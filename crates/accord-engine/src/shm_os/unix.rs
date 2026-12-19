//! POSIX shared memory backing on verified Linux x86_64/aarch64 (`shm_open` + `ftruncate` +
//! `mmap` + `shm_unlink`) and fail-closed `Unsupported` stub for other Unix targets.
//!
//! - **Inputs**: POSIX shared memory name (`/<name>`), non-zero byte length, and open timeout.
//! - **Outputs**: [`OsShmRegion`] owning the mapped region, file descriptor, and optional unlink name.
//! - **Invariants**: `O_CREAT | O_EXCL` with mode `0o600` and `FD_CLOEXEC`; every error path
//!   closes the descriptor and unlinks the shared memory object before returning.

#[cfg(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod imp {
    use std::ffi::{CString, c_char, c_int, c_void};
    use std::io;
    use std::os::unix::io::{AsRawFd, FromRawFd, IntoRawFd};
    use std::ptr::null_mut;
    use std::time::{Duration, Instant};

    type OffT = i64;

    const F_SETFD: c_int = 2;
    const FD_CLOEXEC: c_int = 1;
    const O_RDWR: c_int = 2;
    const O_CREAT: c_int = 0o100;
    const O_EXCL: c_int = 0o200;

    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_SHARED: c_int = 1;
    const MAP_FAILED: *mut c_void = (-1isize) as *mut c_void;
    const EINTR: i32 = 4;

    // SAFETY: Standard POSIX libc syscalls on verified Linux x86_64/aarch64 ABI (`OffT = i64`).
    unsafe extern "C" {
        fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn ftruncate(fd: c_int, length: OffT) -> c_int;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: OffT,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
    }

    // SAFETY: Standard POSIX shared memory symbols (`librt` on glibc, libc on musl).
    #[cfg_attr(target_env = "gnu", link(name = "rt"))]
    unsafe extern "C" {
        fn shm_open(name: *const c_char, oflag: c_int, mode: u32) -> c_int;
        fn shm_unlink(name: *const c_char) -> c_int;
    }

    pub(crate) struct OsShmRegion {
        name: Option<CString>,
        fd: c_int,
        ptr: *mut u8,
        len: usize,
    }

    impl OsShmRegion {
        pub(crate) fn create_exclusive(name: &str, byte_len: usize) -> io::Result<Self> {
            if byte_len == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "shm byte_len must be > 0",
                ));
            }
            let size_off = OffT::try_from(byte_len).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidInput, "byte_len exceeds off_t::MAX")
            })?;
            let posix_name = format!("/{name}");
            let c_name = CString::new(posix_name)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "interior NUL"))?;
            // SAFETY: `c_name` is a valid NUL-terminated POSIX shm name, `size_off` fits in `OffT`,
            // and every error path closes `fd` and unlinks `c_name` before returning.
            unsafe {
                let fd = shm_open(c_name.as_ptr(), O_CREAT | O_EXCL | O_RDWR, 0o600);
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                if fcntl(fd, F_SETFD, FD_CLOEXEC) < 0 {
                    let err = io::Error::last_os_error();
                    close(fd);
                    shm_unlink(c_name.as_ptr());
                    return Err(err);
                }
                loop {
                    if ftruncate(fd, size_off) == 0 {
                        break;
                    }
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() == Some(EINTR) {
                        continue;
                    }
                    close(fd);
                    shm_unlink(c_name.as_ptr());
                    return Err(err);
                }
                let mapped = mmap(null_mut(), byte_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                if mapped == MAP_FAILED {
                    let err = io::Error::last_os_error();
                    close(fd);
                    shm_unlink(c_name.as_ptr());
                    return Err(err);
                }
                if mapped.is_null() {
                    munmap(mapped, byte_len);
                    close(fd);
                    shm_unlink(c_name.as_ptr());
                    return Err(io::Error::other("mmap returned null pointer"));
                }
                Ok(Self {
                    name: Some(c_name),
                    fd,
                    ptr: mapped as *mut u8,
                    len: byte_len,
                })
            }
        }

        pub(crate) fn open_existing(
            name: &str,
            byte_len: usize,
            timeout: Duration,
        ) -> io::Result<Self> {
            if byte_len == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "shm byte_len must be > 0",
                ));
            }
            let posix_name = format!("/{name}");
            let c_name = CString::new(posix_name)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "interior NUL"))?;
            // SAFETY: `c_name` is NUL-terminated; the opened `fd` is immediately owned by `File`
            // so all error/unwind paths close it automatically until ownership transfers on success.
            unsafe {
                let fd = shm_open(c_name.as_ptr(), O_RDWR, 0);
                if fd < 0 {
                    return Err(io::Error::last_os_error());
                }
                let file = std::fs::File::from_raw_fd(fd);
                if fcntl(file.as_raw_fd(), F_SETFD, FD_CLOEXEC) < 0 {
                    return Err(io::Error::last_os_error());
                }
                let deadline = Instant::now() + timeout;
                let actual_len = loop {
                    let len = file.metadata()?.len();
                    if len >= byte_len as u64 {
                        break len;
                    }
                    if len == 0 && Instant::now() < deadline {
                        std::thread::yield_now();
                        continue;
                    }
                    break len;
                };
                if actual_len < byte_len as u64 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("shm section size {actual_len} < required {byte_len}"),
                    ));
                }
                let mapped = mmap(
                    null_mut(),
                    byte_len,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                );
                if mapped == MAP_FAILED {
                    return Err(io::Error::last_os_error());
                }
                if mapped.is_null() {
                    munmap(mapped, byte_len);
                    return Err(io::Error::other("mmap returned null pointer"));
                }
                Ok(Self {
                    name: None,
                    fd: file.into_raw_fd(),
                    ptr: mapped as *mut u8,
                    len: byte_len,
                })
            }
        }

        pub(crate) fn unlink_early(&mut self) -> io::Result<()> {
            if let Some(ref c_name) = self.name {
                // SAFETY: `c_name` is a valid NUL-terminated POSIX shm name owned by `self`.
                if unsafe { shm_unlink(c_name.as_ptr()) } != 0 {
                    return Err(io::Error::last_os_error());
                }
                self.name = None;
            }
            Ok(())
        }

        pub(crate) fn as_ptr(&self) -> *const u8 {
            self.ptr
        }

        pub(crate) fn as_mut_ptr(&self) -> *mut u8 {
            self.ptr
        }
    }

    impl Drop for OsShmRegion {
        fn drop(&mut self) {
            // SAFETY: `self.ptr`, `self.fd`, and `self.name` are exclusively owned by `self`;
            // unmapping before closing `fd` and clearing each field prevents double-free/unlink.
            unsafe {
                if !self.ptr.is_null() {
                    munmap(self.ptr as *mut c_void, self.len);
                    self.ptr = null_mut();
                }
                if self.fd >= 0 {
                    close(self.fd);
                    self.fd = -1;
                }
                if let Some(c_name) = self.name.take() {
                    shm_unlink(c_name.as_ptr());
                }
            }
        }
    }
}

#[cfg(not(all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod imp {
    use std::io;
    use std::time::Duration;

    pub(crate) struct OsShmRegion;

    impl OsShmRegion {
        pub(crate) fn create_exclusive(_name: &str, _byte_len: usize) -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "shm:// requires verified Windows or Linux x86_64/aarch64 target ABI",
            ))
        }

        pub(crate) fn open_existing(
            _name: &str,
            _byte_len: usize,
            _timeout: Duration,
        ) -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "shm:// requires verified Windows or Linux x86_64/aarch64 target ABI",
            ))
        }

        pub(crate) fn unlink_early(&mut self) -> io::Result<()> {
            Ok(())
        }

        pub(crate) fn as_ptr(&self) -> *const u8 {
            std::ptr::null()
        }

        pub(crate) fn as_mut_ptr(&self) -> *mut u8 {
            std::ptr::null_mut()
        }
    }
}

pub(crate) use imp::OsShmRegion;
