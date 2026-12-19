//! Platform-native handle-based OS primitives for `fs_safety` (Unix POSIX `*at` and Windows Win32).
//!
//! - **Inputs**: Open directory/file handles, leaf names, and filesystem paths from `fs_safety`.
//! - **Outputs**: Race-free handle-anchored directory creation, exclusive file creation, identity
//!   queries, and atomic link/rename/unlink primitives.
//! - **Invariants**: Unix POSIX `*at` implementations stay inline here while Windows Win32 handle
//!   primitives live in `win.rs` and are re-exported under `#[cfg(windows)]`.

#[cfg(windows)]
mod win;
#[cfg(windows)]
pub(crate) use win::*;

#[cfg(unix)]
use crate::fs_safety::FileIdentity;
#[cfg(unix)]
use std::fs::File;
#[cfg(unix)]
use std::io;
#[cfg(unix)]
use std::path::Path;

#[cfg(unix)]
pub(crate) const UNIX_AT_REMOVEDIR: core::ffi::c_int = {
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        0x0080
    }
    #[cfg(not(any(target_os = "macos", target_os = "ios")))]
    {
        0x0200
    }
};

#[cfg(unix)]
pub(crate) fn open_dir_handle(dir: &Path) -> io::Result<File> {
    File::open(dir)
}

#[cfg(unix)]
pub(crate) fn file_identity_from_open_file(file: &File) -> io::Result<FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    let meta = file.metadata()?;
    Ok(FileIdentity::Unix {
        dev: meta.dev(),
        ino: meta.ino(),
    })
}

#[cfg(unix)]
pub(crate) fn file_identity_os(path: &Path) -> io::Result<FileIdentity> {
    use std::os::unix::fs::MetadataExt;
    let meta = std::fs::metadata(path)?;
    Ok(FileIdentity::Unix {
        dev: meta.dev(),
        ino: meta.ino(),
    })
}

#[cfg(unix)]
pub(crate) fn file_identity_os_nofollow(path: &Path) -> io::Result<Option<FileIdentity>> {
    use std::os::unix::fs::MetadataExt;
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Ok(None);
            }
            Ok(Some(FileIdentity::Unix {
                dev: meta.dev(),
                ino: meta.ino(),
            }))
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}

#[cfg(unix)]
pub(crate) fn unix_mkdirat_0700(parent_handle: &File, leaf: &str) -> io::Result<()> {
    use core::ffi::{c_char, c_int};
    use std::ffi::CString;
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn mkdirat(dirfd: c_int, pathname: *const c_char, mode: u32) -> c_int;
    }
    let c = CString::new(leaf).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL"))?;
    let rc = unsafe { mkdirat(parent_handle.as_raw_fd(), c.as_ptr(), 0o700) };
    if rc == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

#[cfg(all(
    unix,
    not(any(
        target_os = "linux",
        target_os = "android",
        target_os = "macos",
        target_os = "ios"
    ))
))]
compile_error!("unsupported Unix target_os for raw O_DIRECTORY/O_NOFOLLOW/O_CLOEXEC flags");

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    not(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64"
    ))
))]
compile_error!("unsupported Linux/Android target_arch for raw O_DIRECTORY/O_NOFOLLOW/O_CLOEXEC flags");

#[cfg(unix)]
const UNIX_O_DIRECTORY: core::ffi::c_int = {
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "aarch64", target_arch = "arm")
    ))]
    {
        0o40000
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "riscv32",
            target_arch = "loongarch64"
        )
    ))]
    {
        0o200000
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        0x0010_0000
    }
};

#[cfg(unix)]
const UNIX_O_NOFOLLOW: core::ffi::c_int = {
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "aarch64", target_arch = "arm")
    ))]
    {
        0o100000
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "riscv32",
            target_arch = "loongarch64"
        )
    ))]
    {
        0o400000
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        0x0100
    }
};

#[cfg(unix)]
const UNIX_O_CLOEXEC: core::ffi::c_int = {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        0o2000000
    }
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    {
        0x0100_0000
    }
};

#[cfg(unix)]
pub(crate) fn unix_open_stage_dir_nofollow(parent_handle: &File, leaf: &str) -> io::Result<File> {
    use core::ffi::{c_char, c_int};
    use std::ffi::CString;
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::io::{AsRawFd, FromRawFd};
    const O_RDONLY: c_int = 0;
    unsafe extern "C" {
        fn openat(dirfd: c_int, pathname: *const c_char, flags: c_int, ...) -> c_int;
        fn geteuid() -> u32;
    }
    let c = CString::new(leaf).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL"))?;
    let fd = unsafe {
        openat(
            parent_handle.as_raw_fd(),
            c.as_ptr(),
            O_RDONLY | UNIX_O_DIRECTORY | UNIX_O_NOFOLLOW | UNIX_O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    let dir_file = unsafe { File::from_raw_fd(fd) };
    let meta = dir_file.metadata()?;
    let my_uid = unsafe { geteuid() };
    if !meta.is_dir() || meta.uid() != my_uid || (meta.mode() & 0o777) != 0o700 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "staging directory ownership or 0700 mode check failed",
        ));
    }
    Ok(dir_file)
}

#[cfg(unix)]
pub(crate) fn unix_open_exclusive_part(stage_dir_handle: &File, leaf: &str) -> io::Result<File> {
    use core::ffi::{c_char, c_int};
    use std::ffi::CString;
    use std::os::unix::io::{AsRawFd, FromRawFd};
    const O_RDWR: c_int = 2;
    const O_CREAT: c_int = {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            0x0200
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            0o100
        }
    };
    const O_EXCL: c_int = {
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        {
            0x0800
        }
        #[cfg(not(any(target_os = "macos", target_os = "ios")))]
        {
            0o200
        }
    };
    unsafe extern "C" {
        fn openat(dirfd: c_int, pathname: *const c_char, flags: c_int, ...) -> c_int;
    }
    let c = CString::new(leaf).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL"))?;
    let fd = unsafe {
        openat(
            stage_dir_handle.as_raw_fd(),
            c.as_ptr(),
            O_RDWR | O_CREAT | O_EXCL | UNIX_O_NOFOLLOW | UNIX_O_CLOEXEC,
            0o600u32,
        )
    };
    if fd < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(unsafe { File::from_raw_fd(fd) })
    }
}

#[cfg(unix)]
pub(crate) fn unix_linkat(
    src_dir: &File,
    src_leaf: &str,
    dst_dir: &File,
    dst_leaf: &str,
) -> io::Result<()> {
    use core::ffi::{c_char, c_int};
    use std::ffi::CString;
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn linkat(
            olddirfd: c_int,
            oldpath: *const c_char,
            newdirfd: c_int,
            newpath: *const c_char,
            flags: c_int,
        ) -> c_int;
    }
    let s = CString::new(src_leaf).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL"))?;
    let d = CString::new(dst_leaf).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL"))?;
    let rc = unsafe { linkat(src_dir.as_raw_fd(), s.as_ptr(), dst_dir.as_raw_fd(), d.as_ptr(), 0) };
    if rc == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

#[cfg(unix)]
pub(crate) fn unix_renameat(
    src_dir: &File,
    src_leaf: &str,
    dst_dir: &File,
    dst_leaf: &str,
) -> io::Result<()> {
    use core::ffi::{c_char, c_int};
    use std::ffi::CString;
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn renameat(
            olddirfd: c_int,
            oldpath: *const c_char,
            newdirfd: c_int,
            newpath: *const c_char,
        ) -> c_int;
    }
    let s = CString::new(src_leaf).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL"))?;
    let d = CString::new(dst_leaf).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL"))?;
    let rc = unsafe { renameat(src_dir.as_raw_fd(), s.as_ptr(), dst_dir.as_raw_fd(), d.as_ptr()) };
    if rc == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}

#[cfg(unix)]
pub(crate) fn unix_unlinkat(
    dir_handle: &File,
    leaf: &str,
    flags: core::ffi::c_int,
) -> io::Result<()> {
    use core::ffi::{c_char, c_int};
    use std::ffi::CString;
    use std::os::unix::io::AsRawFd;
    unsafe extern "C" {
        fn unlinkat(dirfd: c_int, pathname: *const c_char, flags: c_int) -> c_int;
    }
    let c = CString::new(leaf).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL"))?;
    let rc = unsafe { unlinkat(dir_handle.as_raw_fd(), c.as_ptr(), flags) };
    if rc == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
}
