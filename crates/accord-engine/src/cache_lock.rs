//! Exclusive in-process + OS file lock ownership for a canonical `SliceCache` directory.

use anyhow::{Context, ensure};
use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

pub(crate) const CACHE_LOCK_FILENAME: &str = ".accord_cache.lock";
static ACTIVE_CACHE_DIRS: OnceLock<Mutex<BTreeSet<PathBuf>>> = OnceLock::new();

pub(crate) struct CacheDirLock {
    norm_key: PathBuf,
    _lock_file: File,
}

impl CacheDirLock {
    pub(crate) fn acquire(canon_dir: &Path, norm_key: PathBuf) -> anyhow::Result<Self> {
        let reg = ACTIVE_CACHE_DIRS.get_or_init(|| Mutex::new(BTreeSet::new()));
        {
            let mut set = reg.lock().map_err(|_| anyhow::anyhow!("cache dir registry poisoned"))?;
            ensure!(
                set.insert(norm_key.clone()),
                "cache_dir {} is already exclusively owned by an active SliceCache or CachePinGuard",
                canon_dir.display()
            );
        }
        let lock_path = canon_dir.join(CACHE_LOCK_FILENAME);
        let lock_res = (|| -> anyhow::Result<File> {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(&lock_path)
                .with_context(|| format!("failed to open cache lockfile {}", lock_path.display()))?;
            lock_file_exclusive_nonblocking(&f).with_context(|| {
                format!("cache_dir {} is exclusively locked by another process", canon_dir.display())
            })?;
            Ok(f)
        })();
        match lock_res {
            Ok(f) => Ok(Self { norm_key, _lock_file: f }),
            Err(e) => {
                if let Ok(mut set) = reg.lock() {
                    set.remove(&norm_key);
                }
                Err(e)
            }
        }
    }
}

impl Drop for CacheDirLock {
    fn drop(&mut self) {
        if let Some(reg) = ACTIVE_CACHE_DIRS.get() {
            if let Ok(mut set) = reg.lock() {
                set.remove(&self.norm_key);
            }
        }
    }
}

#[cfg(windows)]
fn lock_file_exclusive_nonblocking(file: &File) -> std::io::Result<()> {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x0000_0001;
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;
    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut c_void,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LockFileEx(
            h_file: *mut c_void,
            dw_flags: u32,
            dw_reserved: u32,
            n_number_of_bytes_to_lock_low: u32,
            n_number_of_bytes_to_lock_high: u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
    }
    let mut ov = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 0,
        offset_high: 0,
        h_event: std::ptr::null_mut(),
    };
    let ok = unsafe {
        LockFileEx(
            file.as_raw_handle() as *mut c_void,
            LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
            0,
            1,
            0,
            &mut ov,
        )
    };
    if ok != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(unix)]
fn lock_file_exclusive_nonblocking(file: &File) -> std::io::Result<()> {
    use std::ffi::c_int;
    use std::os::unix::io::AsRawFd;
    const LOCK_EX: c_int = 2;
    const LOCK_NB: c_int = 4;
    unsafe extern "C" {
        fn flock(fd: c_int, operation: c_int) -> c_int;
    }
    let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}
