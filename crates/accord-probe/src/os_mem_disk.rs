//! Direct OS ABI system memory and filesystem disk-space probes.
//!
//! Role: queries host physical/available RAM and filesystem capacity across Windows, Linux/Android
//! 64-bit, macOS, and iOS/iPadOS without external crates.
//! Inputs: filesystem paths (for disk space) and raw memory readings (for pure parser/clamp helpers).
//! Outputs: `(total_bytes, available_bytes)` tuples and iOS Jetsam-safe memory budget helpers.
//! Invariants: iOS paths use direct Darwin C FFI (`sysctlbyname`, `os_proc_available_memory`,
//! `statvfs`) and never spawn subprocesses.

use anyhow::{Context, Result, bail, ensure};
use std::path::Path;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

/// Clamp iOS `os_proc_available_memory()` to a Jetsam-safe working budget.
///
/// Caps available memory at 74% of physical RAM on `<= 10 GiB` devices and 88% on `> 10 GiB`
/// devices. Falls back to 50% of physical RAM when `proc_avail_bytes == 0`.
pub fn clamp_ios_available_memory(total_bytes: u64, proc_avail_bytes: u64) -> u64 {
    if proc_avail_bytes == 0 {
        return ((u128::from(total_bytes) * 50) / 100) as u64;
    }
    let pct: u128 = if total_bytes <= 10 * GIB { 74 } else { 88 };
    let cap = ((u128::from(total_bytes) * pct) / 100) as u64;
    proc_avail_bytes.min(cap)
}

/// Heuristic detecting when `com.apple.developer.kernel.increased-memory-limit` appears missing
/// on a `>= 7 GiB` iOS/iPadOS device (`0 < proc_avail_bytes < 3.5 GiB`).
pub fn ios_entitlement_suspected_missing(total_bytes: u64, proc_avail_bytes: u64) -> bool {
    total_bytes >= 7 * GIB && proc_avail_bytes > 0 && proc_avail_bytes < 3584 * MIB
}

/// Query `(total_bytes, available_bytes)` of host physical RAM.
#[cfg(windows)]
pub fn probe_system_memory() -> Result<(u64, u64)> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is initialized with its exact struct byte size.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        let os_err = std::io::Error::last_os_error();
        bail!("GlobalMemoryStatusEx failed: {os_err}");
    }
    ensure!(
        status.ull_total_phys > 0,
        "GlobalMemoryStatusEx reported 0 total RAM"
    );
    Ok((status.ull_total_phys, status.ull_avail_phys))
}

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub fn probe_system_memory() -> Result<(u64, u64)> {
    let meminfo =
        std::fs::read_to_string("/proc/meminfo").context("failed to read /proc/meminfo")?;
    parse_linux_meminfo(&meminfo)
}

#[cfg(target_os = "macos")]
pub fn probe_system_memory() -> Result<(u64, u64)> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .context("failed to execute sysctl -n hw.memsize")?;
    ensure!(out.status.success(), "sysctl -n hw.memsize failed");
    let total: u64 = String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse()
        .context("invalid hw.memsize value")?;
    ensure!(total > 0, "sysctl reported 0 hw.memsize");

    let avail = probe_macos_vm_stat_free(total).unwrap_or(total / 2);
    Ok((total, avail.min(total)))
}

#[cfg(target_os = "macos")]
fn probe_macos_vm_stat_free(total: u64) -> Option<u64> {
    let out = std::process::Command::new("vm_stat").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let page_bytes = crate::cpu::probe_os_page_bytes();
    parse_macos_vm_stat(&String::from_utf8_lossy(&out.stdout), page_bytes)
        .map(|avail| avail.min(total))
}

#[cfg(target_os = "ios")]
pub fn probe_system_memory() -> Result<(u64, u64)> {
    use std::ffi::{c_char, c_int, c_void};

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
        fn os_proc_available_memory() -> usize;
    }

    let mut total: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `c"hw.memsize"` is NUL-terminated; `total` is an initialized 8-byte output buffer
    // whose exact length is passed via `len`, and `newp` is null with `newlen = 0`.
    let rc = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut total as *mut u64).cast::<c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 {
        let os_err = std::io::Error::last_os_error();
        bail!("sysctlbyname(hw.memsize) failed: {os_err}");
    }
    ensure!(total > 0, "sysctlbyname(hw.memsize) reported 0 bytes");

    // SAFETY: `os_proc_available_memory` takes no arguments and returns current Jetsam headroom.
    let proc_avail = unsafe { os_proc_available_memory() } as u64;
    let safe_avail = clamp_ios_available_memory(total, proc_avail);
    Ok((total, safe_avail.min(total)))
}

#[cfg(not(any(
    windows,
    target_os = "macos",
    target_os = "ios",
    all(
        any(target_os = "linux", target_os = "android"),
        target_pointer_width = "64",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
)))]
pub fn probe_system_memory() -> Result<(u64, u64)> {
    bail!(
        "system memory probe is unsupported on {}/{} ({}-bit)",
        std::env::consts::OS,
        std::env::consts::ARCH,
        usize::BITS
    )
}

/// Parse macOS `vm_stat` output to estimate available memory (`free + inactive + speculative`).
pub fn parse_macos_vm_stat(text: &str, page_bytes: u64) -> Option<u64> {
    let mut free_pages = 0u64;
    let mut saw_any = false;
    for line in text.lines() {
        let lower = line.to_ascii_lowercase();
        if lower.starts_with("pages free:")
            || lower.starts_with("pages inactive:")
            || lower.starts_with("pages speculative:")
        {
            if let Some((_, rhs)) = line.split_once(':') {
                let digits = rhs.trim().trim_end_matches('.');
                if let Ok(n) = digits.parse::<u64>() {
                    free_pages = free_pages.saturating_add(n);
                    saw_any = true;
                }
            }
        }
    }
    saw_any.then(|| free_pages.saturating_mul(page_bytes))
}

/// Strictly parse Linux `/proc/meminfo`, requiring both `MemTotal` and `MemAvailable` in `kB`.
pub fn parse_linux_meminfo(meminfo: &str) -> Result<(u64, u64)> {
    let mut total_kib: Option<u64> = None;
    let mut avail_kib: Option<u64> = None;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = Some(parse_meminfo_kib(rest, "MemTotal")?);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = Some(parse_meminfo_kib(rest, "MemAvailable")?);
        }
    }
    let total = total_kib
        .context("/proc/meminfo missing MemTotal")?
        .checked_mul(1024)
        .context("MemTotal byte calculation overflow")?;
    let avail = avail_kib
        .context("/proc/meminfo missing MemAvailable")?
        .checked_mul(1024)
        .context("MemAvailable byte calculation overflow")?;
    ensure!(total > 0, "/proc/meminfo reported 0 MemTotal");
    Ok((total, avail))
}

fn parse_meminfo_kib(rest: &str, field: &str) -> Result<u64> {
    let mut parts = rest.split_whitespace();
    let num_str = parts
        .next()
        .with_context(|| format!("{field} missing value in /proc/meminfo"))?;
    let unit = parts
        .next()
        .with_context(|| format!("{field} missing unit in /proc/meminfo"))?;
    ensure!(
        unit == "kB",
        "{field} expected unit `kB` in /proc/meminfo, got {unit:?}"
    );
    num_str
        .parse::<u64>()
        .with_context(|| format!("invalid integer for {field} in /proc/meminfo"))
}

/// Normalize a Windows directory path for `GetDiskFreeSpaceExW` (adds required trailing `\` on UNC).
pub fn normalize_windows_disk_path(path: &Path) -> Result<Vec<u16>> {
    #[cfg(windows)]
    let raw_units: Vec<u16> = {
        use std::os::windows::ffi::OsStrExt;
        path.as_os_str().encode_wide().collect()
    };
    #[cfg(not(windows))]
    let raw_units: Vec<u16> = path.to_string_lossy().encode_utf16().collect();

    ensure!(!raw_units.is_empty(), "disk path must not be empty");
    ensure!(
        !raw_units.contains(&0),
        "disk path must not contain interior NUL bytes"
    );

    let mut wide = raw_units;
    let is_unc = wide.len() >= 2 && wide[0] == b'\\' as u16 && wide[1] == b'\\' as u16;
    if is_unc && wide.last() != Some(&(b'\\' as u16)) {
        wide.push(b'\\' as u16);
    }
    wide.push(0);
    Ok(wide)
}

/// Query `(total_bytes, free_bytes)` for the filesystem containing `path`.
#[cfg(windows)]
pub fn probe_disk_space(path: &Path) -> Result<(u64, u64)> {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }

    let wide = normalize_windows_disk_path(path)?;
    let mut avail_caller = 0u64;
    let mut total_bytes = 0u64;
    let mut total_free = 0u64;
    // SAFETY: `wide` is NUL-terminated UTF-16 without interior NULs and outputs are stack locals.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            wide.as_ptr(),
            &mut avail_caller,
            &mut total_bytes,
            &mut total_free,
        )
    };
    if ok == 0 {
        let os_err = std::io::Error::last_os_error();
        bail!(
            "GetDiskFreeSpaceExW failed for {}: {os_err}",
            path.display()
        );
    }
    Ok((total_bytes, avail_caller))
}

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    target_pointer_width = "64",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub fn probe_disk_space(path: &Path) -> Result<(u64, u64)> {
    use std::ffi::{CString, c_char};
    use std::os::unix::ffi::OsStrExt;

    #[repr(C)]
    struct LinuxStatVfs64 {
        f_bsize: u64,
        f_frsize: u64,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_favail: u64,
        f_fsid: u64,
        f_flag: u64,
        f_namemax: u64,
        __f_spare: [i32; 6],
    }

    unsafe extern "C" {
        fn statvfs(path: *const c_char, buf: *mut LinuxStatVfs64) -> i32;
    }

    let c_path = CString::new(path.as_os_str().as_bytes())
        .with_context(|| format!("invalid path for statvfs: {}", path.display()))?;
    let mut st: LinuxStatVfs64 = unsafe { std::mem::zeroed() };
    // SAFETY: `c_path` is NUL-terminated and `st` matches 64-bit Linux `struct statvfs` (112 B).
    let rc = unsafe { statvfs(c_path.as_ptr(), &mut st) };
    if rc != 0 {
        let os_err = std::io::Error::last_os_error();
        bail!("statvfs failed for {}: {os_err}", path.display());
    }
    let frag = if st.f_frsize > 0 {
        st.f_frsize
    } else {
        st.f_bsize
    };
    let total = st
        .f_blocks
        .checked_mul(frag)
        .context("statvfs total byte overflow")?;
    let avail = st
        .f_bavail
        .checked_mul(frag)
        .context("statvfs free byte overflow")?;
    Ok((total, avail))
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn probe_disk_space(path: &Path) -> Result<(u64, u64)> {
    use std::ffi::{CString, c_char};
    use std::os::unix::ffi::OsStrExt;

    // macOS `struct statvfs` ABI (Darwin 64-bit).
    #[repr(C)]
    struct DarwinStatVfs {
        f_bsize: u64,
        f_frsize: u64,
        f_blocks: u32,
        f_bfree: u32,
        f_bavail: u32,
        f_files: u32,
        f_ffree: u32,
        f_favail: u32,
        f_fsid: u64,
        f_flag: u64,
        f_namemax: u64,
    }

    unsafe extern "C" {
        fn statvfs(path: *const c_char, buf: *mut DarwinStatVfs) -> i32;
    }

    let c_path = CString::new(path.as_os_str().as_bytes())
        .with_context(|| format!("invalid path for statvfs: {}", path.display()))?;
    let mut st: DarwinStatVfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { statvfs(c_path.as_ptr(), &mut st) };
    if rc != 0 {
        let os_err = std::io::Error::last_os_error();
        bail!("statvfs failed for {}: {os_err}", path.display());
    }
    let frag = if st.f_frsize > 0 {
        st.f_frsize
    } else {
        st.f_bsize
    };
    let total = u64::from(st.f_blocks)
        .checked_mul(frag)
        .context("statvfs total byte overflow")?;
    let avail = u64::from(st.f_bavail)
        .checked_mul(frag)
        .context("statvfs free byte overflow")?;
    Ok((total, avail))
}

#[cfg(not(any(
    windows,
    target_os = "macos",
    target_os = "ios",
    all(
        any(target_os = "linux", target_os = "android"),
        target_pointer_width = "64",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
)))]
pub fn probe_disk_space(_path: &Path) -> Result<(u64, u64)> {
    bail!(
        "disk space probe is unsupported on {}/{} ({}-bit)",
        std::env::consts::OS,
        std::env::consts::ARCH,
        usize::BITS
    )
}
