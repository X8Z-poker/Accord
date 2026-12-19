//! iOS / host memory diagnostics helper for `accord_ios_memory_diag_json` and on-demand telemetry.
//!
//! Role: queries physical RAM, process-available memory (`os_proc_available_memory()`), and
//! process footprint (`task_info(TASK_VM_INFO).phys_footprint`) on `target_os = "ios"` (or
//! `accord_probe::probe_system_memory` on desktop test hosts), then applies `accord_probe`'s
//! canonical iOS safety cap and missing `increased-memory-limit` entitlement heuristic.
//! Inputs: on-demand OS memory queries (zero timers, zero private APIs).
//! Outputs: serializable `MemoryDiag` and optional `phys_footprint` byte count.
//! Invariants: zero subprocess invocations; cap math always delegates to `accord_probe`.

use anyhow::Result;
use serde::Serialize;

/// JSON payload returned by `accord_ios_memory_diag_json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MemoryDiag {
    pub physical_bytes: u64,
    pub proc_available_bytes: u64,
    pub safe_budget_bytes: u64,
    pub entitlement_suspected_missing: bool,
}

/// Build `MemoryDiag` from raw `(physical_bytes, proc_available_bytes)` using canonical formulas.
pub fn build_memory_diag(physical_bytes: u64, proc_available_bytes: u64) -> MemoryDiag {
    MemoryDiag {
        physical_bytes,
        proc_available_bytes,
        safe_budget_bytes: accord_probe::clamp_ios_available_memory(
            physical_bytes,
            proc_available_bytes,
        ),
        entitlement_suspected_missing: accord_probe::ios_entitlement_suspected_missing(
            physical_bytes,
            proc_available_bytes,
        ),
    }
}

/// Query current process memory diagnostics without spawning any subprocesses.
pub fn query_memory_diag() -> Result<MemoryDiag> {
    let (physical_bytes, proc_available_bytes) = query_raw_memory_bytes()?;
    Ok(build_memory_diag(physical_bytes, proc_available_bytes))
}

#[cfg(target_os = "ios")]
fn query_raw_memory_bytes() -> Result<(u64, u64)> {
    use anyhow::ensure;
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

    let mut phys: u64 = 0;
    let mut len: usize = std::mem::size_of::<u64>();
    // SAFETY: `"hw.memsize\0"` is a static NUL-terminated string, `phys` is a valid 8-byte buffer
    // with `len == size_of::<u64>()`, and `newp` is null with `newlen == 0`.
    let rc = unsafe {
        sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut phys as *mut u64).cast::<c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    ensure!(
        rc == 0 && len == std::mem::size_of::<u64>() && phys > 0,
        "sysctlbyname(hw.memsize) failed (rc={rc}, len={len}, phys={phys})"
    );

    // SAFETY: `os_proc_available_memory()` takes no arguments and returns current Jetsam headroom.
    let proc_avail = unsafe { os_proc_available_memory() } as u64;
    Ok((phys, proc_avail))
}

#[cfg(not(target_os = "ios"))]
fn query_raw_memory_bytes() -> Result<(u64, u64)> {
    accord_probe::probe_system_memory()
}

/// Query current process physical memory footprint (`phys_footprint`) on-demand via Darwin
/// `task_info(mach_task_self_, TASK_VM_INFO, ...)` on iOS/iPadOS. Returns `None` on non-iOS hosts.
#[cfg(target_os = "ios")]
pub fn query_phys_footprint_bytes() -> Option<u64> {
    use std::ffi::c_int;

    // Darwin <mach/task_info.h> public ABI constants (`TASK_VM_INFO = 22`, rev1 = 38 x 32-bit words).
    const TASK_VM_INFO: u32 = 22;
    const KERN_SUCCESS: c_int = 0;
    const TASK_VM_INFO_REV1_COUNT: u32 = 38;

    #[repr(C)]
    #[derive(Default)]
    struct TaskVmInfoRev1 {
        virtual_size: u64,
        region_count: i32,
        page_size: i32,
        resident_size: u64,
        resident_size_peak: u64,
        device: u64,
        device_peak: u64,
        internal: u64,
        internal_peak: u64,
        external: u64,
        external_peak: u64,
        reusable: u64,
        reusable_peak: u64,
        purgeable_volatile_pmap: u64,
        purgeable_volatile_resident: u64,
        purgeable_volatile_virtual: u64,
        compressed: u64,
        compressed_peak: u64,
        compressed_lifetime: u64,
        phys_footprint: u64,
    }

    const _: () = assert!(
        std::mem::size_of::<TaskVmInfoRev1>() == (TASK_VM_INFO_REV1_COUNT as usize) * 4
    );

    unsafe extern "C" {
        static mach_task_self_: u32;
        fn task_info(
            target_task: u32,
            flavor: u32,
            task_info_out: *mut i32,
            task_info_out_cnt: *mut u32,
        ) -> c_int;
    }

    let mut info = TaskVmInfoRev1::default();
    let mut count = TASK_VM_INFO_REV1_COUNT;
    // SAFETY: `mach_task_self_` is the current Mach task port, `info` is an aligned 152-byte
    // (`TASK_VM_INFO_REV1_COUNT` 32-bit words) buffer matching `task_vm_info_rev1`, and `count`
    // matches its exact word capacity.
    let rc = unsafe {
        task_info(
            mach_task_self_,
            TASK_VM_INFO,
            (&mut info as *mut TaskVmInfoRev1).cast::<i32>(),
            &mut count,
        )
    };
    if rc == KERN_SUCCESS && count >= TASK_VM_INFO_REV1_COUNT {
        Some(info.phys_footprint)
    } else {
        None
    }
}

/// Query current process physical memory footprint (`None` on non-iOS test hosts).
#[cfg(not(target_os = "ios"))]
pub fn query_phys_footprint_bytes() -> Option<u64> {
    None
}
