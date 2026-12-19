//! Windows non-root FFI telemetry readers (`kernel32` and `powrprof`).
//!
//! Role: queries Windows physical memory/pagefile delta (`GlobalMemoryStatusEx`), per-cluster
//! CPU clocks (`CallNtPowerInformation(ProcessorInformation)`), and active worker process RSS
//! (`OpenProcess` + `K32GetProcessMemoryInfo`).
//! Inputs: deduplicated positive `worker_pids`.
//! Outputs: optional memory tuples, `Vec<CpuClusterFreq>`, and summed working-set bytes.
//! Invariants: strictly on-demand with zero background timers; every `unsafe` block carries a
//! `// SAFETY:` justification; all Win32 handles are closed via RAII `WinHandleGuard`.

use super::telemetry::group_cpu_cluster_freqs;
use accord_wire::CpuClusterFreq;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::null;

type BOOL = i32;
type DWORD = u32;
type HANDLE = *mut c_void;
type NTSTATUS = i32;

const ALL_PROCESSOR_GROUPS: u16 = 0xFFFF;
const PROCESS_QUERY_LIMITED_INFORMATION: DWORD = 0x1000;
const POWER_INFO_PROCESSOR_INFORMATION: u32 = 11;
const STATUS_SUCCESS: NTSTATUS = 0;

#[repr(C)]
struct MemoryStatusEx {
    dw_length: DWORD,
    dw_memory_load: DWORD,
    ull_total_phys: u64,
    ull_avail_phys: u64,
    ull_total_page_file: u64,
    ull_avail_page_file: u64,
    ull_total_virtual: u64,
    ull_avail_virtual: u64,
    ull_avail_extended_virtual: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ProcessorPowerInformation {
    number: u32,
    max_mhz: u32,
    current_mhz: u32,
    mhz_limit: u32,
    max_idle_state: u32,
    current_idle_state: u32,
}

#[repr(C)]
#[derive(Default)]
struct ProcessMemoryCounters {
    cb: DWORD,
    page_fault_count: DWORD,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> BOOL;
    fn GetActiveProcessorCount(group_number: u16) -> DWORD;
    fn OpenProcess(
        dw_desired_access: DWORD,
        b_inherit_handle: BOOL,
        dw_process_id: DWORD,
    ) -> HANDLE;
    fn CloseHandle(h_object: HANDLE) -> BOOL;
    fn K32GetProcessMemoryInfo(
        process: HANDLE,
        ppsmem_counters: *mut ProcessMemoryCounters,
        cb: DWORD,
    ) -> BOOL;
}

#[link(name = "powrprof")]
unsafe extern "system" {
    fn CallNtPowerInformation(
        information_level: u32,
        input_buffer: *const c_void,
        input_buffer_length: u32,
        output_buffer: *mut c_void,
        output_buffer_length: u32,
    ) -> NTSTATUS;
}

struct WinHandleGuard(HANDLE);

impl Drop for WinHandleGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is a valid non-null Win32 process handle owned exclusively by this guard.
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

pub(super) fn query_memory() -> Option<(u64, u64, Option<u64>)> {
    let mut status = MemoryStatusEx {
        dw_length: size_of::<MemoryStatusEx>() as DWORD,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is initialized with `dw_length == size_of::<MemoryStatusEx>()`.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 || status.ull_total_phys == 0 {
        return None;
    }
    let swap_used = if status.ull_total_page_file > status.ull_total_phys {
        let commit_used = status
            .ull_total_page_file
            .saturating_sub(status.ull_avail_page_file);
        let phys_used = status.ull_total_phys.saturating_sub(status.ull_avail_phys);
        Some(commit_used.saturating_sub(phys_used))
    } else {
        None
    };
    Some((status.ull_total_phys, status.ull_avail_phys, swap_used))
}

pub(super) fn query_cpu_cluster_freqs() -> Option<Vec<CpuClusterFreq>> {
    // SAFETY: `GetActiveProcessorCount(ALL_PROCESSOR_GROUPS)` takes a plain value argument.
    let active_count = unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) } as usize;
    let n_cpus = if active_count > 0 {
        active_count
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    };
    if n_cpus == 0 || n_cpus > 4_096 {
        return None;
    }
    let mut info = vec![ProcessorPowerInformation::default(); n_cpus];
    let out_bytes =
        u32::try_from(info.len().checked_mul(size_of::<ProcessorPowerInformation>())?).ok()?;
    // SAFETY: `info` is a contiguous writable buffer sized to `out_bytes` matching
    // `n_cpus * size_of::<ProcessorPowerInformation>()` for `ProcessorInformation` (11).
    let status = unsafe {
        CallNtPowerInformation(
            POWER_INFO_PROCESSOR_INFORMATION,
            null(),
            0,
            info.as_mut_ptr().cast::<c_void>(),
            out_bytes,
        )
    };
    if status != STATUS_SUCCESS {
        return None;
    }
    let samples: Vec<(u32, Option<u32>)> = info
        .iter()
        .map(|p| (p.current_mhz, (p.max_mhz > 0).then_some(p.max_mhz)))
        .collect();
    group_cpu_cluster_freqs(&samples)
}

pub(super) fn query_worker_rss_bytes(pids: &[u32]) -> Option<u64> {
    let mut total = 0u64;
    let mut saw_any = false;
    for &pid in pids {
        // SAFETY: `OpenProcess` with `PROCESS_QUERY_LIMITED_INFORMATION` is read-only; the
        // returned handle is checked for null and released deterministically by `WinHandleGuard`.
        let raw = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if raw.is_null() {
            continue;
        }
        let handle = WinHandleGuard(raw);
        let mut pmc = ProcessMemoryCounters {
            cb: size_of::<ProcessMemoryCounters>() as DWORD,
            ..ProcessMemoryCounters::default()
        };
        // SAFETY: `handle.0` is a valid process handle and `pmc.cb` matches the struct size.
        let ok = unsafe {
            K32GetProcessMemoryInfo(
                handle.0,
                &mut pmc,
                size_of::<ProcessMemoryCounters>() as DWORD,
            )
        };
        if ok != 0 {
            total = total.saturating_add(pmc.working_set_size as u64);
            saw_any = true;
        }
    }
    saw_any.then_some(total)
}
