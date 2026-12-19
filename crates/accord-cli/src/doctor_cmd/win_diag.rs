//! Zero-subprocess Win32 registry and power-policy probe for `accord doctor`.
//!
//! Input: read-only queries against `advapi32.dll`, `powrprof.dll`, and `accord_probe`.
//! Output: `WindowsPerfSnapshot` passed to `win_eval::evaluate_windows_perf_diagnostics`.
//! Invariants: loads system DLLs exclusively with `LOAD_LIBRARY_SEARCH_SYSTEM32` and
//! releases all DLL and `LocalFree` handles deterministically on exit.

use super::win_eval::{WinGuid, WindowsPerfSnapshot};
use core::ffi::{c_char, c_void};

type Hkey = isize;
const HKEY_LOCAL_MACHINE: Hkey = -2147483646; // 0x80000002 sign-extended
const RRF_RT_REG_SZ: u32 = 0x0000_0002;
const RRF_RT_REG_DWORD: u32 = 0x0000_0010;
const ERROR_SUCCESS: u32 = 0;

static GUID_SUB_PROCESSOR: WinGuid = WinGuid {
    data1: 0x5453_3251,
    data2: 0x82be,
    data3: 0x4824,
    data4: [0x96, 0xc1, 0x47, 0xb6, 0x0b, 0x74, 0x0d, 0x00],
};
static GUID_CPMINCORES: WinGuid = WinGuid {
    data1: 0x0cc5_b647,
    data2: 0xc1df,
    data3: 0x4637,
    data4: [0x89, 0x1a, 0xde, 0xc3, 0x5c, 0x31, 0x85, 0x83],
};
static GUID_CPMINCORES1: WinGuid = WinGuid {
    data1: 0x0cc5_b647,
    data2: 0xc1df,
    data3: 0x4637,
    data4: [0x89, 0x1a, 0xde, 0xc3, 0x5c, 0x31, 0x85, 0x84],
};

type RegGetValueWFn = unsafe extern "system" fn(
    Hkey,
    *const u16,
    *const u16,
    u32,
    *mut u32,
    *mut c_void,
    *mut u32,
) -> u32;
type PowerGetActiveSchemeFn = unsafe extern "system" fn(Hkey, *mut *mut WinGuid) -> u32;
type PowerReadACValueIndexFn = unsafe extern "system" fn(
    Hkey,
    *const WinGuid,
    *const WinGuid,
    *const WinGuid,
    *mut u32,
) -> u32;

const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

// SAFETY: Standard `kernel32.dll` Win32 dynamic-loading and `LocalFree` symbols with matching
// `extern "system"` ABI signatures.
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryExW(
        lp_lib_file_name: *const u16,
        h_file: *mut c_void,
        dw_flags: u32,
    ) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *const c_void;
    fn LocalFree(hmem: *mut c_void) -> *mut c_void;
}

struct DllHandle(*mut c_void);
impl DllHandle {
    fn load(name: &str) -> Option<Self> {
        let wide = to_wide(name);
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 DLL name, `h_file` is null per
        // `LoadLibraryExW` contract, and `LOAD_LIBRARY_SEARCH_SYSTEM32` restricts loading to
        // System32. Returned non-null handle is owned and freed by `Drop`.
        let h = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                core::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        (!h.is_null()).then_some(Self(h))
    }
    fn proc_addr(&self, symbol: &core::ffi::CStr) -> Option<*const c_void> {
        // SAFETY: `self.0` is a live module handle from `LoadLibraryExW` and `symbol` is a valid
        // NUL-terminated export name.
        let p = unsafe { GetProcAddress(self.0, symbol.as_ptr()) };
        (!p.is_null()).then_some(p)
    }
}
impl Drop for DllHandle {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a live non-null module handle owned exclusively by this guard.
        unsafe {
            let _ = FreeLibrary(self.0);
        }
    }
}

fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(core::iter::once(0)).collect()
}

fn read_hklm_dword(reg_get: RegGetValueWFn, subkey: &str, value: &str) -> Option<u32> {
    let sk = to_wide(subkey);
    let vn = to_wide(value);
    let mut data: u32 = 0;
    let mut size: u32 = core::mem::size_of::<u32>() as u32;
    // SAFETY: `sk` and `vn` are NUL-terminated UTF-16 strings; `data` is a writable 4-byte `u32`
    // buffer with `size == 4` and `RRF_RT_REG_DWORD` restricts output to a 4-byte `REG_DWORD`.
    let rc = unsafe {
        reg_get(
            HKEY_LOCAL_MACHINE,
            sk.as_ptr(),
            vn.as_ptr(),
            RRF_RT_REG_DWORD,
            core::ptr::null_mut(),
            (&raw mut data).cast(),
            &raw mut size,
        )
    };
    (rc == ERROR_SUCCESS && size as usize == core::mem::size_of::<u32>()).then_some(data)
}

fn read_hklm_sz(reg_get: RegGetValueWFn, subkey: &str, value: &str) -> Option<String> {
    let sk = to_wide(subkey);
    let vn = to_wide(value);
    let mut buf = [0u16; 128];
    let mut size: u32 = (buf.len() * 2) as u32;
    // SAFETY: `sk` and `vn` are NUL-terminated UTF-16 strings; `buf` provides `size` writable
    // bytes (`256` bytes) and `RRF_RT_REG_SZ` guarantees NUL-terminated UTF-16 output on success.
    let rc = unsafe {
        reg_get(
            HKEY_LOCAL_MACHINE,
            sk.as_ptr(),
            vn.as_ptr(),
            RRF_RT_REG_SZ,
            core::ptr::null_mut(),
            buf.as_mut_ptr().cast(),
            &raw mut size,
        )
    };
    if rc != ERROR_SUCCESS {
        return None;
    }
    let max_u16 = (size as usize / 2).min(buf.len());
    let len = buf[..max_u16]
        .iter()
        .position(|&c| c == 0)
        .unwrap_or(max_u16);
    Some(String::from_utf16_lossy(&buf[..len]))
}

pub(super) fn probe_windows_perf_snapshot() -> WindowsPerfSnapshot {
    let mut snap = WindowsPerfSnapshot::default();

    if let Some(advapi) = DllHandle::load("advapi32.dll")
        && let Some(ptr) = advapi.proc_addr(c"RegGetValueW")
    {
        // SAFETY: `ptr` is a non-null `RegGetValueW` export from System32 `advapi32.dll` matching
        // `RegGetValueWFn`, and `advapi` remains loaded for the entire scope of its calls.
        let reg_get: RegGetValueWFn = unsafe { core::mem::transmute(ptr) };
        snap.hw_sch_mode = read_hklm_dword(
            reg_get,
            r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers",
            "HwSchMode",
        );
        snap.overlay_ac_scheme = read_hklm_sz(
            reg_get,
            r"SYSTEM\CurrentControlSet\Control\Power\User\PowerSchemes",
            "ActiveOverlayAcPowerScheme",
        );
    }

    if let Some(powr) = DllHandle::load("powrprof.dll")
        && let Some(get_ptr) = powr.proc_addr(c"PowerGetActiveScheme")
        && let Some(read_ptr) = powr.proc_addr(c"PowerReadACValueIndex")
    {
        // SAFETY: `get_ptr` is a non-null `PowerGetActiveScheme` export from System32
        // `powrprof.dll` matching `PowerGetActiveSchemeFn`, while `powr` remains loaded.
        let get_scheme: PowerGetActiveSchemeFn = unsafe { core::mem::transmute(get_ptr) };
        // SAFETY: `read_ptr` is a non-null `PowerReadACValueIndex` export from System32
        // `powrprof.dll` matching `PowerReadACValueIndexFn`, while `powr` remains loaded.
        let read_ac: PowerReadACValueIndexFn = unsafe { core::mem::transmute(read_ptr) };
        // SAFETY: `PowerGetActiveScheme` allocates a `WinGuid` via `LocalAlloc` on `ERROR_SUCCESS`;
        // we verify `!ptr.is_null()`, copy out the `Copy` value, and immediately release it with
        // `LocalFree`. Subsequent `PowerReadACValueIndex` calls pass valid `WinGuid` and `u32`
        // pointers while `powr` remains loaded.
        unsafe {
            let mut ptr: *mut WinGuid = core::ptr::null_mut();
            if get_scheme(0, &raw mut ptr) == ERROR_SUCCESS && !ptr.is_null() {
                let active = ptr.read_unaligned();
                let _ = LocalFree(ptr.cast());
                snap.active_scheme = Some(active);

                let mut c0 = 0u32;
                if read_ac(
                    0,
                    &raw const active,
                    &raw const GUID_SUB_PROCESSOR,
                    &raw const GUID_CPMINCORES,
                    &raw mut c0,
                ) == ERROR_SUCCESS
                {
                    snap.cpmincores_ac = Some(c0);
                }

                let mut c1 = 0u32;
                if read_ac(
                    0,
                    &raw const active,
                    &raw const GUID_SUB_PROCESSOR,
                    &raw const GUID_CPMINCORES1,
                    &raw mut c1,
                ) == ERROR_SUCCESS
                {
                    snap.cpmincores1_ac = Some(c1);
                }
            }
        }
    }

    if let Ok((tot, free)) = accord_probe::probe_system_memory() {
        snap.ram_total_bytes = Some(tot);
        snap.ram_free_bytes = Some(free);
    }

    let dxgi_adapters = accord_probe::dxgi_win::enumerate_dxgi_adapters();
    if !dxgi_adapters.is_empty() {
        let host_ram_free = snap.ram_free_bytes.unwrap_or(0);
        let discrete_count = dxgi_adapters
            .iter()
            .filter(|obs| {
                let mem = accord_probe::resolve_dxgi_memory(obs, host_ram_free);
                mem.total_bytes > 0 && !mem.is_unified_memory
            })
            .count();
        snap.discrete_gpu_count = Some(discrete_count);
    }

    snap
}
