//! Dynamic `dxgi.dll` COM FFI probe for Windows multi-vendor GPUs (NVIDIA, AMD, Intel, Qualcomm).
//!
//! Uses `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_SYSTEM32)` / `GetProcAddress("CreateDXGIFactory1")` with zero external crates:
//! - `IDXGIFactory1::EnumAdapters1` (vtable slot 12)
//! - `IDXGIAdapter1::GetDesc1` (vtable slot 10)
//! - `IDXGIAdapter3::QueryVideoMemoryInfo` (vtable slot 14)
//! - Skips software/remote adapters (`flags & (SOFTWARE | REMOTE) != 0`, Microsoft Basic Render Driver).
//! - On UMA/APU (`NON_LOCAL.budget == 0`), sets `is_unified = true` and NEVER sums `LOCAL + NON_LOCAL`.

use crate::types::GpuVendor;

/// Raw DXGI adapter observation before classification and deduplication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DxgiAdapterObservation {
    pub adapter_index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub luid_low: u32,
    pub luid_high: i32,
    pub flags: u32,
    pub dedicated_video_memory: u64,
    pub shared_system_memory: u64,
    pub local_budget: Option<u64>,
    pub local_usage: Option<u64>,
    pub non_local_budget: Option<u64>,
}

/// Derived memory & UMA properties from a DXGI adapter observation (pure, unit-testable on all OSes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DxgiResolvedMemory {
    pub vendor: GpuVendor,
    pub is_unified_memory: bool,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

const DXGI_ADAPTER_FLAG_REMOTE: u32 = 1;
const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
const MS_BASIC_RENDER_VENDOR: u32 = 0x1414;
const MS_BASIC_RENDER_DEVICE: u32 = 0x008C;

/// Returns `true` if the adapter is software/remote (e.g. Microsoft Basic Render Driver) and must be skipped.
pub fn is_skipped_dxgi_adapter(vendor_id: u32, device_id: u32, flags: u32) -> bool {
    (flags & (DXGI_ADAPTER_FLAG_SOFTWARE | DXGI_ADAPTER_FLAG_REMOTE)) != 0
        || (vendor_id == MS_BASIC_RENDER_VENDOR && device_id == MS_BASIC_RENDER_DEVICE)
}

/// Resolve UMA status and `(total_bytes, free_bytes)` from a DXGI observation.
///
/// Follows WDDM `QueryVideoMemoryInfo` semantics:
/// - On UMA/APU, `NON_LOCAL` reports `budget == 0`: mark `is_unified_memory = true` and NEVER sum
///   `LOCAL + NON_LOCAL`.
/// - Effective free headroom is `local_budget.saturating_sub(local_usage)`.
pub fn resolve_dxgi_memory(obs: &DxgiAdapterObservation, host_ram_free: u64) -> DxgiResolvedMemory {
    let vendor = GpuVendor::from_pci_vendor_id(obs.vendor_id);
    let is_unified_memory = match obs.non_local_budget {
        Some(0) => true,
        Some(_) => false,
        None => {
            obs.dedicated_video_memory <= 1024 * 1024 * 1024
                && obs.shared_system_memory > obs.dedicated_video_memory
        }
    };

    let (total_bytes, free_bytes) = if is_unified_memory {
        let total = obs
            .local_budget
            .filter(|&b| b > 0)
            .unwrap_or_else(|| obs.shared_system_memory.max(obs.dedicated_video_memory));
        let free = match (obs.local_budget, obs.local_usage) {
            (Some(b), Some(u)) if b > 0 => b.saturating_sub(u),
            _ => total,
        };
        let bounded_free = if host_ram_free > 0 {
            free.min(host_ram_free)
        } else {
            free
        };
        (total, bounded_free.min(total))
    } else {
        let total = obs
            .dedicated_video_memory
            .max(obs.local_budget.unwrap_or(0));
        let free = match (obs.local_budget, obs.local_usage) {
            (Some(b), Some(u)) if b > 0 => b.saturating_sub(u).min(total),
            _ => total,
        };
        (total, free)
    };

    DxgiResolvedMemory {
        vendor,
        is_unified_memory,
        total_bytes,
        free_bytes,
    }
}

#[cfg(windows)]
pub fn enumerate_dxgi_adapters() -> Vec<DxgiAdapterObservation> {
    use core::ffi::{c_char, c_void};

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: Luid,
        flags: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct DxgiQueryVideoMemoryInfo {
        budget: u64,
        current_usage: u64,
        available_for_reservation: u64,
        current_reservation: u64,
    }

    #[repr(C)]
    struct ComObject {
        vtbl: *const *const c_void,
    }

    const IID_IDXGIFACTORY1: Guid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };
    const IID_IDXGIADAPTER3: Guid = Guid {
        data1: 0x6459_67a4,
        data2: 0x1392,
        data3: 0x4310,
        data4: [0xa7, 0x98, 0x80, 0x53, 0xce, 0x3e, 0x93, 0xfd],
    };
    const DXGI_ERROR_NOT_FOUND: i32 = 0x887A_0002u32 as i32;
    const DXGI_MEMORY_SEGMENT_GROUP_LOCAL: u32 = 0;
    const DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL: u32 = 1;
    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

    // SAFETY: Standard `kernel32.dll` Win32 dynamic-loading symbols with matching `extern "system"` ABI.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryExW(
            lp_lib_file_name: *const u16,
            h_file: *mut c_void,
            dw_flags: u32,
        ) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *const c_void;
    }

    struct DllHandle(*mut c_void);

    impl DllHandle {
        fn load_system32(name: &str) -> Option<Self> {
            let wide: Vec<u16> = name.encode_utf16().chain(core::iter::once(0)).collect();
            // SAFETY: `wide` is a valid NUL-terminated UTF-16 DLL name, `h_file` is null per
            // `LoadLibraryExW` contract, and `LOAD_LIBRARY_SEARCH_SYSTEM32` prevents DLL search-
            // order hijacking. Returned non-null handle is owned and freed by `Drop`.
            let h = unsafe {
                LoadLibraryExW(
                    wide.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_LIBRARY_SEARCH_SYSTEM32,
                )
            };
            (!h.is_null()).then_some(Self(h))
        }

        fn proc_addr(&self, symbol: &core::ffi::CStr) -> Option<*const c_void> {
            // SAFETY: `self.0` is a live module handle from `LoadLibraryExW` and `symbol` is a
            // valid NUL-terminated export name.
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

    type CreateDxgiFactory1Fn =
        unsafe extern "system" fn(riid: *const Guid, pp_factory: *mut *mut ComObject) -> i32;
    type QueryInterfaceFn = unsafe extern "system" fn(
        this: *mut ComObject,
        riid: *const Guid,
        ppv: *mut *mut ComObject,
    ) -> i32;
    type ReleaseFn = unsafe extern "system" fn(this: *mut ComObject) -> u32;
    type EnumAdapters1Fn = unsafe extern "system" fn(
        this: *mut ComObject,
        adapter: u32,
        pp_adapter: *mut *mut ComObject,
    ) -> i32;
    type GetDesc1Fn =
        unsafe extern "system" fn(this: *mut ComObject, p_desc: *mut DxgiAdapterDesc1) -> i32;
    type QueryVideoMemoryInfoFn = unsafe extern "system" fn(
        this: *mut ComObject,
        node_index: u32,
        segment_group: u32,
        p_info: *mut DxgiQueryVideoMemoryInfo,
    ) -> i32;

    let mut out = Vec::new();
    let Some(dll) = DllHandle::load_system32("dxgi.dll") else {
        return out;
    };
    let Some(proc_ptr) = dll.proc_addr(c"CreateDXGIFactory1") else {
        return out;
    };
    // SAFETY: `proc_ptr` is a non-null `CreateDXGIFactory1` export from System32 `dxgi.dll`
    // matching the documented DXGI `extern "system"` signature, and `dll` stays loaded until exit.
    let create_factory: CreateDxgiFactory1Fn = unsafe { std::mem::transmute(proc_ptr) };

    let mut factory: *mut ComObject = std::ptr::null_mut();
    // SAFETY: `IID_IDXGIFACTORY1` and `&mut factory` are valid aligned pointers for the COM call.
    let hr = unsafe { create_factory(&IID_IDXGIFACTORY1, &mut factory) };
    if hr < 0 || factory.is_null() {
        return out;
    }

    // SAFETY: `factory` is a live non-null `IDXGIFactory1` COM object obtained above. Every COM
    // vtable pointer (`f_vtbl`, `a_vtbl`, `a3_vtbl`) and extracted slot function pointer is
    // checked non-null before dereference or transmute, `DxgiAdapterDesc1` is all-zero-valid, and
    // every acquired COM interface is released before `dll` drops and calls `FreeLibrary`.
    unsafe {
        let f_vtbl = (*factory).vtbl;
        if f_vtbl.is_null() {
            return out;
        }
        let rel_f_ptr = *f_vtbl.add(2);
        let enum_ptr = *f_vtbl.add(12);
        if rel_f_ptr.is_null() {
            return out;
        }
        let release_factory: ReleaseFn = std::mem::transmute(rel_f_ptr);
        if enum_ptr.is_null() {
            release_factory(factory);
            return out;
        }
        let enum_adapters1: EnumAdapters1Fn = std::mem::transmute(enum_ptr);

        let mut idx = 0u32;
        while idx < 64 {
            let mut adapter1: *mut ComObject = std::ptr::null_mut();
            let ehr = enum_adapters1(factory, idx, &mut adapter1);
            if ehr == DXGI_ERROR_NOT_FOUND || ehr < 0 || adapter1.is_null() {
                break;
            }
            let a_vtbl = (*adapter1).vtbl;
            if a_vtbl.is_null() {
                break;
            }
            let qi_ptr = *a_vtbl.add(0);
            let rel_a1_ptr = *a_vtbl.add(2);
            let get_desc1_ptr = *a_vtbl.add(10);
            if rel_a1_ptr.is_null() {
                break;
            }
            let release_a1: ReleaseFn = std::mem::transmute(rel_a1_ptr);
            if qi_ptr.is_null() || get_desc1_ptr.is_null() {
                release_a1(adapter1);
                break;
            }
            let qi: QueryInterfaceFn = std::mem::transmute(qi_ptr);
            let get_desc1: GetDesc1Fn = std::mem::transmute(get_desc1_ptr);

            let mut desc: DxgiAdapterDesc1 = std::mem::zeroed();
            if get_desc1(adapter1, &mut desc) >= 0
                && !is_skipped_dxgi_adapter(desc.vendor_id, desc.device_id, desc.flags)
            {
                let nul_len = desc
                    .description
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(desc.description.len());
                let name = String::from_utf16_lossy(&desc.description[..nul_len])
                    .trim()
                    .to_string();

                let (mut local_budget, mut local_usage, mut non_local_budget) = (None, None, None);
                let mut adapter3: *mut ComObject = std::ptr::null_mut();
                if qi(adapter1, &IID_IDXGIADAPTER3, &mut adapter3) >= 0 && !adapter3.is_null() {
                    let a3_vtbl = (*adapter3).vtbl;
                    if !a3_vtbl.is_null() {
                        let rel_a3_ptr = *a3_vtbl.add(2);
                        let query_mem_ptr = *a3_vtbl.add(14);
                        if !rel_a3_ptr.is_null() {
                            let release_a3: ReleaseFn = std::mem::transmute(rel_a3_ptr);
                            if !query_mem_ptr.is_null() {
                                let query_mem: QueryVideoMemoryInfoFn =
                                    std::mem::transmute(query_mem_ptr);

                                let mut local_info = DxgiQueryVideoMemoryInfo::default();
                                if query_mem(
                                    adapter3,
                                    0,
                                    DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                                    &mut local_info,
                                ) >= 0
                                {
                                    local_budget = Some(local_info.budget);
                                    local_usage = Some(local_info.current_usage);
                                }
                                let mut nonlocal_info = DxgiQueryVideoMemoryInfo::default();
                                if query_mem(
                                    adapter3,
                                    0,
                                    DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL,
                                    &mut nonlocal_info,
                                ) >= 0
                                {
                                    non_local_budget = Some(nonlocal_info.budget);
                                }
                            }
                            release_a3(adapter3);
                        }
                    }
                }

                out.push(DxgiAdapterObservation {
                    adapter_index: idx as usize,
                    name,
                    vendor_id: desc.vendor_id,
                    device_id: desc.device_id,
                    luid_low: desc.adapter_luid.low_part,
                    luid_high: desc.adapter_luid.high_part,
                    flags: desc.flags,
                    dedicated_video_memory: desc.dedicated_video_memory as u64,
                    shared_system_memory: desc.shared_system_memory as u64,
                    local_budget,
                    local_usage,
                    non_local_budget,
                });
            }
            release_a1(adapter1);
            idx += 1;
        }
        release_factory(factory);
    }

    out
}

#[cfg(not(windows))]
pub fn enumerate_dxgi_adapters() -> Vec<DxgiAdapterObservation> {
    Vec::new()
}
