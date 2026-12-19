//! Core Win32 Kernel32 and dynamic `winusb.dll` FFI bindings (zero external crates).
//!
//! Input: System32 DLL names and WinUSB C-ABI transfer structures.
//! Output: `DllHandle` (`LOAD_LIBRARY_SEARCH_SYSTEM32`), `WinUsbLib`, and Kernel32 I/O helpers.
//! Invariants: all `#[repr(C)]` layouts match Windows SDK `<winusb.h>` / `<winusbio.h>`;
//! every `unsafe` call documents its handle and pointer lifetime invariants.

#![cfg(windows)]

use anyhow::{Result, bail};
use core::ffi::{CStr, c_char, c_void};

pub const INVALID_HANDLE_VALUE: *mut c_void = (-1isize) as *mut c_void;
pub const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;

pub const GENERIC_READ: u32 = 0x8000_0000;
pub const GENERIC_WRITE: u32 = 0x4000_0000;
pub const FILE_SHARE_READ: u32 = 0x0000_0001;
pub const FILE_SHARE_WRITE: u32 = 0x0000_0002;
pub const OPEN_EXISTING: u32 = 3;
pub const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
pub const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;

pub const ERROR_ACCESS_DENIED: u32 = 5;
pub const ERROR_GEN_FAILURE: u32 = 31;
pub const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
pub const ERROR_NO_MORE_ITEMS: u32 = 259;
pub const ERROR_OPERATION_ABORTED: u32 = 995;
pub const ERROR_IO_PENDING: u32 = 997;

pub const WAIT_OBJECT_0: u32 = 0x0000_0000;
pub const WAIT_TIMEOUT: u32 = 0x0000_0102;
pub const INFINITE: u32 = 0xFFFF_FFFF;
pub const STATUS_PENDING: usize = 0x0000_0103;

pub const USBD_PIPE_TYPE_BULK: u32 = 2;
pub const PIPE_POLICY_SHORT_PACKET_TERMINATE: u32 = 0x01;
pub const PIPE_POLICY_RAW_IO: u32 = 0x07;
pub const PIPE_POLICY_MAXIMUM_TRANSFER_SIZE: u32 = 0x08;
pub const PIPE_POLICY_RESET_PIPE_ON_RESUME: u32 = 0x09;
pub const POWER_POLICY_AUTO_SUSPEND: u32 = 0x81;

#[repr(C, packed(1))]
#[derive(Clone, Copy, Default)]
pub struct UsbInterfaceDescriptor {
    pub b_length: u8,
    pub b_descriptor_type: u8,
    pub b_interface_number: u8,
    pub b_alternate_setting: u8,
    pub b_num_endpoints: u8,
    pub b_interface_class: u8,
    pub b_interface_sub_class: u8,
    pub b_interface_protocol: u8,
    pub i_interface: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct WinUsbPipeInformation {
    pub pipe_type: u32,
    pub pipe_id: u8,
    pub maximum_packet_size: u16,
    pub interval: u8,
}

#[repr(C, packed(1))]
#[derive(Clone, Copy, Default)]
pub struct WinUsbSetupPacket {
    pub request_type: u8,
    pub request: u8,
    pub value: u16,
    pub index: u16,
    pub length: u16,
}

#[repr(C)]
pub struct Overlapped {
    pub internal: usize,
    pub internal_high: usize,
    pub offset: u32,
    pub offset_high: u32,
    pub h_event: *mut c_void,
}

impl Overlapped {
    pub fn with_event(h_event: *mut c_void) -> Self {
        Self {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            h_event,
        }
    }
}

pub type ConsoleCtrlHandlerFn = unsafe extern "system" fn(ctrl_type: u32) -> i32;

// SAFETY: Standard `kernel32.dll` Win32 exports with documented `extern "system"` ABIs.
#[link(name = "kernel32")]
unsafe extern "system" {
    pub fn LoadLibraryExW(
        lp_lib_file_name: *const u16,
        h_file: *mut c_void,
        dw_flags: u32,
    ) -> *mut c_void;
    pub fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
    pub fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *const c_void;
    pub fn GetLastError() -> u32;
    pub fn CreateFileW(
        lp_file_name: *const u16,
        dw_desired_access: u32,
        dw_share_mode: u32,
        lp_security_attributes: *mut c_void,
        dw_creation_disposition: u32,
        dw_flags_and_attributes: u32,
        h_template_file: *mut c_void,
    ) -> *mut c_void;
    pub fn CloseHandle(h_object: *mut c_void) -> i32;
    pub fn CreateEventW(
        lp_event_attributes: *mut c_void,
        b_manual_reset: i32,
        b_initial_state: i32,
        lp_name: *const u16,
    ) -> *mut c_void;
    pub fn SetEvent(h_event: *mut c_void) -> i32;
    pub fn ResetEvent(h_event: *mut c_void) -> i32;
    pub fn WaitForMultipleObjects(
        n_count: u32,
        lp_handles: *const *mut c_void,
        b_wait_all: i32,
        dw_milliseconds: u32,
    ) -> u32;
    pub fn CancelIoEx(h_file: *mut c_void, lp_overlapped: *const Overlapped) -> i32;
    pub fn SetConsoleCtrlHandler(handler: Option<ConsoleCtrlHandlerFn>, add: i32) -> i32;
}

/// Owned System32 DLL handle freed automatically on drop.
pub struct DllHandle(*mut c_void);

// SAFETY: Win32 HMODULE handles are immutable process-wide addresses safe to share across threads.
unsafe impl Send for DllHandle {}
// SAFETY: Win32 HMODULE handles are immutable process-wide addresses safe to share across threads.
unsafe impl Sync for DllHandle {}

impl DllHandle {
    pub fn load_system32(name: &str) -> Result<Self> {
        let wide = to_wide_nul(name);
        // SAFETY: `wide` is NUL-terminated UTF-16, `h_file` is null per `LoadLibraryExW` contract,
        // and `LOAD_LIBRARY_SEARCH_SYSTEM32` restricts resolution strictly to System32.
        let handle = unsafe {
            LoadLibraryExW(
                wide.as_ptr(),
                core::ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
        if handle.is_null() {
            // SAFETY: `GetLastError` reads thread-local Win32 error state.
            let err = unsafe { GetLastError() };
            bail!("failed to load System32 DLL '{name}' (Win32 error {err})");
        }
        Ok(Self(handle))
    }

    pub fn proc_addr(&self, symbol: &CStr) -> Result<*const c_void> {
        // SAFETY: `self.0` is a live HMODULE owned by `self` and `symbol` is NUL-terminated.
        let ptr = unsafe { GetProcAddress(self.0, symbol.as_ptr()) };
        if ptr.is_null() {
            bail!("missing export '{:?}' in loaded System32 DLL", symbol);
        }
        Ok(ptr)
    }
}

impl Drop for DllHandle {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a non-null module handle owned exclusively by this guard.
        unsafe {
            let _ = FreeLibrary(self.0);
        }
    }
}

pub type WinUsbInitializeFn = unsafe extern "system" fn(
    device_handle: *mut c_void,
    interface_handle: *mut *mut c_void,
) -> i32;
pub type WinUsbFreeFn = unsafe extern "system" fn(interface_handle: *mut c_void) -> i32;
pub type WinUsbQueryInterfaceSettingsFn = unsafe extern "system" fn(
    interface_handle: *mut c_void,
    alternate_setting_number: u8,
    usb_alt_interface_descriptor: *mut UsbInterfaceDescriptor,
) -> i32;
pub type WinUsbQueryPipeFn = unsafe extern "system" fn(
    interface_handle: *mut c_void,
    alternate_interface_number: u8,
    pipe_index: u8,
    pipe_information: *mut WinUsbPipeInformation,
) -> i32;
pub type WinUsbSetPipePolicyFn = unsafe extern "system" fn(
    interface_handle: *mut c_void,
    pipe_id: u8,
    policy_type: u32,
    value_length: u32,
    value: *const c_void,
) -> i32;
pub type WinUsbGetPipePolicyFn = unsafe extern "system" fn(
    interface_handle: *mut c_void,
    pipe_id: u8,
    policy_type: u32,
    value_length: *mut u32,
    value: *mut c_void,
) -> i32;
pub type WinUsbSetPowerPolicyFn = unsafe extern "system" fn(
    interface_handle: *mut c_void,
    policy_type: u32,
    value_length: u32,
    value: *const c_void,
) -> i32;
pub type WinUsbReadPipeFn = unsafe extern "system" fn(
    interface_handle: *mut c_void,
    pipe_id: u8,
    buffer: *mut u8,
    buffer_length: u32,
    length_transferred: *mut u32,
    overlapped: *mut Overlapped,
) -> i32;
pub type WinUsbWritePipeFn = unsafe extern "system" fn(
    interface_handle: *mut c_void,
    pipe_id: u8,
    buffer: *const u8,
    buffer_length: u32,
    length_transferred: *mut u32,
    overlapped: *mut Overlapped,
) -> i32;
pub type WinUsbControlTransferFn = unsafe extern "system" fn(
    interface_handle: *mut c_void,
    setup_packet: WinUsbSetupPacket,
    buffer: *mut u8,
    buffer_length: u32,
    length_transferred: *mut u32,
    overlapped: *mut Overlapped,
) -> i32;
pub type WinUsbAbortPipeFn =
    unsafe extern "system" fn(interface_handle: *mut c_void, pipe_id: u8) -> i32;
pub type WinUsbResetPipeFn =
    unsafe extern "system" fn(interface_handle: *mut c_void, pipe_id: u8) -> i32;
pub type WinUsbFlushPipeFn =
    unsafe extern "system" fn(interface_handle: *mut c_void, pipe_id: u8) -> i32;
pub type WinUsbGetOverlappedResultFn = unsafe extern "system" fn(
    interface_handle: *mut c_void,
    lp_overlapped: *mut Overlapped,
    lp_number_of_bytes_transferred: *mut u32,
    b_wait: i32,
) -> i32;

pub struct WinUsbLib {
    _dll: DllHandle,
    pub initialize: WinUsbInitializeFn,
    pub free: WinUsbFreeFn,
    pub query_interface_settings: WinUsbQueryInterfaceSettingsFn,
    pub query_pipe: WinUsbQueryPipeFn,
    pub set_pipe_policy: WinUsbSetPipePolicyFn,
    pub get_pipe_policy: WinUsbGetPipePolicyFn,
    pub set_power_policy: WinUsbSetPowerPolicyFn,
    pub read_pipe: WinUsbReadPipeFn,
    pub write_pipe: WinUsbWritePipeFn,
    pub control_transfer: WinUsbControlTransferFn,
    pub abort_pipe: WinUsbAbortPipeFn,
    pub reset_pipe: WinUsbResetPipeFn,
    pub flush_pipe: WinUsbFlushPipeFn,
    pub get_overlapped_result: WinUsbGetOverlappedResultFn,
}

impl WinUsbLib {
    pub fn load() -> Result<Self> {
        let dll = DllHandle::load_system32("winusb.dll")?;
        // SAFETY: Each symbol is loaded from System32 `winusb.dll` and matches the documented
        // WinUSB `extern "system"` ABI; `_dll` remains loaded for the lifetime of `Self`.
        unsafe {
            Ok(Self {
                initialize: core::mem::transmute(dll.proc_addr(c"WinUsb_Initialize")?),
                free: core::mem::transmute(dll.proc_addr(c"WinUsb_Free")?),
                query_interface_settings: core::mem::transmute(
                    dll.proc_addr(c"WinUsb_QueryInterfaceSettings")?,
                ),
                query_pipe: core::mem::transmute(dll.proc_addr(c"WinUsb_QueryPipe")?),
                set_pipe_policy: core::mem::transmute(dll.proc_addr(c"WinUsb_SetPipePolicy")?),
                get_pipe_policy: core::mem::transmute(dll.proc_addr(c"WinUsb_GetPipePolicy")?),
                set_power_policy: core::mem::transmute(dll.proc_addr(c"WinUsb_SetPowerPolicy")?),
                read_pipe: core::mem::transmute(dll.proc_addr(c"WinUsb_ReadPipe")?),
                write_pipe: core::mem::transmute(dll.proc_addr(c"WinUsb_WritePipe")?),
                control_transfer: core::mem::transmute(dll.proc_addr(c"WinUsb_ControlTransfer")?),
                abort_pipe: core::mem::transmute(dll.proc_addr(c"WinUsb_AbortPipe")?),
                reset_pipe: core::mem::transmute(dll.proc_addr(c"WinUsb_ResetPipe")?),
                flush_pipe: core::mem::transmute(dll.proc_addr(c"WinUsb_FlushPipe")?),
                get_overlapped_result: core::mem::transmute(
                    dll.proc_addr(c"WinUsb_GetOverlappedResult")?,
                ),
                _dll: dll,
            })
        }
    }
}

/// Convert a Rust `&str` into a NUL-terminated UTF-16 vector for Win32 `*W` calls.
pub fn to_wide_nul(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(core::iter::once(0)).collect()
}

/// Decode a NUL-terminated UTF-16 byte buffer returned by Win32 registry/SetupAPI calls.
pub fn decode_utf16_bytes(bytes: &[u8]) -> String {
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let end = units.iter().position(|&c| c == 0).unwrap_or(units.len());
    String::from_utf16_lossy(&units[..end]).trim().to_string()
}

/// Decode a `REG_MULTI_SZ` UTF-16 byte buffer into individual non-empty strings.
pub fn decode_multi_sz_bytes(bytes: &[u8]) -> Vec<String> {
    let units: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let mut out = Vec::new();
    for part in units.split(|&c| c == 0) {
        if part.is_empty() {
            continue;
        }
        let s = String::from_utf16_lossy(part).trim().to_string();
        if !s.is_empty() {
            out.push(s);
        }
    }
    out
}
