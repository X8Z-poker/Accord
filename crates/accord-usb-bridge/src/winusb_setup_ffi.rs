//! Dynamic `setupapi.dll` and `advapi32.dll` FFI bindings for USB interface discovery.
//!
//! Input: System32 DLL exports for SetupAPI device enumeration and hardware registry key queries.
//! Output: `SetupApiLib`, `Advapi32Lib`, standard USB/WinUSB GUIDs, and SetupAPI C-ABI structs.
//! Invariants: `SP_DEVICE_INTERFACE_DETAIL_CB_SIZE` matches target pointer width (8 on 64-bit,
//! 6 on 32-bit); DLLs load strictly from System32 via `DllHandle::load_system32`.

#![cfg(windows)]

use crate::winusb_ffi::DllHandle;
use anyhow::Result;
use core::ffi::c_void;

pub const DIGCF_PRESENT: u32 = 0x0000_0002;
pub const DIGCF_ALLCLASSES: u32 = 0x0000_0004;
pub const DIGCF_DEVICEINTERFACE: u32 = 0x0000_0010;

pub const SPDRP_DEVICEDESC: u32 = 0x0000_0000;
pub const SPDRP_HARDWAREID: u32 = 0x0000_0001;
pub const SPDRP_SERVICE: u32 = 0x0000_0004;
pub const SPDRP_FRIENDLYNAME: u32 = 0x0000_000C;

pub const DICS_FLAG_GLOBAL: u32 = 0x0000_0001;
pub const DIREG_DEV: u32 = 0x0000_0001;
pub const KEY_READ: u32 = 0x0002_0019;
pub const REG_SZ: u32 = 1;
pub const REG_MULTI_SZ: u32 = 7;

#[cfg(target_pointer_width = "64")]
pub const SP_DEVICE_INTERFACE_DETAIL_CB_SIZE: u32 = 8;
#[cfg(target_pointer_width = "32")]
pub const SP_DEVICE_INTERFACE_DETAIL_CB_SIZE: u32 = 6;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Guid {
    pub data1: u32,
    pub data2: u16,
    pub data3: u16,
    pub data4: [u8; 8],
}

/// `{A5DCBF10-6530-11D2-901F-00C04FB951ED}` — standard USB device interface GUID.
pub const GUID_DEVINTERFACE_USB_DEVICE: Guid = Guid {
    data1: 0xA5DC_BF10,
    data2: 0x6530,
    data3: 0x11D2,
    data4: [0x90, 0x1F, 0x00, 0xC0, 0x4F, 0xB9, 0x51, 0xED],
};

/// `{F72FE0D4-CBCB-407D-8814-9ED673D0DD6B}` — Android ADB / Google WinUSB interface GUID.
pub const GUID_ANDROID_WINUSB: Guid = Guid {
    data1: 0xF72F_E0D4,
    data2: 0xCBCB,
    data3: 0x407D,
    data4: [0x88, 0x14, 0x9E, 0xD6, 0x73, 0xD0, 0xDD, 0x6B],
};

/// `{DEE824EF-729B-4A0E-9C14-B7117D33A817}` — generic WinUSB device interface GUID.
pub const GUID_GENERIC_WINUSB: Guid = Guid {
    data1: 0xDEE8_24EF,
    data2: 0x729B,
    data3: 0x4A0E,
    data4: [0x9C, 0x14, 0xB7, 0x11, 0x7D, 0x33, 0xA8, 0x17],
};

#[repr(C)]
pub struct SpDevinfoData {
    pub cb_size: u32,
    pub class_guid: Guid,
    pub dev_inst: u32,
    pub reserved: usize,
}

impl Default for SpDevinfoData {
    fn default() -> Self {
        Self {
            cb_size: core::mem::size_of::<Self>() as u32,
            class_guid: Guid {
                data1: 0,
                data2: 0,
                data3: 0,
                data4: [0; 8],
            },
            dev_inst: 0,
            reserved: 0,
        }
    }
}

#[repr(C)]
pub struct SpDeviceInterfaceData {
    pub cb_size: u32,
    pub interface_class_guid: Guid,
    pub flags: u32,
    pub reserved: usize,
}

impl Default for SpDeviceInterfaceData {
    fn default() -> Self {
        Self {
            cb_size: core::mem::size_of::<Self>() as u32,
            interface_class_guid: Guid {
                data1: 0,
                data2: 0,
                data3: 0,
                data4: [0; 8],
            },
            flags: 0,
            reserved: 0,
        }
    }
}

pub type SetupDiGetClassDevsWFn = unsafe extern "system" fn(
    class_guid: *const Guid,
    enumerator: *const u16,
    hwnd_parent: *mut c_void,
    flags: u32,
) -> *mut c_void;
pub type SetupDiDestroyDeviceInfoListFn =
    unsafe extern "system" fn(device_info_set: *mut c_void) -> i32;
pub type SetupDiEnumDeviceInfoFn = unsafe extern "system" fn(
    device_info_set: *mut c_void,
    member_index: u32,
    device_info_data: *mut SpDevinfoData,
) -> i32;
pub type SetupDiEnumDeviceInterfacesFn = unsafe extern "system" fn(
    device_info_set: *mut c_void,
    device_info_data: *const SpDevinfoData,
    interface_class_guid: *const Guid,
    member_index: u32,
    device_interface_data: *mut SpDeviceInterfaceData,
) -> i32;
pub type SetupDiGetDeviceInterfaceDetailWFn = unsafe extern "system" fn(
    device_info_set: *mut c_void,
    device_interface_data: *mut SpDeviceInterfaceData,
    device_interface_detail_data: *mut c_void,
    device_interface_detail_data_size: u32,
    required_size: *mut u32,
    device_info_data: *mut SpDevinfoData,
) -> i32;
pub type SetupDiGetDeviceRegistryPropertyWFn = unsafe extern "system" fn(
    device_info_set: *mut c_void,
    device_info_data: *mut SpDevinfoData,
    property: u32,
    property_reg_data_type: *mut u32,
    property_buffer: *mut u8,
    property_buffer_size: u32,
    required_size: *mut u32,
) -> i32;
pub type SetupDiOpenDevRegKeyFn = unsafe extern "system" fn(
    device_info_set: *mut c_void,
    device_info_data: *mut SpDevinfoData,
    scope: u32,
    hw_profile: u32,
    key_type: u32,
    sam_desired: u32,
) -> *mut c_void;

pub struct SetupApiLib {
    _dll: DllHandle,
    pub get_class_devs_w: SetupDiGetClassDevsWFn,
    pub destroy_device_info_list: SetupDiDestroyDeviceInfoListFn,
    pub enum_device_info: SetupDiEnumDeviceInfoFn,
    pub enum_device_interfaces: SetupDiEnumDeviceInterfacesFn,
    pub get_device_interface_detail_w: SetupDiGetDeviceInterfaceDetailWFn,
    pub get_device_registry_property_w: SetupDiGetDeviceRegistryPropertyWFn,
    pub open_dev_reg_key: SetupDiOpenDevRegKeyFn,
}

impl SetupApiLib {
    pub fn load() -> Result<Self> {
        let dll = DllHandle::load_system32("setupapi.dll")?;
        // SAFETY: Each symbol is loaded from System32 `setupapi.dll` and matches its documented
        // Win32 `extern "system"` signature; `_dll` outlives all calls.
        unsafe {
            Ok(Self {
                get_class_devs_w: core::mem::transmute(dll.proc_addr(c"SetupDiGetClassDevsW")?),
                destroy_device_info_list: core::mem::transmute(
                    dll.proc_addr(c"SetupDiDestroyDeviceInfoList")?,
                ),
                enum_device_info: core::mem::transmute(dll.proc_addr(c"SetupDiEnumDeviceInfo")?),
                enum_device_interfaces: core::mem::transmute(
                    dll.proc_addr(c"SetupDiEnumDeviceInterfaces")?,
                ),
                get_device_interface_detail_w: core::mem::transmute(
                    dll.proc_addr(c"SetupDiGetDeviceInterfaceDetailW")?,
                ),
                get_device_registry_property_w: core::mem::transmute(
                    dll.proc_addr(c"SetupDiGetDeviceRegistryPropertyW")?,
                ),
                open_dev_reg_key: core::mem::transmute(dll.proc_addr(c"SetupDiOpenDevRegKey")?),
                _dll: dll,
            })
        }
    }
}

pub type RegQueryValueExWFn = unsafe extern "system" fn(
    h_key: *mut c_void,
    lp_value_name: *const u16,
    lp_reserved: *mut u32,
    lp_type: *mut u32,
    lp_data: *mut u8,
    lpcb_data: *mut u32,
) -> i32;
pub type RegCloseKeyFn = unsafe extern "system" fn(h_key: *mut c_void) -> i32;

pub struct Advapi32Lib {
    _dll: DllHandle,
    pub reg_query_value_ex_w: RegQueryValueExWFn,
    pub reg_close_key: RegCloseKeyFn,
}

impl Advapi32Lib {
    pub fn load() -> Result<Self> {
        let dll = DllHandle::load_system32("advapi32.dll")?;
        // SAFETY: Exports from System32 `advapi32.dll` matching documented Win32 signatures.
        unsafe {
            Ok(Self {
                reg_query_value_ex_w: core::mem::transmute(dll.proc_addr(c"RegQueryValueExW")?),
                reg_close_key: core::mem::transmute(dll.proc_addr(c"RegCloseKey")?),
                _dll: dll,
            })
        }
    }
}
