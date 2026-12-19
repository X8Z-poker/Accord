//! Windows SetupAPI USB and WinUSB device interface enumeration (including Zadig GUIDs).
//!
//! Input: SetupAPI USB devnodes and hardware registry `DeviceInterfaceGUIDs` / `DeviceInterfaceGUID`.
//! Output: sorted `Vec<UsbDeviceInfo>` with VID/PID/interface, driver service, and device paths.
//! Invariants: discovers both standard Android/WinUSB/USB_DEVICE interfaces and arbitrary Zadig
//! custom GUIDs automatically; provides a non-Windows stub so the crate compiles cross-platform.

#[cfg(not(windows))]
use crate::device::UsbDeviceInfo;
#[cfg(not(windows))]
use anyhow::Result;

#[cfg(windows)]
mod imp {
    use crate::device::{UsbDeviceInfo, UsbIdInfo, parse_guid_parts, parse_usb_id_from_path};
    use crate::winusb_ffi::{
        ERROR_INSUFFICIENT_BUFFER, ERROR_NO_MORE_ITEMS, GetLastError, INVALID_HANDLE_VALUE,
        decode_multi_sz_bytes, decode_utf16_bytes, to_wide_nul,
    };
    use crate::winusb_setup_ffi::{
        Advapi32Lib, DICS_FLAG_GLOBAL, DIGCF_ALLCLASSES, DIGCF_DEVICEINTERFACE, DIGCF_PRESENT,
        DIREG_DEV, GUID_ANDROID_WINUSB, GUID_DEVINTERFACE_USB_DEVICE, GUID_GENERIC_WINUSB, Guid,
        KEY_READ, REG_MULTI_SZ, REG_SZ, SP_DEVICE_INTERFACE_DETAIL_CB_SIZE, SPDRP_DEVICEDESC,
        SPDRP_FRIENDLYNAME, SPDRP_HARDWAREID, SPDRP_SERVICE, SetupApiLib, SpDeviceInterfaceData,
        SpDevinfoData,
    };
    use anyhow::Result;
    use core::ffi::c_void;
    use std::collections::{HashMap, HashSet};

    struct DevInfoGuard<'a> {
        api: &'a SetupApiLib,
        handle: *mut c_void,
    }

    impl Drop for DevInfoGuard<'_> {
        fn drop(&mut self) {
            if !self.handle.is_null() && self.handle != INVALID_HANDLE_VALUE {
                // SAFETY: `self.handle` is a valid HDEVINFO returned by `SetupDiGetClassDevsW`.
                unsafe {
                    let _ = (self.api.destroy_device_info_list)(self.handle);
                }
            }
        }
    }

    fn query_dev_reg_prop(
        api: &SetupApiLib,
        dev_info: *mut c_void,
        dev_data: &mut SpDevinfoData,
        prop: u32,
    ) -> Option<Vec<u8>> {
        let mut reg_type: u32 = 0;
        let mut required: u32 = 0;
        // SAFETY: Size-only query with null output buffer per `SetupDiGetDeviceRegistryPropertyW`.
        let _ = unsafe {
            (api.get_device_registry_property_w)(
                dev_info,
                dev_data,
                prop,
                &mut reg_type,
                core::ptr::null_mut(),
                0,
                &mut required,
            )
        };
        if required == 0 || required > 64 * 1024 {
            return None;
        }
        let mut buf = vec![0u8; required as usize];
        // SAFETY: `buf` matches `required` bytes for `SetupDiGetDeviceRegistryPropertyW`.
        let ok = unsafe {
            (api.get_device_registry_property_w)(
                dev_info,
                dev_data,
                prop,
                &mut reg_type,
                buf.as_mut_ptr(),
                required,
                &mut required,
            )
        };
        (ok != 0).then_some(buf)
    }

    fn query_dev_string_prop(
        api: &SetupApiLib,
        dev_info: *mut c_void,
        dev_data: &mut SpDevinfoData,
        prop: u32,
    ) -> String {
        query_dev_reg_prop(api, dev_info, dev_data, prop)
            .map(|b| decode_utf16_bytes(&b))
            .unwrap_or_default()
    }

    fn read_registry_interface_guids(
        api: &SetupApiLib,
        advapi: &Advapi32Lib,
        dev_info: *mut c_void,
        dev_data: &mut SpDevinfoData,
        out_guids: &mut HashSet<Guid>,
    ) {
        // SAFETY: Opens device hardware registry key read-only; closed before return.
        let hkey = unsafe {
            (api.open_dev_reg_key)(
                dev_info,
                dev_data,
                DICS_FLAG_GLOBAL,
                0,
                DIREG_DEV,
                KEY_READ,
            )
        };
        if hkey.is_null() || hkey == INVALID_HANDLE_VALUE {
            return;
        }

        for val_name in ["DeviceInterfaceGUIDs", "DeviceInterfaceGUID"] {
            let wide_name = to_wide_nul(val_name);
            let mut reg_type: u32 = 0;
            let mut size: u32 = 0;
            // SAFETY: Size-only `RegQueryValueExW` call on live `hkey`.
            let rc = unsafe {
                (advapi.reg_query_value_ex_w)(
                    hkey,
                    wide_name.as_ptr(),
                    core::ptr::null_mut(),
                    &mut reg_type,
                    core::ptr::null_mut(),
                    &mut size,
                )
            };
            if rc != 0 || size == 0 || size > 32 * 1024 {
                continue;
            }
            let mut buf = vec![0u8; size as usize];
            // SAFETY: `buf` has `size` bytes matching the preceding query.
            let rc2 = unsafe {
                (advapi.reg_query_value_ex_w)(
                    hkey,
                    wide_name.as_ptr(),
                    core::ptr::null_mut(),
                    &mut reg_type,
                    buf.as_mut_ptr(),
                    &mut size,
                )
            };
            if rc2 != 0 {
                continue;
            }
            let raw_strings = if reg_type == REG_MULTI_SZ {
                decode_multi_sz_bytes(&buf)
            } else if reg_type == REG_SZ {
                vec![decode_utf16_bytes(&buf)]
            } else {
                Vec::new()
            };
            for s in raw_strings {
                if let Some((data1, data2, data3, data4)) = parse_guid_parts(&s) {
                    out_guids.insert(Guid {
                        data1,
                        data2,
                        data3,
                        data4,
                    });
                }
            }
        }

        // SAFETY: `hkey` was opened above and is closed exactly once.
        unsafe {
            let _ = (advapi.reg_close_key)(hkey);
        }
    }

    fn collect_usb_guids_and_devnodes(
        setupapi: &SetupApiLib,
        advapi: &Advapi32Lib,
    ) -> (Vec<Guid>, HashMap<UsbIdInfo, (String, String)>) {
        let mut guid_set: HashSet<Guid> = HashSet::from([
            GUID_ANDROID_WINUSB,
            GUID_GENERIC_WINUSB,
            GUID_DEVINTERFACE_USB_DEVICE,
        ]);
        let mut fallback: HashMap<UsbIdInfo, (String, String)> = HashMap::new();

        let usb_enum = to_wide_nul("USB");
        // SAFETY: Enumerates present USB devnodes across all classes; freed by `DevInfoGuard`.
        let all_usb = unsafe {
            (setupapi.get_class_devs_w)(
                core::ptr::null(),
                usb_enum.as_ptr(),
                core::ptr::null_mut(),
                DIGCF_PRESENT | DIGCF_ALLCLASSES,
            )
        };
        if !all_usb.is_null() && all_usb != INVALID_HANDLE_VALUE {
            let _guard = DevInfoGuard {
                api: setupapi,
                handle: all_usb,
            };
            let mut idx = 0u32;
            loop {
                let mut dev_data = SpDevinfoData::default();
                // SAFETY: `dev_data.cb_size` matches `SP_DEVINFO_DATA`.
                let ok = unsafe { (setupapi.enum_device_info)(all_usb, idx, &mut dev_data) };
                if ok == 0 {
                    break;
                }
                idx += 1;

                read_registry_interface_guids(
                    setupapi,
                    advapi,
                    all_usb,
                    &mut dev_data,
                    &mut guid_set,
                );

                let hw_ids = query_dev_reg_prop(setupapi, all_usb, &mut dev_data, SPDRP_HARDWAREID)
                    .map(|b| decode_multi_sz_bytes(&b))
                    .unwrap_or_default();
                if let Some(id) = hw_ids.iter().find_map(|s| parse_usb_id_from_path(s)) {
                    let service =
                        query_dev_string_prop(setupapi, all_usb, &mut dev_data, SPDRP_SERVICE);
                    let friendly =
                        query_dev_string_prop(setupapi, all_usb, &mut dev_data, SPDRP_FRIENDLYNAME);
                    let desc = if !friendly.is_empty() {
                        friendly
                    } else {
                        query_dev_string_prop(setupapi, all_usb, &mut dev_data, SPDRP_DEVICEDESC)
                    };
                    fallback.entry(id).or_insert((service, desc));
                }
            }
        }

        // Scan WinUSB/ADB/Zadig custom GUIDs before generic `GUID_DEVINTERFACE_USB_DEVICE`.
        let mut ordered: Vec<Guid> = guid_set
            .into_iter()
            .filter(|g| *g != GUID_DEVINTERFACE_USB_DEVICE)
            .collect();
        ordered.push(GUID_DEVINTERFACE_USB_DEVICE);
        (ordered, fallback)
    }

    /// Enumerate all present USB devices and WinUSB/ADB/Zadig device interface paths.
    pub fn list_usb_devices() -> Result<Vec<UsbDeviceInfo>> {
        let setupapi = SetupApiLib::load()?;
        let advapi = Advapi32Lib::load()?;
        let (ordered_guids, fallback_instances) =
            collect_usb_guids_and_devnodes(&setupapi, &advapi);

        let mut results: Vec<UsbDeviceInfo> = Vec::new();
        let mut seen_paths: HashSet<String> = HashSet::new();
        let mut seen_ids_with_path: HashSet<UsbIdInfo> = HashSet::new();

        for guid in ordered_guids {
            // SAFETY: Enumerates present device interfaces for `guid`; freed by `DevInfoGuard`.
            let hdev = unsafe {
                (setupapi.get_class_devs_w)(
                    &guid,
                    core::ptr::null(),
                    core::ptr::null_mut(),
                    DIGCF_PRESENT | DIGCF_DEVICEINTERFACE,
                )
            };
            if hdev.is_null() || hdev == INVALID_HANDLE_VALUE {
                continue;
            }
            let _guard = DevInfoGuard {
                api: &setupapi,
                handle: hdev,
            };

            let mut idx = 0u32;
            loop {
                let mut iface_data = SpDeviceInterfaceData::default();
                // SAFETY: `iface_data.cb_size` matches `SP_DEVICE_INTERFACE_DATA`.
                let ok = unsafe {
                    (setupapi.enum_device_interfaces)(
                        hdev,
                        core::ptr::null(),
                        &guid,
                        idx,
                        &mut iface_data,
                    )
                };
                if ok == 0 {
                    // SAFETY: Thread-local Win32 error check.
                    let _ = unsafe { GetLastError() == ERROR_NO_MORE_ITEMS };
                    break;
                }
                idx += 1;

                let mut required: u32 = 0;
                // SAFETY: Size-only `SetupDiGetDeviceInterfaceDetailW` call.
                let _ = unsafe {
                    (setupapi.get_device_interface_detail_w)(
                        hdev,
                        &mut iface_data,
                        core::ptr::null_mut(),
                        0,
                        &mut required,
                        core::ptr::null_mut(),
                    )
                };
                // SAFETY: Thread-local Win32 error check.
                let err = unsafe { GetLastError() };
                if required < 8 || required > 32 * 1024 || err != ERROR_INSUFFICIENT_BUFFER {
                    continue;
                }

                let words = (required as usize).div_ceil(4);
                let mut detail_buf = vec![0u32; words];
                detail_buf[0] = SP_DEVICE_INTERFACE_DETAIL_CB_SIZE;
                let mut dev_data = SpDevinfoData::default();

                // SAFETY: `detail_buf` is 4-byte aligned, >= `required` bytes, with valid `cbSize`.
                let ok2 = unsafe {
                    (setupapi.get_device_interface_detail_w)(
                        hdev,
                        &mut iface_data,
                        detail_buf.as_mut_ptr() as *mut c_void,
                        required,
                        core::ptr::null_mut(),
                        &mut dev_data,
                    )
                };
                if ok2 == 0 {
                    continue;
                }

                // SAFETY: `detail_buf` contains `words * 4 >= required` initialized bytes.
                let detail_bytes = unsafe {
                    core::slice::from_raw_parts(
                        detail_buf.as_ptr() as *const u8,
                        required as usize,
                    )
                };
                let path = decode_utf16_bytes(&detail_bytes[4..]);
                let norm_path = path.to_ascii_lowercase();
                if path.is_empty() || !seen_paths.insert(norm_path) {
                    continue;
                }
                let Some(id) = parse_usb_id_from_path(&path) else {
                    continue;
                };
                let service =
                    query_dev_string_prop(&setupapi, hdev, &mut dev_data, SPDRP_SERVICE);
                let friendly =
                    query_dev_string_prop(&setupapi, hdev, &mut dev_data, SPDRP_FRIENDLYNAME);
                let desc = if !friendly.is_empty() {
                    friendly
                } else {
                    query_dev_string_prop(&setupapi, hdev, &mut dev_data, SPDRP_DEVICEDESC)
                };
                seen_ids_with_path.insert(id);
                results.push(UsbDeviceInfo::new(id, Some(path), service, desc));
            }
        }

        for (id, (service, desc)) in fallback_instances {
            if !seen_ids_with_path.contains(&id) {
                results.push(UsbDeviceInfo::new(id, None, service, desc));
            }
        }

        results.sort_by(|a, b| {
            b.is_aoa_bulk_interface
                .cmp(&a.is_aoa_bulk_interface)
                .then_with(|| b.winusb_ready.cmp(&a.winusb_ready))
                .then_with(|| a.vid.cmp(&b.vid))
                .then_with(|| a.pid.cmp(&b.pid))
                .then_with(|| a.interface.cmp(&b.interface))
        });
        Ok(results)
    }
}

#[cfg(windows)]
pub use imp::list_usb_devices;

#[cfg(not(windows))]
pub fn list_usb_devices() -> Result<Vec<UsbDeviceInfo>> {
    anyhow::bail!("WinUSB USB enumeration is only supported on Windows")
}
