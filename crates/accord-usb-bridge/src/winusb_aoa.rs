//! Android Open Accessory (`AOA_GET_PROTOCOL=51`, `AOA_SEND_STRING=52`, `AOA_START=53`)
//! Windows WinUSB switcher and re-enumeration waiter.
//!
//! Input: optional VID/PID filter and re-enumeration timeout in seconds.
//! Output: `UsbDeviceInfo` of the resulting WinUSB-ready AOA interface (`0x18D1:0x2D00/2D01 MI_00`).
//! Invariants: NEVER calls `reset_device` after `AOA_START (53)`; immediately closes both WinUSB
//! and file handles before polling for re-enumeration; advises `adb kill-server` on error 5.

#[cfg(not(windows))]
use crate::device::UsbDeviceInfo;
#[cfg(not(windows))]
use anyhow::Result;

#[cfg(windows)]
mod imp {
    use crate::device::{
        UsbDeviceInfo, format_access_denied_hint, format_no_aoa_diagnostic, matches_serial_filter,
        select_aoa_switch_candidates,
    };
    use crate::protocol::{AOA_GET_PROTOCOL, AOA_SEND_STRING, AOA_START, AOA_STRINGS};
    use crate::winusb_enum::list_usb_devices;
    use crate::winusb_ffi::{
        CancelIoEx, CloseHandle, CreateEventW, CreateFileW, ERROR_ACCESS_DENIED, ERROR_IO_PENDING,
        FILE_ATTRIBUTE_NORMAL, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, FILE_SHARE_WRITE,
        GENERIC_READ, GENERIC_WRITE, GetLastError, INVALID_HANDLE_VALUE, OPEN_EXISTING, Overlapped,
        WAIT_OBJECT_0, WAIT_TIMEOUT, WaitForMultipleObjects, WinUsbLib, WinUsbSetupPacket,
        to_wide_nul,
    };
    use anyhow::{Result, bail};
    use core::ffi::c_void;
    use std::collections::HashSet;
    use std::thread;
    use std::time::{Duration, Instant};

    struct RawHandleGuard(*mut c_void);

    impl Drop for RawHandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
                // SAFETY: `self.0` is an owned Win32 HANDLE (file or event).
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    struct WinUsbHandleGuard<'a> {
        lib: &'a WinUsbLib,
        handle: *mut c_void,
    }

    impl Drop for WinUsbHandleGuard<'_> {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `self.handle` is an owned WINUSB_INTERFACE_HANDLE from `WinUsb_Initialize`.
                unsafe {
                    let _ = (self.lib.free)(self.handle);
                }
            }
        }
    }

    fn control_transfer_sync(
        winusb: &WinUsbLib,
        file_handle: *mut c_void,
        winusb_handle: *mut c_void,
        setup: WinUsbSetupPacket,
        data: &mut [u8],
        timeout_ms: u32,
    ) -> Result<usize> {
        // SAFETY: Creates an unnamed manual-reset event closed automatically by `RawHandleGuard`.
        let ev = unsafe { CreateEventW(core::ptr::null_mut(), 1, 0, core::ptr::null()) };
        if ev.is_null() {
            bail!("CreateEventW failed for WinUSB control transfer");
        }
        let _ev_guard = RawHandleGuard(ev);
        let mut ov = Overlapped::with_event(ev);
        let mut transferred: u32 = 0;
        let buf_ptr = if data.is_empty() {
            core::ptr::null_mut()
        } else {
            data.as_mut_ptr()
        };

        // SAFETY: `winusb_handle` is live; `length_transferred` must be NULL when `overlapped`
        // is non-null per MSDN WinUSB contract; `data` and `ov` stay valid until
        // `WinUsb_GetOverlappedResult(..., TRUE)` completes below.
        let ok = unsafe {
            (winusb.control_transfer)(
                winusb_handle,
                setup,
                buf_ptr,
                data.len() as u32,
                core::ptr::null_mut(),
                &mut ov,
            )
        };
        if ok != 0 {
            // SAFETY: Synchronous completion still reads byte count via `WinUsb_GetOverlappedResult`.
            let done = unsafe {
                (winusb.get_overlapped_result)(winusb_handle, &mut ov, &mut transferred, 1)
            };
            if done == 0 {
                // SAFETY: Reads thread-local Win32 error state.
                let done_err = unsafe { GetLastError() };
                bail!(
                    "WinUsb_ControlTransfer (req={}) completed with Win32 error {done_err}",
                    setup.request
                );
            }
            return Ok(transferred as usize);
        }
        // SAFETY: Reads thread-local Win32 error state.
        let err = unsafe { GetLastError() };
        if err != ERROR_IO_PENDING {
            bail!(
                "WinUsb_ControlTransfer (req={}) failed with Win32 error {err}",
                setup.request
            );
        }

        let handles = [ev];
        // SAFETY: `handles` holds one live event handle.
        let wait = unsafe { WaitForMultipleObjects(1, handles.as_ptr(), 0, timeout_ms) };
        if wait != WAIT_OBJECT_0 {
            // SAFETY: Cancel pending I/O and wait for completion before dropping `ov` and `data`.
            unsafe {
                let _ = CancelIoEx(file_handle, &ov);
                let mut ignored: u32 = 0;
                let _ = (winusb.get_overlapped_result)(winusb_handle, &mut ov, &mut ignored, 1);
            }
            if wait == WAIT_TIMEOUT {
                bail!(
                    "WinUsb_ControlTransfer (req={}) timed out after {timeout_ms} ms",
                    setup.request
                );
            }
            bail!("WaitForMultipleObjects failed (code {wait}) during control transfer");
        }

        // SAFETY: Event signaled; retrieves final completion status and byte count.
        let done = unsafe {
            (winusb.get_overlapped_result)(winusb_handle, &mut ov, &mut transferred, 1)
        };
        if done == 0 {
            // SAFETY: Reads thread-local Win32 error state.
            let done_err = unsafe { GetLastError() };
            bail!(
                "WinUsb_ControlTransfer (req={}) completed with Win32 error {done_err}",
                setup.request
            );
        }
        Ok(transferred as usize)
    }

    fn send_aoa_handshake(winusb: &WinUsbLib, path: &str) -> Result<u16> {
        let wide = to_wide_nul(path);
        // SAFETY: Opens existing WinUSB device interface with `FILE_FLAG_OVERLAPPED`.
        let file = unsafe {
            CreateFileW(
                wide.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                core::ptr::null_mut(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
                core::ptr::null_mut(),
            )
        };
        if file == INVALID_HANDLE_VALUE || file.is_null() {
            // SAFETY: Reads thread-local Win32 error state.
            let err = unsafe { GetLastError() };
            if err == ERROR_ACCESS_DENIED {
                bail!("{}", format_access_denied_hint(path));
            }
            bail!("CreateFileW failed for '{path}' (Win32 error {err})");
        }
        let _file_guard = RawHandleGuard(file);

        let mut winusb_handle: *mut c_void = core::ptr::null_mut();
        // SAFETY: `file` is a valid overlapped handle; `winusb_handle` is freed on drop.
        let init_ok = unsafe { (winusb.initialize)(file, &mut winusb_handle) };
        if init_ok == 0 || winusb_handle.is_null() {
            // SAFETY: Reads thread-local Win32 error state.
            let err = unsafe { GetLastError() };
            bail!("WinUsb_Initialize failed for '{path}' (Win32 error {err})");
        }
        let _usb_guard = WinUsbHandleGuard {
            lib: winusb,
            handle: winusb_handle,
        };

        // 1. AOA_GET_PROTOCOL (51)
        let mut proto_buf = [0u8; 2];
        let got = control_transfer_sync(
            winusb,
            file,
            winusb_handle,
            WinUsbSetupPacket {
                request_type: 0xC0,
                request: AOA_GET_PROTOCOL,
                value: 0,
                index: 0,
                length: 2,
            },
            &mut proto_buf,
            3_000,
        )?;
        if got < 2 {
            bail!("AOA_GET_PROTOCOL returned only {got} bytes");
        }
        let proto_ver = u16::from_le_bytes(proto_buf);
        if proto_ver == 0 {
            bail!("device reported AOA protocol version 0 (AOA unsupported)");
        }

        // 2. AOA_SEND_STRING (52) for indices 0..=5 (NUL-terminated UTF-8).
        for (idx, text) in AOA_STRINGS {
            let mut payload = text.as_bytes().to_vec();
            payload.push(0);
            let _ = control_transfer_sync(
                winusb,
                file,
                winusb_handle,
                WinUsbSetupPacket {
                    request_type: 0x40,
                    request: AOA_SEND_STRING,
                    value: 0,
                    index: idx,
                    length: payload.len() as u16,
                },
                &mut payload,
                3_000,
            )?;
        }

        // 3. AOA_START (53) — CRITICAL: NEVER call reset_device afterward; guards close handles now.
        let _ = control_transfer_sync(
            winusb,
            file,
            winusb_handle,
            WinUsbSetupPacket {
                request_type: 0x40,
                request: AOA_START,
                value: 0,
                index: 0,
                length: 0,
            },
            &mut [],
            3_000,
        )?;

        Ok(proto_ver)
    }

    /// Send AOA `51/52/53` control transfers and wait up to `wait_secs` for AOA re-enumeration.
    pub fn switch_to_aoa(
        vid_filter: Option<u16>,
        pid_filter: Option<u16>,
        serial_filter: Option<&str>,
        wait_secs: u64,
    ) -> Result<UsbDeviceInfo> {
        let initial = list_usb_devices()?;
        if vid_filter.is_none()
            && pid_filter.is_none()
            && let Some(existing) = initial.iter().find(|d| {
                d.is_aoa_bulk_interface
                    && d.winusb_ready
                    && matches_serial_filter(d.device_path.as_deref(), serial_filter)
            })
        {
            return Ok(existing.clone());
        }

        let pre_existing_aoa: HashSet<String> = initial
            .iter()
            .filter(|d| d.is_aoa_bulk_interface && d.winusb_ready)
            .filter_map(|d| d.device_path.as_ref().map(|p| p.to_ascii_lowercase()))
            .collect();

        let candidates =
            select_aoa_switch_candidates(&initial, vid_filter, pid_filter, serial_filter);

        if candidates.is_empty() {
            bail!(
                "No eligible pre-switch Android WinUSB device found.\n{}",
                format_no_aoa_diagnostic(&initial)
            );
        }

        let winusb = WinUsbLib::load()?;
        let mut last_err = None;
        let mut switched = false;
        for cand in candidates {
            let Some(path) = cand.device_path.as_deref() else {
                continue;
            };
            match send_aoa_handshake(&winusb, path) {
                Ok(_proto) => {
                    switched = true;
                    break;
                }
                Err(e) => {
                    if e.to_string().contains("adb kill-server") {
                        return Err(e);
                    }
                    last_err = Some(e);
                }
            }
        }
        if !switched {
            if let Some(err) = last_err {
                return Err(err);
            }
            bail!(
                "Failed to send AOA switch control transfers.\n{}",
                format_no_aoa_diagnostic(&initial)
            );
        }

        let deadline = Instant::now() + Duration::from_secs(wait_secs.max(1));
        loop {
            thread::sleep(Duration::from_millis(120));
            let now_devs = list_usb_devices()?;
            if let Some(aoa) = pick_post_switch_aoa(&now_devs, &pre_existing_aoa, serial_filter) {
                return Ok(aoa.clone());
            }
            if Instant::now() >= deadline {
                bail!(
                    "AOA_START succeeded, but no WinUSB-ready AOA interface appeared within {wait_secs}s.\n{}",
                    format_no_aoa_diagnostic(&now_devs)
                );
            }
        }
    }

    fn pick_post_switch_aoa<'a>(
        now_devs: &'a [UsbDeviceInfo],
        pre_existing_aoa: &HashSet<String>,
        serial_filter: Option<&str>,
    ) -> Option<&'a UsbDeviceInfo> {
        let ready: Vec<&UsbDeviceInfo> = now_devs
            .iter()
            .filter(|d| d.is_aoa_bulk_interface && d.winusb_ready)
            .collect();
        let newly_appeared: Vec<&UsbDeviceInfo> = ready
            .iter()
            .copied()
            .filter(|d| {
                d.device_path
                    .as_ref()
                    .is_none_or(|p| !pre_existing_aoa.contains(&p.to_ascii_lowercase()))
            })
            .collect();
        if let Some(matched) = newly_appeared
            .iter()
            .copied()
            .find(|d| matches_serial_filter(d.device_path.as_deref(), serial_filter))
        {
            return Some(matched);
        }
        if let Some(first_new) = newly_appeared.first().copied() {
            return Some(first_new);
        }
        if pre_existing_aoa.is_empty() {
            return ready.first().copied();
        }
        None
    }
}

#[cfg(windows)]
pub use imp::switch_to_aoa;

#[cfg(not(windows))]
pub fn switch_to_aoa(
    _vid_filter: Option<u16>,
    _pid_filter: Option<u16>,
    _serial_filter: Option<&str>,
    _wait_secs: u64,
) -> Result<UsbDeviceInfo> {
    anyhow::bail!("WinUSB AOA switching is only supported on Windows")
}
