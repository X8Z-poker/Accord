//! WinUSB device-handle opening, bulk endpoint discovery, and pipe/power policy initialization.
//!
//! Input: a Windows WinUSB device interface path (e.g. `\\?\usb#vid_18d1&pid_2d01&mi_00#...`).
//! Output: `OpenedWinUsbPipes` holding owned Win32 file/cancel handles, `WINUSB_INTERFACE_HANDLE`,
//! bulk IN/OUT pipe IDs, `RAW_IO` status, and loaded `WinUsbLib`, configured with
//! `SHORT_PACKET_TERMINATE = 1`, `RAW_IO = 1` (IN, best-effort), `RESET_PIPE_ON_RESUME = 1`,
//! `AUTO_SUSPEND = 0`, and initial pipe reset/flush.
//! Invariants: RAII guards guarantee zero leaked handles if any initialization step fails.

#![cfg(windows)]

use crate::device::format_access_denied_hint;
use crate::protocol::{MAX_RX_USB_TRANSFER, MAX_USB_CHUNK};
use crate::winusb_ffi::{
    CloseHandle, CreateEventW, CreateFileW, ERROR_ACCESS_DENIED, FILE_ATTRIBUTE_NORMAL,
    FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, FILE_SHARE_WRITE, GENERIC_READ, GENERIC_WRITE,
    GetLastError, INVALID_HANDLE_VALUE, OPEN_EXISTING, PIPE_POLICY_MAXIMUM_TRANSFER_SIZE,
    PIPE_POLICY_RAW_IO, PIPE_POLICY_RESET_PIPE_ON_RESUME, PIPE_POLICY_SHORT_PACKET_TERMINATE,
    POWER_POLICY_AUTO_SUSPEND, USBD_PIPE_TYPE_BULK, UsbInterfaceDescriptor, WinUsbLib,
    WinUsbPipeInformation, to_wide_nul,
};
use anyhow::{Result, bail};
use core::ffi::c_void;

pub(crate) struct OpenedWinUsbPipes {
    pub(crate) file_handle: *mut c_void,
    pub(crate) winusb_handle: *mut c_void,
    pub(crate) in_pipe: u8,
    pub(crate) out_pipe: u8,
    pub(crate) in_transfer_len: usize,
    pub(crate) raw_io_enabled: bool,
    pub(crate) cancel_event: *mut c_void,
    pub(crate) winusb: WinUsbLib,
}

struct RawHandleGuard(*mut c_void);

impl RawHandleGuard {
    fn into_raw(mut self) -> *mut c_void {
        let h = self.0;
        self.0 = core::ptr::null_mut();
        h
    }
}

impl Drop for RawHandleGuard {
    fn drop(&mut self) {
        if !self.0.is_null() && self.0 != INVALID_HANDLE_VALUE {
            // SAFETY: `self.0` is an owned Win32 HANDLE closed on early-error unwind.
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

impl WinUsbHandleGuard<'_> {
    fn into_raw(mut self) -> *mut c_void {
        let h = self.handle;
        self.handle = core::ptr::null_mut();
        h
    }
}

impl Drop for WinUsbHandleGuard<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is an owned WINUSB_INTERFACE_HANDLE freed on early error.
            unsafe {
                let _ = (self.lib.free)(self.handle);
            }
        }
    }
}

/// Open a WinUSB interface path, discover bulk IN/OUT pipes, apply policies, and reset/flush pipes.
pub(crate) fn open_and_configure_pipes(path: &str) -> Result<OpenedWinUsbPipes> {
    let winusb = WinUsbLib::load()?;
    let wide = to_wide_nul(path);
    // SAFETY: Opens existing WinUSB device interface with `FILE_FLAG_OVERLAPPED`.
    let file_handle = unsafe {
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
    if file_handle == INVALID_HANDLE_VALUE || file_handle.is_null() {
        // SAFETY: Reads thread-local Win32 error state.
        let err = unsafe { GetLastError() };
        if err == ERROR_ACCESS_DENIED {
            bail!("{}", format_access_denied_hint(path));
        }
        bail!("CreateFileW failed for '{path}' (Win32 error {err})");
    }
    let file_guard = RawHandleGuard(file_handle);

    let mut winusb_handle: *mut c_void = core::ptr::null_mut();
    // SAFETY: `file_handle` is a valid overlapped handle; `file_guard` cleans up on error.
    let ok = unsafe { (winusb.initialize)(file_handle, &mut winusb_handle) };
    if ok == 0 || winusb_handle.is_null() {
        // SAFETY: Reads thread-local Win32 error state.
        let err = unsafe { GetLastError() };
        bail!("WinUsb_Initialize failed for '{path}' (Win32 error {err})");
    }
    let usb_guard = WinUsbHandleGuard {
        lib: &winusb,
        handle: winusb_handle,
    };

    let (in_pipe, in_max_packet_size, out_pipe) = discover_bulk_pipes(&winusb, winusb_handle)?;
    let (raw_io_enabled, in_transfer_len) =
        configure_pipes(&winusb, winusb_handle, in_pipe, in_max_packet_size, out_pipe)?;

    let cancel_ev = create_manual_event()?;

    let raw_usb = usb_guard.into_raw();
    let raw_file = file_guard.into_raw();
    Ok(OpenedWinUsbPipes {
        file_handle: raw_file,
        winusb_handle: raw_usb,
        in_pipe,
        out_pipe,
        in_transfer_len,
        raw_io_enabled,
        cancel_event: cancel_ev.into_raw(),
        winusb,
    })
}

fn create_manual_event() -> Result<RawHandleGuard> {
    // SAFETY: Creates an unnamed manual-reset event closed automatically on error.
    let ev = unsafe { CreateEventW(core::ptr::null_mut(), 1, 0, core::ptr::null()) };
    if ev.is_null() {
        bail!("CreateEventW failed while initializing WinUSB transport");
    }
    Ok(RawHandleGuard(ev))
}

fn configure_pipes(
    winusb: &WinUsbLib,
    winusb_handle: *mut c_void,
    in_pipe: u8,
    in_max_packet_size: u16,
    out_pipe: u8,
) -> Result<(bool, usize)> {
    let one: u8 = 1;
    let zero: u8 = 0;

    // Fail-closed: Android `acc_read()` requires short-packet termination on OUT.
    // SAFETY: `winusb_handle` is live; `&one` is a valid 1-byte policy value.
    let spt_ok = unsafe {
        (winusb.set_pipe_policy)(
            winusb_handle,
            out_pipe,
            PIPE_POLICY_SHORT_PACKET_TERMINATE,
            1,
            &one as *const u8 as *const c_void,
        )
    };
    if spt_ok == 0 {
        // SAFETY: Reads thread-local Win32 error state.
        let err = unsafe { GetLastError() };
        bail!(
            "WinUsb_SetPipePolicy(SHORT_PACKET_TERMINATE=1) failed on OUT pipe \
             {out_pipe:#04x} (Win32 error {err}); Android acc_read() requires short-packet termination"
        );
    }

    // Best-effort: enable RAW_IO=1 on Bulk IN with up to 64 KiB transfers (clamped to
    // MAXIMUM_TRANSFER_SIZE and aligned to max_packet_size) to cut kernel IRPs 4x.
    let (raw_io_enabled, in_transfer_len) =
        enable_raw_io_best_effort(winusb, winusb_handle, in_pipe, in_max_packet_size);

    // Best-effort: reset pipes automatically on resume from link suspend/power transition.
    for pipe in [in_pipe, out_pipe] {
        // SAFETY: `winusb_handle` is live; `&one` is a valid 1-byte policy value.
        let ok = unsafe {
            (winusb.set_pipe_policy)(
                winusb_handle,
                pipe,
                PIPE_POLICY_RESET_PIPE_ON_RESUME,
                1,
                &one as *const u8 as *const c_void,
            )
        };
        if ok == 0 {
            // SAFETY: Reads thread-local Win32 error state.
            let err = unsafe { GetLastError() };
            eprintln!(
                "accord-usb-bridge: warning: WinUsb_SetPipePolicy(RESET_PIPE_ON_RESUME=1) \
                 failed on pipe {pipe:#04x} (Win32 error {err})"
            );
        }
    }

    // Best-effort: disable USB selective auto-suspend.
    // SAFETY: `winusb_handle` is live; `&zero` is a valid 1-byte power policy value.
    let susp_ok = unsafe {
        (winusb.set_power_policy)(
            winusb_handle,
            POWER_POLICY_AUTO_SUSPEND,
            1,
            &zero as *const u8 as *const c_void,
        )
    };
    if susp_ok == 0 {
        // SAFETY: Reads thread-local Win32 error state.
        let err = unsafe { GetLastError() };
        eprintln!(
            "accord-usb-bridge: warning: WinUsb_SetPowerPolicy(AUTO_SUSPEND=0) failed (Win32 error {err})"
        );
    }

    // Best-effort initial reset + IN flush to clear stale host/endpoint toggle or buffered bytes.
    for (name, pipe, func) in [
        ("WinUsb_ResetPipe(IN)", in_pipe, winusb.reset_pipe),
        ("WinUsb_ResetPipe(OUT)", out_pipe, winusb.reset_pipe),
        ("WinUsb_FlushPipe(IN)", in_pipe, winusb.flush_pipe),
    ] {
        // SAFETY: `winusb_handle` is live; no I/O has been submitted yet.
        let ok = unsafe { func(winusb_handle, pipe) };
        if ok == 0 {
            // SAFETY: Reads thread-local Win32 error state.
            let err = unsafe { GetLastError() };
            eprintln!(
                "accord-usb-bridge: warning: {name} on pipe {pipe:#04x} failed on open (Win32 error {err})"
            );
        }
    }
    Ok((raw_io_enabled, in_transfer_len))
}

fn choose_in_transfer_len(max_xfer: usize, mps: usize) -> usize {
    let capped = MAX_RX_USB_TRANSFER.min(max_xfer);
    if mps == 0 || capped < MAX_USB_CHUNK {
        return MAX_USB_CHUNK;
    }
    let aligned = (capped / mps) * mps;
    if aligned >= MAX_USB_CHUNK {
        aligned
    } else {
        MAX_USB_CHUNK
    }
}

fn enable_raw_io_best_effort(
    winusb: &WinUsbLib,
    winusb_handle: *mut c_void,
    in_pipe: u8,
    in_max_packet_size: u16,
) -> (bool, usize) {
    let mps = in_max_packet_size as usize;
    if mps == 0 || !MAX_USB_CHUNK.is_multiple_of(mps) {
        eprintln!(
            "accord-usb-bridge: warning: skipping RAW_IO=1 on IN pipe {in_pipe:#04x} \
             (MAX_USB_CHUNK={MAX_USB_CHUNK} is not a multiple of max_packet_size={mps})"
        );
        return (false, MAX_USB_CHUNK);
    }

    let mut max_xfer: u32 = 0;
    let mut len: u32 = core::mem::size_of::<u32>() as u32;
    // SAFETY: `winusb_handle` is live; `max_xfer` and `len` are valid stack locals.
    let qok = unsafe {
        (winusb.get_pipe_policy)(
            winusb_handle,
            in_pipe,
            PIPE_POLICY_MAXIMUM_TRANSFER_SIZE,
            &mut len,
            &mut max_xfer as *mut u32 as *mut c_void,
        )
    };
    if qok == 0 {
        // SAFETY: Reads thread-local Win32 error state.
        let err = unsafe { GetLastError() };
        eprintln!(
            "accord-usb-bridge: warning: WinUsb_GetPipePolicy(MAXIMUM_TRANSFER_SIZE) failed on \
             IN pipe {in_pipe:#04x} (Win32 error {err}); skipping RAW_IO=1"
        );
        return (false, MAX_USB_CHUNK);
    }
    if MAX_USB_CHUNK > (max_xfer as usize) {
        eprintln!(
            "accord-usb-bridge: warning: skipping RAW_IO=1 on IN pipe {in_pipe:#04x} \
             (MAX_USB_CHUNK={MAX_USB_CHUNK} exceeds MAXIMUM_TRANSFER_SIZE={max_xfer})"
        );
        return (false, MAX_USB_CHUNK);
    }

    let in_transfer_len = choose_in_transfer_len(max_xfer as usize, mps);
    let one: u8 = 1;
    // SAFETY: `winusb_handle` is live; `&one` is a valid 1-byte policy value and every IN read
    // uses fixed `in_transfer_len` buffers aligned to `mps` and `<= max_xfer`.
    let ok = unsafe {
        (winusb.set_pipe_policy)(
            winusb_handle,
            in_pipe,
            PIPE_POLICY_RAW_IO,
            1,
            &one as *const u8 as *const c_void,
        )
    };
    if ok == 0 {
        // SAFETY: Reads thread-local Win32 error state.
        let err = unsafe { GetLastError() };
        eprintln!(
            "accord-usb-bridge: warning: WinUsb_SetPipePolicy(RAW_IO=1) failed on IN pipe \
             {in_pipe:#04x} (Win32 error {err}); falling back to standard WinUSB IN reads"
        );
        return (false, MAX_USB_CHUNK);
    }
    (true, in_transfer_len)
}

fn discover_bulk_pipes(winusb: &WinUsbLib, winusb_handle: *mut c_void) -> Result<(u8, u16, u8)> {
    let mut iface_desc = UsbInterfaceDescriptor::default();
    // SAFETY: `winusb_handle` is valid and `iface_desc` matches `USB_INTERFACE_DESCRIPTOR`.
    let ok = unsafe { (winusb.query_interface_settings)(winusb_handle, 0, &mut iface_desc) };
    if ok == 0 {
        // SAFETY: Reads thread-local Win32 error state.
        let err = unsafe { GetLastError() };
        bail!("WinUsb_QueryInterfaceSettings failed (Win32 error {err})");
    }
    let mut in_pipe: Option<(u8, u16)> = None;
    let mut out_pipe: Option<u8> = None;
    for idx in 0..iface_desc.b_num_endpoints {
        let mut pipe = WinUsbPipeInformation::default();
        // SAFETY: `pipe` matches `WINUSB_PIPE_INFORMATION` layout.
        let qok = unsafe { (winusb.query_pipe)(winusb_handle, 0, idx, &mut pipe) };
        if qok == 0 {
            continue;
        }
        if pipe.pipe_type == USBD_PIPE_TYPE_BULK {
            if (pipe.pipe_id & 0x80) != 0 {
                in_pipe.get_or_insert((pipe.pipe_id, pipe.maximum_packet_size));
            } else {
                out_pipe.get_or_insert(pipe.pipe_id);
            }
        }
    }
    match (in_pipe, out_pipe) {
        (Some((i, mps)), Some(o)) => Ok((i, mps, o)),
        _ => bail!(
            "WinUSB interface does not expose both bulk IN and bulk OUT endpoints \
             (in={in_pipe:?}, out={out_pipe:?})"
        ),
    }
}
