//! Windows WinUSB 4-slot overlapped bulk IN/OUT transport with pipe recovery and cancellation.
//!
//! Input: an AOA WinUSB device interface path (or auto-discovered `0x18D1:0x2D00/2D01 MI_00`).
//! Output: `WinUsbBulkDevice` implementing `UsbBulkTransport` over 4-slot heap-pinned IN/OUT
//! overlapped rings (`RAW_IO = 1` on IN), bounded `recover_pipes()`, and instant abort teardown.
//! Invariants: every pending overlapped IRP in both rings is cancelled and drained via
//! `WinUsb_GetOverlappedResult(..., TRUE)` before `ResetPipe`/`FlushPipe` or `Drop`.

#[cfg(not(windows))]
use crate::transport::UsbBulkTransport;
#[cfg(not(windows))]
use anyhow::Result;
#[cfg(not(windows))]
use std::sync::Arc;

/// Returns `true` when a 0-byte USB bulk IN completion represents a trailing ZLP that must be
/// skipped by re-issuing the read (not treated as EOF).
pub fn should_retry_bulk_read_zlp(transferred: usize, aborted: bool) -> bool {
    transferred == 0 && !aborted
}

#[cfg(windows)]
mod imp {
    use crate::device::format_no_aoa_diagnostic;
    use crate::transport::UsbBulkTransport;
    use crate::winusb_aoa::switch_to_aoa;
    use crate::winusb_enum::list_usb_devices;
    use crate::winusb_ffi::{CloseHandle, GetLastError, SetEvent, WinUsbLib};
    use crate::winusb_pipe_setup::open_and_configure_pipes;
    use crate::winusb_ring::{InRing, OutRing, PipeIoCtx};
    use anyhow::{Result, bail};
    use core::ffi::c_void;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex, TryLockError};
    use std::time::{Duration, Instant};

    struct RecoverGuard<'a>(&'a AtomicBool);
    impl Drop for RecoverGuard<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::Release);
        }
    }

    /// Active WinUSB bulk endpoint pair backed by 4-slot overlapped IN and OUT rings.
    pub struct WinUsbBulkDevice {
        file_handle: *mut c_void,
        winusb_handle: *mut c_void,
        in_pipe: u8,
        out_pipe: u8,
        cancel_event: *mut c_void,
        in_ring: Mutex<InRing>,
        out_ring: Mutex<OutRing>,
        aborted: AtomicBool,
        recovering: AtomicBool,
        label: String,
        // Kept last so `winusb.dll` remains loaded until `Drop` finishes draining and `WinUsb_Free`.
        winusb: WinUsbLib,
    }

    // SAFETY: Win32 file/event handles and `WINUSB_INTERFACE_HANDLE` support concurrent overlapped
    // operations on distinct bulk IN and OUT pipes; `in_ring` and `out_ring` serialize each pipe's
    // 4-slot ring state, while `abort()` / `recover_pipes()` use thread-safe WinUSB APIs.
    unsafe impl Send for WinUsbBulkDevice {}
    // SAFETY: See `Send` justification above; all mutable access is synchronized via atomics/mutexes.
    unsafe impl Sync for WinUsbBulkDevice {}

    impl WinUsbBulkDevice {
        /// Open a specific WinUSB device interface path and configure bulk IN/OUT pipes.
        pub fn open_path(path: &str) -> Result<Self> {
            let opened = open_and_configure_pipes(path)?;
            let in_ring = match InRing::new(opened.in_transfer_len) {
                Ok(r) => r,
                Err(err) => {
                    // SAFETY: Closes owned handles cleanly on early ring allocation failure.
                    unsafe {
                        let _ = CloseHandle(opened.cancel_event);
                        let _ = (opened.winusb.free)(opened.winusb_handle);
                        let _ = CloseHandle(opened.file_handle);
                    }
                    return Err(err);
                }
            };
            let out_ring = match OutRing::new() {
                Ok(r) => r,
                Err(err) => {
                    drop(in_ring);
                    // SAFETY: Closes owned handles cleanly on early ring allocation failure.
                    unsafe {
                        let _ = CloseHandle(opened.cancel_event);
                        let _ = (opened.winusb.free)(opened.winusb_handle);
                        let _ = CloseHandle(opened.file_handle);
                    }
                    return Err(err);
                }
            };
            let raw_tag = if opened.raw_io_enabled { "on" } else { "off" };
            let label = format!(
                "{path} (IN={:#04x} {}B, OUT={:#04x}, RAW_IO={raw_tag})",
                opened.in_pipe, opened.in_transfer_len, opened.out_pipe
            );
            Ok(Self {
                file_handle: opened.file_handle,
                winusb_handle: opened.winusb_handle,
                in_pipe: opened.in_pipe,
                out_pipe: opened.out_pipe,
                cancel_event: opened.cancel_event,
                in_ring: Mutex::new(in_ring),
                out_ring: Mutex::new(out_ring),
                aborted: AtomicBool::new(false),
                recovering: AtomicBool::new(false),
                label,
                winusb: opened.winusb,
            })
        }

        fn pipe_ctx(&self, pipe_id: u8) -> PipeIoCtx<'_> {
            PipeIoCtx {
                file_handle: self.file_handle,
                winusb_handle: self.winusb_handle,
                pipe_id,
                cancel_event: self.cancel_event,
                aborted: &self.aborted,
                recovering: &self.recovering,
                winusb: &self.winusb,
            }
        }
    }

    impl UsbBulkTransport for WinUsbBulkDevice {
        fn read_bulk(&self, buf: &mut [u8]) -> Result<usize> {
            let mut ring = self.in_ring.lock().unwrap_or_else(|e| e.into_inner());
            let ctx = self.pipe_ctx(self.in_pipe);
            ring.read_into(&ctx, buf)
        }

        fn write_bulk(&self, data: &[u8]) -> Result<()> {
            let mut ring = self.out_ring.lock().unwrap_or_else(|e| e.into_inner());
            let ctx = self.pipe_ctx(self.out_pipe);
            ring.write_all(&ctx, data)
        }

        fn flush_out(&self) -> Result<()> {
            let mut ring = self.out_ring.lock().unwrap_or_else(|e| e.into_inner());
            let ctx = self.pipe_ctx(self.out_pipe);
            ring.flush_all(&ctx)
        }

        fn recover_pipes(&self) -> Result<()> {
            if self.aborted.load(Ordering::Acquire) {
                bail!("WinUSB transport aborted");
            }
            self.recovering.store(true, Ordering::Release);
            let _recover_guard = RecoverGuard(&self.recovering);

            // Abort both pipes BEFORE acquiring ring locks so blocked I/O threads unwind cleanly.
            // SAFETY: `self.winusb_handle` is live for `&self`.
            unsafe {
                let _ = (self.winusb.abort_pipe)(self.winusb_handle, self.in_pipe);
                let _ = (self.winusb.abort_pipe)(self.winusb_handle, self.out_pipe);
            }

            let lock_deadline = Instant::now() + Duration::from_secs(2);
            let mut in_ring = loop {
                match self.in_ring.try_lock() {
                    Ok(g) => break g,
                    Err(TryLockError::Poisoned(e)) => break e.into_inner(),
                    Err(TryLockError::WouldBlock) => {}
                }
                if self.aborted.load(Ordering::Acquire) {
                    bail!("WinUSB transport aborted");
                }
                if Instant::now() >= lock_deadline {
                    bail!("timed out waiting for WinUSB IN pipe lock during pipe recovery");
                }
                // SAFETY: Re-abort IN pipe in case `read_bulk` raced past the `recovering` check.
                unsafe {
                    let _ = (self.winusb.abort_pipe)(self.winusb_handle, self.in_pipe);
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            let mut out_ring = loop {
                match self.out_ring.try_lock() {
                    Ok(g) => break g,
                    Err(TryLockError::Poisoned(e)) => break e.into_inner(),
                    Err(TryLockError::WouldBlock) => {}
                }
                if self.aborted.load(Ordering::Acquire) {
                    bail!("WinUSB transport aborted");
                }
                if Instant::now() >= lock_deadline {
                    bail!("timed out waiting for WinUSB OUT pipe lock during pipe recovery");
                }
                // SAFETY: Re-abort OUT pipe in case `write_bulk` raced past the `recovering` check.
                unsafe {
                    let _ = (self.winusb.abort_pipe)(self.winusb_handle, self.out_pipe);
                }
                std::thread::sleep(Duration::from_millis(5));
            };

            // CRITICAL: cancel and drain ALL armed overlapped slots on both rings BEFORE calling
            // `WinUsb_ResetPipe` or `WinUsb_FlushPipe`.
            in_ring.cancel_and_drain_all(&self.pipe_ctx(self.in_pipe));
            out_ring.cancel_and_drain_all(&self.pipe_ctx(self.out_pipe));

            if self.aborted.load(Ordering::Acquire) {
                bail!("WinUSB transport aborted");
            }

            // SAFETY: Both ring locks are held and zero overlapped IRPs are in flight.
            let reset_in = unsafe { (self.winusb.reset_pipe)(self.winusb_handle, self.in_pipe) };
            if reset_in == 0 {
                // SAFETY: Reads thread-local Win32 error state.
                let err = unsafe { GetLastError() };
                bail!(
                    "WinUsb_ResetPipe(IN {:#04x}) failed (Win32 error {err})",
                    self.in_pipe
                );
            }
            // SAFETY: Both ring locks are held and zero overlapped IRPs are in flight.
            let reset_out = unsafe { (self.winusb.reset_pipe)(self.winusb_handle, self.out_pipe) };
            if reset_out == 0 {
                // SAFETY: Reads thread-local Win32 error state.
                let err = unsafe { GetLastError() };
                bail!(
                    "WinUsb_ResetPipe(OUT {:#04x}) failed (Win32 error {err})",
                    self.out_pipe
                );
            }
            // SAFETY: Both ring locks are held; clears stale buffered IN data.
            let flush_in = unsafe { (self.winusb.flush_pipe)(self.winusb_handle, self.in_pipe) };
            if flush_in == 0 {
                // SAFETY: Reads thread-local Win32 error state.
                let err = unsafe { GetLastError() };
                eprintln!(
                    "accord-usb-bridge: warning: WinUsb_FlushPipe(IN {:#04x}) failed during \
                     recovery (Win32 error {err})",
                    self.in_pipe
                );
            }
            self.recovering.store(false, Ordering::Release);
            Ok(())
        }

        fn abort(&self) {
            if !self.aborted.swap(true, Ordering::AcqRel) {
                // SAFETY: Signals `cancel_event` and aborts both bulk pipes so waiting threads exit.
                unsafe {
                    let _ = SetEvent(self.cancel_event);
                    let _ = (self.winusb.abort_pipe)(self.winusb_handle, self.in_pipe);
                    let _ = (self.winusb.abort_pipe)(self.winusb_handle, self.out_pipe);
                }
            }
        }

        fn label(&self) -> String {
            self.label.clone()
        }
    }

    impl Drop for WinUsbBulkDevice {
        fn drop(&mut self) {
            self.abort();
            // CRITICAL: cancel and drain every armed slot in both rings BEFORE freeing WinUSB
            // handles or allowing `OverlappedSlot` boxes/events to drop.
            let in_ctx = PipeIoCtx {
                file_handle: self.file_handle,
                winusb_handle: self.winusb_handle,
                pipe_id: self.in_pipe,
                cancel_event: self.cancel_event,
                aborted: &self.aborted,
                recovering: &self.recovering,
                winusb: &self.winusb,
            };
            let out_ctx = PipeIoCtx {
                file_handle: self.file_handle,
                winusb_handle: self.winusb_handle,
                pipe_id: self.out_pipe,
                cancel_event: self.cancel_event,
                aborted: &self.aborted,
                recovering: &self.recovering,
                winusb: &self.winusb,
            };
            let in_ring = match self.in_ring.get_mut() {
                Ok(r) => r,
                Err(e) => e.into_inner(),
            };
            in_ring.cancel_and_drain_all(&in_ctx);
            let out_ring = match self.out_ring.get_mut() {
                Ok(r) => r,
                Err(e) => e.into_inner(),
            };
            out_ring.cancel_and_drain_all(&out_ctx);

            // SAFETY: Exclusive drop; all IRPs have been drained and all I/O threads stopped.
            unsafe {
                let _ = CloseHandle(self.cancel_event);
                let _ = (self.winusb.free)(self.winusb_handle);
                let _ = CloseHandle(self.file_handle);
            }
        }
    }

    /// Open an AOA WinUSB bulk transport by explicit path or automatic discovery (+ optional switch).
    pub fn open_aoa_transport(
        device_path: Option<&str>,
        auto_switch: bool,
        wait_secs: u64,
    ) -> Result<Arc<dyn UsbBulkTransport>> {
        if let Some(path) = device_path {
            return Ok(Arc::new(WinUsbBulkDevice::open_path(path)?));
        }

        let mut devices = list_usb_devices()?;
        let mut aoa_paths: Vec<String> = devices
            .iter()
            .filter(|d| d.is_aoa_bulk_interface && d.winusb_ready)
            .filter_map(|d| d.device_path.clone())
            .collect();

        if aoa_paths.is_empty() && auto_switch {
            let switched = switch_to_aoa(None, None, None, wait_secs)?;
            if let Some(p) = switched.device_path {
                aoa_paths.push(p);
            }
            devices = list_usb_devices()?;
        }

        if aoa_paths.is_empty() {
            bail!("{}", format_no_aoa_diagnostic(&devices));
        }

        let mut last_err = None;
        for path in aoa_paths {
            match WinUsbBulkDevice::open_path(&path) {
                Ok(dev) => return Ok(Arc::new(dev)),
                Err(e) => last_err = Some(e),
            }
        }
        Err(last_err.unwrap_or_else(|| anyhow::anyhow!("{}", format_no_aoa_diagnostic(&devices))))
    }
}

#[cfg(windows)]
pub use imp::open_aoa_transport;

#[cfg(not(windows))]
pub fn open_aoa_transport(
    _device_path: Option<&str>,
    _auto_switch: bool,
    _wait_secs: u64,
) -> Result<Arc<dyn UsbBulkTransport>> {
    anyhow::bail!("WinUSB bulk transport is only supported on Windows")
}
