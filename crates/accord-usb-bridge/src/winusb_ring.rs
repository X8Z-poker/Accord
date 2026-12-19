//! 4-slot heap-pinned overlapped I/O rings for pipelined WinUSB bulk IN and bulk OUT transfers.
//!
//! Input: borrowed WinUSB handles, pipe ID, cancel event, and abort/recovery atomics (`PipeIoCtx`).
//! Output: `InRing` (4 pre-armed 16 KiB `RAW_IO`-safe bulk IN slots returned in FIFO order with
//! ZLP skipping) and `OutRing` (up to 4 in-flight pipelined bulk OUT slots with `flush_all()`).
//! Invariants: every `WinUsb_ReadPipe`/`WinUsb_WritePipe` passes `LengthTransferred = NULL` and
//! retrieves length via `WinUsb_GetOverlappedResult`; `cancel_and_drain_all()` cancels and drains
//! every pending kernel IRP before `ResetPipe`/`FlushPipe` or dropping heap-pinned buffers.

#![cfg(windows)]

use crate::protocol::MAX_USB_CHUNK;
use crate::winusb_ffi::{
    CancelIoEx, CloseHandle, CreateEventW, ERROR_GEN_FAILURE, ERROR_IO_PENDING,
    ERROR_OPERATION_ABORTED, GetLastError, INFINITE, Overlapped, ResetEvent, STATUS_PENDING,
    WAIT_OBJECT_0, WaitForMultipleObjects, WinUsbLib,
};
use crate::winusb_io::should_retry_bulk_read_zlp;
use anyhow::{Result, anyhow, bail};
use core::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering, fence};

/// Number of concurrent overlapped WinUSB IRPs per direction (IN and OUT).
pub(crate) const RING_SLOTS: usize = 4;

/// Borrowed WinUSB pipe handles and coordination flags passed into ring operations.
pub(crate) struct PipeIoCtx<'a> {
    pub(crate) file_handle: *mut c_void,
    pub(crate) winusb_handle: *mut c_void,
    pub(crate) pipe_id: u8,
    pub(crate) cancel_event: *mut c_void,
    pub(crate) aborted: &'a AtomicBool,
    pub(crate) recovering: &'a AtomicBool,
    pub(crate) winusb: &'a WinUsbLib,
}

enum SlotState {
    Idle,
    Pending { expected_len: usize },
    Ready { transferred: usize },
    Failed(String),
}

struct OverlappedSlot {
    ov: Box<Overlapped>,
    buf: Box<[u8]>,
    event: *mut c_void,
    state: SlotState,
}

// SAFETY: `OverlappedSlot` owns its heap allocations and Win32 Event handle exclusively;
// rings are synchronized behind per-pipe `Mutex`es inside `WinUsbBulkDevice`.
unsafe impl Send for OverlappedSlot {}

impl OverlappedSlot {
    fn new(buf_len: usize) -> Result<Self> {
        // SAFETY: Creates an unnamed manual-reset event closed in `Drop`.
        let event = unsafe { CreateEventW(core::ptr::null_mut(), 1, 0, core::ptr::null()) };
        if event.is_null() {
            bail!("CreateEventW failed while initializing WinUSB overlapped ring slot");
        }
        Ok(Self {
            ov: Box::new(Overlapped::with_event(event)),
            buf: vec![0u8; buf_len].into_boxed_slice(),
            event,
            state: SlotState::Idle,
        })
    }

    /// Reset the manual-reset event and re-initialize `OVERLAPPED` before a new WinUSB submission.
    fn prepare(&mut self) {
        debug_assert!(matches!(self.state, SlotState::Idle));
        // SAFETY: `self.event` is a dedicated manual-reset event with no pending IRP.
        unsafe {
            let _ = ResetEvent(self.event);
        }
        *self.ov = Overlapped::with_event(self.event);
    }

    fn pending_expected_len(&self) -> usize {
        match self.state {
            SlotState::Pending { expected_len } => expected_len,
            _ => unreachable!("OutRing head slot must be Pending while in_flight > 0"),
        }
    }
}

fn verify_written(ctx: &PipeIoCtx<'_>, written: usize, expected_len: usize) -> Result<()> {
    if ctx.aborted.load(Ordering::Acquire) {
        bail!("WinUSB transport aborted");
    }
    if written != expected_len {
        bail!("short WinUSB bulk write: wrote {written} of {expected_len} bytes");
    }
    Ok(())
}

impl Drop for OverlappedSlot {
    fn drop(&mut self) {
        debug_assert!(
            !matches!(self.state, SlotState::Pending { .. }),
            "OverlappedSlot dropped while WinUSB IRP is still pending"
        );
        if !self.event.is_null() {
            // SAFETY: `self.event` is an owned Win32 Event handle; no IRP references it once idle.
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }
}

fn new_slot_array(buf_len: usize) -> Result<[OverlappedSlot; RING_SLOTS]> {
    Ok([
        OverlappedSlot::new(buf_len)?,
        OverlappedSlot::new(buf_len)?,
        OverlappedSlot::new(buf_len)?,
        OverlappedSlot::new(buf_len)?,
    ])
}

fn collect_overlapped_result(ctx: &PipeIoCtx<'_>, ov: &mut Overlapped) -> Result<usize> {
    let mut transferred: u32 = 0;
    // SAFETY: `ctx.winusb_handle` and heap-pinned `ov` remain live for this call.
    let ok = unsafe { (ctx.winusb.get_overlapped_result)(ctx.winusb_handle, ov, &mut transferred, 1) };
    if ok == 0 {
        // SAFETY: Reads thread-local Win32 error state and completed IRP NTSTATUS.
        let err = unsafe { GetLastError() };
        let ntstatus = ov.internal;
        if ctx.aborted.load(Ordering::Acquire)
            && (err == ERROR_OPERATION_ABORTED || err == ERROR_GEN_FAILURE)
        {
            return Ok(0);
        }
        if err == ERROR_OPERATION_ABORTED && ctx.recovering.load(Ordering::Acquire) {
            bail!(
                "WinUSB pipe {:#04x} aborted during transient USB pipe recovery \
                 (Win32 error {err}, ntstatus={ntstatus:#010x})",
                ctx.pipe_id
            );
        }
        bail!(
            "WinUSB overlapped I/O on pipe {:#04x} failed \
             (Win32 error {err}, ntstatus={ntstatus:#010x})",
            ctx.pipe_id
        );
    }
    Ok(transferred as usize)
}

fn wait_slot_or_cancel(event: *mut c_void, ctx: &PipeIoCtx<'_>) -> Result<bool> {
    let handles = [event, ctx.cancel_event];
    // SAFETY: Both event handles remain live for the duration of this wait.
    let wait = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, INFINITE) };
    match wait {
        WAIT_OBJECT_0 => Ok(true),
        w if w == WAIT_OBJECT_0 + 1 => Ok(false),
        w => bail!("WaitForMultipleObjects failed (code {w}) on pipe {:#04x}", ctx.pipe_id),
    }
}

fn cancel_and_drain_slots(slots: &mut [OverlappedSlot; RING_SLOTS], ctx: &PipeIoCtx<'_>) {
    if slots.iter().any(|s| matches!(s.state, SlotState::Pending { .. })) {
        // SAFETY: Abort the pipe once, then cancel and await every pending slot before reset/drop.
        unsafe {
            let _ = (ctx.winusb.abort_pipe)(ctx.winusb_handle, ctx.pipe_id);
        }
        for slot in slots.iter_mut() {
            if matches!(slot.state, SlotState::Pending { .. }) {
                // SAFETY: `slot.ov` and `slot.buf` stay live until `get_overlapped_result` returns.
                unsafe {
                    let _ = CancelIoEx(ctx.file_handle, &*slot.ov);
                    let mut ignored: u32 = 0;
                    let _ = (ctx.winusb.get_overlapped_result)(
                        ctx.winusb_handle, &mut *slot.ov, &mut ignored, 1,
                    );
                }
            }
        }
    }
    for slot in slots.iter_mut() {
        slot.state = SlotState::Idle;
    }
}

/// 4-slot pre-armed bulk IN ring returning completed transfers in strict FIFO order.
pub(crate) struct InRing {
    slots: [OverlappedSlot; RING_SLOTS],
    transfer_len: usize,
    head: usize,
    tail: usize,
    in_flight: usize,
    leftover: Box<[u8]>,
    leftover_pos: usize,
    leftover_len: usize,
}

impl InRing {
    pub(crate) fn new(transfer_len: usize) -> Result<Self> {
        let len = transfer_len.max(MAX_USB_CHUNK);
        Ok(Self {
            slots: new_slot_array(len)?,
            transfer_len: len,
            head: 0, tail: 0, in_flight: 0,
            leftover: vec![0u8; len].into_boxed_slice(),
            leftover_pos: 0, leftover_len: 0,
        })
    }

    pub(crate) fn cancel_and_drain_all(&mut self, ctx: &PipeIoCtx<'_>) {
        cancel_and_drain_slots(&mut self.slots, ctx);
        (self.head, self.tail, self.in_flight) = (0, 0, 0);
        (self.leftover_pos, self.leftover_len) = (0, 0);
    }

    fn arm_idle_slots(&mut self, ctx: &PipeIoCtx<'_>) {
        while self.in_flight < RING_SLOTS {
            if ctx.aborted.load(Ordering::Acquire) || ctx.recovering.load(Ordering::Acquire) {
                break;
            }
            let slot = &mut self.slots[self.tail];
            slot.prepare();
            // SAFETY: `slot.buf` (`self.transfer_len` B) and `slot.ov` are heap-pinned and remain
            // untouched until `get_overlapped_result` completes; `length_transferred` is NULL.
            let ok = unsafe {
                (ctx.winusb.read_pipe)(
                    ctx.winusb_handle,
                    ctx.pipe_id,
                    slot.buf.as_mut_ptr(),
                    self.transfer_len as u32,
                    core::ptr::null_mut(),
                    &mut *slot.ov,
                )
            };
            let next_state = if ok != 0 {
                match collect_overlapped_result(ctx, &mut *slot.ov) {
                    Ok(n) => SlotState::Ready { transferred: n },
                    Err(err) => SlotState::Failed(err.to_string()),
                }
            } else {
                // SAFETY: Reads thread-local Win32 error state.
                let err = unsafe { GetLastError() };
                if err == ERROR_IO_PENDING {
                    SlotState::Pending { expected_len: self.transfer_len }
                } else if ctx.aborted.load(Ordering::Acquire)
                    && (err == ERROR_OPERATION_ABORTED || err == ERROR_GEN_FAILURE)
                {
                    break;
                } else if err == ERROR_OPERATION_ABORTED && ctx.recovering.load(Ordering::Acquire) {
                    SlotState::Failed(format!(
                        "WinUsb_ReadPipe aborted during transient USB pipe recovery (Win32 error {err})"
                    ))
                } else {
                    SlotState::Failed(format!("WinUsb_ReadPipe failed (Win32 error {err})"))
                }
            };
            let failed = matches!(next_state, SlotState::Failed(_));
            slot.state = next_state;
            self.tail = (self.tail + 1) % RING_SLOTS;
            self.in_flight += 1;
            if failed {
                break;
            }
        }
    }

    pub(crate) fn read_into(&mut self, ctx: &PipeIoCtx<'_>, dst: &mut [u8]) -> Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if self.leftover_len > 0 {
            let take = dst.len().min(self.leftover_len);
            dst[..take]
                .copy_from_slice(&self.leftover[self.leftover_pos..self.leftover_pos + take]);
            self.leftover_pos += take;
            self.leftover_len -= take;
            return Ok(take);
        }

        loop {
            if ctx.aborted.load(Ordering::Acquire) {
                self.cancel_and_drain_all(ctx);
                return Ok(0);
            }
            if ctx.recovering.load(Ordering::Acquire) {
                bail!("WinUSB read skipped during transient USB pipe recovery");
            }
            self.arm_idle_slots(ctx);
            if self.in_flight == 0 {
                if ctx.aborted.load(Ordering::Acquire) {
                    return Ok(0);
                }
                bail!("WinUSB read skipped during transient USB pipe recovery");
            }

            let idx = self.head;
            let n = match core::mem::replace(&mut self.slots[idx].state, SlotState::Idle) {
                SlotState::Pending { expected_len } => {
                    self.slots[idx].state = SlotState::Pending { expected_len };
                    match wait_slot_or_cancel(self.slots[idx].event, ctx) {
                        Ok(true) => {}
                        Ok(false) => {
                            self.cancel_and_drain_all(ctx);
                            return Ok(0);
                        }
                        Err(e) => {
                            self.cancel_and_drain_all(ctx);
                            return Err(e);
                        }
                    }
                    let res = collect_overlapped_result(ctx, &mut *self.slots[idx].ov);
                    self.slots[idx].state = SlotState::Idle;
                    self.head = (self.head + 1) % RING_SLOTS;
                    self.in_flight -= 1;
                    res?
                }
                SlotState::Ready { transferred } => {
                    self.head = (self.head + 1) % RING_SLOTS;
                    self.in_flight -= 1;
                    transferred
                }
                SlotState::Failed(msg) => {
                    self.head = (self.head + 1) % RING_SLOTS;
                    self.in_flight -= 1;
                    return Err(anyhow!(msg));
                }
                SlotState::Idle => unreachable!("in_flight > 0 guarantees non-idle head slot"),
            };

            if should_retry_bulk_read_zlp(n, ctx.aborted.load(Ordering::Acquire)) {
                continue;
            }
            if n == 0 {
                self.cancel_and_drain_all(ctx);
                return Ok(0);
            }

            let take = n.min(dst.len());
            dst[..take].copy_from_slice(&self.slots[idx].buf[..take]);
            if n > take {
                let rem = n - take;
                self.leftover[..rem].copy_from_slice(&self.slots[idx].buf[take..n]);
                self.leftover_pos = 0;
                self.leftover_len = rem;
            }
            // Defer re-arming the consumed slot until the next `read_into()` entry so the caller
            // dispatches the received frame immediately while 3 other IN slots remain armed.
            return Ok(take);
        }
    }
}

/// 4-slot pipelined bulk OUT ring supporting up to 4 concurrent overlapped writes.
pub(crate) struct OutRing {
    slots: [OverlappedSlot; RING_SLOTS],
    head: usize,
    tail: usize,
    in_flight: usize,
}

impl OutRing {
    pub(crate) fn new() -> Result<Self> {
        Ok(Self { slots: new_slot_array(MAX_USB_CHUNK)?, head: 0, tail: 0, in_flight: 0 })
    }

    pub(crate) fn cancel_and_drain_all(&mut self, ctx: &PipeIoCtx<'_>) {
        cancel_and_drain_slots(&mut self.slots, ctx);
        (self.head, self.tail, self.in_flight) = (0, 0, 0);
    }

    fn complete_oldest(&mut self, ctx: &PipeIoCtx<'_>, expected_len: usize) -> Result<()> {
        let idx = self.head;
        let res = collect_overlapped_result(ctx, &mut *self.slots[idx].ov);
        self.slots[idx].state = SlotState::Idle;
        self.head = (self.head + 1) % RING_SLOTS;
        self.in_flight -= 1;
        verify_written(ctx, res?, expected_len)
    }

    fn wait_oldest(&mut self, ctx: &PipeIoCtx<'_>) -> Result<()> {
        debug_assert!(self.in_flight > 0);
        let idx = self.head;
        let expected_len = self.slots[idx].pending_expected_len();
        match wait_slot_or_cancel(self.slots[idx].event, ctx) {
            Ok(true) => self.complete_oldest(ctx, expected_len),
            Ok(false) => {
                self.cancel_and_drain_all(ctx);
                bail!("WinUSB transport aborted");
            }
            Err(e) => {
                self.cancel_and_drain_all(ctx);
                Err(e)
            }
        }
    }

    fn reap_completed(&mut self, ctx: &PipeIoCtx<'_>) -> Result<()> {
        while self.in_flight > 0 {
            let idx = self.head;
            let expected_len = self.slots[idx].pending_expected_len();
            // Fast-path `HasOverlappedIoCompleted` check avoids a kernel wait syscall while the
            // oldest IRP is still in flight (`Internal == STATUS_PENDING`).
            // SAFETY: `self.slots[idx].ov` is heap-pinned and live for the pending IRP.
            let internal = unsafe { core::ptr::read_volatile(&self.slots[idx].ov.internal) };
            if internal == STATUS_PENDING {
                break;
            }
            fence(Ordering::Acquire);
            self.complete_oldest(ctx, expected_len)?;
        }
        Ok(())
    }

    pub(crate) fn write_all(&mut self, ctx: &PipeIoCtx<'_>, data: &[u8]) -> Result<()> {
        if ctx.aborted.load(Ordering::Acquire) {
            self.cancel_and_drain_all(ctx);
            bail!("WinUSB transport aborted");
        }
        if ctx.recovering.load(Ordering::Acquire) {
            bail!("WinUSB write skipped during transient USB pipe recovery");
        }
        if data.is_empty() {
            return Ok(());
        }

        // Opportunistically reap finished oldest slots so async errors surface promptly.
        self.reap_completed(ctx)?;

        for chunk in data.chunks(MAX_USB_CHUNK) {
            if self.in_flight == RING_SLOTS {
                self.wait_oldest(ctx)?;
            }
            let slot = &mut self.slots[self.tail];
            slot.buf[..chunk.len()].copy_from_slice(chunk);
            slot.prepare();
            // SAFETY: `slot.buf` and `slot.ov` are heap-pinned; `length_transferred` is NULL.
            let ok = unsafe {
                (ctx.winusb.write_pipe)(
                    ctx.winusb_handle,
                    ctx.pipe_id,
                    slot.buf.as_ptr(),
                    chunk.len() as u32,
                    core::ptr::null_mut(),
                    &mut *slot.ov,
                )
            };
            if ok != 0 {
                let written = collect_overlapped_result(ctx, &mut *slot.ov)?;
                verify_written(ctx, written, chunk.len())?;
            } else {
                // SAFETY: Reads thread-local Win32 error state.
                let err = unsafe { GetLastError() };
                if err == ERROR_IO_PENDING {
                    slot.state = SlotState::Pending { expected_len: chunk.len() };
                    self.tail = (self.tail + 1) % RING_SLOTS;
                    self.in_flight += 1;
                } else if err == ERROR_OPERATION_ABORTED && ctx.recovering.load(Ordering::Acquire) {
                    bail!(
                        "WinUsb_WritePipe aborted during transient USB pipe recovery \
                         (Win32 error {err})"
                    );
                } else {
                    bail!("WinUsb_WritePipe failed (Win32 error {err})");
                }
            }
        }
        Ok(())
    }

    pub(crate) fn flush_all(&mut self, ctx: &PipeIoCtx<'_>) -> Result<()> {
        if self.in_flight == 0 {
            return Ok(());
        }
        if ctx.aborted.load(Ordering::Acquire) {
            self.cancel_and_drain_all(ctx);
            bail!("WinUSB transport aborted");
        }
        while self.in_flight > 0 {
            self.wait_oldest(ctx)?;
        }
        Ok(())
    }
}
