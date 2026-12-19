//! Abstract USB bulk transport trait and in-memory loopback mock for unit/E2E tests.
//!
//! Input: raw bulk OUT byte slices and mutable bulk IN buffers (up to `MAX_USB_CHUNK`).
//! Output: full-duplex bulk I/O results with explicit cancellation via `abort()`.
//! Invariants: implementations must be `Send + Sync` so dedicated RX and TX threads can operate
//! concurrently without mutex contention, and `abort()` must unblock any pending `read_bulk` or
//! `write_bulk` call cleanly.

use anyhow::Result;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Returns `true` when `err` represents Windows WinUSB `ERROR_GEN_FAILURE` (`Win32 error 31`).
pub fn is_winusb_gen_failure(err: &anyhow::Error) -> bool {
    has_win32_error_code(&err.to_string(), 31)
}

/// Returns `true` when a bulk TX error was transiently caused by an in-flight `recover_pipes()`.
pub fn is_transient_recovery_abort(err: &anyhow::Error) -> bool {
    err.to_string().contains("transient USB pipe recovery")
}

fn has_win32_error_code(msg: &str, code: u32) -> bool {
    let needle = format!("Win32 error {code}");
    let mut rest = msg;
    while let Some(idx) = rest.find(&needle) {
        let after = &rest[idx + needle.len()..];
        if !after.starts_with(|c: char| c.is_ascii_digit()) {
            return true;
        }
        rest = after;
    }
    false
}

/// Full-duplex USB bulk endpoint pair supporting concurrent RX/TX threads and cancellation.
pub trait UsbBulkTransport: Send + Sync + 'static {
    /// Read up to `buf.len()` bytes from the bulk IN endpoint. Returns `Ok(0)` on clean shutdown.
    fn read_bulk(&self, buf: &mut [u8]) -> Result<usize>;

    /// Write all bytes in `data` to the bulk OUT endpoint as a bulk transfer.
    /// Implementations with pipelined overlapped rings may return once queued to the kernel;
    /// call `flush_out()` when a completion barrier is required.
    fn write_bulk(&self, data: &[u8]) -> Result<()>;

    /// Wait for any pipelined bulk OUT transfers submitted via `write_bulk()` to complete.
    fn flush_out(&self) -> Result<()> {
        Ok(())
    }

    /// Cancel any in-flight `read_bulk` / `write_bulk` operations so threads exit cleanly.
    fn abort(&self);

    /// Abort pending I/O, reset IN/OUT pipes, and flush the IN pipe for resumed transfers
    /// without permanently aborting the transport.
    fn recover_pipes(&self) -> Result<()> {
        Ok(())
    }

    /// Returns `true` when a `read_bulk` error is eligible for bounded USB pipe reset recovery.
    fn is_recoverable_rx_error(&self, err: &anyhow::Error) -> bool {
        is_winusb_gen_failure(err)
    }

    /// Returns `true` when a `write_bulk` error is eligible for bounded USB pipe reset recovery.
    fn is_recoverable_tx_error(&self, err: &anyhow::Error) -> bool {
        is_winusb_gen_failure(err)
    }

    /// Returns `true` when a `read_bulk` error was caused transiently by `recover_pipes()`.
    fn is_transient_rx_error(&self, err: &anyhow::Error) -> bool {
        is_transient_recovery_abort(err)
    }

    /// Returns `true` when a `write_bulk` error was caused transiently by `recover_pipes()`.
    fn is_transient_tx_error(&self, err: &anyhow::Error) -> bool {
        is_transient_recovery_abort(err)
    }

    /// Human-readable description of the opened transport (for logs).
    fn label(&self) -> String;
}

/// Shared byte-pipe state used by `MockUsbTransport` to simulate a paired PC <-> Android USB link.
#[derive(Default)]
struct PipeInner {
    queue: VecDeque<Vec<u8>>,
    injected_errors: VecDeque<String>,
    waiters: usize,
    closed: bool,
}

#[derive(Default)]
struct HalfPipe {
    inner: Mutex<PipeInner>,
    cv: Condvar,
}

impl HalfPipe {
    fn push(&self, chunk: Vec<u8>) -> Result<()> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.closed {
            anyhow::bail!("mock USB pipe closed");
        }
        guard.queue.push_back(chunk);
        self.cv.notify_all();
        Ok(())
    }

    fn inject_error(&self, msg: String) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.injected_errors.push_back(msg);
        self.cv.notify_all();
    }

    fn abort_for_recovery(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.queue.clear();
        if guard.waiters > 0 {
            guard
                .injected_errors
                .push_front("mock USB IN pipe aborted during transient USB pipe recovery".to_string());
            self.cv.notify_all();
        }
    }

    fn is_closed(&self) -> bool {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).closed
    }

    fn pop_into(&self, dst: &mut [u8]) -> Result<usize> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            while guard.queue.is_empty() && guard.injected_errors.is_empty() && !guard.closed {
                guard.waiters += 1;
                guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                guard.waiters -= 1;
            }
            if let Some(err_msg) = guard.injected_errors.pop_front() {
                anyhow::bail!("{err_msg}");
            }
            if let Some(mut front) = guard.queue.pop_front() {
                // Skip 0-byte USB ZLPs just like WinUsbBulkDevice::read_bulk().
                if front.is_empty() {
                    continue;
                }
                if front.len() <= dst.len() {
                    let n = front.len();
                    dst[..n].copy_from_slice(&front);
                    return Ok(n);
                }
                let n = dst.len();
                dst.copy_from_slice(&front[..n]);
                let remainder = front.split_off(n);
                guard.queue.push_front(remainder);
                return Ok(n);
            }
            return Ok(0);
        }
    }

    fn close(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.closed = true;
        self.cv.notify_all();
    }
}

/// Paired in-memory mock USB bulk transport (simulates both host and accessory endpoints).
pub struct MockUsbTransport {
    rx: Arc<HalfPipe>,
    tx: Arc<HalfPipe>,
    name: String,
    max_chunk_split: Option<usize>,
    recover_count: AtomicUsize,
    fail_recover: AtomicBool,
    injected_tx_errors: Mutex<VecDeque<String>>,
}

impl MockUsbTransport {
    /// Inject a 0-byte USB Zero-Length Packet (ZLP) onto the outgoing pipe for testing.
    pub fn write_zlp(&self) -> Result<()> {
        self.tx.push(Vec::new())
    }

    /// Inject a simulated `read_bulk` error on this endpoint (e.g. `"Win32 error 31"`).
    pub fn inject_read_error(&self, msg: impl Into<String>) {
        self.rx.inject_error(msg.into());
    }

    /// Inject a simulated `write_bulk` error on this endpoint (e.g. transient recovery abort).
    pub fn inject_write_error(&self, msg: impl Into<String>) {
        self.injected_tx_errors.lock().unwrap_or_else(|e| e.into_inner()).push_back(msg.into());
    }

    /// Number of times `recover_pipes()` was invoked on this mock transport.
    pub fn recover_count(&self) -> usize {
        self.recover_count.load(Ordering::Acquire)
    }

    /// Configure whether subsequent `recover_pipes()` calls should fail (simulating unplug).
    pub fn set_fail_recover(&self, fail: bool) {
        self.fail_recover.store(fail, Ordering::Release);
    }

    /// Create a connected `(host_side, device_side)` pair of mock USB bulk transports.
    pub fn pair(max_chunk_split: Option<usize>) -> (Arc<Self>, Arc<Self>) {
        let h2d = Arc::new(HalfPipe::default());
        let d2h = Arc::new(HalfPipe::default());
        let host = Arc::new(Self {
            rx: Arc::clone(&d2h),
            tx: Arc::clone(&h2d),
            name: "mock-usb-host".to_string(),
            max_chunk_split,
            recover_count: AtomicUsize::new(0),
            fail_recover: AtomicBool::new(false),
            injected_tx_errors: Mutex::new(VecDeque::new()),
        });
        let device = Arc::new(Self {
            rx: h2d,
            tx: d2h,
            name: "mock-usb-device".to_string(),
            max_chunk_split,
            recover_count: AtomicUsize::new(0),
            fail_recover: AtomicBool::new(false),
            injected_tx_errors: Mutex::new(VecDeque::new()),
        });
        (host, device)
    }
}

impl UsbBulkTransport for MockUsbTransport {
    fn read_bulk(&self, buf: &mut [u8]) -> Result<usize> {
        self.rx.pop_into(buf)
    }

    fn write_bulk(&self, data: &[u8]) -> Result<()> {
        if let Some(err_msg) = self.injected_tx_errors.lock().unwrap_or_else(|e| e.into_inner()).pop_front() {
            anyhow::bail!("{err_msg}");
        }
        if let Some(split) = self.max_chunk_split
            && split > 0
            && data.len() > split
        {
            for piece in data.chunks(split) {
                self.tx.push(piece.to_vec())?;
            }
            return Ok(());
        }
        self.tx.push(data.to_vec())
    }

    fn abort(&self) {
        self.rx.close();
        self.tx.close();
    }

    fn recover_pipes(&self) -> Result<()> {
        self.recover_count.fetch_add(1, Ordering::AcqRel);
        if self.rx.is_closed() || self.tx.is_closed() {
            anyhow::bail!("mock USB transport aborted");
        }
        if self.fail_recover.load(Ordering::Acquire) {
            anyhow::bail!("WinUsb_ResetPipe failed (Win32 error 22)");
        }
        self.rx.abort_for_recovery();
        Ok(())
    }

    fn label(&self) -> String {
        self.name.clone()
    }
}
