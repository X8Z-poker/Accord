//! Pre-authentication connection deadline enforcement, bounded admission permits,
//! and active-socket shutdown helpers for `ManagedAgentServer` (`agent_daemon`).
//!
//! Input: accepted raw `TcpStream`, absolute pre-auth deadline, server shutdown flag,
//! and atomic pre-auth slot counter.
//! Output: bounded `PreauthPermit` admission, `DeadlineStream` (`Read` + `Write` +
//! `into_inner`) enforcing a true per-connection absolute deadline, bounded `peek_wire_op`,
//! and `ActiveSockets` registry for clean teardown on server shutdown.
//! Invariant: an unauthenticated peer never stalls past its absolute deadline or exceeds
//! `max_preauth_conns` concurrent pre-auth handshakes.

use accord_wire::{ACRD_REQ_MAGIC, FrameHeader, HEADER_BYTES, WireOp};
use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub(crate) const PREAUTH_TIMEOUT: Duration = Duration::from_secs(5);
pub(crate) const SESSION_TIMEOUT: Duration = Duration::from_secs(45);
pub(crate) const MAX_PREAUTH_CONNS: usize = 8;
pub(crate) const MAX_AUTH_CONNS: usize = 32;

pub(crate) struct PreauthPermit<'a> {
    counter: &'a AtomicUsize,
}

impl Drop for PreauthPermit<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

pub(crate) struct AuthConnPermit<'a> {
    counter: &'a AtomicUsize,
}

impl Drop for AuthConnPermit<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_slot(counter: &AtomicUsize, limit: usize) -> bool {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        if cur >= limit {
            return false;
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(actual) => cur = actual,
        }
    }
}

pub(crate) fn try_acquire_preauth(
    counter: &AtomicUsize,
    limit: usize,
) -> Option<PreauthPermit<'_>> {
    try_acquire_slot(counter, limit).then_some(PreauthPermit { counter })
}

pub(crate) fn try_acquire_auth_conn(
    counter: &AtomicUsize,
    limit: usize,
) -> Option<AuthConnPermit<'_>> {
    try_acquire_slot(counter, limit).then_some(AuthConnPermit { counter })
}

/// Tracks open connection socket clones so `serve_until_shutdown` can wake blocked I/O on exit.
pub(crate) struct ActiveSockets {
    next_id: AtomicU64,
    sockets: Mutex<BTreeMap<u64, TcpStream>>,
}

impl ActiveSockets {
    pub(crate) fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            sockets: Mutex::new(BTreeMap::new()),
        }
    }

    pub(crate) fn register(&self, sock: &TcpStream) -> ActiveSocketGuard<'_> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        if let Ok(cloned) = sock.try_clone() {
            self.sockets
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(id, cloned);
        }
        ActiveSocketGuard { reg: self, id }
    }

    pub(crate) fn shutdown_all(&self) {
        let handles: Vec<TcpStream> = self
            .sockets
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter_map(|s| s.try_clone().ok())
            .collect();
        for s in handles {
            let _ = s.shutdown(Shutdown::Both);
        }
    }
}

pub(crate) struct ActiveSocketGuard<'a> {
    reg: &'a ActiveSockets,
    id: u64,
}

impl Drop for ActiveSocketGuard<'_> {
    fn drop(&mut self) {
        self.reg
            .sockets
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.id);
    }
}

/// `TcpStream` wrapper enforcing a true per-connection absolute deadline across every I/O call.
pub(crate) struct DeadlineStream {
    inner: TcpStream,
    deadline: Instant,
    shutdown: Arc<AtomicBool>,
}

impl DeadlineStream {
    pub(crate) fn new(inner: TcpStream, deadline: Instant, shutdown: Arc<AtomicBool>) -> Self {
        Self {
            inner,
            deadline,
            shutdown,
        }
    }

    pub(crate) fn inner(&self) -> &TcpStream {
        &self.inner
    }

    pub(crate) fn into_inner(self) -> TcpStream {
        self.inner
    }

    fn remaining(&self) -> io::Result<Duration> {
        if self.shutdown.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                ErrorKind::ConnectionAborted,
                "agent server shutting down during pre-auth",
            ));
        }
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or_else(|| io::Error::new(ErrorKind::TimedOut, "pre-auth deadline exceeded"))
    }

    /// Peek the 24-byte `ACRD` request header to verify incoming `AuthInit`, strictly
    /// bounded by the stream's remaining absolute deadline.
    pub(crate) fn peek_wire_op(&self) -> Result<Option<WireOp>> {
        let mut hb = [0u8; HEADER_BYTES];
        loop {
            let rem = self.remaining()?;
            self.inner
                .set_read_timeout(Some(rem.max(Duration::from_millis(1))))?;
            match self.inner.peek(&mut hb) {
                Ok(0) => return Ok(None),
                Ok(n) if n >= HEADER_BYTES => {
                    let hdr = FrameHeader::decode(&hb, ACRD_REQ_MAGIC)?;
                    return Ok(Some(hdr.op));
                }
                Ok(_) => {
                    let rem_after = self.remaining().map_err(|_| {
                        anyhow::anyhow!("truncated wire header before pre-auth deadline")
                    })?;
                    std::thread::sleep(rem_after.min(Duration::from_millis(5)));
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    bail!("timed out peeking wire header");
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
}

impl Read for DeadlineStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let rem = self.remaining()?;
        self.inner
            .set_read_timeout(Some(rem.max(Duration::from_millis(1))))?;
        self.inner.read(buf)
    }
}

impl Write for DeadlineStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let rem = self.remaining()?;
        self.inner
            .set_write_timeout(Some(rem.max(Duration::from_millis(1))))?;
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        let rem = self.remaining()?;
        self.inner
            .set_write_timeout(Some(rem.max(Duration::from_millis(1))))?;
        self.inner.flush()
    }
}
