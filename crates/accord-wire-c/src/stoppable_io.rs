//! Cooperative-stop TCP accept and `Read + Write` stream adapter for `accord-wire-c`.
//!
//! Role: enables `acrd_serve_stage_tcp` and `acrd_serve_expert_tcp` to wake from idle `accept()`
//! or idle authenticated `recv_frame_into()` loops within `<= 250 ms` when an external `AtomicU8`
//! stop flag is raised.
//! Inputs: `TcpListener` / `TcpStream`, optional `&AtomicU8` stop flag, and cumulative `io_timeout`.
//! Outputs: accepted blocking `TcpStream`s or `StoppableStream` wrappers preserving `io_timeout`.
//! Invariants: when `stop_flag` is `None`, delegates directly to blocking I/O with zero polling
//! overhead; short read slices never return spurious timeout errors to `AuthenticatedChannel`.

use anyhow::Context;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(25);
const READ_POLL_SLICE: Duration = Duration::from_millis(200);
const MIN_SOCKET_TIMEOUT: Duration = Duration::from_millis(1);

/// Return `true` when a cooperative stop flag is present and non-zero.
#[inline]
pub(crate) fn stop_requested(stop_flag: Option<&AtomicU8>) -> bool {
    stop_flag.is_some_and(|flag| flag.load(Ordering::Acquire) != 0)
}

/// Accept the next TCP connection, polling every 25 ms when `stop_flag` is active.
///
/// Returns `Ok(None)` when `stop_flag` becomes non-zero before a peer connects.
pub(crate) fn accept_stoppable(
    listener: &TcpListener,
    stop_flag: Option<&AtomicU8>,
) -> anyhow::Result<Option<TcpStream>> {
    if stop_flag.is_none() {
        let (stream, _peer_addr) = listener.accept().context("accept TCP connection")?;
        return Ok(Some(stream));
    }

    loop {
        if stop_requested(stop_flag) {
            return Ok(None);
        }
        match listener.accept() {
            Ok((stream, _peer_addr)) => {
                // On Darwin/BSD, accepted sockets can inherit non-blocking mode from the listener.
                stream
                    .set_nonblocking(false)
                    .context("restore blocking mode on accepted TCP stream")?;
                return Ok(Some(stream));
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(ACCEPT_POLL_INTERVAL);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e).context("accept TCP connection"),
        }
    }
}

/// `TcpStream` wrapper that polls an optional cooperative stop flag on short 200 ms read slices
/// while enforcing the full cumulative `io_timeout` (or a strict wall-clock `deadline` during
/// pre-auth handshakes) before reporting `ErrorKind::TimedOut`.
pub(crate) struct StoppableStream<'a> {
    inner: TcpStream,
    stop_flag: Option<&'a AtomicU8>,
    io_timeout: Duration,
    deadline: Option<Instant>,
}

impl<'a> StoppableStream<'a> {
    #[cfg(test)]
    pub(crate) fn new(
        stream: TcpStream,
        stop_flag: Option<&'a AtomicU8>,
        io_timeout: Duration,
    ) -> Self {
        let mut s = Self {
            inner: stream,
            stop_flag,
            io_timeout,
            deadline: None,
        };
        s.apply_post_auth_timeouts();
        s
    }

    /// Wrap `stream` with an absolute wall-clock handshake deadline starting now.
    ///
    /// Both `read` and `write` bound every underlying syscall to the remaining deadline so idle or
    /// trickle-read unauthenticated peers cannot hold the server beyond `handshake_timeout`.
    pub(crate) fn with_deadline(
        stream: TcpStream,
        stop_flag: Option<&'a AtomicU8>,
        io_timeout: Duration,
        handshake_timeout: Duration,
    ) -> Self {
        let now = Instant::now();
        let deadline = now.checked_add(handshake_timeout).unwrap_or(now);
        let init = handshake_timeout.max(MIN_SOCKET_TIMEOUT);
        let read_timeout = if stop_flag.is_some() {
            init.min(READ_POLL_SLICE)
        } else {
            init
        };
        let _ = stream.set_read_timeout(Some(read_timeout));
        let _ = stream.set_write_timeout(Some(init));
        Self {
            inner: stream,
            stop_flag,
            io_timeout,
            deadline: Some(deadline),
        }
    }

    /// Clear the pre-auth wall-clock deadline and restore the operational read/write timeout.
    pub(crate) fn restore_io_timeout(&mut self, io_timeout: Duration) {
        self.io_timeout = io_timeout;
        self.deadline = None;
        self.apply_post_auth_timeouts();
    }

    fn apply_post_auth_timeouts(&mut self) {
        let bounded = self.io_timeout.max(MIN_SOCKET_TIMEOUT);
        let read_timeout = if self.stop_flag.is_some() {
            bounded.min(READ_POLL_SLICE)
        } else {
            bounded
        };
        let _ = self.inner.set_read_timeout(Some(read_timeout));
        let _ = self.inner.set_write_timeout(Some(bounded));
    }

    fn remaining_before(deadline: Instant) -> io::Result<Duration> {
        match deadline.checked_duration_since(Instant::now()) {
            Some(rem) if !rem.is_zero() => Ok(rem),
            _ => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "ACRD pre-auth handshake timeout",
            )),
        }
    }

    fn read_with_deadline(&mut self, buf: &mut [u8], deadline: Instant) -> io::Result<usize> {
        loop {
            if stop_requested(self.stop_flag) {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "cooperative stop requested",
                ));
            }
            let rem = Self::remaining_before(deadline)?;
            let slice = if self.stop_flag.is_some() {
                rem.min(READ_POLL_SLICE)
            } else {
                rem
            };
            let _ = self.inner.set_read_timeout(Some(slice.max(MIN_SOCKET_TIMEOUT)));
            match self.inner.read(buf) {
                Ok(n) => return Ok(n),
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut | io::ErrorKind::Interrupted
                    ) =>
                {
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
    }

    #[inline]
    pub(crate) fn tcp_stream(&self) -> &TcpStream {
        &self.inner
    }
}

impl Read for StoppableStream<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if let Some(deadline) = self.deadline {
            return self.read_with_deadline(buf, deadline);
        }
        let Some(flag) = self.stop_flag else {
            return self.inner.read(buf);
        };
        let mut start: Option<Instant> = None;
        loop {
            if flag.load(Ordering::Acquire) != 0 {
                return Err(io::Error::new(
                    io::ErrorKind::ConnectionAborted,
                    "cooperative stop requested",
                ));
            }
            match self.inner.read(buf) {
                Ok(n) => return Ok(n),
                Err(e)
                    if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) =>
                {
                    if flag.load(Ordering::Acquire) != 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::ConnectionAborted,
                            "cooperative stop requested",
                        ));
                    }
                    let t0 = *start.get_or_insert_with(Instant::now);
                    if t0.elapsed() >= self.io_timeout {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "ACRD worker read timeout",
                        ));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
    }
}

impl Write for StoppableStream<'_> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(deadline) = self.deadline {
            let rem = Self::remaining_before(deadline)?;
            let _ = self.inner.set_write_timeout(Some(rem.max(MIN_SOCKET_TIMEOUT)));
        }
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
