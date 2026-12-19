//! Low-latency per-socket TCP tuning helpers (`TCP_NODELAY`, best-effort `SO_SNDBUF`/`SO_RCVBUF`,
//! Windows `SIO_TCP_SET_ACK_FREQUENCY = 1`, Linux `TCP_QUICKACK = 1`, Darwin iOS
//! `SO_NET_SERVICE_TYPE`, listener buffer pre-sizing, and `BufferedTcpStream` 128 KiB read-ahead).
//!
//! Input: connected/accepted `TcpStream` or `TcpListener` references and optional I/O timeouts.
//! Output: tuned TCP sockets and read-ahead buffered streams with zero OS registry edits.
//! Invariants: buffer sizing, delayed-ACK suppression, and QoS hints are strictly best-effort
//! and never fail socket setup; `BufferedTcpStream` never buffers outbound writes.

use anyhow::Context;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::ops::Deref;
use std::time::Duration;

/// Default read-ahead buffer size for [`BufferedTcpStream`] (`128 KiB`), large enough to coalesce
/// the 24-byte `FrameHeader` and typical Decode frames (35–65 KiB) into a single `recv()` syscall.
pub const READ_AHEAD_BUF_BYTES: usize = 128 * 1024;

/// Target `SO_SNDBUF`/`SO_RCVBUF` fallback ladder (best-effort): `2 MiB -> 1 MiB -> 512 KiB` on
/// desktop Windows/Linux, and `1 MiB -> 512 KiB` on Darwin/iOS/Android.
#[cfg(any(target_os = "ios", target_os = "macos", target_os = "android"))]
const SOCKET_BUF_CANDIDATES: &[i32] = &[1024 * 1024, 512 * 1024];
#[cfg(not(any(target_os = "ios", target_os = "macos", target_os = "android")))]
const SOCKET_BUF_CANDIDATES: &[i32] = &[2 * 1024 * 1024, 1024 * 1024, 512 * 1024];

/// Outcome of best-effort per-socket delayed-ACK tuning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelayedAckTuning {
    Applied,
    UnsupportedOrSkipped,
}

/// Accessor for an underlying [`TcpStream`], allowing [`BufferedTcpStream`] to expose socket
/// timeout controls and per-frame Linux `TCP_QUICKACK` re-arming across stream adapters.
pub trait AsTcpStream {
    fn as_tcp_stream(&self) -> &TcpStream;
}

impl AsTcpStream for TcpStream {
    #[inline]
    fn as_tcp_stream(&self) -> &TcpStream {
        self
    }
}

/// Zero-copy write-through, 128 KiB read-ahead TCP stream wrapper.
///
/// Coalesces the 24-byte `FrameHeader` and payload+MAC reads into a single kernel `recv()`
/// syscall while bypassing the read buffer for large bulk frames (`>= 128 KiB`) and forwarding
/// `write`/`write_all`/`flush` directly to the underlying stream for single-syscall frame writes.
/// Does NOT invoke `TCP_QUICKACK` on every inner `read()`; callers call [`Self::rearm_quickack`]
/// once per completed frame.
pub struct BufferedTcpStream<S> {
    inner: S,
    buf: Vec<u8>,
    pos: usize,
    filled: usize,
}

impl<S> BufferedTcpStream<S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            buf: vec![0u8; READ_AHEAD_BUF_BYTES],
            pos: 0,
            filled: 0,
        }
    }

    #[inline]
    pub fn inner(&self) -> &S {
        &self.inner
    }

    #[inline]
    pub fn inner_mut(&mut self) -> &mut S {
        &mut self.inner
    }

    #[inline]
    pub fn into_inner(self) -> S {
        self.inner
    }
}

impl<S: AsTcpStream> BufferedTcpStream<S> {
    /// Re-arm Linux/Android `TCP_QUICKACK` once per completed frame (no-op on other OSes).
    #[inline]
    pub fn rearm_quickack(&self) {
        rearm_linux_quickack(self.inner.as_tcp_stream());
    }
}

impl<S: AsTcpStream> Deref for BufferedTcpStream<S> {
    type Target = TcpStream;

    #[inline]
    fn deref(&self) -> &TcpStream {
        self.inner.as_tcp_stream()
    }
}

impl<S: Read> Read for BufferedTcpStream<S> {
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if dst.is_empty() {
            return Ok(0);
        }
        if self.pos < self.filled {
            let take = dst.len().min(self.filled - self.pos);
            dst[..take].copy_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
            return Ok(take);
        }
        self.pos = 0;
        self.filled = 0;
        if dst.len() >= self.buf.len() {
            return self.inner.read(dst);
        }
        let n = self.inner.read(&mut self.buf)?;
        if n == 0 {
            return Ok(0);
        }
        let take = dst.len().min(n);
        dst[..take].copy_from_slice(&self.buf[..take]);
        self.pos = take;
        self.filled = n;
        Ok(take)
    }
}

impl<S: Write> Write for BufferedTcpStream<S> {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    #[inline]
    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        self.inner.write_all(buf)
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Apply `TCP_NODELAY`, best-effort `SO_SNDBUF`/`SO_RCVBUF` + iOS `SO_NET_SERVICE_TYPE`,
/// best-effort per-socket delayed-ACK suppression (Windows `SIO_TCP_SET_ACK_FREQUENCY = 1` /
/// Linux `TCP_QUICKACK = 1`), and bounded timeouts.
pub fn tune_tcp_stream(
    stream: &TcpStream,
    read_timeout: Option<Duration>,
    write_timeout: Option<Duration>,
) -> anyhow::Result<DelayedAckTuning> {
    stream
        .set_nodelay(true)
        .context("failed to enable TCP_NODELAY")?;
    set_stream_buffers_best_effort(stream);
    set_ios_net_service_type_best_effort(stream);
    let ack_status = suppress_delayed_ack_best_effort(stream);
    stream
        .set_read_timeout(read_timeout)
        .context("failed to set TCP read timeout")?;
    stream
        .set_write_timeout(write_timeout)
        .context("failed to set TCP write timeout")?;
    Ok(ack_status)
}

/// Apply best-effort `TCP_NODELAY`, `SO_SNDBUF`/`SO_RCVBUF`, iOS `SO_NET_SERVICE_TYPE`,
/// and delayed-ACK suppression without altering timeouts.
pub fn tune_low_latency_only(stream: &TcpStream) -> DelayedAckTuning {
    let _ = stream.set_nodelay(true);
    set_stream_buffers_best_effort(stream);
    set_ios_net_service_type_best_effort(stream);
    suppress_delayed_ack_best_effort(stream)
}

/// Apply best-effort `SO_SNDBUF`/`SO_RCVBUF` (and iOS `SO_NET_SERVICE_TYPE`) on a listening
/// socket before `accept()` so accepted connections negotiate an appropriate TCP window scale
/// during SYN/ACK.
pub fn tune_listener_buffers(listener: &TcpListener) {
    set_listener_buffers_best_effort(listener);
}

/// Re-arm Linux `TCP_QUICKACK` after reading a frame (Linux resets `TCP_QUICKACK` after reads/ACKs).
/// Zero-cost no-op on non-Linux targets.
#[inline]
pub fn rearm_linux_quickack(stream: &TcpStream) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let _ = suppress_delayed_ack_best_effort(stream);
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        let _ = stream;
    }
}

/// Best-effort override of `SO_SNDBUF` on `stream`, returning the previous `SO_SNDBUF` value
/// (when readable and the update succeeded) so callers can restore it after bulk transfers.
/// On Linux/Android, `getsockopt(SO_SNDBUF)` returns double the kernel-requested size, so the
/// returned value is halved to match what `setsockopt(SO_SNDBUF)` expects on restore.
pub fn set_socket_sndbuf_best_effort(stream: &TcpStream, size_bytes: i32) -> Option<i32> {
    if size_bytes <= 0 {
        return None;
    }
    set_stream_sndbuf_impl(stream, size_bytes)
}

#[cfg(windows)]
const WIN_SOL_SOCKET: i32 = 0xFFFF;
#[cfg(windows)]
const WIN_SO_SNDBUF: i32 = 0x1001;
#[cfg(windows)]
const WIN_SO_RCVBUF: i32 = 0x1002;

#[cfg(windows)]
#[link(name = "ws2_32")]
unsafe extern "system" {
    fn getsockopt(s: usize, level: i32, optname: i32, optval: *mut std::ffi::c_char, optlen: *mut i32) -> i32;
    fn setsockopt(s: usize, level: i32, optname: i32, optval: *const std::ffi::c_char, optlen: i32) -> i32;
}

#[cfg(windows)]
fn set_stream_sndbuf_impl(stream: &TcpStream, size_bytes: i32) -> Option<i32> {
    use std::ffi::c_char;
    use std::os::windows::io::AsRawSocket;
    let sock = stream.as_raw_socket() as usize;
    let (mut prev, mut prev_len) = (0i32, std::mem::size_of::<i32>() as i32);
    // SAFETY: `sock` is a live Winsock handle; `prev`, `prev_len`, and `size_bytes` are valid stack locals.
    let got_prev = unsafe {
        getsockopt(sock, WIN_SOL_SOCKET, WIN_SO_SNDBUF, &mut prev as *mut i32 as *mut c_char, &mut prev_len) == 0
    };
    let rc = unsafe {
        setsockopt(sock, WIN_SOL_SOCKET, WIN_SO_SNDBUF, &size_bytes as *const i32 as *const c_char, std::mem::size_of::<i32>() as i32)
    };
    (rc == 0 && got_prev && prev > 0).then_some(prev)
}

#[cfg(windows)]
fn set_raw_socket_buffers_best_effort(sock: usize) {
    use std::ffi::c_char;
    let optlen = std::mem::size_of::<i32>() as i32;
    for optname in [WIN_SO_SNDBUF, WIN_SO_RCVBUF] {
        for &size_bytes in SOCKET_BUF_CANDIDATES {
            // SAFETY: `sock` is a live Winsock handle; `size_bytes` is a valid stack `i32`.
            if unsafe { setsockopt(sock, WIN_SOL_SOCKET, optname, &size_bytes as *const i32 as *const c_char, optlen) } == 0 {
                break;
            }
        }
    }
}

#[cfg(windows)]
fn set_stream_buffers_best_effort(stream: &TcpStream) {
    use std::os::windows::io::AsRawSocket;
    set_raw_socket_buffers_best_effort(stream.as_raw_socket() as usize);
}

#[cfg(windows)]
fn set_listener_buffers_best_effort(listener: &TcpListener) {
    use std::os::windows::io::AsRawSocket;
    set_raw_socket_buffers_best_effort(listener.as_raw_socket() as usize);
}

#[cfg(unix)]
unsafe extern "C" {
    fn getsockopt(socket: std::ffi::c_int, level: std::ffi::c_int, name: std::ffi::c_int, value: *mut std::ffi::c_void, option_len: *mut u32) -> std::ffi::c_int;
    fn setsockopt(socket: std::ffi::c_int, level: std::ffi::c_int, name: std::ffi::c_int, value: *const std::ffi::c_void, option_len: u32) -> std::ffi::c_int;
}

#[cfg(unix)]
const fn unix_socket_buf_consts() -> (std::ffi::c_int, std::ffi::c_int, std::ffi::c_int) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    { (1, 7, 8) }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    { (0xFFFF, 0x1001, 0x1002) }
}

#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
fn parse_linux_sysctl_max(text: &str) -> Option<i32> {
    let val = text.trim().parse::<u64>().ok()?;
    (val > 0).then_some(val.min(i32::MAX as u64) as i32)
}

#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
fn should_apply_linux_socket_buf(target: i32, sysctl_max: Option<i32>) -> bool {
    target > 0 && sysctl_max.is_some_and(|max| target <= max)
}

#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
fn linux_restore_buf_bytes(raw_prev: i32) -> Option<i32> {
    (raw_prev >= 2).then_some(raw_prev / 2)
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn linux_socket_buf_limits() -> (Option<i32>, Option<i32>) {
    static LIMITS: std::sync::OnceLock<(Option<i32>, Option<i32>)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let read = |p| std::fs::read_to_string(p).ok().as_deref().and_then(parse_linux_sysctl_max);
        (read("/proc/sys/net/core/wmem_max"), read("/proc/sys/net/core/rmem_max"))
    })
}

#[cfg(unix)]
fn set_stream_sndbuf_impl(stream: &TcpStream, size_bytes: i32) -> Option<i32> {
    use std::ffi::{c_int, c_void};
    use std::os::unix::io::AsRawFd;
    let (sol_socket, so_sndbuf, _) = unix_socket_buf_consts();
    let fd = stream.as_raw_fd();
    let (mut prev, mut prev_len) = (0 as c_int, std::mem::size_of::<c_int>() as u32);
    // SAFETY: `fd` is a live socket fd; `prev`, `prev_len`, and `val` are valid stack locals.
    let got_prev = unsafe {
        getsockopt(fd, sol_socket, so_sndbuf, &mut prev as *mut c_int as *mut c_void, &mut prev_len) == 0
    };
    let val: c_int = size_bytes as c_int;
    let rc = unsafe {
        setsockopt(fd, sol_socket, so_sndbuf, &val as *const c_int as *const c_void, std::mem::size_of::<c_int>() as u32)
    };
    if rc != 0 || !got_prev || prev <= 0 {
        return None;
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        linux_restore_buf_bytes(prev as i32)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        Some(prev as i32)
    }
}

#[cfg(unix)]
fn set_raw_fd_buffers_best_effort(fd: std::ffi::c_int) {
    use std::ffi::{c_int, c_void};
    let (sol_socket, so_sndbuf, so_rcvbuf) = unix_socket_buf_consts();
    let optlen = std::mem::size_of::<c_int>() as u32;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let (wmem_max, rmem_max) = linux_socket_buf_limits();
    #[cfg(any(target_os = "linux", target_os = "android"))]
    let opts = [(so_sndbuf, wmem_max), (so_rcvbuf, rmem_max)];
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    let opts = [(so_sndbuf, None::<i32>), (so_rcvbuf, None::<i32>)];
    for (optname, sysctl_max) in opts {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if !SOCKET_BUF_CANDIDATES.first().is_some_and(|&t| should_apply_linux_socket_buf(t, sysctl_max)) {
            continue;
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        let _ = sysctl_max;
        for &size_bytes in SOCKET_BUF_CANDIDATES {
            let val: c_int = size_bytes as c_int;
            // SAFETY: `fd` is a live socket fd; `val` is a valid stack `c_int`.
            if unsafe { setsockopt(fd, sol_socket, optname, &val as *const c_int as *const c_void, optlen) } == 0 {
                break;
            }
        }
    }
}

#[cfg(unix)]
fn set_stream_buffers_best_effort(stream: &TcpStream) {
    use std::os::unix::io::AsRawFd;
    set_raw_fd_buffers_best_effort(stream.as_raw_fd());
}

#[cfg(unix)]
fn set_listener_buffers_best_effort(listener: &TcpListener) {
    use std::os::unix::io::AsRawFd;
    let fd = listener.as_raw_fd();
    set_raw_fd_buffers_best_effort(fd);
    #[cfg(target_os = "ios")]
    set_ios_net_service_type_fd(fd);
}

#[cfg(not(any(windows, unix)))]
fn set_stream_sndbuf_impl(_stream: &TcpStream, _size_bytes: i32) -> Option<i32> { None }
#[cfg(not(any(windows, unix)))]
fn set_stream_buffers_best_effort(_stream: &TcpStream) {}
#[cfg(not(any(windows, unix)))]
fn set_listener_buffers_best_effort(_listener: &TcpListener) {}

#[cfg(target_os = "ios")]
fn set_ios_net_service_type_fd(fd: std::ffi::c_int) {
    use std::ffi::{c_int, c_void};
    const SOL_SOCKET: c_int = 0xFFFF;
    const SO_NET_SERVICE_TYPE: c_int = 0x1116;
    const NET_SERVICE_TYPE_VO: c_int = 4;
    const NET_SERVICE_TYPE_VI: c_int = 3;
    let optlen = std::mem::size_of::<c_int>() as u32;
    for svc in [NET_SERVICE_TYPE_VO, NET_SERVICE_TYPE_VI] {
        // SAFETY: `fd` is a live Darwin socket fd; `svc` is a valid stack `c_int`.
        if unsafe { setsockopt(fd, SOL_SOCKET, SO_NET_SERVICE_TYPE, &svc as *const c_int as *const c_void, optlen) } == 0 {
            break;
        }
    }
}

#[cfg(target_os = "ios")]
fn set_ios_net_service_type_best_effort(stream: &TcpStream) {
    use std::os::unix::io::AsRawFd;
    set_ios_net_service_type_fd(stream.as_raw_fd());
}

#[cfg(not(target_os = "ios"))]
#[inline]
fn set_ios_net_service_type_best_effort(_stream: &TcpStream) {}

#[cfg(windows)]
fn suppress_delayed_ack_best_effort(stream: &TcpStream) -> DelayedAckTuning {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawSocket;

    const SIO_TCP_SET_ACK_FREQUENCY: u32 = 0x9800_0017;

    #[link(name = "ws2_32")]
    unsafe extern "system" {
        fn WSAIoctl(
            s: usize,
            dw_io_control_code: u32,
            lpv_in_buffer: *const c_void,
            cb_in_buffer: u32,
            lpv_out_buffer: *mut c_void,
            cb_out_buffer: u32,
            lpcb_bytes_returned: *mut u32,
            lp_overlapped: *mut c_void,
            lp_completion_routine: *const c_void,
        ) -> i32;
    }

    // Winsock SIO_TCP_SET_ACK_FREQUENCY takes a 4-byte DWORD (frequency = 1).
    let freq: u32 = 1;
    let mut returned: u32 = 0;
    // SAFETY: `stream` holds an open Winsock handle; `freq` (DWORD) and `returned` are stack locals.
    let rc = unsafe {
        WSAIoctl(
            stream.as_raw_socket() as usize,
            SIO_TCP_SET_ACK_FREQUENCY,
            &freq as *const u32 as *const c_void,
            std::mem::size_of::<u32>() as u32,
            std::ptr::null_mut(),
            0,
            &mut returned,
            std::ptr::null_mut(),
            std::ptr::null(),
        )
    };
    if rc == 0 {
        DelayedAckTuning::Applied
    } else {
        DelayedAckTuning::UnsupportedOrSkipped
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn suppress_delayed_ack_best_effort(stream: &TcpStream) -> DelayedAckTuning {
    use std::ffi::{c_int, c_void};
    use std::os::unix::io::AsRawFd;

    const IPPROTO_TCP: c_int = 6;
    const TCP_QUICKACK: c_int = 12;

    unsafe extern "C" {
        fn setsockopt(
            socket: c_int,
            level: c_int,
            name: c_int,
            value: *const c_void,
            option_len: u32,
        ) -> c_int;
    }

    let one: c_int = 1;
    // SAFETY: `stream` holds an open socket fd; `one` is a valid stack `c_int`.
    let rc = unsafe {
        setsockopt(
            stream.as_raw_fd(),
            IPPROTO_TCP,
            TCP_QUICKACK,
            &one as *const c_int as *const c_void,
            std::mem::size_of::<c_int>() as u32,
        )
    };
    if rc == 0 {
        DelayedAckTuning::Applied
    } else {
        DelayedAckTuning::UnsupportedOrSkipped
    }
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
fn suppress_delayed_ack_best_effort(_stream: &TcpStream) -> DelayedAckTuning {
    DelayedAckTuning::UnsupportedOrSkipped
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    use std::ffi::c_char;
    #[cfg(windows)]
    use std::os::windows::io::AsRawSocket;

    #[test]
    fn linux_socket_buf_policy_and_restore_halving() {
        assert_eq!(parse_linux_sysctl_max("212992\n"), Some(212_992));
        assert_eq!(parse_linux_sysctl_max("  16777216 \r\n"), Some(16_777_216));
        assert_eq!(parse_linux_sysctl_max("999999999999\n"), Some(i32::MAX));
        assert_eq!(parse_linux_sysctl_max("0\n"), None);
        assert_eq!(parse_linux_sysctl_max(""), None);
        assert_eq!(parse_linux_sysctl_max("not-a-number"), None);

        let two_mib = 2 * 1024 * 1024;
        assert!(!should_apply_linux_socket_buf(two_mib, Some(212_992)));
        assert!(!should_apply_linux_socket_buf(two_mib, Some(1024 * 1024)));
        assert!(!should_apply_linux_socket_buf(two_mib, Some(two_mib - 1)));
        assert!(!should_apply_linux_socket_buf(two_mib, None));
        assert!(!should_apply_linux_socket_buf(0, Some(two_mib)));
        assert!(!should_apply_linux_socket_buf(-1, Some(two_mib)));
        assert!(should_apply_linux_socket_buf(two_mib, Some(two_mib)));
        assert!(should_apply_linux_socket_buf(two_mib, Some(16 * 1024 * 1024)));
        assert!(should_apply_linux_socket_buf(64 * 1024, Some(212_992)));

        assert_eq!(linux_restore_buf_bytes(425_984), Some(212_992));
        assert_eq!(linux_restore_buf_bytes(131_072), Some(65_536));
        assert_eq!(linux_restore_buf_bytes(46_080), Some(23_040));
        assert_eq!(linux_restore_buf_bytes(2), Some(1));
        assert_eq!(linux_restore_buf_bytes(1), None);
        assert_eq!(linux_restore_buf_bytes(0), None);
        assert_eq!(linux_restore_buf_bytes(-8), None);
    }

    #[cfg(windows)]
    fn getsockopt_i32(sock: usize, optname: i32) -> i32 {
        const SOL_SOCKET: i32 = 0xFFFF;
        #[link(name = "ws2_32")]
        unsafe extern "system" {
            fn getsockopt(
                s: usize,
                level: i32,
                optname: i32,
                optval: *mut c_char,
                optlen: *mut i32,
            ) -> i32;
        }
        let mut val: i32 = 0;
        let mut len: i32 = std::mem::size_of::<i32>() as i32;
        let rc = unsafe {
            getsockopt(
                sock,
                SOL_SOCKET,
                optname,
                &mut val as *mut i32 as *mut c_char,
                &mut len,
            )
        };
        assert_eq!(rc, 0, "getsockopt failed");
        val
    }

    #[cfg(windows)]
    #[test]
    fn windows_sio_tcp_set_ack_frequency_and_socket_buffers_apply() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        tune_listener_buffers(&listener);
        let addr = listener.local_addr().unwrap();
        let client = TcpStream::connect(addr).unwrap();
        let (server, _) = listener.accept().unwrap();
        assert_eq!(tune_low_latency_only(&client), DelayedAckTuning::Applied);
        assert_eq!(tune_low_latency_only(&server), DelayedAckTuning::Applied);

        const SO_SNDBUF: i32 = 0x1001;
        const SO_RCVBUF: i32 = 0x1002;
        assert!(getsockopt_i32(client.as_raw_socket() as usize, SO_SNDBUF) >= 512 * 1024);
        assert!(getsockopt_i32(client.as_raw_socket() as usize, SO_RCVBUF) >= 512 * 1024);
        assert!(getsockopt_i32(server.as_raw_socket() as usize, SO_SNDBUF) >= 512 * 1024);
        assert!(getsockopt_i32(server.as_raw_socket() as usize, SO_RCVBUF) >= 512 * 1024);

        let prev = set_socket_sndbuf_best_effort(&client, 64 * 1024).expect("previous SO_SNDBUF");
        assert!(prev >= 512 * 1024);
        assert_eq!(getsockopt_i32(client.as_raw_socket() as usize, SO_SNDBUF), 64 * 1024);
        let after = set_socket_sndbuf_best_effort(&client, prev).expect("restore SO_SNDBUF");
        assert_eq!(after, 64 * 1024);
        assert_eq!(getsockopt_i32(client.as_raw_socket() as usize, SO_SNDBUF), prev);
        assert_eq!(set_socket_sndbuf_best_effort(&client, 0), None);
    }
}
