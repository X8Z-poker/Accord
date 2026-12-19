//! Low-latency per-socket TCP tuning helpers (`TCP_NODELAY`, 256 KiB `SO_SNDBUF`/`SO_RCVBUF`,
//! and best-effort delayed-ACK suppression via Windows `SIO_TCP_SET_ACK_FREQUENCY = 1` or
//! Linux `TCP_QUICKACK = 1`).
//!
//! Input: connected or accepted `TcpStream` references.
//! Output: tuned TCP sockets without modifying OS-wide registry settings.
//! Invariants: buffer sizing and delayed-ACK tuning are strictly best-effort and never fail setup.

use std::net::{TcpListener, TcpStream};

/// Target per-socket TCP send/receive buffer size (256 KiB, best-effort).
pub const TCP_SOCKET_BUF_BYTES: i32 = 262_144;

/// Outcome of best-effort per-socket delayed-ACK suppression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DelayedAckTuning {
    Applied,
    UnsupportedOrSkipped,
}

/// Apply `TCP_NODELAY`, best-effort 256 KiB `SO_SNDBUF`/`SO_RCVBUF`, and delayed-ACK suppression.
pub fn tune_low_latency(stream: &TcpStream) -> DelayedAckTuning {
    let _ = stream.set_nodelay(true);
    set_socket_buffers_best_effort(stream, TCP_SOCKET_BUF_BYTES);
    suppress_delayed_ack_best_effort(stream)
}

/// Apply best-effort `SO_SNDBUF`/`SO_RCVBUF` on a listening socket before `accept()` so
/// accepted connections negotiate an appropriate TCP window scale during SYN/ACK.
pub fn tune_listener_buffers(listener: &TcpListener) {
    set_listener_buffers_best_effort(listener, TCP_SOCKET_BUF_BYTES);
}

#[cfg(windows)]
fn set_raw_socket_buffers_best_effort(sock: usize, size_bytes: i32) {
    use std::ffi::c_char;

    const SOL_SOCKET: i32 = 0xFFFF;
    const SO_SNDBUF: i32 = 0x1001;
    const SO_RCVBUF: i32 = 0x1002;

    // SAFETY: Standard `ws2_32.dll` Winsock2 symbol with matching `extern "system"` ABI.
    #[link(name = "ws2_32")]
    unsafe extern "system" {
        fn setsockopt(
            s: usize,
            level: i32,
            optname: i32,
            optval: *const c_char,
            optlen: i32,
        ) -> i32;
    }

    let optlen = std::mem::size_of::<i32>() as i32;
    for optname in [SO_SNDBUF, SO_RCVBUF] {
        // SAFETY: Caller passes a live Winsock socket handle; `size_bytes` is a valid stack `i32`.
        unsafe {
            let _ = setsockopt(
                sock,
                SOL_SOCKET,
                optname,
                &size_bytes as *const i32 as *const c_char,
                optlen,
            );
        }
    }
}

#[cfg(windows)]
fn set_socket_buffers_best_effort(stream: &TcpStream, size_bytes: i32) {
    use std::os::windows::io::AsRawSocket;
    set_raw_socket_buffers_best_effort(stream.as_raw_socket() as usize, size_bytes);
}

#[cfg(windows)]
fn set_listener_buffers_best_effort(listener: &TcpListener, size_bytes: i32) {
    use std::os::windows::io::AsRawSocket;
    set_raw_socket_buffers_best_effort(listener.as_raw_socket() as usize, size_bytes);
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn set_raw_fd_buffers_best_effort(fd: std::ffi::c_int, size_bytes: i32) {
    use std::ffi::{c_int, c_void};

    const SOL_SOCKET: c_int = 1;
    const SO_SNDBUF: c_int = 7;
    const SO_RCVBUF: c_int = 8;

    // SAFETY: Standard POSIX `setsockopt` symbol on Linux/Android with `extern "C"` ABI.
    unsafe extern "C" {
        fn setsockopt(
            socket: c_int,
            level: c_int,
            name: c_int,
            value: *const c_void,
            option_len: u32,
        ) -> c_int;
    }

    let val: c_int = size_bytes as c_int;
    let optlen = std::mem::size_of::<c_int>() as u32;
    for optname in [SO_SNDBUF, SO_RCVBUF] {
        // SAFETY: Caller passes a live socket fd; `val` is a valid stack `c_int`.
        unsafe {
            let _ = setsockopt(
                fd,
                SOL_SOCKET,
                optname,
                &val as *const c_int as *const c_void,
                optlen,
            );
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn set_socket_buffers_best_effort(stream: &TcpStream, size_bytes: i32) {
    use std::os::unix::io::AsRawFd;
    set_raw_fd_buffers_best_effort(stream.as_raw_fd(), size_bytes);
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn set_listener_buffers_best_effort(listener: &TcpListener, size_bytes: i32) {
    use std::os::unix::io::AsRawFd;
    set_raw_fd_buffers_best_effort(listener.as_raw_fd(), size_bytes);
}

#[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
fn set_socket_buffers_best_effort(_stream: &TcpStream, _size_bytes: i32) {}

#[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
fn set_listener_buffers_best_effort(_listener: &TcpListener, _size_bytes: i32) {}

#[cfg(windows)]
fn suppress_delayed_ack_best_effort(stream: &TcpStream) -> DelayedAckTuning {
    use std::ffi::c_void;
    use std::os::windows::io::AsRawSocket;

    const SIO_TCP_SET_ACK_FREQUENCY: u32 = 0x9800_0017;

    // SAFETY: Standard `ws2_32.dll` Winsock2 symbol with matching `extern "system"` ABI.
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

    let freq: u32 = 1;
    let mut returned: u32 = 0;
    // SAFETY: `stream` owns a live Winsock socket handle; `freq` (DWORD) and `returned` are stack locals.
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

    // SAFETY: Standard POSIX `setsockopt` symbol on Linux/Android with `extern "C"` ABI.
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
    // SAFETY: `stream` owns a live socket fd; `one` is a valid stack `c_int`.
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

#[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
fn suppress_delayed_ack_best_effort(_stream: &TcpStream) -> DelayedAckTuning {
    DelayedAckTuning::UnsupportedOrSkipped
}
