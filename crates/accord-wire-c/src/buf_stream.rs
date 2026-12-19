//! `AsTcpStream` adapter connecting `StoppableStream` to `accord_wire::tcp_tune::BufferedTcpStream`.
//!
//! Role: re-exports the shared 128 KiB read-ahead, unbuffered write-through `BufferedTcpStream`
//! from `accord-wire` and binds `StoppableStream<'_>` to `AsTcpStream` for per-frame `TCP_QUICKACK`.
//! Input: `StoppableStream<'_>` or `TcpStream`.
//! Output: `BufferedTcpStream<S>` with single-syscall write pass-through and per-frame quickack.
//! Invariants: never buffers outbound writes; never loses unread bytes within a session.

use crate::stoppable_io::StoppableStream;
pub(crate) use accord_wire::tcp_tune::{AsTcpStream, BufferedTcpStream};
use std::net::TcpStream;

impl AsTcpStream for StoppableStream<'_> {
    #[inline]
    fn as_tcp_stream(&self) -> &TcpStream {
        self.tcp_stream()
    }
}
