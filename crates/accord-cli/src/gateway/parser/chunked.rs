//! HTTP/1.1 body readers (`Content-Length` and RFC 9112 §7.1 chunked) and deadline socket I/O.
//!
//! Inputs:
//! - Client `TcpStream` positioned immediately after the `\r\n\r\n` header terminator, byte caps,
//!   and an absolute `Instant` deadline.
//!
//! Outputs & invariants:
//! - Enforces cumulative `max_body_bytes` BEFORE allocating or reading excess chunk payload bytes.
//! - Rejects empty/non-hex/overflowing chunk sizes, bare LF/CR, missing chunk-data CRLF, and
//!   oversized chunk-size lines or trailer sections (bounded at 8 KiB each).

use super::HttpParseError;
use anyhow::{Result, bail};
use std::io::{ErrorKind, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

const MAX_CHUNK_LINE_BYTES: usize = 8 * 1024;
const MAX_TRAILER_BYTES: usize = 8 * 1024;

pub(super) fn is_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.'
                | b'^' | b'_' | b'`' | b'|' | b'~'
        )
}

pub(super) fn trim_ows(mut b: &[u8]) -> &[u8] {
    while matches!(b.first(), Some(b' ' | b'\t')) {
        b = &b[1..];
    }
    while matches!(b.last(), Some(b' ' | b'\t')) {
        b = &b[..b.len() - 1];
    }
    b
}

pub(super) fn configure_read_timeout(
    stream: &TcpStream,
    deadline: Instant,
    err_msg: &'static str,
) -> std::result::Result<(), HttpParseError> {
    let now = Instant::now();
    if now >= deadline {
        return Err(HttpParseError::Timeout);
    }
    let rem = deadline
        .saturating_duration_since(now)
        .max(Duration::from_millis(1));
    stream
        .set_read_timeout(Some(rem))
        .map_err(|_| HttpParseError::SocketError(err_msg))
}

/// Read exact `expected_len` body bytes under an absolute deadline (called ONLY after admission!).
pub(crate) fn read_http_body_exact(
    stream: &mut TcpStream,
    expected_len: usize,
    deadline: Instant,
) -> std::result::Result<Vec<u8>, HttpParseError> {
    if expected_len == 0 {
        return Ok(Vec::new());
    }
    let mut body = vec![0u8; expected_len];
    read_exact_into_with_deadline(
        stream,
        &mut body,
        deadline,
        "truncated request body",
        "socket read error in body",
    )?;
    Ok(body)
}

/// Read an RFC 9112 §7.1 `Transfer-Encoding: chunked` body bounded by `max_body_bytes` and `deadline`.
pub(crate) fn read_http_body_chunked(
    stream: &mut TcpStream,
    max_body_bytes: usize,
    deadline: Instant,
) -> std::result::Result<Vec<u8>, HttpParseError> {
    let mut body = Vec::new();
    let mut data_buf = [0u8; 8192];

    loop {
        let (size_line, _) = read_crlf_line(
            stream,
            MAX_CHUNK_LINE_BYTES,
            deadline,
            "chunk size line exceeds limit",
        )?;
        let chunk_size = parse_chunk_size_line(&size_line)?;
        if chunk_size == 0 {
            break;
        }

        let new_len = body
            .len()
            .checked_add(chunk_size)
            .ok_or(HttpParseError::PayloadTooLarge)?;
        if new_len > max_body_bytes {
            return Err(HttpParseError::PayloadTooLarge);
        }

        let mut remaining = chunk_size;
        while remaining > 0 {
            let want = remaining.min(data_buf.len());
            let n = read_some_with_deadline(
                stream,
                &mut data_buf[..want],
                deadline,
                "truncated chunked request body",
                "socket read error in chunked body",
            )?;
            body.extend_from_slice(&data_buf[..n]);
            remaining -= n;
        }

        let mut crlf = [0u8; 2];
        read_exact_into_with_deadline(
            stream,
            &mut crlf,
            deadline,
            "truncated chunked request body",
            "socket read error in chunked body",
        )?;
        if crlf != *b"\r\n" {
            return Err(HttpParseError::BadRequest(
                "missing CRLF terminator after chunk data",
            ));
        }
    }

    let mut trailer_budget = MAX_TRAILER_BYTES;
    loop {
        let (line, consumed) = read_crlf_line(
            stream,
            trailer_budget,
            deadline,
            "chunked trailer section exceeds limit",
        )?;
        trailer_budget -= consumed;
        if line.is_empty() {
            break;
        }
        validate_trailer_line(&line)?;
    }

    Ok(body)
}

fn read_some_with_deadline(
    stream: &mut TcpStream,
    dst: &mut [u8],
    deadline: Instant,
    eof_msg: &'static str,
    err_msg: &'static str,
) -> std::result::Result<usize, HttpParseError> {
    loop {
        configure_read_timeout(stream, deadline, "failed to configure body read timeout")?;
        match stream.read(dst) {
            Ok(0) => return Err(HttpParseError::BadRequest(eof_msg)),
            Ok(n) => return Ok(n),
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) if matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                return Err(HttpParseError::Timeout);
            }
            Err(_) => return Err(HttpParseError::SocketError(err_msg)),
        }
    }
}

pub(super) fn read_exact_into_with_deadline(
    stream: &mut TcpStream,
    dst: &mut [u8],
    deadline: Instant,
    eof_msg: &'static str,
    err_msg: &'static str,
) -> std::result::Result<(), HttpParseError> {
    let mut filled = 0usize;
    while filled < dst.len() {
        let n = read_some_with_deadline(stream, &mut dst[filled..], deadline, eof_msg, err_msg)?;
        filled += n;
    }
    Ok(())
}

/// Peek-then-consume a single CRLF-terminated line without over-reading past `\r\n`.
fn read_crlf_line(
    stream: &mut TcpStream,
    max_wire_bytes: usize,
    deadline: Instant,
    limit_msg: &'static str,
) -> std::result::Result<(Vec<u8>, usize), HttpParseError> {
    let mut line = Vec::new();
    let mut scratch = [0u8; 256];
    let mut wire_read = 0usize;

    loop {
        let remaining = max_wire_bytes.saturating_sub(wire_read);
        if remaining < 2 {
            return Err(HttpParseError::BadRequest(limit_msg));
        }
        configure_read_timeout(stream, deadline, "failed to configure body read timeout")?;

        let peek_cap = remaining.min(scratch.len());
        let peeked = match stream.peek(&mut scratch[..peek_cap]) {
            Ok(0) => return Err(HttpParseError::BadRequest("truncated chunked request body")),
            Ok(n) => n,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) if matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                return Err(HttpParseError::Timeout);
            }
            Err(_) => {
                return Err(HttpParseError::SocketError(
                    "socket read error in chunked body",
                ));
            }
        };

        let mut cr_idx = None;
        for (idx, &b) in scratch[..peeked].iter().enumerate() {
            if b == b'\r' {
                cr_idx = Some(idx);
                break;
            }
            if b == b'\n' {
                return Err(HttpParseError::BadRequest("bare LF in chunked framing"));
            }
        }

        if let Some(idx) = cr_idx {
            if idx + 1 < peeked {
                if scratch[idx + 1] != b'\n' {
                    return Err(HttpParseError::BadRequest("bare CR in chunked framing"));
                }
                let to_consume = idx + 2;
                read_exact_into_with_deadline(
                    stream,
                    &mut scratch[..to_consume],
                    deadline,
                    "truncated chunked request body",
                    "socket read error in chunked body",
                )?;
                line.extend_from_slice(&scratch[..idx]);
                return Ok((line, wire_read + to_consume));
            }

            // `\r` landed on the final peeked byte: verify budget, consume through `\r`, then check `\n`.
            if wire_read + idx + 2 > max_wire_bytes {
                return Err(HttpParseError::BadRequest(limit_msg));
            }
            let to_consume = idx + 1;
            read_exact_into_with_deadline(
                stream,
                &mut scratch[..to_consume],
                deadline,
                "truncated chunked request body",
                "socket read error in chunked body",
            )?;
            line.extend_from_slice(&scratch[..idx]);
            wire_read += to_consume;

            let mut lf = [0u8; 1];
            read_exact_into_with_deadline(
                stream,
                &mut lf,
                deadline,
                "truncated chunked request body",
                "socket read error in chunked body",
            )?;
            if lf[0] != b'\n' {
                return Err(HttpParseError::BadRequest("bare CR in chunked framing"));
            }
            return Ok((line, wire_read + 1));
        }

        read_exact_into_with_deadline(
            stream,
            &mut scratch[..peeked],
            deadline,
            "truncated chunked request body",
            "socket read error in chunked body",
        )?;
        line.extend_from_slice(&scratch[..peeked]);
        wire_read += peeked;
    }
}

fn parse_chunk_size_line(line: &[u8]) -> std::result::Result<usize, HttpParseError> {
    let size_part = match line.iter().position(|&b| b == b';') {
        Some(semi) => {
            let ext = &line[semi + 1..];
            if ext.iter().any(|&b| (b < 0x20 && b != b'\t') || b == 0x7F) {
                return Err(HttpParseError::BadRequest(
                    "control character in chunk extension",
                ));
            }
            trim_trailing_ows(&line[..semi])
        }
        None => line,
    };

    if size_part.is_empty() {
        return Err(HttpParseError::BadRequest("empty chunk size"));
    }

    let mut acc = 0usize;
    for &b in size_part {
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as usize,
            b'a'..=b'f' => (b - b'a' + 10) as usize,
            b'A'..=b'F' => (b - b'A' + 10) as usize,
            _ => return Err(HttpParseError::BadRequest("invalid hex digit in chunk size")),
        };
        acc = acc
            .checked_mul(16)
            .and_then(|v| v.checked_add(digit))
            .ok_or(HttpParseError::BadRequest("chunk size integer overflow"))?;
    }
    Ok(acc)
}

fn trim_trailing_ows(mut b: &[u8]) -> &[u8] {
    while let Some(&last) = b.last() {
        if last == b' ' || last == b'\t' {
            b = &b[..b.len() - 1];
        } else {
            break;
        }
    }
    b
}

fn validate_trailer_line(line: &[u8]) -> std::result::Result<(), HttpParseError> {
    let colon = line
        .iter()
        .position(|&b| b == b':')
        .ok_or(HttpParseError::BadRequest("trailer header missing colon"))?;
    let name = &line[..colon];
    if name.is_empty() || !name.iter().all(|&b| is_tchar(b)) {
        return Err(HttpParseError::BadRequest("invalid trailer field name"));
    }
    let val = trim_ows(&line[colon + 1..]);
    if val.iter().any(|&b| (b < 0x20 && b != b'\t') || b == 0x7F) {
        return Err(HttpParseError::BadRequest(
            "control character in trailer value",
        ));
    }
    Ok(())
}

/// Write `data` completely using a pre-configured `SO_SNDTIMEO` (`wt`) on the fast path,
/// avoiding a per-token `setsockopt` syscall while preserving strict total-deadline enforcement
/// on partial writes.
pub(crate) fn write_all_with_configured_timeout(
    stream: &mut TcpStream,
    mut data: &[u8],
    wt: Duration,
) -> Result<()> {
    loop {
        if data.is_empty() {
            return Ok(());
        }
        match stream.write(data) {
            Ok(0) => bail!("socket write returned 0 bytes"),
            Ok(n) if n == data.len() => return Ok(()),
            Ok(n) => {
                data = &data[n..];
                let res = write_all_with_deadline(stream, data, Instant::now() + wt);
                let _ = stream.set_write_timeout(Some(wt.max(Duration::from_millis(1))));
                return res;
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
    }
}

/// Write `data` completely under an absolute deadline, updating the socket timeout per partial write.
pub(crate) fn write_all_with_deadline(
    stream: &mut TcpStream,
    mut data: &[u8],
    deadline: Instant,
) -> Result<()> {
    while !data.is_empty() {
        let now = Instant::now();
        if now >= deadline {
            bail!("socket write deadline exceeded");
        }
        let rem = deadline
            .saturating_duration_since(now)
            .max(Duration::from_millis(1));
        stream.set_write_timeout(Some(rem))?;
        match stream.write(data) {
            Ok(0) => bail!("socket write returned 0 bytes"),
            Ok(n) => data = &data[n..],
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
    }
    stream.flush()?;
    Ok(())
}

/// Non-blocking peek detecting peer socket reset/abort while preserving valid HTTP half-close
/// (`Ok(0)` read EOF when a client sends a request, calls `shutdown(Write)`, and still awaits the reply).
pub(crate) fn is_peer_broken(stream: &TcpStream) -> Result<bool> {
    stream.set_nonblocking(true)?;
    let mut byte = [0u8; 1];
    let peek_res = stream.peek(&mut byte);
    let restore_res = stream.set_nonblocking(false);
    restore_res?;
    Ok(match peek_res {
        Ok(_) => false, // Valid data OR clean half-close (Ok(0)) — client may still read response!
        Err(err) if matches!(err.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => false,
        Err(_) => true, // ConnectionReset / BrokenPipe / ConnectionAborted
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener};
    use std::thread;

    fn run_chunked(
        chunks: Vec<Vec<u8>>,
        max_body_bytes: usize,
    ) -> std::result::Result<Vec<u8>, HttpParseError> {
        let listener =
            TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let sender = thread::spawn(move || {
            let mut client = TcpStream::connect(addr).unwrap();
            client.set_nodelay(true).unwrap();
            for part in chunks {
                if client.write_all(&part).is_err() {
                    break;
                }
                let _ = client.flush();
                thread::sleep(Duration::from_millis(5));
            }
        });
        let (mut server, _) = listener.accept().unwrap();
        let res = read_http_body_chunked(
            &mut server,
            max_body_bytes,
            Instant::now() + Duration::from_secs(3),
        );
        drop(server);
        let _ = sender.join();
        res
    }

    #[test]
    fn chunked_normal_multi_chunk_and_split_crlf() {
        let body = run_chunked(
            vec![
                b"5\r".to_vec(),
                b"\nhello\r\n".to_vec(),
                b"6\r\n world\r\n0\r\n\r\n".to_vec(),
            ],
            64,
        )
        .unwrap();
        assert_eq!(body, b"hello world");
    }

    #[test]
    fn chunked_extensions_and_trailers() {
        let body = run_chunked(
            vec![
                b"4;foo=bar;baz=\"1\"\r\nbody\r\n0 ;last=yes\r\nX-Digest: deadbeef\r\nX-Trace: ok\r\n\r\n"
                    .to_vec(),
            ],
            64,
        )
        .unwrap();
        assert_eq!(body, b"body");
    }

    #[test]
    fn chunked_empty_body() {
        let body = run_chunked(vec![b"000\r\n\r\n".to_vec()], 0).unwrap();
        assert!(body.is_empty());
    }

    #[test]
    fn chunked_rejects_max_body_bytes_before_reading_excess() {
        // Peer declares a 1 MiB chunk and withholds all payload bytes: MUST fail immediately with PayloadTooLarge!
        let listener =
            TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let sender = thread::spawn(move || {
            let mut client = TcpStream::connect(addr).unwrap();
            client.write_all(b"100000\r\n").unwrap();
            client.flush().unwrap();
            // Keep socket open without sending payload bytes until server closes.
            let mut sink = [0u8; 16];
            let _ = client.read(&mut sink);
        });
        let (mut server, _) = listener.accept().unwrap();
        let err = read_http_body_chunked(
            &mut server,
            64,
            Instant::now() + Duration::from_secs(3),
        )
        .unwrap_err();
        assert_eq!(err, HttpParseError::PayloadTooLarge);
        drop(server);
        let _ = sender.join();

        // Cumulative multi-chunk overflow on second chunk.
        let err2 = run_chunked(vec![b"4\r\nabcd\r\n4\r\nefgh\r\n0\r\n\r\n".to_vec()], 6)
            .unwrap_err();
        assert_eq!(err2, HttpParseError::PayloadTooLarge);
    }

    #[test]
    fn chunked_rejects_malformed_sizes_framing_and_trailers() {
        assert!(matches!(
            run_chunked(vec![b"\r\n".to_vec()], 64),
            Err(HttpParseError::BadRequest(_))
        ));
        assert!(matches!(
            run_chunked(vec![b"zz\r\n".to_vec()], 64),
            Err(HttpParseError::BadRequest(_))
        ));
        assert!(matches!(
            run_chunked(vec![b" 5\r\nhello\r\n0\r\n\r\n".to_vec()], 64),
            Err(HttpParseError::BadRequest(_))
        ));
        assert!(matches!(
            run_chunked(vec![b"5 \r\nhello\r\n0\r\n\r\n".to_vec()], 64),
            Err(HttpParseError::BadRequest(_))
        ));
        assert!(matches!(
            run_chunked(vec![b"ffffffffffffffffffff\r\n".to_vec()], 64),
            Err(HttpParseError::BadRequest(_))
        ));
        assert!(matches!(
            run_chunked(vec![b"5\nhello\r\n0\r\n\r\n".to_vec()], 64),
            Err(HttpParseError::BadRequest(_))
        ));
        assert!(matches!(
            run_chunked(vec![b"5\r\nhelloXX0\r\n\r\n".to_vec()], 64),
            Err(HttpParseError::BadRequest(_))
        ));
        assert!(matches!(
            run_chunked(vec![b"0\r\nBadTrailerNoColon\r\n\r\n".to_vec()], 64),
            Err(HttpParseError::BadRequest(_))
        ));
        let huge_trailer = format!("0\r\nX-Big: {}\r\n\r\n", "a".repeat(9000));
        assert!(matches!(
            run_chunked(vec![huge_trailer.into_bytes()], 64),
            Err(HttpParseError::BadRequest(_))
        ));
    }

    #[test]
    fn write_all_with_configured_timeout_streams_multiple_frames_cleanly() {
        let listener =
            TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let reader = thread::spawn(move || {
            let mut client = TcpStream::connect(addr).unwrap();
            let mut out = Vec::new();
            client.read_to_end(&mut out).unwrap();
            out
        });
        let (mut server, _) = listener.accept().unwrap();
        let wt = Duration::from_secs(2);
        server.set_write_timeout(Some(wt)).unwrap();
        write_all_with_configured_timeout(&mut server, b"data: 1\n\n", wt).unwrap();
        write_all_with_configured_timeout(&mut server, b"data: 2\n\n", wt).unwrap();
        drop(server);
        let received = reader.join().unwrap();
        assert_eq!(received, b"data: 1\n\ndata: 2\n\n");
    }
}
