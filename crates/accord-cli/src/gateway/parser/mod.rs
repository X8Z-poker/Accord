//! Strict RFC 9112 byte-level HTTP/1.1 request-head parser and credential scrubbing.
//!
//! Inputs:
//! - Accepted client `TcpStream`, `max_header_bytes` limit, and an absolute `Instant` deadline.
//!
//! Outputs & invariants:
//! - Returns `ParsedHttpHead` with `BodyFraming` (`ContentLength` or `Chunked`) and scrubbed `Authorization`.
//! - Uses a single fixed-capacity, non-reallocating, drop-wiped buffer for raw HTTP headers so
//!   credentials are scrubbed on ALL exit paths (success, timeout, EOF, oversize, syntax error).
//! - Peeks before consuming so zero body bytes are read or buffered prior to auth/`413`/`429`.

mod chunked;

pub(crate) use chunked::{
    is_peer_broken, read_http_body_chunked, read_http_body_exact,
    write_all_with_configured_timeout, write_all_with_deadline,
};

use accord_wire::zeroize_bytes;
use chunked::{is_tchar, trim_ows};
use std::io::ErrorKind;
use std::net::TcpStream;
use std::time::Instant;

/// Sensitive byte buffer scrubbed on drop so `Authorization` bytes are never retained.
pub(crate) struct ZeroizingBytes(Vec<u8>);

impl ZeroizingBytes {
    fn fixed(cap: usize) -> Self {
        Self(vec![0u8; cap])
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for ZeroizingBytes {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
        self.0.clear();
    }
}

struct ZeroizingScratch([u8; 1024]);

impl Drop for ZeroizingScratch {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BodyFraming {
    ContentLength(usize),
    Chunked,
}

pub(crate) struct ParsedHttpHead {
    pub(crate) method: String,
    pub(crate) path: String,
    pub(crate) body_framing: BodyFraming,
    pub(crate) authorization: Option<ZeroizingBytes>,
    pub(crate) host: Option<String>,
    pub(crate) origin: Option<String>,
    pub(crate) access_control_request_headers: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum HttpParseError {
    BadRequest(&'static str),
    HeadersTooLarge,
    PayloadTooLarge,
    Timeout,
    SocketError(&'static str),
    NotImplemented(&'static str),
    VersionNotSupported,
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

/// Read ONLY the HTTP request head (stopping at the exact `\r\n\r\n` terminator without
/// consuming a single body byte!) using a fixed-capacity drop-wiped buffer.
pub(crate) fn read_http_head(
    stream: &mut TcpStream,
    max_header_bytes: usize,
    deadline: Instant,
) -> std::result::Result<ParsedHttpHead, HttpParseError> {
    let mut storage = ZeroizingBytes::fixed(max_header_bytes);
    let mut filled = 0usize;
    let mut scratch = ZeroizingScratch([0u8; 1024]);

    let head_len = loop {
        if filled >= max_header_bytes {
            return Err(HttpParseError::HeadersTooLarge);
        }
        chunked::configure_read_timeout(stream, deadline, "failed to configure socket read timeout")?;

        let peek_cap = (max_header_bytes - filled).min(scratch.0.len());
        let peeked = match stream.peek(&mut scratch.0[..peek_cap]) {
            Ok(0) => return Err(HttpParseError::BadRequest("unexpected EOF in HTTP headers")),
            Ok(n) => n,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) if matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                return Err(HttpParseError::Timeout);
            }
            Err(_) => return Err(HttpParseError::SocketError("socket read error in headers")),
        };

        // Copy peeked bytes into fixed storage temporarily to detect `\r\n\r\n` across boundaries.
        let prev_filled = filled;
        let cand_end = prev_filled + peeked;
        storage.0[prev_filled..cand_end].copy_from_slice(&scratch.0[..peeked]);
        let scan_start = prev_filled.saturating_sub(3);
        let found = find_header_end(&storage.0[scan_start..cand_end]).map(|rel| scan_start + rel);

        let consume = match found {
            Some(pos) => (pos + 4) - prev_filled,
            None => peeked,
        };
        // Zero any bytes past `prev_filled + consume` (e.g., peeked body bytes!).
        if prev_filled + consume < cand_end {
            zeroize_bytes(&mut storage.0[prev_filled + consume..cand_end]);
        }

        // Consume ONLY `consume` bytes from the TCP stream (never consuming body bytes!).
        chunked::read_exact_into_with_deadline(
            stream,
            &mut storage.0[prev_filled..prev_filled + consume],
            deadline,
            "unexpected EOF in HTTP headers",
            "socket read error in headers",
        )?;
        filled = prev_filled + consume;

        if let Some(pos) = found {
            break pos;
        }
        if filled >= max_header_bytes {
            return Err(HttpParseError::HeadersTooLarge);
        }
    };

    parse_head_bytes(&storage.0[..head_len])
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TransferEncodingSeen {
    None,
    SingleChunked,
    Unsupported,
}

fn parse_head_bytes(head: &[u8]) -> std::result::Result<ParsedHttpHead, HttpParseError> {
    let mut lines = split_crlf(head)?;
    let req_line = lines
        .next()
        .ok_or(HttpParseError::BadRequest("missing request line"))?;

    let sp1 = req_line
        .iter()
        .position(|&b| b == b' ')
        .ok_or(HttpParseError::BadRequest("malformed request line"))?;
    let method_bytes = &req_line[..sp1];
    let rest1 = &req_line[sp1 + 1..];
    let sp2 = rest1
        .iter()
        .position(|&b| b == b' ')
        .ok_or(HttpParseError::BadRequest("malformed request line"))?;
    let target_bytes = &rest1[..sp2];
    let version_bytes = &rest1[sp2 + 1..];

    if method_bytes.is_empty()
        || !method_bytes.iter().all(|&b| is_tchar(b))
        || target_bytes.is_empty()
        || target_bytes.iter().any(|&b| b <= 0x20 || b == 0x7F)
    {
        return Err(HttpParseError::BadRequest("invalid request line syntax"));
    }

    // Strict RFC 9112 §2.3 HTTP-version grammar: `HTTP/<DIGIT>.<DIGIT>`.
    let is_http_11 = parse_http_version(version_bytes)?;
    let path = parse_request_target_path(target_bytes)?;
    let method = std::str::from_utf8(method_bytes)
        .map_err(|_| HttpParseError::BadRequest("non-ASCII method"))?
        .to_string();

    let mut host_count = 0usize;
    let mut host: Option<String> = None;
    let mut origin: Option<String> = None;
    let mut access_control_request_headers: Option<String> = None;
    let mut content_length: Option<usize> = None;
    let mut transfer_encoding = TransferEncodingSeen::None;
    let mut authorization: Option<ZeroizingBytes> = None;

    for line in lines {
        if line.is_empty() {
            return Err(HttpParseError::BadRequest("empty header line"));
        }
        let colon = line
            .iter()
            .position(|&b| b == b':')
            .ok_or(HttpParseError::BadRequest("header missing colon"))?;
        let name = &line[..colon];
        if name.is_empty() || !name.iter().all(|&b| is_tchar(b)) {
            return Err(HttpParseError::BadRequest(
                "invalid header field name or whitespace before colon",
            ));
        }
        let val = trim_ows(&line[colon + 1..]);
        if val.iter().any(|&b| (b < 0x20 && b != b'\t') || b == 0x7F) {
            return Err(HttpParseError::BadRequest("control character in header value"));
        }

        if name.eq_ignore_ascii_case(b"host") {
            host_count += 1;
            if host_count > 1 || !is_valid_host_authority(val) {
                return Err(HttpParseError::BadRequest("invalid or duplicate Host header"));
            }
            let h = std::str::from_utf8(val)
                .map_err(|_| HttpParseError::BadRequest("non-UTF-8 Host header"))?;
            host = Some(h.to_string());
        } else if name.eq_ignore_ascii_case(b"origin") {
            if origin.is_some() {
                return Err(HttpParseError::BadRequest("duplicate Origin header"));
            }
            let o = std::str::from_utf8(val)
                .map_err(|_| HttpParseError::BadRequest("non-UTF-8 Origin header"))?;
            origin = Some(o.to_string());
        } else if name.eq_ignore_ascii_case(b"access-control-request-headers") {
            let hdrs = std::str::from_utf8(val).map_err(|_| {
                HttpParseError::BadRequest("non-UTF-8 Access-Control-Request-Headers header")
            })?;
            match &mut access_control_request_headers {
                Some(existing) if !hdrs.is_empty() => {
                    if !existing.is_empty() {
                        existing.push_str(", ");
                    }
                    existing.push_str(hdrs);
                }
                Some(_) => {}
                None => access_control_request_headers = Some(hdrs.to_string()),
            }
        } else if name.eq_ignore_ascii_case(b"content-length") {
            if content_length.is_some() {
                return Err(HttpParseError::BadRequest("duplicate Content-Length header"));
            }
            content_length = Some(parse_decimal_usize(val)?);
        } else if name.eq_ignore_ascii_case(b"transfer-encoding") {
            transfer_encoding = if transfer_encoding == TransferEncodingSeen::None
                && val.eq_ignore_ascii_case(b"chunked")
            {
                TransferEncodingSeen::SingleChunked
            } else {
                TransferEncodingSeen::Unsupported
            };
        } else if name.eq_ignore_ascii_case(b"authorization") {
            if authorization.is_some() {
                return Err(HttpParseError::BadRequest("duplicate Authorization header"));
            }
            authorization = Some(ZeroizingBytes(val.to_vec()));
        }
    }

    if is_http_11 && host_count != 1 {
        return Err(HttpParseError::BadRequest(
            "HTTP/1.1 requires exactly one Host header",
        ));
    }

    let body_framing = match transfer_encoding {
        TransferEncodingSeen::None => BodyFraming::ContentLength(content_length.unwrap_or(0)),
        TransferEncodingSeen::SingleChunked | TransferEncodingSeen::Unsupported
            if content_length.is_some() =>
        {
            return Err(HttpParseError::BadRequest(
                "conflicting Transfer-Encoding and Content-Length headers",
            ));
        }
        TransferEncodingSeen::SingleChunked => BodyFraming::Chunked,
        TransferEncodingSeen::Unsupported => {
            return Err(HttpParseError::NotImplemented(
                "only Transfer-Encoding: chunked is supported",
            ));
        }
    };

    Ok(ParsedHttpHead {
        method,
        path,
        body_framing,
        authorization,
        host,
        origin,
        access_control_request_headers,
    })
}

fn parse_http_version(v: &[u8]) -> std::result::Result<bool, HttpParseError> {
    if v.len() != 8
        || &v[0..5] != b"HTTP/"
        || !v[5].is_ascii_digit()
        || v[6] != b'.'
        || !v[7].is_ascii_digit()
    {
        return Err(HttpParseError::BadRequest("malformed HTTP version syntax"));
    }
    match (v[5], v[7]) {
        (b'1', b'1') => Ok(true),
        (b'1', b'0') => Ok(false),
        _ => Err(HttpParseError::VersionNotSupported),
    }
}

/// Parse origin-form (`/path?q`) or absolute-form (`http://host[:port]/path?q`) per RFC 9112 §3.2.
fn parse_request_target_path(target: &[u8]) -> std::result::Result<String, HttpParseError> {
    let raw = std::str::from_utf8(target)
        .map_err(|_| HttpParseError::BadRequest("non-UTF-8 request target"))?;
    let origin = if raw.starts_with('/') {
        raw
    } else if let Some(rest) = raw
        .strip_prefix("http://")
        .or_else(|| raw.strip_prefix("https://"))
    {
        let (authority, path_part) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        };
        if !is_valid_host_authority(authority.as_bytes()) {
            return Err(HttpParseError::BadRequest(
                "invalid authority in absolute-form request target",
            ));
        }
        path_part
    } else {
        return Err(HttpParseError::BadRequest("invalid request target form"));
    };
    Ok(origin.split('?').next().unwrap_or(origin).to_string())
}

/// Validate `Host` header (`host [ ":" port ]`) per RFC 9110 §7.2.
fn is_valid_host_authority(val: &[u8]) -> bool {
    if val.is_empty() || val.contains(&b'@') || val.contains(&b'/') {
        return false;
    }
    let (host, port_opt) = if val[0] == b'[' {
        let Some(end_bracket) = val.iter().position(|&b| b == b']') else {
            return false;
        };
        let ip_inner = &val[1..end_bracket];
        if ip_inner.is_empty()
            || !ip_inner
                .iter()
                .all(|&b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
        {
            return false;
        }
        let rest = &val[end_bracket + 1..];
        if rest.is_empty() {
            (ip_inner, None)
        } else if let Some(p) = rest.strip_prefix(b":") {
            (ip_inner, Some(p))
        } else {
            return false;
        }
    } else if let Some(colon) = val.iter().rposition(|&b| b == b':') {
        (&val[..colon], Some(&val[colon + 1..]))
    } else {
        (val, None)
    };

    if host.is_empty()
        || !host.iter().all(|&b| {
            b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~' | b':')
        })
    {
        return false;
    }
    if let Some(port) = port_opt {
        if port.is_empty() || port.len() > 5 || !port.iter().all(|b| b.is_ascii_digit()) {
            return false;
        }
        let Ok(s) = std::str::from_utf8(port) else {
            return false;
        };
        if s.parse::<u16>().is_err() {
            return false;
        }
    }
    true
}

fn split_crlf(data: &[u8]) -> std::result::Result<std::vec::IntoIter<&[u8]>, HttpParseError> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < data.len() {
        if data[i] == b'\r' {
            if i + 1 >= data.len() || data[i + 1] != b'\n' {
                return Err(HttpParseError::BadRequest("bare CR in HTTP headers"));
            }
            lines.push(&data[start..i]);
            i += 2;
            start = i;
        } else if data[i] == b'\n' {
            return Err(HttpParseError::BadRequest("bare LF in HTTP headers"));
        } else {
            i += 1;
        }
    }
    lines.push(&data[start..]);
    Ok(lines.into_iter())
}

fn parse_decimal_usize(val: &[u8]) -> std::result::Result<usize, HttpParseError> {
    if val.is_empty() || !val.iter().all(|b| b.is_ascii_digit()) {
        return Err(HttpParseError::BadRequest(
            "Content-Length must contain ASCII digits only",
        ));
    }
    let mut acc = 0usize;
    for &b in val {
        acc = acc
            .checked_mul(10)
            .and_then(|v| v.checked_add((b - b'0') as usize))
            .ok_or(HttpParseError::BadRequest("Content-Length integer overflow"))?;
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_chunked_transfer_encoding_case_insensitive_and_ows() {
        let head = parse_head_bytes(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: \tChUnKeD \r\nAccess-Control-Request-Headers: Authorization, Content-Type",
        )
        .unwrap();
        assert_eq!(head.body_framing, BodyFraming::Chunked);
        assert_eq!(
            head.access_control_request_headers.as_deref(),
            Some("Authorization, Content-Type")
        );
    }

    #[test]
    fn rejects_conflicting_content_length_and_transfer_encoding() {
        let err = parse_head_bytes(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 5\r\nTransfer-Encoding: chunked",
        )
        .err()
        .unwrap();
        assert_eq!(
            err,
            HttpParseError::BadRequest(
                "conflicting Transfer-Encoding and Content-Length headers"
            )
        );
    }

    #[test]
    fn rejects_non_chunked_or_multiple_transfer_encodings_as_not_implemented() {
        let gzip = parse_head_bytes(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip",
        )
        .err()
        .unwrap();
        assert_eq!(
            gzip,
            HttpParseError::NotImplemented("only Transfer-Encoding: chunked is supported")
        );

        let multi = parse_head_bytes(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip, chunked",
        )
        .err()
        .unwrap();
        assert_eq!(
            multi,
            HttpParseError::NotImplemented("only Transfer-Encoding: chunked is supported")
        );

        let dup = parse_head_bytes(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked",
        )
        .err()
        .unwrap();
        assert_eq!(
            dup,
            HttpParseError::NotImplemented("only Transfer-Encoding: chunked is supported")
        );
    }
}
