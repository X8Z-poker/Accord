//! HTTP/1.1 connection handler, authentication, CORS, loopback guards, routing, and admission dispatch.
//!
//! Inputs:
//! - Accepted client `TcpStream`, `GatewayConfig`, `CompletionBackend`, and `GatewayScheduler`.
//!
//! Outputs & invariants:
//! - Parses strict RFC 9112 headers, authenticates and scrubs raw `Authorization` bytes immediately.
//! - Preserves unauthenticated loopback DNS-rebinding & CSRF 403 defense while supporting CORS.
//! - Enforces `max_body_bytes` (for both `Content-Length` and `chunked`) and pre-body admission.

use super::parser::{
    BodyFraming, HttpParseError, read_http_body_chunked, read_http_body_exact, read_http_head,
    write_all_with_deadline,
};
use super::responses::ResponsesRequest;
use super::stream::{
    StreamParams, begin_sse_response, serve_buffered_completion, serve_responses_buffered,
    serve_responses_sse, serve_sse_stream, write_json_error, write_json_error_with_code,
    write_json_response, write_no_content_cors, write_sse_start_error,
};
use super::{
    AcquireError, ActiveTurnGuard, ChatCompletionRequest, CompletionBackend, GatewayConfig,
    GatewayScheduler,
};
use anyhow::Result;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PAUSED_ERROR_MSG: &str =
    "gateway is paused (workers unloaded). Hint: run 'accord resume' to resume serving";

#[derive(Clone, Copy, PartialEq, Eq)]
enum PostEndpoint {
    ChatCompletions,
    Responses,
}

pub(crate) fn handle_connection(
    mut stream: TcpStream,
    cfg: &GatewayConfig,
    backend: &dyn CompletionBackend,
    sched: &Arc<GatewayScheduler>,
    req_num: u64,
) -> Result<()> {
    let wt = cfg.sse_write_timeout;
    let read_deadline = Instant::now() + cfg.read_timeout;
    let head = match read_http_head(&mut stream, cfg.max_header_bytes, read_deadline) {
        Ok(h) => h,
        Err(err) => return write_head_parse_error(&mut stream, err, wt),
    };

    // Authenticate immediately and scrub raw `Authorization` header bytes before proceeding!
    let auth_owner = cfg.authenticate_bearer(head.authorization.as_ref().map(|z| z.as_slice()));
    let method = head.method;
    let path = head.path;
    let body_framing = head.body_framing;
    let host = head.host;
    let origin = head.origin;
    let req_headers = head.access_control_request_headers;
    drop(head.authorization);

    // DNS rebinding & cross-origin CSRF guard for unauthenticated loopback gateways.
    let is_unauth_loopback = cfg.bind.ip().is_loopback() && cfg.api_keys.is_empty();
    if is_unauth_loopback {
        if let Some(ref h) = host
            && !is_loopback_host_header(h)
        {
            return write_json_error(
                &mut stream, 403, "Forbidden", "forbidden_host",
                "Host header must be localhost, 127.0.0.1, or [::1] on loopback gateway", None, wt,
            );
        }
        if let Some(ref o) = origin
            && !is_loopback_origin_header(o)
        {
            return write_json_error(
                &mut stream, 403, "Forbidden", "forbidden_origin",
                "Origin header must be localhost, 127.0.0.1, or [::1] on loopback gateway", None, wt,
            );
        }
    }

    let cors_origin = resolve_cors_origin(is_unauth_loopback, origin.as_deref());
    let cors = cors_origin.as_deref();

    if method == "OPTIONS"
        && matches!(
            path.as_str(),
            "/v1/chat/completions" | "/v1/responses" | "/v1/models" | "/health"
        )
    {
        let allow_headers = req_headers
            .as_deref()
            .map(str::trim)
            .filter(|h| !h.is_empty() && is_safe_header_val(h))
            .unwrap_or("Authorization, Content-Type");
        return write_no_content_cors(&mut stream, cors, allow_headers, wt);
    }

    if method == "GET" && path == "/health" {
        if !is_unauth_loopback && auth_owner.is_none() {
            return write_unauthorized(&mut stream, cors, wt);
        }
        let (active, queued, queued_bytes) = sched.snapshot();
        let payload = serde_json::json!({
            "status": "ok",
            "active": usize::from(active),
            "queued": queued,
            "queued_bytes": queued_bytes,
            "max_queue": cfg.max_queue_len,
            "loopback_only": cfg.bind.ip().is_loopback(),
        });
        return write_json_response(&mut stream, 200, "OK", &payload, &[], cors, wt);
    }

    if method == "GET" && path == "/v1/models" {
        if !is_unauth_loopback && auth_owner.is_none() {
            return write_unauthorized(&mut stream, cors, wt);
        }
        let payload = serde_json::json!({
            "object": "list",
            "data": [{ "id": cfg.default_model, "object": "model", "owned_by": "accord" }]
        });
        return write_json_response(&mut stream, 200, "OK", &payload, &[], cors, wt);
    }

    if method == "GET" && path == "/" {
        // Static chat UI HTML contains no secrets or model metadata; serve without Bearer auth
        // so browser users can open the page and enter their API key into `#apiKey`.
        return write_html_response(&mut stream, crate::chat_ui::INDEX_HTML, wt);
    }

    let endpoint = match (method.as_str(), path.as_str()) {
        ("POST", "/v1/chat/completions") => PostEndpoint::ChatCompletions,
        ("POST", "/v1/responses") => PostEndpoint::Responses,
        _ => {
            return write_json_error(
                &mut stream, 404, "Not Found", "invalid_request_error",
                "endpoint not found (supported: GET /, GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/responses)",
                cors, wt,
            );
        }
    };

    let Some(owner_id) = auth_owner else {
        return write_unauthorized(&mut stream, cors, wt);
    };

    // Enforce body byte cap BEFORE allocating or reserving: Content-Length reserves exact bytes,
    // while chunked framing conservatively reserves `cfg.max_body_bytes` until body read completes.
    let declared_bytes = match body_framing {
        BodyFraming::ContentLength(n) => {
            if n > cfg.max_body_bytes {
                return write_json_error(
                    &mut stream, 413, "Payload Too Large", "invalid_request_error",
                    "HTTP request body exceeds max_body_bytes", cors, wt,
                );
            }
            n
        }
        BodyFraming::Chunked => cfg.max_body_bytes,
    };

    // Reserve concurrency/queue count + declared body bytes BEFORE allocating/reading body!
    let cancel = Arc::new(AtomicBool::new(false));
    let mut reservation = match sched.reserve_admission(declared_bytes) {
        Ok(res) => res,
        Err(AcquireError::QueueFull) => {
            let body = serde_json::json!({
                "error": { "message": "gateway wait queue is full", "type": "rate_limit_error" }
            });
            return write_json_response(
                &mut stream, 429, "Too Many Requests", &body, &[("Retry-After", "1")], cors, wt,
            );
        }
        Err(_) => unreachable!("reserve_admission only returns QueueFull"),
    };

    let body_res = match body_framing {
        BodyFraming::ContentLength(n) => read_http_body_exact(&mut stream, n, read_deadline),
        BodyFraming::Chunked => read_http_body_chunked(&mut stream, cfg.max_body_bytes, read_deadline),
    };
    let body = match body_res {
        Ok(b) => b,
        Err(err) => {
            drop(reservation);
            return write_body_parse_error(&mut stream, err, cors, wt);
        }
    };
    if matches!(body_framing, BodyFraming::Chunked) {
        reservation.shrink_reserved_bytes(body.len());
    }

    let (chat_req, is_streaming) = match parse_post_body(endpoint, &body) {
        Ok(pair) => pair,
        Err(msg) => {
            drop(reservation);
            return write_json_error(
                &mut stream, 400, "Bad Request", "invalid_request_error", &msg, cors, wt,
            );
        }
    };
    if chat_req.messages.is_empty() {
        drop(reservation);
        return write_json_error(
            &mut stream, 400, "Bad Request", "invalid_request_error",
            "messages must contain at least one message", cors, wt,
        );
    }
    if let Err(err) = chat_req.validate_sampling() {
        drop(reservation);
        return write_json_error(
            &mut stream, 400, "Bad Request", "invalid_request_error", &err.to_string(), cors, wt,
        );
    }

    let active_guard = match reservation.promote_to_active(&stream, &cancel) {
        Ok(guard) => guard,
        Err(AcquireError::Cancelled) => return Ok(()),
        Err(AcquireError::WaitTimeout) => {
            return write_json_error(
                &mut stream, 503, "Service Unavailable", "server_error",
                "timed out waiting in gateway queue", cors, wt,
            );
        }
        Err(AcquireError::QueueFull) => unreachable!(),
    };

    if backend.is_paused() {
        drop(active_guard);
        return write_json_error(&mut stream, 503, "Service Unavailable", "server_error", PAUSED_ERROR_MSG, cors, wt);
    }
    let prompt_tokens = match backend.count_prompt_tokens(&chat_req) {
        Ok(n) => n,
        Err(err) => {
            drop(active_guard);
            return write_json_error(
                &mut stream, 503, "Service Unavailable", "server_error",
                &format!("prompt tokenization failed: {err}"), cors, wt,
            );
        }
    };
    if prompt_tokens >= cfg.max_context_tokens || prompt_tokens > cfg.max_prompt_tokens {
        let msg = format!(
            "prompt token count ({prompt_tokens}) exceeds context limit (max_prompt_tokens={}, max_context_tokens={})",
            cfg.max_prompt_tokens, cfg.max_context_tokens
        );
        drop(active_guard);
        return write_json_error_with_code(
            &mut stream, 400, "Bad Request", "invalid_request_error",
            Some("context_length_exceeded"), &msg, cors, wt,
        );
    }

    let tok_param = if endpoint == PostEndpoint::Responses { "max_output_tokens" } else { "max_tokens" };
    let requested = chat_req.effective_max_tokens();
    if requested == Some(0) {
        let msg = format!("requested {tok_param} (0) must be >= 1");
        drop(active_guard);
        return write_json_error(&mut stream, 400, "Bad Request", "invalid_request_error", &msg, cors, wt);
    }
    let remaining = cfg.max_context_tokens.saturating_sub(prompt_tokens);
    let max_output = requested.unwrap_or(cfg.max_output_tokens).min(cfg.max_output_tokens).min(remaining).max(1);
    if backend.is_paused() {
        drop(active_guard);
        return write_json_error(&mut stream, 503, "Service Unavailable", "server_error", PAUSED_ERROR_MSG, cors, wt);
    }

    // `start_turn` runs synchronous prefill without a progress callback; flush SSE headers and an
    // initial keep-alive comment first so clients/proxies do not time out waiting for headers.
    let sse_last_write = if is_streaming {
        match begin_sse_response(&mut stream, cors, wt) {
            Ok(ts) => Some(ts),
            Err(_) => {
                cancel.store(true, Ordering::Relaxed);
                drop(active_guard);
                return Ok(());
            }
        }
    } else {
        None
    };

    let session = match backend.start_turn(&chat_req, &owner_id, max_output, Arc::clone(&cancel)) {
        Ok(sess) => sess,
        Err(err) => {
            cancel.store(true, Ordering::Relaxed);
            let msg = format!("failed to start turn: {err}");
            if is_streaming {
                return write_sse_start_error(
                    &mut stream, active_guard, endpoint == PostEndpoint::Responses, &msg, wt,
                );
            }
            drop(active_guard);
            return write_json_error(
                &mut stream, 503, "Service Unavailable", "server_error", &msg, cors, wt,
            );
        }
    };
    let turn = ActiveTurnGuard::new(session);

    let model_name = chat_req.model.as_deref().unwrap_or(&cfg.default_model).to_string();
    let response_id = match endpoint {
        PostEndpoint::ChatCompletions => format!("chatcmpl-accord-{req_num}"),
        PostEndpoint::Responses => format!("resp_accord_{req_num}"),
    };
    let params = StreamParams {
        req_num,
        response_id: &response_id,
        created: unix_timestamp_secs(),
        model_name: &model_name,
        prompt_tokens,
        max_output,
        write_timeout: wt,
        keepalive_interval: cfg.sse_keepalive_interval,
        include_usage: chat_req.include_usage(),
        stop_sequences: chat_req.stop_sequences(),
        parse_tools: chat_req.has_active_tools(),
        cors_origin: cors,
    };

    match (endpoint, sse_last_write) {
        (PostEndpoint::ChatCompletions, Some(last_write)) => {
            serve_sse_stream(&mut stream, active_guard, turn, &cancel, last_write, params)
        }
        (PostEndpoint::ChatCompletions, None) => {
            serve_buffered_completion(&mut stream, active_guard, turn, &cancel, params)
        }
        (PostEndpoint::Responses, Some(last_write)) => {
            serve_responses_sse(&mut stream, active_guard, turn, &cancel, last_write, params)
        }
        (PostEndpoint::Responses, None) => {
            serve_responses_buffered(&mut stream, active_guard, turn, &cancel, params)
        }
    }
}

fn parse_post_body(
    endpoint: PostEndpoint,
    body: &[u8],
) -> std::result::Result<(ChatCompletionRequest, bool), String> {
    match endpoint {
        PostEndpoint::ChatCompletions => {
            let parsed: ChatCompletionRequest =
                serde_json::from_slice(body).map_err(|err| format!("invalid JSON body: {err}"))?;
            let streaming = parsed.stream.unwrap_or(false);
            Ok((parsed, streaming))
        }
        PostEndpoint::Responses => {
            let parsed: ResponsesRequest =
                serde_json::from_slice(body).map_err(|err| format!("invalid JSON body: {err}"))?;
            let streaming = parsed.is_streaming();
            let chat_req = parsed.into_chat_request().map_err(|err| err.to_string())?;
            Ok((chat_req, streaming))
        }
    }
}

fn resolve_cors_origin(is_unauth_loopback: bool, origin: Option<&str>) -> Option<String> {
    let cleaned = origin
        .map(str::trim)
        .filter(|o| !o.is_empty() && is_safe_header_val(o));
    if is_unauth_loopback {
        cleaned.map(str::to_string)
    } else {
        Some(cleaned.unwrap_or("*").to_string())
    }
}

fn is_safe_header_val(s: &str) -> bool {
    s.is_ascii() && !s.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0)
}

fn write_head_parse_error(stream: &mut TcpStream, err: HttpParseError, wt: Duration) -> Result<()> {
    let (status, reason, err_type, msg) = match err {
        HttpParseError::BadRequest(m) => (400, "Bad Request", "invalid_request_error", m),
        HttpParseError::HeadersTooLarge => (
            431, "Request Header Fields Too Large", "invalid_request_error",
            "HTTP headers exceed max_header_bytes",
        ),
        HttpParseError::PayloadTooLarge => (
            413, "Payload Too Large", "invalid_request_error",
            "HTTP request body exceeds max_body_bytes",
        ),
        HttpParseError::Timeout => (
            408, "Request Timeout", "invalid_request_error", "timed out reading HTTP request",
        ),
        HttpParseError::SocketError(m) => (500, "Internal Server Error", "server_error", m),
        HttpParseError::NotImplemented(m) => (501, "Not Implemented", "invalid_request_error", m),
        HttpParseError::VersionNotSupported => (
            505, "HTTP Version Not Supported", "invalid_request_error",
            "only HTTP/1.0 and HTTP/1.1 are supported",
        ),
    };
    write_json_error(stream, status, reason, err_type, msg, None, wt)
}

fn write_body_parse_error(
    stream: &mut TcpStream,
    err: HttpParseError,
    cors: Option<&str>,
    wt: Duration,
) -> Result<()> {
    let (status, reason, err_type, msg) = match err {
        HttpParseError::PayloadTooLarge => (
            413, "Payload Too Large", "invalid_request_error",
            "HTTP request body exceeds max_body_bytes",
        ),
        HttpParseError::Timeout => (
            408, "Request Timeout", "invalid_request_error", "timed out reading HTTP request body",
        ),
        HttpParseError::SocketError(m) => (500, "Internal Server Error", "server_error", m),
        HttpParseError::BadRequest(m) => (400, "Bad Request", "invalid_request_error", m),
        _ => (400, "Bad Request", "invalid_request_error", "failed to read request body"),
    };
    write_json_error(stream, status, reason, err_type, msg, cors, wt)
}

fn is_loopback_host_header(host: &str) -> bool {
    let h = host.trim();
    if !h.is_ascii() {
        return false;
    }
    if h.starts_with('[') {
        return h.eq_ignore_ascii_case("[::1]")
            || h.strip_prefix("[::1]:")
                .is_some_and(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) && p.parse::<u16>().is_ok());
    }
    let host_only = match h.rsplit_once(':') {
        Some((name, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok() => name,
        None => h,
        _ => return false,
    };
    host_only.eq_ignore_ascii_case("localhost") || host_only == "127.0.0.1"
}

fn is_loopback_origin_header(origin: &str) -> bool {
    let o = origin.trim();
    if !o.is_ascii() {
        return false;
    }
    let rest = if o.len() >= 7 && o[..7].eq_ignore_ascii_case("http://") {
        &o[7..]
    } else if o.len() >= 8 && o[..8].eq_ignore_ascii_case("https://") {
        &o[8..]
    } else {
        return false;
    };
    for allowed in ["localhost", "127.0.0.1", "[::1]"] {
        if rest.len() >= allowed.len() && rest[..allowed.len()].eq_ignore_ascii_case(allowed) {
            let tail = &rest[allowed.len()..];
            if let Some(after_colon) = tail.strip_prefix(':') {
                let port = after_colon.split('/').next().unwrap_or("");
                return !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) && port.parse::<u16>().is_ok();
            }
            return tail.is_empty() || tail.starts_with('/');
        }
    }
    false
}

fn write_unauthorized(stream: &mut TcpStream, cors_origin: Option<&str>, wt: Duration) -> Result<()> {
    let body = serde_json::json!({
        "error": { "message": "missing or invalid Bearer token", "type": "authentication_error" }
    });
    write_json_response(stream, 401, "Unauthorized", &body, &[("WWW-Authenticate", "Bearer")], cors_origin, wt)
}

fn write_html_response(stream: &mut TcpStream, html: &str, wt: Duration) -> Result<()> {
    let bytes = html.as_bytes();
    let head = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nX-Frame-Options: DENY\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\nContent-Security-Policy: frame-ancestors 'none'\r\nConnection: close\r\n\r\n",
        bytes.len()
    );
    let deadline = Instant::now() + wt;
    write_all_with_deadline(stream, head.as_bytes(), deadline)?;
    write_all_with_deadline(stream, bytes, deadline)?;
    let _ = stream.shutdown(std::net::Shutdown::Write);
    Ok(())
}

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
