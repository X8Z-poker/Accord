//! SSE/buffered responders for Chat & Responses APIs and shared HTTP response writers.
//!
//! Inputs:
//! - Started `CompletionSession` wrapped in `ActiveTurnGuard`, client `TcpStream`, and `StreamParams`.
//!
//! Outputs & invariants:
//! - Emits terminal `finish_reason` / `[DONE]` / `response.completed` ONLY after `FinalizeTurn` succeeds.
//! - Drops `ActiveTurnGuard` then `ActiveGuard` strictly before writing terminal response bytes or FIN.

use super::output_parser::{OutputEvent, ParsedToolCall, StreamOutputParser};
use super::parser::{is_peer_broken, write_all_with_configured_timeout, write_all_with_deadline};
use super::responses::{ResponsesSseEmitter, build_responses_buffered_json};
use super::sse_format::{ChatSseFormat, ResponsesSseFormat, SseFormat};
use super::{ActiveGuard, ActiveTurnGuard, TurnStep};
use anyhow::Result;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const SSE_KEEPALIVE: &[u8] = b": keep-alive\n\n";
const PEER_CHECK_INTERVAL: Duration = Duration::from_millis(50);

pub(super) struct StreamParams<'a> {
    pub(super) req_num: u64,
    pub(super) response_id: &'a str,
    pub(super) created: u64,
    pub(super) model_name: &'a str,
    pub(super) prompt_tokens: usize,
    pub(super) max_output: usize,
    pub(super) write_timeout: Duration,
    pub(super) keepalive_interval: Duration,
    pub(super) include_usage: bool,
    pub(super) stop_sequences: Vec<String>,
    pub(super) parse_tools: bool,
    pub(super) cors_origin: Option<&'a str>,
}

struct CollectedTurn {
    finish_reason: String,
    reasoning: String,
    content: String,
    tool_calls: Vec<ParsedToolCall>,
    completion_tokens: usize,
}

fn resolve_finish_reason(raw: String, parser: &StreamOutputParser) -> String {
    if raw == "length" {
        raw
    } else if parser.had_tool_calls() {
        "tool_calls".to_string()
    } else if parser.matched_stop() {
        "stop".to_string()
    } else {
        raw
    }
}

fn write_sse_bytes(stream: &mut TcpStream, data: &[u8], wt: Duration, last_write: &mut Instant, cancel: &AtomicBool) -> bool {
    if write_all_with_configured_timeout(stream, data, wt).is_err() {
        cancel.store(true, Ordering::Relaxed);
        return false;
    }
    *last_write = Instant::now();
    true
}

fn maybe_keepalive(stream: &mut TcpStream, params: &StreamParams<'_>, last_write: &mut Instant, cancel: &AtomicBool) -> bool {
    last_write.elapsed() < params.keepalive_interval
        || write_sse_bytes(stream, SSE_KEEPALIVE, params.write_timeout, last_write, cancel)
}

fn check_peer_throttled(stream: &TcpStream, first: &mut bool, last_check: &mut Instant) -> bool {
    if !*first && last_check.elapsed() < PEER_CHECK_INTERVAL {
        return false;
    }
    *first = false;
    *last_check = Instant::now();
    is_peer_broken(stream).unwrap_or(true)
}

fn run_sse_turn(
    stream: &mut TcpStream,
    active_guard: ActiveGuard,
    mut turn: ActiveTurnGuard,
    cancel: &AtomicBool,
    mut last_write: Instant,
    params: StreamParams<'_>,
    fmt: &mut impl SseFormat,
) -> Result<()> {
    let _ = stream.set_write_timeout(Some(params.write_timeout.max(Duration::from_millis(1))));
    let mut last_peer_check = last_write;
    let mut first_peer_check = true;
    for frame in fmt.init_frames() {
        if !write_sse_bytes(stream, frame.as_bytes(), params.write_timeout, &mut last_write, cancel) {
            return Ok(());
        }
    }

    let mut parser = StreamOutputParser::new_with_initial_reasoning(
        params.req_num,
        params.stop_sequences.clone(),
        params.parse_tools,
        turn.session().initial_reasoning_close_tag(),
    );
    let mut events: Vec<OutputEvent> = Vec::with_capacity(4);
    let mut sse_buf: Vec<u8> = Vec::with_capacity(512);
    let (mut generated, mut stop_hit) = (0usize, false);

    let raw_finish = loop {
        if turn.session().generated_tokens().unwrap_or(generated) >= params.max_output {
            break "length".to_string();
        }
        if check_peer_throttled(stream, &mut first_peer_check, &mut last_peer_check) {
            cancel.store(true, Ordering::Relaxed);
            return Ok(());
        }
        if !maybe_keepalive(stream, &params, &mut last_write, cancel) {
            return Ok(());
        }
        match turn.session_mut().next_step(cancel) {
            Ok(TurnStep::KeepAlive) => {
                if !write_sse_bytes(stream, SSE_KEEPALIVE, params.write_timeout, &mut last_write, cancel) {
                    return Ok(());
                }
            }
            Ok(TurnStep::Token(text)) => {
                generated += 1;
                let mut wrote = false;
                events.clear();
                parser.push_into(&text, &mut events);
                for ev in &events {
                    if matches!(ev, OutputEvent::StopMatched) {
                        stop_hit = true;
                        break;
                    }
                    if fmt.write_event_bytes(ev, &mut sse_buf) {
                        if !write_sse_bytes(stream, &sse_buf, params.write_timeout, &mut last_write, cancel) {
                            return Ok(());
                        }
                        last_peer_check = last_write;
                        wrote = true;
                    }
                }
                if stop_hit {
                    break "stop".to_string();
                }
                if !wrote && !maybe_keepalive(stream, &params, &mut last_write, cancel) {
                    return Ok(());
                }
            }
            Ok(TurnStep::Finished { finish_reason }) => break finish_reason,
            Err(err) => {
                cancel.store(true, Ordering::Relaxed);
                let frame = fmt.error_frame("stream_error", &err.to_string());
                drop(turn);
                drop(active_guard);
                let _ = write_all_with_deadline(stream, frame.as_bytes(), Instant::now() + params.write_timeout);
                return Ok(());
            }
        }
    };

    if !stop_hit {
        for ev in parser.finish() {
            if !matches!(ev, OutputEvent::StopMatched) && fmt.write_event_bytes(&ev, &mut sse_buf) {
                if !write_sse_bytes(stream, &sse_buf, params.write_timeout, &mut last_write, cancel) {
                    return Ok(());
                }
            }
        }
    }

    // Emit terminal `finish_reason` / `[DONE]` / `response.completed` ONLY after `FinalizeTurn` succeeds!
    if let Err(err) = turn.finalize() {
        cancel.store(true, Ordering::Relaxed);
        let frame = fmt.error_frame("finalize_error", &format!("FinalizeTurn failed: {err}"));
        drop(turn);
        drop(active_guard);
        let _ = write_all_with_deadline(stream, frame.as_bytes(), Instant::now() + params.write_timeout);
        return Ok(());
    }

    let finish_reason = resolve_finish_reason(raw_finish, &parser);
    let completion_tokens = turn.session().generated_tokens().unwrap_or(generated);
    let tail: String = fmt.done_frames(&finish_reason, params.prompt_tokens, completion_tokens).concat();
    drop(turn);
    drop(active_guard);
    write_all_with_deadline(stream, tail.as_bytes(), Instant::now() + params.write_timeout)
}

pub(super) fn serve_sse_stream(
    stream: &mut TcpStream, active_guard: ActiveGuard, turn: ActiveTurnGuard,
    cancel: &AtomicBool, last_write: Instant, params: StreamParams<'_>,
) -> Result<()> {
    let mut fmt = ChatSseFormat {
        id: params.response_id, created: params.created,
        model: params.model_name, include_usage: params.include_usage,
    };
    run_sse_turn(stream, active_guard, turn, cancel, last_write, params, &mut fmt)
}

pub(super) fn serve_responses_sse(
    stream: &mut TcpStream, active_guard: ActiveGuard, turn: ActiveTurnGuard,
    cancel: &AtomicBool, last_write: Instant, params: StreamParams<'_>,
) -> Result<()> {
    let mut fmt = ResponsesSseFormat(ResponsesSseEmitter::new(
        params.response_id, params.created, params.model_name,
    ));
    run_sse_turn(stream, active_guard, turn, cancel, last_write, params, &mut fmt)
}

fn push_buffered_event(
    ev: OutputEvent, reasoning: &mut String, content: &mut String, tool_calls: &mut Vec<ParsedToolCall>,
) -> bool {
    match ev {
        OutputEvent::Reasoning(r) => reasoning.push_str(&r),
        OutputEvent::Content(c) => content.push_str(&c),
        OutputEvent::ToolCall(tc) => tool_calls.push(tc),
        OutputEvent::StopMatched => return true,
    }
    false
}

fn collect_buffered_turn(
    stream: &mut TcpStream,
    active_guard: ActiveGuard,
    mut turn: ActiveTurnGuard,
    cancel: &AtomicBool,
    params: &StreamParams<'_>,
) -> Result<Option<CollectedTurn>> {
    let mut parser = StreamOutputParser::new_with_initial_reasoning(
        params.req_num,
        params.stop_sequences.clone(),
        params.parse_tools,
        turn.session().initial_reasoning_close_tag(),
    );
    let mut events: Vec<OutputEvent> = Vec::with_capacity(4);
    let (mut reasoning, mut content, mut tool_calls) = (String::new(), String::new(), Vec::new());
    let (mut generated, mut stop_hit) = (0usize, false);
    let mut last_peer_check = Instant::now();
    let mut first_peer_check = true;

    let raw_finish = loop {
        if turn.session().generated_tokens().unwrap_or(generated) >= params.max_output {
            break "length".to_string();
        }
        if check_peer_throttled(stream, &mut first_peer_check, &mut last_peer_check) {
            cancel.store(true, Ordering::Relaxed);
            return Ok(None);
        }
        match turn.session_mut().next_step(cancel) {
            Ok(TurnStep::KeepAlive) => continue,
            Ok(TurnStep::Token(tok)) => {
                generated += 1;
                events.clear();
                parser.push_into(&tok, &mut events);
                for ev in events.drain(..) {
                    if push_buffered_event(ev, &mut reasoning, &mut content, &mut tool_calls) {
                        stop_hit = true;
                        break;
                    }
                }
                if stop_hit {
                    break "stop".to_string();
                }
            }
            Ok(TurnStep::Finished { finish_reason }) => break finish_reason,
            Err(err) => {
                cancel.store(true, Ordering::Relaxed);
                drop(turn);
                drop(active_guard);
                write_json_error(
                    stream, 502, "Bad Gateway", "server_error",
                    &format!("generation failed: {err}"), params.cors_origin, params.write_timeout,
                )?;
                return Ok(None);
            }
        }
    };

    if !stop_hit {
        for ev in parser.finish() {
            let _ = push_buffered_event(ev, &mut reasoning, &mut content, &mut tool_calls);
        }
    }

    if let Err(err) = turn.finalize() {
        cancel.store(true, Ordering::Relaxed);
        drop(turn);
        drop(active_guard);
        write_json_error(
            stream, 502, "Bad Gateway", "server_error",
            &format!("FinalizeTurn failed: {err}"), params.cors_origin, params.write_timeout,
        )?;
        return Ok(None);
    }

    let completion_tokens = turn.session().generated_tokens().unwrap_or(generated);
    drop(turn);
    drop(active_guard);

    Ok(Some(CollectedTurn {
        finish_reason: resolve_finish_reason(raw_finish, &parser),
        reasoning,
        content,
        tool_calls,
        completion_tokens,
    }))
}

pub(super) fn serve_buffered_completion(
    stream: &mut TcpStream, active_guard: ActiveGuard, turn: ActiveTurnGuard,
    cancel: &AtomicBool, params: StreamParams<'_>,
) -> Result<()> {
    let Some(done) = collect_buffered_turn(stream, active_guard, turn, cancel, &params)? else {
        return Ok(());
    };
    let mut msg = serde_json::Map::new();
    msg.insert("role".into(), serde_json::Value::String("assistant".into()));
    if done.tool_calls.is_empty() || !done.content.is_empty() {
        msg.insert("content".into(), serde_json::Value::String(done.content));
    } else {
        msg.insert("content".into(), serde_json::Value::Null);
    }
    if !done.reasoning.is_empty() {
        msg.insert("reasoning_content".into(), serde_json::Value::String(done.reasoning));
    }
    if !done.tool_calls.is_empty() {
        let tcs: Vec<serde_json::Value> = done
            .tool_calls
            .into_iter()
            .map(|tc| serde_json::json!({
                "id": tc.id, "type": "function",
                "function": { "name": tc.name, "arguments": tc.arguments }
            }))
            .collect();
        msg.insert("tool_calls".into(), serde_json::Value::Array(tcs));
    }
    let payload = serde_json::json!({
        "id": params.response_id, "object": "chat.completion",
        "created": params.created, "model": params.model_name,
        "choices": [{ "index": 0, "message": serde_json::Value::Object(msg), "finish_reason": done.finish_reason }],
        "usage": {
            "prompt_tokens": params.prompt_tokens,
            "completion_tokens": done.completion_tokens,
            "total_tokens": params.prompt_tokens.saturating_add(done.completion_tokens)
        }
    });
    write_json_response(stream, 200, "OK", &payload, &[], params.cors_origin, params.write_timeout)
}

pub(super) fn serve_responses_buffered(
    stream: &mut TcpStream, active_guard: ActiveGuard, turn: ActiveTurnGuard,
    cancel: &AtomicBool, params: StreamParams<'_>,
) -> Result<()> {
    let Some(done) = collect_buffered_turn(stream, active_guard, turn, cancel, &params)? else {
        return Ok(());
    };
    let payload = build_responses_buffered_json(
        params.response_id, params.created, params.model_name, &done.finish_reason,
        &done.reasoning, &done.content, &done.tool_calls, params.prompt_tokens, done.completion_tokens,
    );
    write_json_response(stream, 200, "OK", &payload, &[], params.cors_origin, params.write_timeout)
}

fn append_cors_headers(head: &mut String, cors_origin: Option<&str>) {
    if let Some(origin) = cors_origin {
        head.push_str("Access-Control-Allow-Origin: ");
        head.push_str(origin);
        head.push_str("\r\n");
        if origin != "*" {
            head.push_str("Vary: Origin\r\n");
        }
    }
}

/// Flush `HTTP/1.1 200 OK` SSE headers plus an initial keep-alive comment so reverse proxies
/// and clients do not hit idle header timeouts during synchronous prompt prefill.
pub(super) fn begin_sse_response(
    stream: &mut TcpStream, cors_origin: Option<&str>, wt: Duration,
) -> Result<Instant> {
    let mut head = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\n",
    );
    append_cors_headers(&mut head, cors_origin);
    head.push_str("Connection: close\r\n\r\n: keep-alive\n\n");
    write_all_with_deadline(stream, head.as_bytes(), Instant::now() + wt)?;
    Ok(Instant::now())
}

/// Emit a terminal SSE `event: error` frame (without `[DONE]`, preserving the invariant that
/// `[DONE]` is emitted only after `FinalizeTurn` succeeds) after dropping `active_guard`.
pub(super) fn write_sse_start_error(
    stream: &mut TcpStream, active_guard: ActiveGuard, is_responses: bool, msg: &str, wt: Duration,
) -> Result<()> {
    let frame = if is_responses {
        ResponsesSseEmitter::new("", 0, "").emit_error("server_error", msg)
    } else {
        ChatSseFormat { id: "", created: 0, model: "", include_usage: false }
            .error_frame("server_error", msg)
    };
    drop(active_guard);
    let _ = write_all_with_deadline(stream, frame.as_bytes(), Instant::now() + wt);
    Ok(())
}

pub(super) fn write_no_content_cors(
    stream: &mut TcpStream, cors_origin: Option<&str>, allow_headers: &str, wt: Duration,
) -> Result<()> {
    let mut head = String::from("HTTP/1.1 204 No Content\r\n");
    append_cors_headers(&mut head, cors_origin);
    head.push_str("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: ");
    head.push_str(allow_headers);
    head.push_str("\r\nAccess-Control-Max-Age: 600\r\nConnection: close\r\n\r\n");
    write_all_with_deadline(stream, head.as_bytes(), Instant::now() + wt)?;
    let _ = stream.shutdown(std::net::Shutdown::Write);
    Ok(())
}

pub(super) fn write_json_error(
    stream: &mut TcpStream, status: u16, reason: &str, err_type: &str, msg: &str,
    cors_origin: Option<&str>, wt: Duration,
) -> Result<()> {
    write_json_error_with_code(stream, status, reason, err_type, None, msg, cors_origin, wt)
}

pub(super) fn write_json_error_with_code(
    stream: &mut TcpStream, status: u16, reason: &str, err_type: &str, code: Option<&str>,
    msg: &str, cors_origin: Option<&str>, wt: Duration,
) -> Result<()> {
    let mut err_obj = serde_json::Map::new();
    err_obj.insert("message".into(), serde_json::Value::String(msg.to_string()));
    err_obj.insert("type".into(), serde_json::Value::String(err_type.to_string()));
    if let Some(c) = code {
        err_obj.insert("code".into(), serde_json::Value::String(c.to_string()));
    }
    let payload = serde_json::Value::Object(
        [("error".to_string(), serde_json::Value::Object(err_obj))].into_iter().collect(),
    );
    write_json_response(stream, status, reason, &payload, &[], cors_origin, wt)
}

pub(super) fn write_json_response(
    stream: &mut TcpStream, status: u16, reason: &str, body: &serde_json::Value,
    extra_headers: &[(&str, &str)], cors_origin: Option<&str>, wt: Duration,
) -> Result<()> {
    let bytes = serde_json::to_vec(body)?;
    let mut head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
        bytes.len()
    );
    append_cors_headers(&mut head, cors_origin);
    for (k, v) in extra_headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let deadline = Instant::now() + wt;
    write_all_with_deadline(stream, head.as_bytes(), deadline)?;
    write_all_with_deadline(stream, &bytes, deadline)?;
    let _ = stream.shutdown(std::net::Shutdown::Write);
    Ok(())
}
