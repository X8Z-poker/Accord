//! End-to-end HTTP/1.1 and SSE compatibility tests for the OpenAI gateway.
//!
//! Exercises `GatewayServer` over real loopback TCP sockets covering:
//! - `/v1/chat/completions` input normalization, reasoning extraction, tools, stop sequences,
//!   sampling passthrough, `stream_options.include_usage`, and SSE keep-alive comments.
//! - HTTP transport framing (`Transfer-Encoding: chunked`, 413/400/501), CORS `OPTIONS`
//!   preflight, loopback origin protection, and local dummy Bearer acceptance.
//! - `/v1/responses` buffered, streaming, tool-call, `max_output_tokens`, and rejection flows.

use super::openai_types::render_leader_messages;
use super::{
    ChatCompletionRequest, CompletionBackend, CompletionSession, GatewayConfig, GatewayServer,
    TurnStep,
};
use crate::secrets::{ApiKeyEntry, SecretString};
use anyhow::Result;
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

fn read_http_response(stream: TcpStream) -> (String, String) {
    let mut reader = BufReader::new(stream);
    let mut head = String::new();
    let mut content_length: Option<usize> = None;
    let mut is_sse = false;
    let mut is_no_content = false;

    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .expect("read HTTP response header line");
        assert!(n > 0, "unexpected EOF while reading response headers: {head:?}");
        if head.is_empty() && line.contains(" 204 ") {
            is_no_content = true;
        }
        if line == "\r\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                content_length = Some(val.parse().expect("valid Content-Length"));
            } else if key.eq_ignore_ascii_case("content-type")
                && val.to_ascii_lowercase().starts_with("text/event-stream")
            {
                is_sse = true;
            }
        }
        head.push_str(&line);
    }

    let body = if is_sse {
        let mut s = String::new();
        reader.read_to_string(&mut s).expect("read SSE stream");
        s
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf).expect("read exact body");
        String::from_utf8(buf).expect("UTF-8 body")
    } else if is_no_content {
        String::new()
    } else {
        let mut s = String::new();
        let _ = reader.read_to_string(&mut s);
        s
    };
    (head, body)
}

fn send_raw_http(addr: SocketAddr, raw: &str) -> (String, String) {
    let mut stream = TcpStream::connect(addr).expect("connect gateway");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let _ = stream.write_all(raw.as_bytes());
    let _ = stream.flush();
    read_http_response(stream)
}

fn post_json(addr: SocketAddr, path: &str, body: &Value, extra_headers: &str) -> (String, String) {
    let serialized = serde_json::to_string(body).unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{extra_headers}Content-Length: {}\r\n\r\n{}",
        serialized.len(),
        serialized
    );
    send_raw_http(addr, &req)
}

fn header_value(head: &str, name: &str) -> Option<String> {
    for line in head.lines().skip(1) {
        if let Some((k, v)) = line.split_once(':')
            && k.trim().eq_ignore_ascii_case(name)
        {
            return Some(v.trim().to_string());
        }
    }
    None
}

fn key_entry(owner: &str, tok: &str) -> ApiKeyEntry {
    ApiKeyEntry::from_secret(owner.to_string(), SecretString::new(tok.to_string()).unwrap())
}

#[derive(Clone)]
struct RecordingBackend {
    steps: Vec<TurnStep>,
    captured_requests: Arc<Mutex<Vec<ChatCompletionRequest>>>,
    captured_max_output: Arc<Mutex<Vec<usize>>>,
}

impl RecordingBackend {
    fn from_tokens(tokens: &[&str]) -> Self {
        let mut steps: Vec<TurnStep> = tokens
            .iter()
            .map(|t| TurnStep::Token((*t).to_string()))
            .collect();
        steps.push(TurnStep::Finished {
            finish_reason: "stop".to_string(),
        });
        Self {
            steps,
            captured_requests: Arc::new(Mutex::new(Vec::new())),
            captured_max_output: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn from_steps(steps: Vec<TurnStep>) -> Self {
        Self {
            steps,
            captured_requests: Arc::new(Mutex::new(Vec::new())),
            captured_max_output: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

struct RecordingSession {
    steps: Vec<TurnStep>,
    idx: usize,
}

impl CompletionSession for RecordingSession {
    fn next_step(&mut self, _cancel: &AtomicBool) -> Result<TurnStep> {
        if self.idx < self.steps.len() {
            let step = self.steps[self.idx].clone();
            self.idx += 1;
            return Ok(step);
        }
        Ok(TurnStep::Finished {
            finish_reason: "stop".to_string(),
        })
    }

    fn finalize_turn(&mut self) -> Result<()> {
        Ok(())
    }
}

impl CompletionBackend for RecordingBackend {
    fn count_prompt_tokens(&self, req: &ChatCompletionRequest) -> Result<usize> {
        let words: usize = req
            .messages
            .iter()
            .map(|m| m.content.split_whitespace().count().max(1))
            .sum();
        Ok(words.max(1))
    }

    fn start_turn(
        &self,
        req: &ChatCompletionRequest,
        _owner_id: &str,
        max_output_tokens: usize,
        _cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn CompletionSession>> {
        self.captured_requests.lock().unwrap().push(req.clone());
        self.captured_max_output
            .lock()
            .unwrap()
            .push(max_output_tokens);
        Ok(Box::new(RecordingSession {
            steps: self.steps.clone(),
            idx: 0,
        }))
    }
}

fn spawn_gateway(
    cfg: GatewayConfig,
    backend: Arc<dyn CompletionBackend>,
) -> (SocketAddr, Arc<AtomicBool>, thread::JoinHandle<()>) {
    let srv = GatewayServer::bind(cfg, backend).expect("bind test gateway");
    let addr = srv.local_addr();
    let shutdown = srv.shutdown_flag();
    let handle = thread::spawn(move || {
        let _ = srv.serve_until_shutdown();
    });
    (addr, shutdown, handle)
}

fn default_loopback_cfg() -> GatewayConfig {
    GatewayConfig {
        bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        ..GatewayConfig::default()
    }
}

fn parse_chat_sse_chunks(body: &str) -> (Vec<Value>, bool) {
    let mut chunks = Vec::new();
    let mut saw_done = false;
    for line in body.lines() {
        if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                saw_done = true;
            } else {
                let parsed: Value = serde_json::from_str(data)
                    .unwrap_or_else(|e| panic!("invalid SSE JSON `{data}`: {e}"));
                chunks.push(parsed);
            }
        }
    }
    (chunks, saw_done)
}

fn parse_named_sse_events(body: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut current_event: Option<String> = None;
    for line in body.lines() {
        if let Some(ev) = line.strip_prefix("event: ") {
            current_event = Some(ev.trim().to_string());
        } else if let Some(data) = line.strip_prefix("data: ") {
            if data == "[DONE]" {
                continue;
            }
            let ev_name = current_event.take().unwrap_or_default();
            let parsed: Value = serde_json::from_str(data)
                .unwrap_or_else(|e| panic!("invalid Responses SSE JSON `{data}`: {e}"));
            out.push((ev_name, parsed));
        }
    }
    out
}

#[test]
fn chat_accepts_array_content_null_developer_role_and_unknown_openai_fields() {
    let backend = Arc::new(RecordingBackend::from_tokens(&["ok"]));
    let (addr, shutdown, handle) = spawn_gateway(default_loopback_cfg(), backend.clone());

    let req_body = json!({
        "model": "accord-test",
        "messages": [
            { "role": "developer", "content": null },
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": "hello" },
                    { "type": "input_text", "text": " world" }
                ]
            }
        ],
        "store": true,
        "metadata": { "trace": "t1" },
        "parallel_tool_calls": true,
        "reasoning_effort": "medium",
        "stream": false
    });

    let (head, body) = post_json(addr, "/v1/chat/completions", &req_body, "");
    assert!(head.starts_with("HTTP/1.1 200 OK"), "head={head} body={body}");

    let captured = backend.captured_requests.lock().unwrap();
    assert_eq!(captured.len(), 1);
    let req = &captured[0];
    assert_eq!(req.messages.len(), 2);
    assert_eq!(req.messages[0].role, "developer");
    assert_eq!(req.messages[0].content, "");
    assert_eq!(req.messages[1].role, "user");
    assert_eq!(req.messages[1].content, "hello world");
    assert_eq!(req.reasoning_effort.as_deref(), Some("medium"));

    let leader_msgs = render_leader_messages(req);
    assert!(
        leader_msgs.iter().any(|m| m.content.contains("hello world")),
        "leader_msgs={leader_msgs:?}"
    );

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn chat_accepts_historical_reasoning_and_extracts_split_think_tags_buffered_and_streaming() {
    let backend = Arc::new(RecordingBackend::from_tokens(&[
        "<thi",
        "nk>plan ",
        "step</th",
        "ink>Final ",
        "answer",
    ]));
    let (addr, shutdown, handle) = spawn_gateway(default_loopback_cfg(), backend.clone());

    let base_messages = json!([
        { "role": "user", "content": "q1" },
        {
            "role": "assistant",
            "content": "a1",
            "reasoning_content": "prior chain of thought"
        },
        {
            "role": "assistant",
            "content": "a2",
            "reasoning": "legacy reasoning field"
        },
        { "role": "user", "content": "q2" }
    ]);

    // Buffered mode.
    let (head_buf, body_buf) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({ "messages": base_messages, "stream": false }),
        "",
    );
    assert!(
        head_buf.starts_with("HTTP/1.1 200 OK"),
        "head={head_buf} body={body_buf}"
    );
    let v: Value = serde_json::from_str(&body_buf).unwrap();
    assert_eq!(v["choices"][0]["message"]["reasoning_content"], "plan step");
    assert_eq!(v["choices"][0]["message"]["content"], "Final answer");

    // Verify historical reasoning fields were accepted cleanly on input.
    {
        let captured = backend.captured_requests.lock().unwrap();
        assert_eq!(
            captured[0].messages[1].reasoning_content.as_deref(),
            Some("prior chain of thought")
        );
        assert_eq!(
            captured[0].messages[2].reasoning.as_deref(),
            Some("legacy reasoning field")
        );
    }

    // Streaming mode.
    let (head_sse, body_sse) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({ "messages": base_messages, "stream": true }),
        "",
    );
    assert!(head_sse.starts_with("HTTP/1.1 200 OK"), "head={head_sse}");
    let (chunks, saw_done) = parse_chat_sse_chunks(&body_sse);
    assert!(saw_done, "missing [DONE] in SSE body: {body_sse}");
    let mut reasoning_acc = String::new();
    let mut content_acc = String::new();
    for chunk in &chunks {
        if let Some(delta) = chunk["choices"][0].get("delta") {
            if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                reasoning_acc.push_str(r);
            }
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                content_acc.push_str(c);
            }
        }
    }
    assert_eq!(reasoning_acc, "plan step");
    assert_eq!(content_acc, "Final answer");

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn chat_tools_buffered_streaming_and_multi_turn_tool_role_round_trip() {
    let backend = Arc::new(RecordingBackend::from_tokens(&[
        "<tool_call>",
        r#"{"name":"get_weather","arguments":{"city":"Tokyo"}}"#,
        "</tool_call>",
        "<tool_call>",
        r#"{"name":"get_time","arguments":{"tz":"UTC"}}"#,
        "</tool_call>",
    ]));
    let (addr, shutdown, handle) = spawn_gateway(default_loopback_cfg(), backend.clone());

    let tools = json!([
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Fetch weather by city",
                "parameters": {
                    "type": "object",
                    "properties": { "city": { "type": "string" } }
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Fetch time by timezone",
                "parameters": {
                    "type": "object",
                    "properties": { "tz": { "type": "string" } }
                }
            }
        }
    ]);

    // 1. Buffered tool_calls.
    let (head_buf, body_buf) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{ "role": "user", "content": "weather and time?" }],
            "tools": tools,
            "stream": false
        }),
        "",
    );
    assert!(
        head_buf.starts_with("HTTP/1.1 200 OK"),
        "head={head_buf} body={body_buf}"
    );
    let v: Value = serde_json::from_str(&body_buf).unwrap();
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
    let calls = v["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("buffered tool_calls array");
    assert_eq!(calls.len(), 2, "calls={calls:?}");
    let id0 = calls[0]["id"].as_str().expect("id0");
    let id1 = calls[1]["id"].as_str().expect("id1");
    assert!(!id0.is_empty() && !id1.is_empty() && id0 != id1);
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(calls[1]["type"], "function");
    assert_eq!(calls[1]["function"]["name"], "get_time");

    // 2. Streaming delta.tool_calls.
    let (head_sse, body_sse) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{ "role": "user", "content": "weather and time?" }],
            "tools": tools,
            "stream": true
        }),
        "",
    );
    assert!(head_sse.starts_with("HTTP/1.1 200 OK"), "head={head_sse}");
    let (chunks, saw_done) = parse_chat_sse_chunks(&body_sse);
    assert!(saw_done);
    let mut streamed_calls = Vec::new();
    let mut finish_reason = None;
    for chunk in &chunks {
        let choice = &chunk["choices"][0];
        if let Some(arr) = choice["delta"].get("tool_calls").and_then(Value::as_array) {
            streamed_calls.extend(arr.iter().cloned());
        }
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            finish_reason = Some(fr.to_string());
        }
    }
    assert_eq!(finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(streamed_calls.len(), 2, "streamed_calls={streamed_calls:?}");
    assert_eq!(streamed_calls[0]["index"], 0);
    assert_eq!(streamed_calls[1]["index"], 1);
    assert_eq!(streamed_calls[0]["type"], "function");
    assert_eq!(streamed_calls[1]["type"], "function");
    let sid0 = streamed_calls[0]["id"].as_str().unwrap();
    let sid1 = streamed_calls[1]["id"].as_str().unwrap();
    assert!(!sid0.is_empty() && !sid1.is_empty() && sid0 != sid1);
    assert_eq!(streamed_calls[0]["function"]["name"], "get_weather");
    assert_eq!(streamed_calls[1]["function"]["name"], "get_time");

    // 3. Multi-turn `role: "tool"` round-trip into `render_leader_messages`.
    let followup_req: ChatCompletionRequest = serde_json::from_value(json!({
        "messages": [
            { "role": "user", "content": "weather in Tokyo?" },
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {
                        "id": id0,
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"Tokyo\"}"
                        }
                    }
                ]
            },
            {
                "role": "tool",
                "tool_call_id": id0,
                "name": "get_weather",
                "content": "{\"temp_c\":22}"
            }
        ],
        "tools": tools
    }))
    .unwrap();
    let rendered = render_leader_messages(&followup_req);
    let combined: String = rendered
        .iter()
        .map(|m| format!("[{}]{}", m.role, m.content))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(combined.contains("get_weather"), "rendered={combined}");
    assert!(combined.contains("Tokyo"), "rendered={combined}");
    assert!(combined.contains("temp_c"), "rendered={combined}");

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn chat_stop_sequence_cross_token_truncation_and_sampling_passthrough() {
    let backend = Arc::new(RecordingBackend::from_tokens(&[
        "alpha ",
        "beta ST",
        "OP_HERE gamma",
    ]));
    let (addr, shutdown, handle) = spawn_gateway(default_loopback_cfg(), backend.clone());

    let req_buf = json!({
        "messages": [{ "role": "user", "content": "go" }],
        "stop": ["STOP_HERE"],
        "min_p": 0.05,
        "top_k": 40,
        "repeat_penalty": 1.15,
        "stream": false
    });
    let (head_buf, body_buf) = post_json(addr, "/v1/chat/completions", &req_buf, "");
    assert!(
        head_buf.starts_with("HTTP/1.1 200 OK"),
        "head={head_buf} body={body_buf}"
    );
    let v: Value = serde_json::from_str(&body_buf).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "alpha beta ");
    assert_eq!(v["choices"][0]["finish_reason"], "stop");

    {
        let captured = backend.captured_requests.lock().unwrap();
        let req = &captured[0];
        assert!((req.min_p.unwrap() - 0.05).abs() < 1e-6);
        assert_eq!(req.top_k, Some(40));
        assert!((req.effective_repeat_penalty().unwrap() - 1.15).abs() < 1e-6);
    }

    // Streaming stop truncation across token boundary.
    let req_sse = json!({
        "messages": [{ "role": "user", "content": "go" }],
        "stop": "STOP_HERE",
        "stream": true
    });
    let (head_sse, body_sse) = post_json(addr, "/v1/chat/completions", &req_sse, "");
    assert!(head_sse.starts_with("HTTP/1.1 200 OK"), "head={head_sse}");
    let (chunks, saw_done) = parse_chat_sse_chunks(&body_sse);
    assert!(saw_done);
    let text: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(text, "alpha beta ");

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn chat_stream_options_include_usage_emits_separate_empty_choices_usage_chunk() {
    let backend = Arc::new(RecordingBackend::from_tokens(&["hi", " there"]));
    let (addr, shutdown, handle) = spawn_gateway(default_loopback_cfg(), backend);

    let (head, body) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{ "role": "user", "content": "hello world" }],
            "stream": true,
            "stream_options": { "include_usage": true }
        }),
        "",
    );
    assert!(head.starts_with("HTTP/1.1 200 OK"), "head={head}");
    let (chunks, saw_done) = parse_chat_sse_chunks(&body);
    assert!(saw_done, "missing [DONE]: {body}");
    assert!(chunks.len() >= 3, "expected delta + finish + usage chunks: {chunks:?}");

    let usage_chunk = chunks.last().unwrap();
    let finish_chunk = &chunks[chunks.len() - 2];

    assert_eq!(finish_chunk["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        usage_chunk["choices"].as_array().map(Vec::len),
        Some(0),
        "usage chunk must have empty choices array: {usage_chunk}"
    );
    assert!(usage_chunk["usage"]["prompt_tokens"].as_u64().unwrap() >= 1);
    assert_eq!(usage_chunk["usage"]["completion_tokens"], 2);
    assert_eq!(
        usage_chunk["usage"]["total_tokens"].as_u64().unwrap(),
        usage_chunk["usage"]["prompt_tokens"].as_u64().unwrap() + 2
    );

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn cors_preflight_headers_and_loopback_origin_guard() {
    // 1. Authenticated gateway: OPTIONS succeeds with 204 without Authorization header.
    let mut authed_cfg = default_loopback_cfg();
    authed_cfg
        .api_keys
        .push(key_entry("alice", "secret-cors-token"));
    let (authed_addr, authed_shut, authed_handle) = spawn_gateway(
        authed_cfg,
        Arc::new(RecordingBackend::from_tokens(&["ok"])),
    );

    let preflight_req = "OPTIONS /v1/chat/completions HTTP/1.1\r\n\
        Host: localhost\r\n\
        Origin: https://client.example\r\n\
        Access-Control-Request-Method: POST\r\n\
        Access-Control-Request-Headers: authorization, content-type\r\n\r\n";
    let (h_opt, _) = send_raw_http(authed_addr, preflight_req);
    assert!(
        h_opt.starts_with("HTTP/1.1 204"),
        "authed OPTIONS must return 204 without Bearer: {h_opt}"
    );
    assert!(
        header_value(&h_opt, "Access-Control-Allow-Origin").is_some(),
        "missing ACAO header: {h_opt}"
    );
    assert!(
        header_value(&h_opt, "Access-Control-Allow-Methods").is_some(),
        "missing ACAM header: {h_opt}"
    );
    assert!(
        header_value(&h_opt, "Access-Control-Allow-Headers").is_some(),
        "missing ACAH header: {h_opt}"
    );

    let (h_post, _) = post_json(
        authed_addr,
        "/v1/chat/completions",
        &json!({ "messages": [{ "role": "user", "content": "hi" }], "stream": false }),
        "Origin: https://client.example\r\nAuthorization: Bearer secret-cors-token\r\n",
    );
    assert!(h_post.starts_with("HTTP/1.1 200 OK"), "h_post={h_post}");
    assert!(
        header_value(&h_post, "Access-Control-Allow-Origin").is_some(),
        "missing ACAO on POST response: {h_post}"
    );

    authed_shut.store(true, Ordering::SeqCst);
    authed_handle.join().unwrap();

    // 2. Unauthenticated loopback gateway: loopback Origin allowed, external Origin still 403.
    let (unauth_addr, unauth_shut, unauth_handle) = spawn_gateway(
        default_loopback_cfg(),
        Arc::new(RecordingBackend::from_tokens(&["ok"])),
    );

    let local_opt = "OPTIONS /v1/chat/completions HTTP/1.1\r\n\
        Host: localhost\r\n\
        Origin: http://localhost:3000\r\n\
        Access-Control-Request-Method: POST\r\n\r\n";
    let (h_local_opt, _) = send_raw_http(unauth_addr, local_opt);
    assert!(
        h_local_opt.starts_with("HTTP/1.1 204"),
        "loopback OPTIONS should return 204: {h_local_opt}"
    );
    assert_eq!(
        header_value(&h_local_opt, "Access-Control-Allow-Origin").as_deref(),
        Some("http://localhost:3000")
    );

    let evil_opt = "OPTIONS /v1/chat/completions HTTP/1.1\r\n\
        Host: localhost\r\n\
        Origin: https://evil.example\r\n\
        Access-Control-Request-Method: POST\r\n\r\n";
    let (h_evil_opt, _) = send_raw_http(unauth_addr, evil_opt);
    assert!(
        h_evil_opt.starts_with("HTTP/1.1 403 Forbidden"),
        "external Origin on unauth loopback OPTIONS must remain 403: {h_evil_opt}"
    );

    unauth_shut.store(true, Ordering::SeqCst);
    unauth_handle.join().unwrap();
}

#[test]
fn chunked_transfer_encoding_valid_413_conflict_400_and_gzip_501() {
    let mut cfg = default_loopback_cfg();
    cfg.max_body_bytes = 256;
    let (addr, shutdown, handle) =
        spawn_gateway(cfg, Arc::new(RecordingBackend::from_tokens(&["chunked-ok"])));

    // 1. Valid multi-chunk request -> 200 OK.
    let part1 = r#"{"messages":[{"role":"user","#;
    let part2 = r#""content":"via chunked"}],"stream":false}"#;
    let chunked_ok = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         Transfer-Encoding: chunked\r\n\r\n\
         {:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
        part1.len(),
        part1,
        part2.len(),
        part2
    );
    let (h_ok, b_ok) = send_raw_http(addr, &chunked_ok);
    assert!(h_ok.starts_with("HTTP/1.1 200 OK"), "h={h_ok} b={b_ok}");
    let v: Value = serde_json::from_str(&b_ok).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "chunked-ok");

    // 2. Chunked body exceeding max_body_bytes -> 413 Payload Too Large.
    let big_chunk = "a".repeat(300);
    let chunked_413 = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         Transfer-Encoding: chunked\r\n\r\n\
         {:x}\r\n{}\r\n0\r\n\r\n",
        big_chunk.len(),
        big_chunk
    );
    let (h_413, _) = send_raw_http(addr, &chunked_413);
    assert!(
        h_413.starts_with("HTTP/1.1 413"),
        "oversized chunked body must return 413: {h_413}"
    );

    // 3. Conflicting Content-Length + Transfer-Encoding -> 400 Bad Request.
    let conflict_req = "POST /v1/chat/completions HTTP/1.1\r\n\
        Host: localhost\r\n\
        Content-Length: 5\r\n\
        Transfer-Encoding: chunked\r\n\r\n\
        0\r\n\r\n";
    let (h_400, _) = send_raw_http(addr, conflict_req);
    assert!(
        h_400.starts_with("HTTP/1.1 400"),
        "conflicting CL + TE must return 400: {h_400}"
    );

    // 4. Unsupported Transfer-Encoding: gzip -> 501 Not Implemented.
    let gzip_req = "POST /v1/chat/completions HTTP/1.1\r\n\
        Host: localhost\r\n\
        Transfer-Encoding: gzip\r\n\r\n";
    let (h_501, _) = send_raw_http(addr, gzip_req);
    assert!(
        h_501.starts_with("HTTP/1.1 501"),
        "Transfer-Encoding: gzip must return 501: {h_501}"
    );

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn local_unauthenticated_gateway_accepts_dummy_bearer_token() {
    let (addr, shutdown, handle) = spawn_gateway(
        default_loopback_cfg(),
        Arc::new(RecordingBackend::from_tokens(&["dummy-ok"])),
    );

    let (h_models, _) = send_raw_http(
        addr,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-dummy\r\n\r\n",
    );
    assert!(
        h_models.starts_with("HTTP/1.1 200 OK"),
        "GET /v1/models with dummy Bearer failed: {h_models}"
    );

    let (h_chat, b_chat) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({ "messages": [{ "role": "user", "content": "hi" }], "stream": false }),
        "Authorization: Bearer sk-dummy\r\n",
    );
    assert!(
        h_chat.starts_with("HTTP/1.1 200 OK"),
        "POST /v1/chat/completions with dummy Bearer failed: {h_chat} {b_chat}"
    );

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn sse_keepalive_step_emits_comment_without_breaking_json_chunks() {
    let backend = Arc::new(RecordingBackend::from_steps(vec![
        TurnStep::Token("hello ".to_string()),
        TurnStep::KeepAlive,
        TurnStep::Token("world".to_string()),
        TurnStep::Finished {
            finish_reason: "stop".to_string(),
        },
    ]));
    let (addr, shutdown, handle) = spawn_gateway(default_loopback_cfg(), backend);

    let (head, body) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({ "messages": [{ "role": "user", "content": "slow" }], "stream": true }),
        "",
    );
    assert!(head.starts_with("HTTP/1.1 200 OK"), "head={head}");
    assert!(
        body.contains(": keep-alive\n\n"),
        "missing SSE keep-alive comment line: {body:?}"
    );

    let (chunks, saw_done) = parse_chat_sse_chunks(&body);
    assert!(saw_done);
    let content: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "hello world");

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn responses_endpoint_buffered_streaming_tools_truncation_and_previous_id_rejection() {
    // 1. Buffered + streaming text + max_output_tokens truncation + previous_response_id 400.
    let backend = Arc::new(RecordingBackend::from_tokens(&["one ", "two ", "three"]));
    let (addr, shutdown, handle) = spawn_gateway(default_loopback_cfg(), backend);

    // Buffered text response.
    let (h_buf, b_buf) = post_json(
        addr,
        "/v1/responses",
        &json!({
            "model": "accord-test",
            "instructions": "Be brief.",
            "input": "count to three",
            "stream": false
        }),
        "",
    );
    assert!(
        h_buf.starts_with("HTTP/1.1 200 OK"),
        "buffered /v1/responses failed: {h_buf} {b_buf}"
    );
    let v_buf: Value = serde_json::from_str(&b_buf).unwrap();
    assert_eq!(v_buf["status"], "completed");
    assert!(v_buf["incomplete_details"].is_null());
    let out_text = v_buf["output"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["type"] == "message")
        .flat_map(|item| item["content"].as_array().into_iter().flatten())
        .filter_map(|c| c["text"].as_str())
        .collect::<String>();
    assert_eq!(out_text, "one two three", "v_buf={v_buf}");

    // Streaming text response.
    let (h_sse, b_sse) = post_json(
        addr,
        "/v1/responses",
        &json!({
            "model": "accord-test",
            "input": "count to three",
            "stream": true
        }),
        "",
    );
    assert!(h_sse.starts_with("HTTP/1.1 200 OK"), "h_sse={h_sse}");
    let events = parse_named_sse_events(&b_sse);
    let event_names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
    assert!(
        event_names.contains(&"response.created"),
        "missing response.created: {event_names:?}"
    );
    assert!(
        event_names.contains(&"response.output_text.delta"),
        "missing response.output_text.delta: {event_names:?}"
    );
    assert!(
        event_names.contains(&"response.completed"),
        "missing response.completed: {event_names:?}"
    );
    let delta_text: String = events
        .iter()
        .filter(|(e, _)| e == "response.output_text.delta")
        .filter_map(|(_, v)| v["delta"].as_str())
        .collect();
    assert_eq!(delta_text, "one two three");

    // `max_output_tokens` truncation -> status: "incomplete", incomplete_details.reason == "max_output_tokens".
    let (h_trunc, b_trunc) = post_json(
        addr,
        "/v1/responses",
        &json!({
            "input": "count to three",
            "max_output_tokens": 2,
            "stream": false
        }),
        "",
    );
    assert!(
        h_trunc.starts_with("HTTP/1.1 200 OK"),
        "truncation /v1/responses failed: {h_trunc} {b_trunc}"
    );
    let v_trunc: Value = serde_json::from_str(&b_trunc).unwrap();
    assert_eq!(v_trunc["status"], "incomplete", "v_trunc={v_trunc}");
    assert_eq!(
        v_trunc["incomplete_details"]["reason"], "max_output_tokens",
        "v_trunc={v_trunc}"
    );

    // `previous_response_id` clean 400 rejection.
    let (h_prev, b_prev) = post_json(
        addr,
        "/v1/responses",
        &json!({
            "input": "continue",
            "previous_response_id": "resp_prev_123"
        }),
        "",
    );
    assert!(
        h_prev.starts_with("HTTP/1.1 400"),
        "previous_response_id must return 400: {h_prev} {b_prev}"
    );
    assert!(
        b_prev.contains("previous_response_id"),
        "400 error should mention previous_response_id: {b_prev}"
    );

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();

    // 2. `/v1/responses` tool call -> `function_call` item in output.
    let tool_backend = Arc::new(RecordingBackend::from_tokens(&[
        "<tool_call>",
        r#"{"name":"lookup_doc","arguments":{"id":42}}"#,
        "</tool_call>",
    ]));
    let (t_addr, t_shut, t_handle) = spawn_gateway(default_loopback_cfg(), tool_backend);

    let (h_tool, b_tool) = post_json(
        t_addr,
        "/v1/responses",
        &json!({
            "input": "look up doc 42",
            "tools": [{
                "type": "function",
                "name": "lookup_doc",
                "description": "Lookup document by id",
                "parameters": { "type": "object", "properties": { "id": { "type": "integer" } } }
            }],
            "stream": false
        }),
        "",
    );
    assert!(
        h_tool.starts_with("HTTP/1.1 200 OK"),
        "tool /v1/responses failed: {h_tool} {b_tool}"
    );
    let v_tool: Value = serde_json::from_str(&b_tool).unwrap();
    let fc_item = v_tool["output"]
        .as_array()
        .expect("output array")
        .iter()
        .find(|item| item["type"] == "function_call")
        .unwrap_or_else(|| panic!("expected function_call item in {v_tool}"));
    assert_eq!(fc_item["name"], "lookup_doc");
    assert!(
        fc_item["arguments"]
            .as_str()
            .is_some_and(|a| a.contains("42")),
        "fc_item={fc_item}"
    );

    t_shut.store(true, Ordering::SeqCst);
    t_handle.join().unwrap();
}

#[test]
fn chunked_transfer_reserves_max_body_bytes_and_shrinks_after_read() {
    use std::sync::mpsc;
    use std::time::Instant;

    struct GateSession {
        release_rx: Option<mpsc::Receiver<()>>,
        done: bool,
    }

    impl CompletionSession for GateSession {
        fn next_step(&mut self, _cancel: &AtomicBool) -> Result<TurnStep> {
            if let Some(rx) = self.release_rx.take() {
                let _ = rx.recv_timeout(Duration::from_secs(5));
            }
            if !self.done {
                self.done = true;
                return Ok(TurnStep::Token("ok".to_string()));
            }
            Ok(TurnStep::Finished {
                finish_reason: "stop".to_string(),
            })
        }

        fn finalize_turn(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct GateBackend {
        started_tx: Mutex<Option<mpsc::Sender<()>>>,
        release_rx: Mutex<Option<mpsc::Receiver<()>>>,
    }

    impl CompletionBackend for GateBackend {
        fn count_prompt_tokens(&self, _req: &ChatCompletionRequest) -> Result<usize> {
            Ok(4)
        }

        fn start_turn(
            &self,
            _req: &ChatCompletionRequest,
            _owner_id: &str,
            _max_output_tokens: usize,
            _cancel: Arc<AtomicBool>,
        ) -> Result<Box<dyn CompletionSession>> {
            if let Some(tx) = self.started_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let release_rx = self.release_rx.lock().unwrap().take();
            Ok(Box::new(GateSession {
                release_rx,
                done: false,
            }))
        }
    }

    let (started_tx, started_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let backend = Arc::new(GateBackend {
        started_tx: Mutex::new(Some(started_tx)),
        release_rx: Mutex::new(Some(release_rx)),
    });
    let cfg = GatewayConfig {
        max_body_bytes: 1024,
        max_queue_len: 4,
        max_queue_bytes: 1024,
        read_timeout: Duration::from_secs(5),
        queue_wait_timeout: Duration::from_secs(5),
        ..default_loopback_cfg()
    };
    let (addr, shutdown, handle) = spawn_gateway(cfg, backend);

    // 1. Occupy the single active turn slot.
    let active_thread = thread::spawn(move || {
        post_json(
            addr,
            "/v1/chat/completions",
            &json!({ "messages": [{ "role": "user", "content": "first" }] }),
            "",
        )
    });
    started_rx
        .recv_timeout(Duration::from_secs(3))
        .expect("first turn became active");

    // 2. Open a queued chunked request without completing its body yet:
    //    it MUST conservatively reserve `max_body_bytes` (1024) immediately.
    let mut chunked_sock = TcpStream::connect(addr).expect("connect chunked client");
    chunked_sock
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    chunked_sock
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    chunked_sock
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\n\
              Host: localhost\r\n\
              Content-Type: application/json\r\n\
              Transfer-Encoding: chunked\r\n\r\n",
        )
        .unwrap();
    chunked_sock.flush().unwrap();

    let poll_health = |target_queued: u64, target_bytes: u64| {
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let (h, b) = send_raw_http(
                addr,
                "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            );
            assert!(h.starts_with("HTTP/1.1 200 OK"), "health failed: {h} {b}");
            let v: Value = serde_json::from_str(&b).unwrap();
            if v["queued"].as_u64() == Some(target_queued)
                && v["queued_bytes"].as_u64() == Some(target_bytes)
            {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for queued={target_queued} queued_bytes={target_bytes}, last={v}"
            );
            thread::sleep(Duration::from_millis(15));
        }
    };
    poll_health(1, 1024);

    // 3. A second chunked request MUST be rejected with 429 while the first holds 1024/1024 bytes.
    let small_json = r#"{"messages":[{"role":"user","content":"ok"}]}"#;
    let chunked_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\n\
         Host: localhost\r\n\
         Content-Type: application/json\r\n\
         Transfer-Encoding: chunked\r\n\r\n\
         {:x}\r\n{small_json}\r\n0\r\n\r\n",
        small_json.len()
    );
    let (h_429, b_429) = send_raw_http(addr, &chunked_req);
    assert!(
        h_429.starts_with("HTTP/1.1 429"),
        "second chunked request must be rejected with 429, got: {h_429} {b_429}"
    );

    // 4. Finish sending the first chunked request's small body: reserved bytes shrink to exact len.
    let body_wire = format!("{:x}\r\n{small_json}\r\n0\r\n\r\n", small_json.len());
    chunked_sock.write_all(body_wire.as_bytes()).unwrap();
    chunked_sock.flush().unwrap();
    poll_health(1, small_json.len() as u64);

    // 5. Now a small Content-Length request fits inside the freed queue byte budget.
    let queued_cl_thread = thread::spawn(move || {
        post_json(
            addr,
            "/v1/chat/completions",
            &json!({ "messages": [{ "role": "user", "content": "third" }] }),
            "",
        )
    });
    let chunked_read_thread = thread::spawn(move || read_http_response(chunked_sock));

    // Wait briefly so the third request enters the queue before releasing turn 1.
    let expected_third_body =
        serde_json::to_string(&json!({ "messages": [{ "role": "user", "content": "third" }] }))
            .unwrap();
    poll_health(2, (small_json.len() + expected_third_body.len()) as u64);

    // 6. Release the first turn; all three admitted requests complete with 200 OK.
    release_tx.send(()).unwrap();
    let (h1, b1) = active_thread.join().unwrap();
    let (h2, b2) = chunked_read_thread.join().unwrap();
    let (h3, b3) = queued_cl_thread.join().unwrap();
    assert!(h1.starts_with("HTTP/1.1 200 OK"), "req1: {h1} {b1}");
    assert!(h2.starts_with("HTTP/1.1 200 OK"), "req2: {h2} {b2}");
    assert!(h3.starts_with("HTTP/1.1 200 OK"), "req3: {h3} {b3}");

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn chat_ui_security_headers_responses_error_param_and_loopback_origin_port_bounds() {
    let mut cfg = default_loopback_cfg();
    cfg.max_output_tokens = 16;
    cfg.max_context_tokens = 32;
    cfg.max_prompt_tokens = 24;
    let backend = Arc::new(RecordingBackend::from_tokens(&["ok"]));
    let (addr, shutdown, handle) = spawn_gateway(cfg, backend.clone());

    // 1. GET / serves Chat UI with clickjacking & MIME-sniffing defense headers.
    let (ui_head, _) = send_raw_http(addr, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    assert!(ui_head.starts_with("HTTP/1.1 200 OK"), "ui_head={ui_head}");
    assert_eq!(header_value(&ui_head, "X-Frame-Options").as_deref(), Some("DENY"));
    assert_eq!(header_value(&ui_head, "X-Content-Type-Options").as_deref(), Some("nosniff"));
    assert_eq!(header_value(&ui_head, "Referrer-Policy").as_deref(), Some("no-referrer"));
    assert_eq!(
        header_value(&ui_head, "Content-Security-Policy").as_deref(),
        Some("frame-ancestors 'none'")
    );

    // 2. Zero requested tokens -> 400 naming the endpoint parameter; oversized requests clamp safely to 200 OK.
    let (h_resp_zero, b_resp_zero) = post_json(
        addr,
        "/v1/responses",
        &json!({ "input": "hi", "max_output_tokens": 0 }),
        "",
    );
    assert!(h_resp_zero.starts_with("HTTP/1.1 400 Bad Request"), "h={h_resp_zero} b={b_resp_zero}");
    assert!(b_resp_zero.contains("max_output_tokens"), "b={b_resp_zero}");

    let (h_chat_zero, b_chat_zero) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 0 }),
        "",
    );
    assert!(h_chat_zero.starts_with("HTTP/1.1 400 Bad Request"), "h={h_chat_zero} b={b_chat_zero}");
    assert!(b_chat_zero.contains("max_tokens"), "b={b_chat_zero}");

    let (h_resp, b_resp) = post_json(
        addr,
        "/v1/responses",
        &json!({ "input": "hi", "max_output_tokens": 99 }),
        "",
    );
    assert!(h_resp.starts_with("HTTP/1.1 200 OK"), "h_resp={h_resp} b_resp={b_resp}");

    let (h_chat, b_chat) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({ "messages": [{ "role": "user", "content": "hi" }], "max_tokens": 99 }),
        "",
    );
    assert!(h_chat.starts_with("HTTP/1.1 200 OK"), "h_chat={h_chat} b_chat={b_chat}");

    // Prompt of 20 words leaves remaining = 32 - 20 = 12 (< cfg.max_output_tokens = 16).
    let twenty_words = std::iter::repeat_n("w", 20).collect::<Vec<_>>().join(" ");
    let (h_rem, b_rem) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({ "messages": [{ "role": "user", "content": twenty_words }], "max_tokens": 99 }),
        "",
    );
    assert!(h_rem.starts_with("HTTP/1.1 200 OK"), "h_rem={h_rem} b_rem={b_rem}");
    assert_eq!(*backend.captured_max_output.lock().unwrap(), vec![16, 16, 12]);

    // Prompt > max_prompt_tokens (25 > 24) and prompt >= max_context_tokens (32 >= 32) return 400 + code.
    let twenty_five_words = std::iter::repeat_n("w", 25).collect::<Vec<_>>().join(" ");
    let (h_mp, b_mp) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({ "messages": [{ "role": "user", "content": twenty_five_words }] }),
        "",
    );
    assert!(h_mp.starts_with("HTTP/1.1 400 Bad Request"), "h_mp={h_mp} b_mp={b_mp}");
    let v_mp: Value = serde_json::from_str(&b_mp).unwrap();
    assert_eq!(v_mp["error"]["code"], "context_length_exceeded");

    let thirty_two_words = std::iter::repeat_n("w", 32).collect::<Vec<_>>().join(" ");
    let (h_ctx, b_ctx) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({ "messages": [{ "role": "user", "content": thirty_two_words }] }),
        "",
    );
    assert!(h_ctx.starts_with("HTTP/1.1 400 Bad Request"), "h_ctx={h_ctx} b_ctx={b_ctx}");
    let v_ctx: Value = serde_json::from_str(&b_ctx).unwrap();
    assert_eq!(v_ctx["error"]["code"], "context_length_exceeded");

    // 3. Out-of-range u16 port in Origin header is rejected with 403 on unauth loopback.
    let bad_origin_req = "GET /v1/models HTTP/1.1\r\nHost: 127.0.0.1\r\nOrigin: http://localhost:99999\r\n\r\n";
    let (h_orig, _) = send_raw_http(addr, bad_origin_req);
    assert!(h_orig.starts_with("HTTP/1.1 403"), "invalid Origin port must be 403, got: {h_orig}");

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn chat_open_reasoning_close_tag_sse_role_chunk_and_null_include_usage() {
    struct OpenReasoningSession {
        steps: Vec<TurnStep>,
        idx: usize,
        close_tag: String,
    }
    impl CompletionSession for OpenReasoningSession {
        fn next_step(&mut self, _cancel: &AtomicBool) -> Result<TurnStep> {
            if self.idx < self.steps.len() {
                let step = self.steps[self.idx].clone();
                self.idx += 1;
                return Ok(step);
            }
            Ok(TurnStep::Finished {
                finish_reason: "stop".to_string(),
            })
        }
        fn initial_reasoning_close_tag(&self) -> Option<&str> {
            Some(&self.close_tag)
        }
        fn finalize_turn(&mut self) -> Result<()> {
            Ok(())
        }
    }
    struct OpenReasoningBackend;
    impl CompletionBackend for OpenReasoningBackend {
        fn count_prompt_tokens(&self, _req: &ChatCompletionRequest) -> Result<usize> {
            Ok(4)
        }
        fn start_turn(
            &self,
            _req: &ChatCompletionRequest,
            _owner_id: &str,
            _max_output_tokens: usize,
            _cancel: Arc<AtomicBool>,
        ) -> Result<Box<dyn CompletionSession>> {
            Ok(Box::new(OpenReasoningSession {
                steps: vec![
                    TurnStep::Token("<think>hidden plan ".into()),
                    TurnStep::Token("</think>visible answer".into()),
                ],
                idx: 0,
                close_tag: "</think>".into(),
            }))
        }
    }

    let (addr, shutdown, handle) = spawn_gateway(default_loopback_cfg(), Arc::new(OpenReasoningBackend));

    // Buffered mode splits reasoning and content cleanly via initial_reasoning_close_tag.
    let (h_buf, b_buf) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({ "messages": [{ "role": "user", "content": "hi" }], "stream": false }),
        "",
    );
    assert!(h_buf.starts_with("HTTP/1.1 200 OK"), "h={h_buf} b={b_buf}");
    let v_buf: Value = serde_json::from_str(&b_buf).unwrap();
    assert_eq!(v_buf["choices"][0]["message"]["reasoning_content"], "hidden plan ");
    assert_eq!(v_buf["choices"][0]["message"]["content"], "visible answer");

    // Streaming mode emits initial role chunk, separates reasoning/content, and accepts null include_usage.
    let (h_sse, b_sse) = post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "stream": true,
            "stream_options": { "include_usage": null }
        }),
        "",
    );
    assert!(h_sse.starts_with("HTTP/1.1 200 OK"), "h={h_sse}");
    let (chunks, saw_done) = parse_chat_sse_chunks(&b_sse);
    assert!(saw_done);
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunks[0]["choices"][0]["delta"]["content"], "");
    let r_acc: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    let c_acc: String = chunks
        .iter()
        .filter_map(|c| c["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(r_acc, "hidden plan ");
    assert_eq!(c_acc, "visible answer");
    assert!(chunks.last().unwrap().get("usage").is_none());

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}
