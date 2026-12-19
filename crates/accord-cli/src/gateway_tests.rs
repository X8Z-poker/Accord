//! Comprehensive HTTP/1.1, SSE, concurrency, auth, and fault-recovery tests for `gateway`.

use crate::gateway::{
    ChatCompletionRequest, CompletionBackend, CompletionSession, GatewayConfig, GatewayServer,
    TurnStep, render_chat_prompt,
};
use crate::secrets::{ApiKeyEntry, SecretString};
use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn wait_condvar_bounded(pair: &(Mutex<bool>, Condvar), timeout: Duration, label: &str) {
    let (lock, cv) = pair;
    let deadline = Instant::now() + timeout;
    let mut guard = lock.lock().unwrap();
    while !*guard {
        let now = Instant::now();
        assert!(now < deadline, "timed out waiting on barrier: {label}");
        let (g, _) = cv
            .wait_timeout(guard, deadline.saturating_duration_since(now))
            .unwrap();
        guard = g;
    }
}

fn read_strict_http_response(stream: TcpStream) -> (String, String) {
    let mut reader = BufReader::new(stream);
    let mut head = String::new();
    let mut content_length: Option<usize> = None;
    let mut is_sse = false;

    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .expect("read HTTP response header line without socket error");
        assert!(n > 0, "unexpected EOF while reading HTTP response headers: {head:?}");
        if line == "\r\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            let val = v.trim();
            if key.eq_ignore_ascii_case("content-length") {
                assert!(
                    content_length.is_none(),
                    "duplicate Content-Length header in response: {head:?}"
                );
                content_length = Some(val.parse().expect("valid response Content-Length"));
            } else if key.eq_ignore_ascii_case("content-type")
                && val.to_ascii_lowercase().starts_with("text/event-stream")
            {
                is_sse = true;
            }
        }
        head.push_str(&line);
    }

    let body = if is_sse {
        assert!(
            content_length.is_none(),
            "SSE response must use close-delimited framing without Content-Length"
        );
        let mut s = String::new();
        reader
            .read_to_string(&mut s)
            .expect("read complete SSE response without socket error");
        s
    } else {
        let len = content_length
            .unwrap_or_else(|| panic!("non-SSE response missing Content-Length: {head:?}"));
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .expect("read exact Content-Length response body");
        String::from_utf8(buf).expect("UTF-8 HTTP response body")
    };
    (head, body)
}

fn send_raw_http_strict(addr: SocketAddr, raw: &str) -> (String, String) {
    let mut stream = TcpStream::connect(addr).expect("connect gateway");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let _ = stream.write_all(raw.as_bytes());
    let _ = stream.flush();
    read_strict_http_response(stream)
}

fn post_chat(addr: SocketAddr, body: &str, bearer: Option<&str>) -> (String, String) {
    let auth = match bearer {
        Some(tok) => format!("Authorization: Bearer {tok}\r\n"),
        None => String::new(),
    };
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n{auth}Content-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    send_raw_http_strict(addr, &req)
}

fn key_entry(owner: &str, tok: &str) -> ApiKeyEntry {
    ApiKeyEntry::from_secret(owner.to_string(), SecretString::new(tok.to_string()).unwrap())
}

#[derive(Clone, Default)]
struct ScriptedBackend {
    tokens: Vec<String>,
    chunk_token_counts: Vec<usize>,
    fail_count_prompt: bool,
    fail_start: bool,
    fail_after: Option<usize>,
    fail_finalize: bool,
    finalize_called: Arc<AtomicBool>,
    abort_called: Arc<AtomicUsize>,
    owner_counts: Arc<Mutex<BTreeMap<String, usize>>>,
    finalize_barrier: Option<(Arc<(Mutex<bool>, Condvar)>, Arc<(Mutex<bool>, Condvar)>)>,
}

struct ScriptedSession {
    tokens: Vec<String>,
    chunk_token_counts: Vec<usize>,
    idx: usize,
    delivered_tokens: usize,
    fail_after: Option<usize>,
    fail_finalize: bool,
    finalize_called: Arc<AtomicBool>,
    abort_called: Arc<AtomicUsize>,
    finalize_barrier: Option<(Arc<(Mutex<bool>, Condvar)>, Arc<(Mutex<bool>, Condvar)>)>,
}

impl CompletionSession for ScriptedSession {
    fn next_step(&mut self, _cancel: &AtomicBool) -> Result<TurnStep> {
        if self.fail_after == Some(self.idx) {
            bail!("stage peer disconnected mid-stream");
        }
        if self.idx < self.tokens.len() {
            let tok = self.tokens[self.idx].clone();
            if let Some(&n) = self.chunk_token_counts.get(self.idx) {
                self.delivered_tokens += n;
            }
            self.idx += 1;
            return Ok(TurnStep::Token(tok));
        }
        Ok(TurnStep::Finished {
            finish_reason: "stop".to_string(),
        })
    }

    fn generated_tokens(&self) -> Option<usize> {
        (!self.chunk_token_counts.is_empty()).then_some(self.delivered_tokens)
    }

    fn finalize_turn(&mut self) -> Result<()> {
        if let Some((entered, release)) = &self.finalize_barrier {
            {
                let (lock, cv) = &**entered;
                *lock.lock().unwrap() = true;
                cv.notify_all();
            }
            wait_condvar_bounded(release, Duration::from_secs(5), "finalize_release");
        }
        self.finalize_called.store(true, Ordering::SeqCst);
        if self.fail_finalize {
            bail!("stage 2 missed FinalizeTurn ACK");
        }
        Ok(())
    }

    fn abort_turn(&mut self) {
        self.abort_called.fetch_add(1, Ordering::SeqCst);
    }
}

impl CompletionBackend for ScriptedBackend {
    fn count_prompt_tokens(&self, req: &ChatCompletionRequest) -> Result<usize> {
        if self.fail_count_prompt {
            bail!("head stage RPC unavailable");
        }
        Ok(render_chat_prompt(req).split_whitespace().count().max(1))
    }

    fn start_turn(
        &self,
        _req: &ChatCompletionRequest,
        owner_id: &str,
        _max_output: usize,
        _cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn CompletionSession>> {
        if self.fail_start {
            bail!("backend unavailable before stream start");
        }
        let mut counts = self.owner_counts.lock().unwrap();
        let entry = counts.entry(owner_id.to_string()).or_insert(0);
        *entry += 1;
        let count_now = *entry;
        drop(counts);

        let mut tokens = self.tokens.clone();
        if tokens.is_empty() {
            tokens.push(format!("{owner_id}:{count_now}"));
        }
        Ok(Box::new(ScriptedSession {
            tokens,
            chunk_token_counts: self.chunk_token_counts.clone(),
            idx: 0,
            delivered_tokens: 0,
            fail_after: self.fail_after,
            fail_finalize: self.fail_finalize,
            finalize_called: Arc::clone(&self.finalize_called),
            abort_called: Arc::clone(&self.abort_called),
            finalize_barrier: self.finalize_barrier.clone(),
        }))
    }
}

struct GateBackend {
    entered_active: Arc<(Mutex<bool>, Condvar)>,
    release_active: Arc<(Mutex<bool>, Condvar)>,
    started_count: Arc<AtomicUsize>,
    panic_next: Arc<AtomicBool>,
    abort_count: Arc<AtomicUsize>,
}

struct GateSession {
    entered_active: Arc<(Mutex<bool>, Condvar)>,
    release_active: Arc<(Mutex<bool>, Condvar)>,
    emitted: bool,
    should_panic: bool,
    abort_count: Arc<AtomicUsize>,
}

impl CompletionSession for GateSession {
    fn next_step(&mut self, _cancel: &AtomicBool) -> Result<TurnStep> {
        if self.should_panic {
            panic!("intentional worker panic for recovery test");
        }
        if !self.emitted {
            self.emitted = true;
            {
                let (lock, cvar) = &*self.entered_active;
                *lock.lock().unwrap() = true;
                cvar.notify_all();
            }
            wait_condvar_bounded(&self.release_active, Duration::from_secs(5), "gate_release");
            return Ok(TurnStep::Token("ok".to_string()));
        }
        Ok(TurnStep::Finished {
            finish_reason: "stop".to_string(),
        })
    }

    fn finalize_turn(&mut self) -> Result<()> {
        Ok(())
    }

    fn abort_turn(&mut self) {
        self.abort_count.fetch_add(1, Ordering::SeqCst);
    }
}

impl CompletionBackend for GateBackend {
    fn count_prompt_tokens(&self, req: &ChatCompletionRequest) -> Result<usize> {
        Ok(render_chat_prompt(req).split_whitespace().count().max(1))
    }

    fn start_turn(
        &self,
        _req: &ChatCompletionRequest,
        _owner_id: &str,
        _max_output: usize,
        _cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn CompletionSession>> {
        self.started_count.fetch_add(1, Ordering::SeqCst);
        let should_panic = self.panic_next.swap(false, Ordering::SeqCst);
        Ok(Box::new(GateSession {
            entered_active: Arc::clone(&self.entered_active),
            release_active: Arc::clone(&self.release_active),
            emitted: false,
            should_panic,
            abort_count: Arc::clone(&self.abort_count),
        }))
    }
}

fn spawn_test_server(
    cfg: GatewayConfig,
    backend: Arc<dyn CompletionBackend>,
) -> (SocketAddr, Arc<AtomicBool>, thread::JoinHandle<()>) {
    let server = GatewayServer::bind(cfg, backend).expect("bind test gateway");
    let addr = server.local_addr();
    let shutdown = server.shutdown_flag();
    let handle = thread::spawn(move || {
        let _ = server.serve_until_shutdown();
    });
    (addr, shutdown, handle)
}

#[test]
fn non_loopback_bind_and_zero_timeouts_validation() {
    let mut cfg = GatewayConfig::default();
    cfg.bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(0, 0, 0, 0)), 8080);
    assert!(cfg.validate().is_err());

    cfg.bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::new(192, 0, 2, 20)), 8080);
    assert!(cfg.validate().is_err());

    cfg.api_keys.push(key_entry("alice", "secret-token"));
    assert!(cfg.validate().is_ok());

    cfg.sse_write_timeout = Duration::ZERO;
    assert!(cfg.validate().is_err());
    cfg.sse_write_timeout = Duration::from_secs(1);

    cfg.api_keys.push(key_entry("bob", "secret-token"));
    assert!(cfg.validate().is_err());
}

#[test]
fn enforces_bearer_auth_on_completions_and_health_with_two_owner_isolation() {
    let backend = Arc::new(ScriptedBackend::default());
    let mut cfg = GatewayConfig::default();
    cfg.bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    cfg.api_keys.push(key_entry("alice", "tok-alice"));
    cfg.api_keys.push(key_entry("bob", "tok-bob"));

    let (addr, shutdown, handle) = spawn_test_server(cfg, backend);
    let body = r#"{"messages":[{"role":"user","content":"hello"}],"stream":false}"#;

    let (h_unauth, _) = send_raw_http_strict(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(h_unauth.starts_with("HTTP/1.1 401 Unauthorized"));

    let (h_ok, h_body) = send_raw_http_strict(
        addr,
        "GET /health HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok-alice\r\n\r\n",
    );
    assert!(h_ok.starts_with("HTTP/1.1 200 OK"));
    assert!(h_body.contains("\"status\":\"ok\""));

    assert!(post_chat(addr, body, None).0.starts_with("HTTP/1.1 401"));
    assert!(post_chat(addr, body, Some("bad tok")).0.starts_with("HTTP/1.1 401"));

    let (ok_a1, body_a1) = post_chat(addr, body, Some("tok-alice"));
    assert!(ok_a1.starts_with("HTTP/1.1 200 OK"));
    assert_eq!(serde_json::from_str::<serde_json::Value>(&body_a1).unwrap()["choices"][0]["message"]["content"], "alice:1");

    let (ok_b1, body_b1) = post_chat(addr, body, Some("tok-bob"));
    assert!(ok_b1.starts_with("HTTP/1.1 200 OK"));
    assert_eq!(serde_json::from_str::<serde_json::Value>(&body_b1).unwrap()["choices"][0]["message"]["content"], "bob:1");

    let (ok_a2, body_a2) = post_chat(addr, body, Some("tok-alice"));
    assert!(ok_a2.starts_with("HTTP/1.1 200 OK"));
    assert_eq!(serde_json::from_str::<serde_json::Value>(&body_a2).unwrap()["choices"][0]["message"]["content"], "alice:2");

    shutdown.store(true, Ordering::Relaxed);
    handle.join().unwrap();
}

#[test]
fn sse_barrier_proves_finish_reason_and_done_wait_for_finalize_and_faults_omit_done() {
    let body = r#"{"messages":[{"role":"user","content":"hello"}],"stream":true}"#;
    let mut cfg = GatewayConfig::default();
    cfg.bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);

    let fin_entered = Arc::new((Mutex::new(false), Condvar::new()));
    let fin_release = Arc::new((Mutex::new(false), Condvar::new()));
    let fin_flag = Arc::new(AtomicBool::new(false));
    let backend_ok = Arc::new(ScriptedBackend {
        tokens: vec!["Hello".to_string(), " world".to_string()],
        finalize_called: Arc::clone(&fin_flag),
        finalize_barrier: Some((Arc::clone(&fin_entered), Arc::clone(&fin_release))),
        ..Default::default()
    });
    let (addr, shutdown, handle) = spawn_test_server(cfg.clone(), backend_ok);

    let mut client = TcpStream::connect(addr).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    client.write_all(req.as_bytes()).unwrap();
    client.flush().unwrap();

    let mut reader = BufReader::new(client);
    let mut status_and_hdrs = String::new();
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).expect("read SSE header line");
        assert!(n > 0, "premature EOF in SSE headers");
        if line == "\r\n" {
            break;
        }
        status_and_hdrs.push_str(&line);
    }
    assert!(status_and_hdrs.starts_with("HTTP/1.1 200 OK"));
    assert!(status_and_hdrs.contains("text/event-stream"));
    assert!(status_and_hdrs.contains("X-Accel-Buffering: no"));

    let mut seen_tokens = Vec::new();
    let mut saw_initial_keepalive = false;
    let mut saw_initial_role = false;
    while seen_tokens.len() < 2 {
        let mut data_line = String::new();
        assert!(reader.read_line(&mut data_line).unwrap() > 0);
        let mut blank = String::new();
        assert!(reader.read_line(&mut blank).unwrap() > 0);
        if data_line.starts_with(':') {
            saw_initial_keepalive = true;
            continue;
        }
        let json_str = data_line.strip_prefix("data: ").expect("data: prefix").trim();
        let val: serde_json::Value = serde_json::from_str(json_str).unwrap();
        let choice = &val["choices"][0];
        assert!(choice.get("finish_reason").is_none(), "pre-finalization delta must omit finish_reason: {val}");
        let content = choice["delta"]["content"].as_str().unwrap();
        if content.is_empty() && choice["delta"].get("role").and_then(|r| r.as_str()) == Some("assistant") {
            assert!(!saw_initial_role, "expected at most one initial assistant role chunk");
            saw_initial_role = true;
            continue;
        }
        seen_tokens.push(content.to_string());
    }
    assert!(saw_initial_keepalive, "expected initial SSE keep-alive comment before first token");
    assert!(saw_initial_role, "expected initial assistant role chunk");
    assert_eq!(seen_tokens, vec!["Hello", " world"]);

    wait_condvar_bounded(&fin_entered, Duration::from_secs(5), "finalize_entered");
    assert!(!fin_flag.load(Ordering::SeqCst));

    // Must hit exact socket timeout while `finalize_turn` is blocked at the barrier!
    reader
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(80)))
        .unwrap();
    let mut probe_line = String::new();
    let err = reader.read_line(&mut probe_line).expect_err("must not emit terminal frame early");
    assert!(
        matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock),
        "expected read timeout while finalize_turn held, got: {err:?}"
    );

    reader.get_ref().set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    {
        let (lock, cv) = &*fin_release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }

    let mut tail_raw = String::new();
    reader.read_to_string(&mut tail_raw).unwrap();
    assert!(fin_flag.load(Ordering::SeqCst));
    let mut lines = tail_raw.lines().filter(|l| !l.is_empty());
    let final_data = lines.next().unwrap().strip_prefix("data: ").unwrap();
    let final_json: serde_json::Value = serde_json::from_str(final_data).unwrap();
    assert_eq!(final_json["choices"][0]["finish_reason"], "stop");
    assert_eq!(lines.next().unwrap(), "data: [DONE]");

    shutdown.store(true, Ordering::Relaxed);
    handle.join().unwrap();

    // Mid-stream fault + FinalizeTurn failure (SSE & buffered) + pre-header 503.
    let abort_mid = Arc::new(AtomicUsize::new(0));
    let (addr2, s2, h2) = spawn_test_server(
        cfg.clone(),
        Arc::new(ScriptedBackend {
            tokens: vec!["partial".into(), "never".into()],
            fail_after: Some(1),
            abort_called: Arc::clone(&abort_mid),
            ..Default::default()
        }),
    );
    let (hdr2, b2) = post_chat(addr2, body, None);
    assert!(hdr2.starts_with("HTTP/1.1 200 OK"));
    assert!(b2.contains("event: error\n") && b2.contains("\"code\":\"stream_error\""));
    assert!(!b2.contains("finish_reason") && !b2.contains("[DONE]"));
    assert_eq!(abort_mid.load(Ordering::SeqCst), 1);
    s2.store(true, Ordering::Relaxed);
    h2.join().unwrap();

    let abort_fin = Arc::new(AtomicUsize::new(0));
    let (addr3, s3, h3) = spawn_test_server(
        cfg.clone(),
        Arc::new(ScriptedBackend {
            tokens: vec!["almost".into()],
            fail_finalize: true,
            abort_called: Arc::clone(&abort_fin),
            ..Default::default()
        }),
    );
    let (_, b3) = post_chat(addr3, body, None);
    assert!(b3.contains("event: error\n") && b3.contains("\"code\":\"finalize_error\""));
    assert!(!b3.contains("finish_reason") && !b3.contains("[DONE]"));
    assert_eq!(abort_fin.load(Ordering::SeqCst), 1);
    let buf_body = r#"{"messages":[{"role":"user","content":"hello"}],"stream":false}"#;
    assert!(post_chat(addr3, buf_body, None).0.starts_with("HTTP/1.1 502 Bad Gateway"));
    s3.store(true, Ordering::Relaxed);
    h3.join().unwrap();

    let (addr4, s4, h4) = spawn_test_server(cfg.clone(), Arc::new(ScriptedBackend { fail_start: true, ..Default::default() }));
    let (h4_sse, b4_sse) = post_chat(addr4, body, None);
    assert!(h4_sse.starts_with("HTTP/1.1 200 OK") && h4_sse.contains("text/event-stream"), "h4_sse={h4_sse}");
    assert!(b4_sse.contains(": keep-alive\n\n"), "missing pre-prefill keep-alive: {b4_sse:?}");
    assert!(b4_sse.contains("event: error\n") && b4_sse.contains("\"code\":\"server_error\""), "b4_sse={b4_sse:?}");
    assert!(!b4_sse.contains("finish_reason") && !b4_sse.contains("[DONE]"), "b4_sse={b4_sse:?}");
    assert!(post_chat(addr4, buf_body, None).0.starts_with("HTTP/1.1 503 Service Unavailable"));
    s4.store(true, Ordering::Relaxed);
    h4.join().unwrap();

    let (addr5, s5, h5) = spawn_test_server(cfg, Arc::new(ScriptedBackend { fail_count_prompt: true, ..Default::default() }));
    let (h5_resp, b5_resp) = post_chat(addr5, body, None);
    assert!(h5_resp.starts_with("HTTP/1.1 503 Service Unavailable") && b5_resp.contains("\"server_error\""));
    s5.store(true, Ordering::Relaxed);
    h5.join().unwrap();
}

#[test]
fn parser_strictness_withheld_body_count_and_byte_429_conn_cap_half_close_and_panic_recovery() {
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let started_count = Arc::new(AtomicUsize::new(0));
    let panic_next = Arc::new(AtomicBool::new(false));
    let abort_count = Arc::new(AtomicUsize::new(0));
    let backend = Arc::new(GateBackend {
        entered_active: Arc::clone(&entered),
        release_active: Arc::clone(&release),
        started_count: Arc::clone(&started_count),
        panic_next: Arc::clone(&panic_next),
        abort_count: Arc::clone(&abort_count),
    });

    let mut cfg = GatewayConfig::default();
    cfg.bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    cfg.max_header_bytes = 1024;
    cfg.max_body_bytes = 512;
    cfg.max_queue_len = 1;
    cfg.max_queue_bytes = 4096;
    cfg.max_prompt_tokens = 20;
    cfg.max_output_tokens = 12;
    cfg.max_context_tokens = 24;

    let (addr, shutdown, handle) = spawn_test_server(cfg, backend.clone());
    let body = r#"{"messages":[{"role":"user","content":"ping"}],"max_tokens":4,"stream":false}"#;

    // 1. Parser strictness: 431, malformed HTTP version (400) vs unsupported HTTP/2.0 (505),
    //    bad Host authority (400), absolute-form target (200), 501 TE, 413 body, 400 token caps.
    let big_path = format!("GET /{} HTTP/1.1\r\nHost: localhost\r\n\r\n", "x".repeat(1200));
    assert!(send_raw_http_strict(addr, &big_path).0.starts_with("HTTP/1.1 431"));
    assert!(send_raw_http_strict(addr, "GET /health HTTP/foo\r\nHost: localhost\r\n\r\n").0.starts_with("HTTP/1.1 400"));
    assert!(send_raw_http_strict(addr, "GET /health HTTP/2.0\r\nHost: localhost\r\n\r\n").0.starts_with("HTTP/1.1 505"));
    assert!(send_raw_http_strict(addr, "GET /health HTTP/1.1\r\nHost: localhost:abc\r\n\r\n").0.starts_with("HTTP/1.1 400"));
    assert!(send_raw_http_strict(addr, "GET http://localhost:8080/health HTTP/1.1\r\nHost: localhost:8080\r\n\r\n").0.starts_with("HTTP/1.1 200"));
    assert!(send_raw_http_strict(addr, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: +4\r\n\r\n{}").0.starts_with("HTTP/1.1 400"));
    assert!(send_raw_http_strict(addr, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: gzip\r\n\r\n").0.starts_with("HTTP/1.1 501"));
    assert!(send_raw_http_strict(addr, "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 999\r\n\r\n").0.starts_with("HTTP/1.1 413"));
    assert!(post_chat(addr, r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#, None).0.starts_with("HTTP/1.1 400"));
    let over_prompt = format!(r#"{{"messages":[{{"role":"user","content":"{}"}}]}}"#, vec!["w"; 21].join(" "));
    let (h_ctx, b_ctx) = post_chat(addr, &over_prompt, None);
    assert!(h_ctx.starts_with("HTTP/1.1 400") && b_ctx.contains("context_length_exceeded"), "h={h_ctx} b={b_ctx}");

    // 2. Independent COUNT saturation (`max_queue_len = 1`) with WITHHELD body + valid queued half-close!
    let b1 = body.to_string();
    let t1 = thread::spawn(move || post_chat(addr, &b1, None));
    wait_condvar_bounded(&entered, Duration::from_secs(5), "active_entered");

    // Client #2 sends full request and performs a VALID half-close (`shutdown(Write)`) while awaiting reply!
    let mut half_close_client = TcpStream::connect(addr).unwrap();
    half_close_client.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let req_full = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    half_close_client.write_all(req_full.as_bytes()).unwrap();
    half_close_client.flush().unwrap();
    half_close_client.shutdown(Shutdown::Write).unwrap();

    let mut observed_queued = false;
    for _ in 0..80 {
        let (_, hb) = send_raw_http_strict(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        if hb.contains("\"queued\":1") {
            observed_queued = true;
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(observed_queued, "half-closed client must remain queued (queued == 1)");

    // Request #3 WITHHOLDS ITS ENTIRE BODY (`Content-Length: 100`, 0 body bytes sent) -> MUST still get immediate 429!
    let withheld_hdr = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n";
    let (h_429_cnt, _) = send_raw_http_strict(addr, withheld_hdr);
    assert!(h_429_cnt.starts_with("HTTP/1.1 429 Too Many Requests"), "expected count 429 on withheld body, got: {h_429_cnt}");
    assert!(h_429_cnt.contains("Retry-After: 1"));

    // Release active #1 -> BOTH #1 and the valid half-closed queued #2 complete with 200 OK!
    {
        let (lock, cv) = &*release;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    assert!(t1.join().unwrap().0.starts_with("HTTP/1.1 200 OK"));
    let (h2_hc, _) = read_strict_http_response(half_close_client);
    assert!(h2_hc.starts_with("HTTP/1.1 200 OK"), "valid half-closed waiter must succeed: {h2_hc}");

    // 3. Panic recovery -> scheduler returns to 0 and follow-up succeeds!
    panic_next.store(true, Ordering::SeqCst);
    let mut panic_stream = TcpStream::connect(addr).unwrap();
    panic_stream.write_all(req_full.as_bytes()).unwrap();
    let _ = panic_stream.read_to_end(&mut Vec::new());

    let mut clean = false;
    for _ in 0..50 {
        let (_, hb) = send_raw_http_strict(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        if hb.contains("\"active\":0") && hb.contains("\"queued\":0") {
            clean = true;
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    assert!(clean && abort_count.load(Ordering::SeqCst) >= 1);
    assert!(post_chat(addr, body, None).0.starts_with("HTTP/1.1 200 OK"));
    // Request exceeding cfg.max_output_tokens (15 > 12) clamps safely to 200 OK instead of 400.
    assert!(post_chat(addr, r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":15}"#, None).0.starts_with("HTTP/1.1 200 OK"));

    shutdown.store(true, Ordering::Relaxed);
    handle.join().unwrap();

    // 4. Independent BYTE saturation (`max_queue_len = 4`, `max_queue_bytes = 80`) with WITHHELD body!
    let ent2 = Arc::new((Mutex::new(false), Condvar::new()));
    let rel2 = Arc::new((Mutex::new(false), Condvar::new()));
    let b_byte = Arc::new(GateBackend {
        entered_active: Arc::clone(&ent2),
        release_active: Arc::clone(&rel2),
        started_count: Arc::new(AtomicUsize::new(0)),
        panic_next: Arc::new(AtomicBool::new(false)),
        abort_count: Arc::new(AtomicUsize::new(0)),
    });
    let mut cfg_b = GatewayConfig::default();
    cfg_b.bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    cfg_b.max_queue_len = 4;
    cfg_b.max_queue_bytes = 80;
    let (addr_b, shut_b, handle_b) = spawn_test_server(cfg_b, b_byte);
    let body_b = body.to_string();
    let tb1 = thread::spawn(move || post_chat(addr_b, &body_b, None));
    wait_condvar_bounded(&ent2, Duration::from_secs(5), "byte_cap_active");
    let (h_429_bytes, _) = send_raw_http_strict(addr_b, withheld_hdr); // declared 100 B > max_queue_bytes 80 B!
    assert!(h_429_bytes.starts_with("HTTP/1.1 429 Too Many Requests"), "expected byte 429 on withheld body: {h_429_bytes}");
    assert!(h_429_bytes.contains("Retry-After: 1"));
    {
        let (lock, cv) = &*rel2;
        *lock.lock().unwrap() = true;
        cv.notify_all();
    }
    assert!(tb1.join().unwrap().0.starts_with("HTTP/1.1 200 OK"));
    shut_b.store(true, Ordering::Relaxed);
    handle_b.join().unwrap();

    // 5. Accept-time `max_connections = 1` cap exhaustion & release!
    let mut cfg_c = GatewayConfig::default();
    cfg_c.bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    cfg_c.max_connections = 1;
    let (addr_c, shut_c, handle_c) = spawn_test_server(cfg_c, backend);
    let mut idle_conn = TcpStream::connect(addr_c).unwrap();
    idle_conn.write_all(b"GET /he").unwrap();
    thread::sleep(Duration::from_millis(40));
    let (h_429_conn, _) = send_raw_http_strict(addr_c, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(h_429_conn.starts_with("HTTP/1.1 429 Too Many Requests"), "expected conn-cap 429: {h_429_conn}");
    drop(idle_conn);
    thread::sleep(Duration::from_millis(40));
    let (h_ok_after, _) = send_raw_http_strict(addr_c, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(h_ok_after.starts_with("HTTP/1.1 200 OK"));
    shut_c.store(true, Ordering::Relaxed);
    handle_c.join().unwrap();
}

#[test]
fn loopback_gateway_blocks_dns_rebinding_host_and_cross_origin_csrf() {
    let backend = Arc::new(ScriptedBackend {
        tokens: vec!["hi".to_string()],
        ..Default::default()
    });
    let mut cfg = GatewayConfig::default();
    cfg.bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let (addr, shutdown, handle) = spawn_test_server(cfg, backend);

    // 1. DNS rebinding / non-loopback Host headers -> 403 Forbidden.
    for evil_host in [
        "evil.example:8080",
        "localhost.evil.example:8080",
        "127.0.0.1.evil.example",
    ] {
        let req = format!("GET /health HTTP/1.1\r\nHost: {evil_host}\r\n\r\n");
        let (h, b) = send_raw_http_strict(addr, &req);
        assert!(
            h.starts_with("HTTP/1.1 403 Forbidden"),
            "expected 403 for Host {evil_host:?}, got: {h} {b}"
        );
    }

    // 2. Cross-origin browser CSRF Origin headers -> 403 Forbidden.
    let body = r#"{"messages":[{"role":"user","content":"ping"}]}"#;
    for evil_origin in [
        "https://evil.example",
        "http://localhost.evil.example:8080",
        "http://127.0.0.1.evil.example",
        "http://localhost:8080@evil.example",
        "null",
        "あああ",
        "http://ああああ",
    ] {
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nOrigin: {evil_origin}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let (h, b) = send_raw_http_strict(addr, &req);
        assert!(
            h.starts_with("HTTP/1.1 403 Forbidden"),
            "expected 403 for Origin {evil_origin:?}, got: {h} {b}"
        );
    }

    // 3. Valid loopback Host/Origin and curl/SDK requests without Origin -> 200 OK.
    for valid_req in [
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:8080\r\n\r\n".to_string(),
        "GET /health HTTP/1.1\r\nHost: localhost:8080\r\n\r\n".to_string(),
        "GET /health HTTP/1.1\r\nHost: [::1]:8080\r\n\r\n".to_string(),
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nOrigin: http://127.0.0.1:8080\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        ),
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost:8080\r\nOrigin: http://localhost:8080\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        ),
        format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        ),
    ] {
        let (h, b) = send_raw_http_strict(addr, &valid_req);
        assert!(
            h.starts_with("HTTP/1.1 200 OK"),
            "expected 200 for valid loopback request, got: {h} {b}"
        );
    }

    shutdown.store(true, Ordering::Relaxed);
    handle.join().unwrap();
}

#[test]
fn static_ui_served_without_auth_while_api_endpoints_require_bearer_on_loopback_and_non_loopback() {
    let body = r#"{"messages":[{"role":"user","content":"hi"}],"stream":false}"#;
    for bind_ip in [IpAddr::V4(Ipv4Addr::LOCALHOST), IpAddr::V4(Ipv4Addr::UNSPECIFIED)] {
        let mut cfg = GatewayConfig::default();
        cfg.bind = SocketAddr::new(bind_ip, 0);
        cfg.api_keys.push(key_entry("alice", "tok-ui-test"));
        let (bound, shutdown, handle) = spawn_test_server(cfg, Arc::new(ScriptedBackend::default()));
        let dial = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), bound.port());
        let (ui_h, ui_b) = send_raw_http_strict(dial, "GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(ui_h.starts_with("HTTP/1.1 200 OK") && ui_h.to_ascii_lowercase().contains("text/html"));
        assert!(ui_b.contains("<!doctype html>") && ui_b.contains("id=\"apiKey\""));
        for p in ["/health", "/v1/models"] {
            let unauth = format!("GET {p} HTTP/1.1\r\nHost: localhost\r\n\r\n");
            assert!(send_raw_http_strict(dial, &unauth).0.starts_with("HTTP/1.1 401 Unauthorized"));
            let authed = format!("GET {p} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok-ui-test\r\n\r\n");
            assert!(send_raw_http_strict(dial, &authed).0.starts_with("HTTP/1.1 200 OK"));
        }
        assert!(post_chat(dial, body, None).0.starts_with("HTTP/1.1 401 Unauthorized"));
        assert!(post_chat(dial, body, Some("tok-ui-test")).0.starts_with("HTTP/1.1 200 OK"));
        shutdown.store(true, Ordering::Relaxed);
        handle.join().unwrap();
    }
}

#[test]
fn multibyte_session_reports_true_completion_tokens_in_sse_and_buffered() {
    let mut cfg = GatewayConfig::default();
    cfg.bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    let backend = Arc::new(ScriptedBackend {
        tokens: vec!["こんにちは".into(), "🎉".into()],
        chunk_token_counts: vec![3, 2],
        ..Default::default()
    });
    let (addr, shutdown, handle) = spawn_test_server(cfg, backend);
    let (sse_h, sse_b) = post_chat(
        addr,
        r#"{"messages":[{"role":"user","content":"ja"}],"max_tokens":10,"stream":true,"stream_options":{"include_usage":true}}"#,
        None,
    );
    assert!(sse_h.starts_with("HTTP/1.1 200 OK") && sse_b.contains("data: [DONE]\n\n"));
    let final_chunk: serde_json::Value = sse_b.lines().filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]").map(|d| serde_json::from_str(d).unwrap()).last().unwrap();
    let sse_pt = final_chunk["usage"]["prompt_tokens"].as_u64().unwrap();
    assert_eq!(final_chunk["usage"]["completion_tokens"], 5);
    assert_eq!(final_chunk["usage"]["total_tokens"], sse_pt + 5);

    let (buf_h, buf_b) = post_chat(addr, r#"{"messages":[{"role":"user","content":"ja"}],"max_tokens":10,"stream":false}"#, None);
    assert!(buf_h.starts_with("HTTP/1.1 200 OK"));
    let v: serde_json::Value = serde_json::from_str(&buf_b).unwrap();
    let buf_pt = v["usage"]["prompt_tokens"].as_u64().unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "こんにちは🎉");
    assert_eq!(v["usage"]["completion_tokens"], 5);
    assert_eq!(v["usage"]["total_tokens"], buf_pt + 5);

    let (_, cap_b) = post_chat(addr, r#"{"messages":[{"role":"user","content":"ja"}],"max_tokens":3,"stream":false}"#, None);
    let cap_v: serde_json::Value = serde_json::from_str(&cap_b).unwrap();
    assert_eq!(cap_v["choices"][0]["finish_reason"], "length");
    assert_eq!(cap_v["choices"][0]["message"]["content"], "こんにちは");
    assert_eq!(cap_v["usage"]["completion_tokens"], 3);
    shutdown.store(true, Ordering::Relaxed);
    handle.join().unwrap();
}
