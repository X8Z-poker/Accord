//! Minimal `std::net::TcpListener` OpenAI-compatible HTTP/1.1 + SSE Gateway.
//!
//! Security & operational invariants:
//! - Defaults to loopback (`127.0.0.1:8080`). Non-loopback bind MUST configure Bearer auth
//!   (enforced on both `/v1/chat/completions` and `/health`).
//! - Bounds concurrent open connection readers at accept time (`max_connections`).
//! - Parses strict RFC 9112 headers with an absolute deadline, authenticates (wiping the raw
//!   `Authorization` header immediately), checks `max_body_bytes` (`413`), and reserves
//!   admission (`active = 1` + bounded wait queue count & bytes -> immediate `429`) **BEFORE**
//!   allocating or reading the request body.
//! - Cancellation-aware queue waits + `ActiveTurnGuard` abort-on-drop for started turns.
//! - Omits `finish_reason` on pre-finalization SSE deltas; emits terminal `finish_reason` +
//!   `[DONE]` ONLY after `FinalizeTurn` succeeds!

mod http;
mod openai_types;
mod output_parser;
mod parser;
mod pause;
mod responses;
mod scheduler;
mod sse_format;
mod stream;
mod tool_call_parse;

#[cfg(test)]
mod api_tests;

#[allow(unused_imports)]
pub use openai_types::{
    ChatCompletionRequest, ChatMessage, IncomingToolCall, IncomingToolCallFn, StopSpec,
    StreamOptions, ToolDef, ToolFunctionDef,
};
pub(crate) use openai_types::render_leader_messages;
pub use pause::PauseController;
pub(crate) use scheduler::{AcquireError, ActiveGuard, GatewayScheduler};

use crate::secrets::{ApiKeyEntry, is_valid_bearer_token};
use accord_wire::sha256;
use anyhow::{Context, Result, bail, ensure};
use pause::{GatewayPauseState, PauseAwareBackend};
use std::collections::BTreeSet;
use std::io::Write;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct GatewayConfig {
    pub bind: SocketAddr,
    pub api_keys: Vec<ApiKeyEntry>,
    pub max_connections: usize,
    pub max_header_bytes: usize,
    pub max_body_bytes: usize,
    pub max_queue_len: usize,
    pub max_queue_bytes: usize,
    pub queue_wait_timeout: Duration,
    pub read_timeout: Duration,
    pub sse_write_timeout: Duration,
    pub sse_keepalive_interval: Duration,
    pub max_prompt_tokens: usize,
    pub max_output_tokens: usize,
    pub max_context_tokens: usize,
    pub default_model: String,
    pub idle_unload: Option<Duration>,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080),
            api_keys: Vec::new(),
            max_connections: 16,
            max_header_bytes: 64 * 1024,
            max_body_bytes: 64 * 1024 * 1024,
            max_queue_len: 8,
            max_queue_bytes: 4_194_304,
            queue_wait_timeout: Duration::from_secs(300),
            read_timeout: Duration::from_secs(15),
            sse_write_timeout: Duration::from_secs(10),
            sse_keepalive_interval: Duration::from_secs(10),
            max_prompt_tokens: 32_768,
            max_output_tokens: 4_096,
            max_context_tokens: 36_864,
            default_model: "accord".to_string(),
            idle_unload: None,
        }
    }
}

impl GatewayConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.bind.ip().is_loopback() && self.api_keys.is_empty() {
            bail!(
                "refusing to bind non-loopback gateway address {} without API bearer auth (--api-key-from file:<path>|env:<VAR>|stdin, or ACCORD_API_KEY)",
                self.bind
            );
        }
        let mut seen = BTreeSet::new();
        for entry in &self.api_keys {
            ensure!(!entry.owner_id.is_empty(), "API key owner_id must not be empty");
            ensure!(
                seen.insert(*entry.digest()),
                "duplicate API key token assigned to multiple entries"
            );
        }
        ensure!(self.max_connections >= 1, "max_connections must be >= 1");
        ensure!(self.max_header_bytes >= 1024, "max_header_bytes must be >= 1024");
        ensure!(self.max_body_bytes >= 256, "max_body_bytes must be >= 256");
        ensure!(
            !self.read_timeout.is_zero(),
            "read_timeout must be > 0"
        );
        ensure!(
            !self.sse_write_timeout.is_zero(),
            "sse_write_timeout must be > 0"
        );
        ensure!(
            !self.sse_keepalive_interval.is_zero(),
            "sse_keepalive_interval must be > 0"
        );
        ensure!(
            !self.queue_wait_timeout.is_zero(),
            "queue_wait_timeout must be > 0"
        );
        ensure!(self.max_prompt_tokens >= 1, "max_prompt_tokens must be >= 1");
        ensure!(self.max_output_tokens >= 1, "max_output_tokens must be >= 1");
        ensure!(
            self.max_context_tokens >= self.max_output_tokens,
            "max_context_tokens must be >= max_output_tokens"
        );
        if let Some(d) = self.idle_unload {
            ensure!(!d.is_zero(), "idle_unload duration must be > 0 when set");
        }
        Ok(())
    }

    pub(crate) fn authenticate_bearer(&self, raw_auth_header: Option<&[u8]>) -> Option<String> {
        if self.api_keys.is_empty() {
            return if self.bind.ip().is_loopback() {
                Some("local".to_string())
            } else {
                None
            };
        }
        let raw = raw_auth_header?;
        let rest = if raw.len() >= 7 && raw[..7].eq_ignore_ascii_case(b"Bearer ") {
            &raw[7..]
        } else {
            return None;
        };
        let token = trim_ascii_bytes(rest);
        if !is_valid_bearer_token(token) {
            return None;
        }
        let candidate_digest = sha256(token);
        let mut matched: Option<String> = None;
        for entry in &self.api_keys {
            if entry.matches_digest(&candidate_digest) && matched.is_none() {
                matched = Some(entry.owner_id.clone());
            }
        }
        matched
    }
}

fn trim_ascii_bytes(mut b: &[u8]) -> &[u8] {
    while let Some(&first) = b.first() {
        if first == b' ' || first == b'\t' {
            b = &b[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = b.last() {
        if last == b' ' || last == b'\t' {
            b = &b[..b.len() - 1];
        } else {
            break;
        }
    }
    b
}

#[allow(dead_code)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TurnStep {
    Token(String),
    KeepAlive,
    Finished { finish_reason: String },
}

/// Stateful per-request generation session executed behind the Gateway's `active = 1` gate.
pub trait CompletionSession: Send {
    fn next_step(&mut self, cancel: &AtomicBool) -> Result<TurnStep>;
    /// Exact count of generated model tokens delivered so far, when distinct from the number
    /// of emitted UTF-8 text chunks (e.g. multi-byte UTF-8 codepoints spanning multiple tokens).
    fn generated_tokens(&self) -> Option<usize> {
        None
    }
    /// Return a reasoning closing tag (e.g. `"</think>"`) when the rendered prompt suffix leaves a
    /// reasoning block open so output parsers initialize in reasoning mode.
    fn initial_reasoning_close_tag(&self) -> Option<&str> {
        None
    }
    /// Finalize turn across all stages (`FinalizeTurn` barrier). Must succeed before `[DONE]`.
    fn finalize_turn(&mut self) -> Result<()>;
    /// Called automatically when a started turn aborts due to disconnect, timeout, error, or panic.
    fn abort_turn(&mut self) {}
}

/// RAII guard guaranteeing `session.abort_turn()` runs on disconnect, timeout, error, or panic
/// unless explicitly disarmed after `finalize_turn()` returns `Ok(())`.
pub(self) struct ActiveTurnGuard {
    session: Box<dyn CompletionSession>,
    finalized: bool,
}

impl ActiveTurnGuard {
    fn new(session: Box<dyn CompletionSession>) -> Self {
        Self { session, finalized: false }
    }

    fn session(&self) -> &dyn CompletionSession {
        self.session.as_ref()
    }

    fn session_mut(&mut self) -> &mut dyn CompletionSession {
        self.session.as_mut()
    }

    fn finalize(&mut self) -> Result<()> {
        self.session.finalize_turn()?;
        self.finalized = true;
        Ok(())
    }
}

impl Drop for ActiveTurnGuard {
    fn drop(&mut self) {
        if !self.finalized {
            self.session.abort_turn();
        }
    }
}

/// Backend invoked by the HTTP/SSE Gateway to run completions.
pub trait CompletionBackend: Send + Sync {
    /// Return `true` when the gateway is currently paused (workers unloaded).
    fn is_paused(&self) -> bool {
        false
    }

    /// Count exact prompt tokens over the rendered chat template (including roles & delimiters).
    fn count_prompt_tokens(&self, req: &ChatCompletionRequest) -> Result<usize>;

    fn start_turn(
        &self,
        req: &ChatCompletionRequest,
        owner_id: &str,
        max_output_tokens: usize,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn CompletionSession>>;
}

/// Render chat messages with explicit role delimiters for conservative default token counting.
#[cfg(test)]
pub fn render_chat_prompt(req: &ChatCompletionRequest) -> String {
    let mut out = String::new();
    for msg in &req.messages {
        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}

struct ConnectionPermit {
    counter: Arc<AtomicUsize>,
}

impl Drop for ConnectionPermit {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct GatewayServer {
    listener: TcpListener,
    local_addr: SocketAddr,
    cfg: Arc<GatewayConfig>,
    backend: Arc<dyn CompletionBackend>,
    sched: Arc<GatewayScheduler>,
    pause: Arc<GatewayPauseState>,
    open_conns: Arc<AtomicUsize>,
    shutdown: Arc<AtomicBool>,
    next_id: Arc<AtomicU64>,
}

impl GatewayServer {
    pub fn bind(cfg: GatewayConfig, backend: Arc<dyn CompletionBackend>) -> Result<Self> {
        Self::bind_with_pause_controller(cfg, backend, None)
    }

    pub fn bind_with_pause_controller(
        cfg: GatewayConfig,
        backend: Arc<dyn CompletionBackend>,
        controller: Option<Arc<dyn PauseController>>,
    ) -> Result<Self> {
        cfg.validate()?;
        let listener = TcpListener::bind(cfg.bind)
            .with_context(|| format!("failed to bind gateway on {}", cfg.bind))?;
        let local_addr = listener.local_addr()?;
        if !cfg.bind.ip().is_loopback() {
            eprintln!(
                "[accord][security] WARNING: gateway bound to non-loopback {} over plain HTTP; \
                 bearer API keys are NOT TLS-encrypted by Accord — run only inside a trusted LAN, \
                 WireGuard/Tailscale tunnel, or behind a TLS reverse proxy.",
                local_addr
            );
        }
        listener.set_nonblocking(true)?;
        let sched = GatewayScheduler::new(
            cfg.max_queue_len,
            cfg.max_queue_bytes,
            cfg.queue_wait_timeout,
        );
        let pause = GatewayPauseState::new(Arc::clone(&sched), controller);
        let wrapped_backend: Arc<dyn CompletionBackend> = Arc::new(PauseAwareBackend {
            inner: backend,
            pause: Arc::clone(&pause),
        });
        Ok(Self {
            listener,
            local_addr,
            cfg: Arc::new(cfg),
            backend: wrapped_backend,
            sched,
            pause,
            open_conns: Arc::new(AtomicUsize::new(0)),
            shutdown: Arc::new(AtomicBool::new(false)),
            next_id: Arc::new(AtomicU64::new(1)),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    #[allow(dead_code)]
    pub fn shutdown_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    #[allow(dead_code)]
    pub fn control_hooks(&self) -> Arc<dyn crate::run_state::ControlHooks> {
        Arc::clone(&self.pause) as Arc<dyn crate::run_state::ControlHooks>
    }

    #[allow(dead_code)]
    pub fn is_paused(&self) -> bool {
        self.pause.is_paused()
    }

    fn try_acquire_conn(&self) -> Option<ConnectionPermit> {
        let mut cur = self.open_conns.load(Ordering::Acquire);
        loop {
            if cur >= self.cfg.max_connections {
                return None;
            }
            match self.open_conns.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Some(ConnectionPermit {
                        counter: Arc::clone(&self.open_conns),
                    });
                }
                Err(actual) => cur = actual,
            }
        }
    }

    pub fn serve_until_shutdown(&self) -> Result<()> {
        while !self.shutdown.load(Ordering::Relaxed) && !crate::signal::is_interrupted() {
            match self.listener.accept() {
                Ok((mut stream, _peer)) => {
                    if stream.set_nonblocking(false).is_err() || stream.set_nodelay(true).is_err() {
                        continue;
                    }
                    let Some(conn_permit) = self.try_acquire_conn() else {
                        let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
                        let body = b"{\"error\":{\"message\":\"too many concurrent connections\",\"type\":\"rate_limit_error\"}}";
                        let hdr = format!(
                            "HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nContent-Length: {}\r\nRetry-After: 1\r\nConnection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(body);
                        let _ = stream.flush();
                        let _ = stream.shutdown(std::net::Shutdown::Write);
                        // Drain tiny buffered client header bytes briefly so Windows TCP does not
                        // emit RST before the client finishes reading the 429 response body.
                        let _ = stream.set_read_timeout(Some(Duration::from_millis(20)));
                        let mut sink = [0u8; 256];
                        let _ = std::io::Read::read(&mut stream, &mut sink);
                        continue;
                    };
                    let cfg = Arc::clone(&self.cfg);
                    let backend = Arc::clone(&self.backend);
                    let sched = Arc::clone(&self.sched);
                    let req_num = self.next_id.fetch_add(1, Ordering::Relaxed);
                    std::thread::spawn(move || {
                        let _permit = conn_permit;
                        let _ = http::handle_connection(
                            stream,
                            &cfg,
                            backend.as_ref(),
                            &sched,
                            req_num,
                        );
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    if let Some(idle_limit) = self.cfg.idle_unload
                        && !self.pause.is_paused()
                        && self.pause.idle_duration() >= idle_limit
                        && self.sched.snapshot() == (false, 0, 0)
                    {
                        let _ = self.pause.pause("idle_unload");
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(err) => {
                    if self.shutdown.load(Ordering::Relaxed) || crate::signal::is_interrupted() {
                        break;
                    }
                    return Err(err.into());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use std::io::Read;
    use std::net::TcpStream;
    use std::sync::Mutex;
    use std::time::Instant;

    struct DummySession;
    impl CompletionSession for DummySession {
        fn next_step(&mut self, _cancel: &AtomicBool) -> Result<TurnStep> {
            Ok(TurnStep::Finished {
                finish_reason: "stop".into(),
            })
        }
        fn finalize_turn(&mut self) -> Result<()> {
            Ok(())
        }
    }

    struct DummyBackend;
    impl CompletionBackend for DummyBackend {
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
            Ok(Box::new(DummySession))
        }
    }

    struct RecordingPauseController {
        pause_reasons: Mutex<Vec<String>>,
        resume_count: AtomicUsize,
    }

    impl PauseController for RecordingPauseController {
        fn on_pause(&self, reason: &str) -> Result<()> {
            self.pause_reasons.lock().unwrap().push(reason.to_string());
            Ok(())
        }
        fn on_resume(&self) -> Result<()> {
            self.resume_count.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    fn post_simple_chat(addr: SocketAddr) -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    #[test]
    fn gateway_config_rejects_zero_idle_unload_and_keepalive_defaults() {
        let def = GatewayConfig::default();
        assert_eq!(def.queue_wait_timeout, Duration::from_secs(300));
        assert_eq!(def.sse_keepalive_interval, Duration::from_secs(10));

        let cfg = GatewayConfig {
            idle_unload: Some(Duration::ZERO),
            ..GatewayConfig::default()
        };
        assert!(cfg.validate().is_err());

        let cfg_ka = GatewayConfig {
            sse_keepalive_interval: Duration::ZERO,
            ..GatewayConfig::default()
        };
        assert!(cfg_ka.validate().is_err());
    }

    #[test]
    fn gateway_manual_pause_returns_503_with_resume_hint_and_resume_restores_200() {
        let ctl = Arc::new(RecordingPauseController {
            pause_reasons: Mutex::new(Vec::new()),
            resume_count: AtomicUsize::new(0),
        });
        let cfg = GatewayConfig {
            bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            ..GatewayConfig::default()
        };
        let srv = Arc::new(
            GatewayServer::bind_with_pause_controller(cfg, Arc::new(DummyBackend), Some(ctl.clone()))
                .unwrap(),
        );
        let addr = srv.local_addr();
        let hooks = srv.control_hooks();
        let shutdown = srv.shutdown_flag();
        let srv_bg = Arc::clone(&srv);
        let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown().unwrap());

        let ok_rsp = post_simple_chat(addr);
        assert!(ok_rsp.starts_with("HTTP/1.1 200 OK"), "rsp={ok_rsp}");

        hooks.on_pause().unwrap();
        assert!(srv.is_paused());
        let paused_rsp = post_simple_chat(addr);
        assert!(
            paused_rsp.starts_with("HTTP/1.1 503 Service Unavailable"),
            "paused_rsp={paused_rsp}"
        );
        assert!(paused_rsp.contains("accord resume"), "paused_rsp={paused_rsp}");

        hooks.on_resume().unwrap();
        assert!(!srv.is_paused());
        let resumed_rsp = post_simple_chat(addr);
        assert!(resumed_rsp.starts_with("HTTP/1.1 200 OK"), "rsp={resumed_rsp}");
        assert_eq!(*ctl.pause_reasons.lock().unwrap(), vec!["manual"]);
        assert_eq!(ctl.resume_count.load(Ordering::SeqCst), 1);

        shutdown.store(true, Ordering::SeqCst);
        handle.join().unwrap();
    }

    #[test]
    fn gateway_idle_unload_automatically_pauses_after_idle_timeout() {
        let ctl = Arc::new(RecordingPauseController {
            pause_reasons: Mutex::new(Vec::new()),
            resume_count: AtomicUsize::new(0),
        });
        let cfg = GatewayConfig {
            bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            idle_unload: Some(Duration::from_millis(60)),
            ..GatewayConfig::default()
        };
        let srv = Arc::new(
            GatewayServer::bind_with_pause_controller(cfg, Arc::new(DummyBackend), Some(ctl.clone()))
                .unwrap(),
        );
        let addr = srv.local_addr();
        let shutdown = srv.shutdown_flag();
        let srv_bg = Arc::clone(&srv);
        let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown().unwrap());

        let deadline = Instant::now() + Duration::from_secs(2);
        while !srv.is_paused() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(15));
        }
        assert!(srv.is_paused(), "gateway should auto-pause after idle_unload");
        assert_eq!(*ctl.pause_reasons.lock().unwrap(), vec!["idle_unload"]);

        let rsp = post_simple_chat(addr);
        assert!(rsp.starts_with("HTTP/1.1 503 Service Unavailable"), "rsp={rsp}");

        shutdown.store(true, Ordering::SeqCst);
        handle.join().unwrap();
    }

    #[test]
    fn gateway_pause_blocks_turns_during_teardown_and_rolls_back_on_error() {
        use std::sync::mpsc;

        struct BlockingPauseController {
            entered_tx: Mutex<Option<mpsc::Sender<()>>>,
            release_rx: Mutex<Option<mpsc::Receiver<Result<()>>>>,
        }

        impl PauseController for BlockingPauseController {
            fn on_pause(&self, _reason: &str) -> Result<()> {
                if let Some(tx) = self.entered_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.release_rx.lock().unwrap().take() {
                    return rx.recv().unwrap();
                }
                Ok(())
            }
            fn on_resume(&self) -> Result<()> {
                Ok(())
            }
        }

        struct CountingBackend {
            start_calls: AtomicUsize,
        }

        impl CompletionBackend for CountingBackend {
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
                self.start_calls.fetch_add(1, Ordering::SeqCst);
                Ok(Box::new(DummySession))
            }
        }

        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let ctl = Arc::new(BlockingPauseController {
            entered_tx: Mutex::new(Some(entered_tx)),
            release_rx: Mutex::new(Some(release_rx)),
        });
        let backend = Arc::new(CountingBackend {
            start_calls: AtomicUsize::new(0),
        });
        let cfg = GatewayConfig {
            bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            ..GatewayConfig::default()
        };
        let srv = Arc::new(
            GatewayServer::bind_with_pause_controller(cfg, backend.clone(), Some(ctl)).unwrap(),
        );
        let addr = srv.local_addr();
        let hooks = srv.control_hooks();
        let shutdown = srv.shutdown_flag();
        let srv_bg = Arc::clone(&srv);
        let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown().unwrap());

        // Start pause on another thread; wait until `on_pause` teardown is in progress.
        let hooks_bg = Arc::clone(&hooks);
        let pause_thread = std::thread::spawn(move || hooks_bg.on_pause());
        entered_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("on_pause entered");

        // Request arriving MID-TEARDOWN must be rejected with 503 and NEVER call `start_turn`!
        let mid_rsp = post_simple_chat(addr);
        assert!(
            mid_rsp.starts_with("HTTP/1.1 503 Service Unavailable"),
            "mid-teardown request must get 503, got: {mid_rsp}"
        );
        assert_eq!(backend.start_calls.load(Ordering::SeqCst), 0);

        // Fail `on_pause`: paused state MUST roll back to false so traffic resumes immediately.
        release_tx.send(Err(anyhow::anyhow!("unload failed"))).unwrap();
        assert!(pause_thread.join().unwrap().is_err());
        assert!(!srv.is_paused());

        let after_rsp = post_simple_chat(addr);
        assert!(after_rsp.starts_with("HTTP/1.1 200 OK"), "after_rsp={after_rsp}");
        assert_eq!(backend.start_calls.load(Ordering::SeqCst), 1);

        shutdown.store(true, Ordering::SeqCst);
        handle.join().unwrap();
    }

    #[test]
    fn gateway_releases_turn_and_active_guard_before_writing_final_response() {
        use std::io::BufRead;

        struct SlowDropSession {
            dropped: Arc<AtomicBool>,
        }
        impl CompletionSession for SlowDropSession {
            fn next_step(&mut self, _cancel: &AtomicBool) -> Result<TurnStep> {
                Ok(TurnStep::Finished {
                    finish_reason: "stop".into(),
                })
            }
            fn finalize_turn(&mut self) -> Result<()> {
                Ok(())
            }
        }
        impl Drop for SlowDropSession {
            fn drop(&mut self) {
                std::thread::sleep(Duration::from_millis(20));
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        struct SlowDropBackend {
            dropped: Arc<AtomicBool>,
        }
        impl CompletionBackend for SlowDropBackend {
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
                Ok(Box::new(SlowDropSession {
                    dropped: Arc::clone(&self.dropped),
                }))
            }
        }

        let dropped = Arc::new(AtomicBool::new(false));
        let cfg = GatewayConfig {
            bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            ..GatewayConfig::default()
        };
        let srv = Arc::new(
            GatewayServer::bind_with_pause_controller(
                cfg,
                Arc::new(SlowDropBackend {
                    dropped: Arc::clone(&dropped),
                }),
                None,
            )
            .unwrap(),
        );
        let addr = srv.local_addr();
        let hooks = srv.control_hooks();
        let shutdown = srv.shutdown_flag();
        let srv_bg = Arc::clone(&srv);
        let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown().unwrap());

        // Buffered response: session and active guard must already be dropped upon 200 OK.
        let rsp = post_simple_chat(addr);
        assert!(rsp.starts_with("HTTP/1.1 200 OK"), "rsp={rsp}");
        assert!(dropped.load(Ordering::SeqCst), "session must drop before buffered response");
        hooks.on_pause().expect("pause must succeed immediately after buffered response");
        hooks.on_resume().unwrap();

        // SSE response: session and active guard must already be dropped upon `data: [DONE]`.
        dropped.store(false, Ordering::SeqCst);
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let body = r#"{"stream":true,"messages":[{"role":"user","content":"hi"}]}"#;
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut reader = std::io::BufReader::new(s);
        let mut line = String::new();
        let mut saw_done = false;
        while reader.read_line(&mut line).unwrap_or(0) > 0 {
            if line.trim() == "data: [DONE]" {
                saw_done = true;
                break;
            }
            line.clear();
        }
        assert!(saw_done, "expected terminal SSE [DONE] frame");
        assert!(dropped.load(Ordering::SeqCst), "session must drop before SSE [DONE]");
        hooks.on_pause().expect("pause must succeed immediately after SSE [DONE]");

        shutdown.store(true, Ordering::SeqCst);
        handle.join().unwrap();
    }

    #[test]
    fn gateway_sse_flushes_headers_before_prefill_and_drops_guard_before_start_error() {
        use std::io::BufRead;
        use std::sync::mpsc;

        struct BlockingErrorBackend {
            entered_tx: Mutex<Option<mpsc::Sender<()>>>,
            release_rx: Mutex<Option<mpsc::Receiver<()>>>,
        }
        impl CompletionBackend for BlockingErrorBackend {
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
                if let Some(tx) = self.entered_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
                if let Some(rx) = self.release_rx.lock().unwrap().take() {
                    let _ = rx.recv_timeout(Duration::from_secs(3));
                }
                anyhow::bail!("prefill boom")
            }
        }

        for (endpoint, body, expect_key) in [
            (
                "/v1/chat/completions",
                r#"{"stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
                "\"code\":\"server_error\"",
            ),
            (
                "/v1/responses",
                r#"{"stream":true,"input":"hi"}"#,
                "\"type\":\"error\"",
            ),
        ] {
            let (entered_tx, entered_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let backend = Arc::new(BlockingErrorBackend {
                entered_tx: Mutex::new(Some(entered_tx)),
                release_rx: Mutex::new(Some(release_rx)),
            });
            let cfg = GatewayConfig {
                bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
                ..GatewayConfig::default()
            };
            let srv = Arc::new(
                GatewayServer::bind_with_pause_controller(cfg, backend, None).unwrap(),
            );
            let addr = srv.local_addr();
            let hooks = srv.control_hooks();
            let shutdown = srv.shutdown_flag();
            let srv_bg = Arc::clone(&srv);
            let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown().unwrap());

            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let req = format!(
                "POST {endpoint} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len(),
            );
            s.write_all(req.as_bytes()).unwrap();

            entered_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("start_turn entered");

            // While `start_turn` is still blocked, headers + initial keep-alive MUST already arrive.
            let mut reader = std::io::BufReader::new(s);
            let mut status = String::new();
            reader.read_line(&mut status).unwrap();
            assert!(status.starts_with("HTTP/1.1 200 OK"), "{endpoint}: status={status}");
            let mut headers = String::new();
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                headers.push_str(&line);
            }
            assert!(headers.contains("text/event-stream"), "{endpoint}: headers={headers}");
            let mut ka = String::new();
            reader.read_line(&mut ka).unwrap();
            assert_eq!(ka, ": keep-alive\n", "{endpoint}: ka={ka:?}");
            let mut blank = String::new();
            reader.read_line(&mut blank).unwrap();
            assert_eq!(blank, "\n", "{endpoint}: blank={blank:?}");

            // Release prefill failure: client receives SSE error without [DONE], and guard drops first.
            release_tx.send(()).unwrap();
            let mut ev_line = String::new();
            reader.read_line(&mut ev_line).unwrap();
            assert_eq!(ev_line, "event: error\n", "{endpoint}: ev_line={ev_line:?}");
            let mut data_line = String::new();
            reader.read_line(&mut data_line).unwrap();
            assert!(
                data_line.contains("prefill boom") && data_line.contains(expect_key),
                "{endpoint}: data_line={data_line:?}"
            );
            hooks
                .on_pause()
                .expect("pause must succeed immediately after SSE start_turn error frame");
            let mut rest = String::new();
            let _ = reader.read_to_string(&mut rest);
            assert!(!rest.contains("[DONE]"), "{endpoint}: unexpected [DONE] in {rest:?}");

            shutdown.store(true, Ordering::SeqCst);
            handle.join().unwrap();
        }
    }
}
