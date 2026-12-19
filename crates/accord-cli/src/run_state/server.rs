//! Loopback token-authenticated control server (`LocalControlServer`) for `run_state`.
//!
//! Role: binds a `127.0.0.1:0` TCP listener, writes `0600` runtime state files, validates
//! 32-byte control tokens in constant time, and dispatches `STOP`, `PAUSE`, `RESUME`, and `STATUS`.
//! Inputs: `UpControlMeta` or agent bind metadata, shutdown `AtomicBool`, and optional `ControlHooks`.
//! Outputs: RAII `LocalControlServer` handle and single-line `OK`/`ERR` loopback responses.
//! Invariants: tokens and read buffers are zeroized after use; accepted connections run on bounded
//! worker threads so `STATUS` and `STOP` do not block behind slow `RESUME` reloads; `PAUSE`/`RESUME`
//! transitions are serialized; `Drop` joins the listener thread and removes the state file only if
//! it still belongs to `owner_pid`.

use super::{
    AGENT_STATE_FILE, AgentRunState, ControlHooks, ServiceLiveStatus, UP_STATE_FILE, UpControlMeta,
    UpRunState, ZeroizeToken, create_run_dir, now_unix_ms, run_state_dir,
};
use crate::keystore::write_secret_json_0600;
use accord_wire::{
    SHA256_BYTES, ct_eq_32, generate_nonce_32, hex_decode_32, hex_encode_32, zeroize_bytes,
};
use anyhow::{Context, Result};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const MAX_CONTROL_LINE_BYTES: usize = 512;
const CONTROL_IO_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_CONTROL_CONNS: usize = 16;

struct ControlConnPermit(Arc<AtomicUsize>);

impl Drop for ControlConnPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_acquire_conn_permit(counter: &Arc<AtomicUsize>) -> Option<ControlConnPermit> {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        if cur >= MAX_CONTROL_CONNS {
            return None;
        }
        match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(ControlConnPermit(Arc::clone(counter))),
            Err(actual) => cur = actual,
        }
    }
}

enum ControlTarget {
    Up {
        state: Box<Mutex<UpRunState>>,
        hooks: Option<Arc<dyn ControlHooks>>,
        paused: AtomicBool,
        transition_lock: Mutex<()>,
    },
    Agent,
}

/// RAII loopback control server that owns a `run/{up,agent}.json` file and removes it on drop.
pub struct LocalControlServer {
    control_addr: SocketAddr,
    state_file: PathBuf,
    owner_pid: u32,
    stop_listener: Arc<AtomicBool>,
    state_file_gate: Arc<Mutex<()>>,
    handle: Option<JoinHandle<()>>,
}

impl LocalControlServer {
    /// Start a local control server for `accord up` and write `<ACCORD_HOME>/run/up.json` (`0600`).
    #[allow(dead_code)]
    pub fn start_for_up(
        meta: UpControlMeta,
        shutdown: Arc<AtomicBool>,
        hooks: Option<Arc<dyn ControlHooks>>,
    ) -> Result<Self> {
        let dir = run_state_dir()?;
        Self::start_for_up_in(&dir, meta, shutdown, hooks)
    }

    pub(crate) fn start_for_up_in(
        run_dir: &Path,
        meta: UpControlMeta,
        shutdown: Arc<AtomicBool>,
        hooks: Option<Arc<dyn ControlHooks>>,
    ) -> Result<Self> {
        create_run_dir(run_dir)?;
        let (listener, control_addr, token_bytes, mut token_hex) = bind_control_listener()?;
        let pid = std::process::id();
        let initial_paused = hooks.as_ref().is_some_and(|h| h.is_paused());
        let state = UpRunState {
            pid,
            started_unix_ms: now_unix_ms(),
            group: meta.group,
            gateway_bind: meta.gateway_bind,
            model: meta.model,
            control_addr: control_addr.to_string(),
            control_token_hex: token_hex.clone(),
            paused: initial_paused,
            idle_unload_secs: meta.idle_unload_secs,
            stages: meta.stages,
        };
        unsafe { zeroize_bytes(token_hex.as_bytes_mut()) };
        let state_file = run_dir.join(UP_STATE_FILE);
        write_secret_json_0600(&state_file, &state)?;
        let target = Arc::new(ControlTarget::Up {
            state: Box::new(Mutex::new(state)),
            hooks,
            paused: AtomicBool::new(initial_paused),
            transition_lock: Mutex::new(()),
        });
        Self::spawn_loop(listener, control_addr, state_file, pid, token_bytes, shutdown, target)
    }

    /// Start a local control server for `accord link` and write `<ACCORD_HOME>/run/agent.json` (`0600`).
    #[allow(dead_code)]
    pub fn start_for_agent(bind: String, groups: Vec<String>, shutdown: Arc<AtomicBool>) -> Result<Self> {
        Self::start_for_agent_in(&run_state_dir()?, bind, groups, shutdown)
    }

    pub(crate) fn start_for_agent_in(
        run_dir: &Path,
        bind: String,
        groups: Vec<String>,
        shutdown: Arc<AtomicBool>,
    ) -> Result<Self> {
        create_run_dir(run_dir)?;
        let (listener, control_addr, token_bytes, mut token_hex) = bind_control_listener()?;
        let pid = std::process::id();
        let state = AgentRunState {
            pid,
            started_unix_ms: now_unix_ms(),
            bind,
            groups,
            control_addr: control_addr.to_string(),
            control_token_hex: token_hex.clone(),
        };
        unsafe { zeroize_bytes(token_hex.as_bytes_mut()) };
        let state_file = run_dir.join(AGENT_STATE_FILE);
        write_secret_json_0600(&state_file, &state)?;
        Self::spawn_loop(listener, control_addr, state_file, pid, token_bytes, shutdown, Arc::new(ControlTarget::Agent))
    }

    #[allow(dead_code)]
    pub fn control_addr(&self) -> SocketAddr { self.control_addr }

    fn spawn_loop(
        listener: TcpListener,
        control_addr: SocketAddr,
        state_file: PathBuf,
        owner_pid: u32,
        token_bytes: [u8; SHA256_BYTES],
        shutdown: Arc<AtomicBool>,
        target: Arc<ControlTarget>,
    ) -> Result<Self> {
        let stop_listener = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_listener);
        let state_file_gate = Arc::new(Mutex::new(()));
        let state_file_gate_bg = Arc::clone(&state_file_gate);
        let state_file_bg = Arc::new(state_file.clone());
        let token = Arc::new(ZeroizeToken(token_bytes));
        let active_conns = Arc::new(AtomicUsize::new(0));
        let handle = thread::Builder::new()
            .name("accord-local-ctl".into())
            .spawn(move || {
                let token_guard = token;
                while !stop_bg.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((mut stream, _peer)) => {
                            if stop_bg.load(Ordering::Acquire) {
                                break;
                            }
                            let Some(permit) = try_acquire_conn_permit(&active_conns) else {
                                let _ = stream.set_nonblocking(false);
                                let _ = stream.set_write_timeout(Some(CONTROL_IO_TIMEOUT));
                                let _ = stream.write_all(b"ERR too many concurrent control connections\n");
                                let _ = stream.flush();
                                continue;
                            };
                            let tok = Arc::clone(&token_guard);
                            let shutdown_c = Arc::clone(&shutdown);
                            let target_c = Arc::clone(&target);
                            let state_file_c = Arc::clone(&state_file_bg);
                            let stop_c = Arc::clone(&stop_bg);
                            let gate_c = Arc::clone(&state_file_gate_bg);
                            let _ = thread::Builder::new()
                                .name("accord-local-ctl-conn".into())
                                .spawn(move || {
                                    let _permit = permit;
                                    handle_control_conn(
                                        stream,
                                        &tok.0,
                                        &shutdown_c,
                                        &target_c,
                                        &state_file_c,
                                        &stop_c,
                                        &gate_c,
                                    );
                                });
                        }
                        Err(_) => thread::sleep(Duration::from_millis(20)),
                    }
                }
            })
            .context("failed to spawn local control listener thread")?;
        Ok(Self {
            control_addr,
            state_file,
            owner_pid,
            stop_listener,
            state_file_gate,
            handle: Some(handle),
        })
    }
}

impl Drop for LocalControlServer {
    fn drop(&mut self) {
        self.stop_listener.store(true, Ordering::Release);
        let _ = TcpStream::connect_timeout(&self.control_addr, Duration::from_millis(50));
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        // Serialize removal against any finishing pause/resume worker so it cannot recreate the file.
        let _gate = self.state_file_gate.lock().unwrap_or_else(|e| e.into_inner());
        // Only remove the state file if it still belongs to our PID (or cannot be parsed).
        let should_remove = match fs::read_to_string(&self.state_file) {
            Ok(mut raw) => {
                let owner_matches = serde_json::from_str::<serde_json::Value>(&raw)
                    .ok()
                    .and_then(|v| v.get("pid").and_then(|p| p.as_u64()))
                    .is_none_or(|p| p == u64::from(self.owner_pid));
                unsafe { zeroize_bytes(raw.as_bytes_mut()) };
                owner_matches
            }
            Err(_) => false,
        };
        if should_remove {
            let _ = fs::remove_file(&self.state_file);
        }
    }
}

fn bind_control_listener() -> Result<(TcpListener, SocketAddr, [u8; SHA256_BYTES], String)> {
    let listener = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .context("failed to bind local control listener on 127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    listener.set_nonblocking(true)?;
    let token_bytes = generate_nonce_32()?;
    let token_hex = hex_encode_32(&token_bytes);
    Ok((listener, addr, token_bytes, token_hex))
}

fn handle_control_conn(
    mut stream: TcpStream,
    expected_token: &[u8; SHA256_BYTES],
    shutdown: &Arc<AtomicBool>,
    target: &Arc<ControlTarget>,
    state_file: &Path,
    stop_listener: &AtomicBool,
    state_file_gate: &Mutex<()>,
) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(CONTROL_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(CONTROL_IO_TIMEOUT));

    let mut line = String::new();
    let read_res = BufReader::new(&stream).take(MAX_CONTROL_LINE_BYTES as u64).read_line(&mut line);
    let reply = match read_res {
        Ok(0) | Err(_) => {
            unsafe { zeroize_bytes(line.as_bytes_mut()) };
            return;
        }
        Ok(_) => {
            let mut parts = line.trim().split_whitespace();
            let verb = parts.next().unwrap_or("");
            let tok_hex = parts.next().unwrap_or("");
            let auth_ok = parts.next().is_none()
                && hex_decode_32(tok_hex)
                    .map(|cand| ct_eq_32(&cand, expected_token))
                    .unwrap_or(false);
            let out = if !auth_ok {
                "ERR unauthorized\n".to_string()
            } else {
                dispatch_control_verb(verb, shutdown, target, state_file, stop_listener, state_file_gate)
            };
            unsafe { zeroize_bytes(line.as_bytes_mut()) };
            out
        }
    };
    let _ = stream.write_all(reply.as_bytes());
    let _ = stream.flush();
}

fn dispatch_control_verb(
    verb: &str,
    shutdown: &Arc<AtomicBool>,
    target: &Arc<ControlTarget>,
    state_file: &Path,
    stop_listener: &AtomicBool,
    state_file_gate: &Mutex<()>,
) -> String {
    match verb {
        "STOP" => {
            shutdown.store(true, Ordering::SeqCst);
            "OK\n".to_string()
        }
        "PAUSE" => apply_pause_transition(target, state_file, true, stop_listener, state_file_gate),
        "RESUME" => apply_pause_transition(target, state_file, false, stop_listener, state_file_gate),
        "STATUS" => match target.as_ref() {
            ControlTarget::Up { state, hooks, paused, .. } => {
                let is_paused = hooks
                    .as_ref()
                    .map_or_else(|| paused.load(Ordering::SeqCst), |h| h.is_paused());
                let idle_secs = hooks.as_ref().map_or(0, |h| h.idle_secs());
                let st = state.lock().unwrap_or_else(|e| e.into_inner());
                let live = ServiceLiveStatus::from_up_state(&st, is_paused, idle_secs);
                serde_json::to_string(&live)
                    .map(|json| format!("OK {json}\n"))
                    .unwrap_or_else(|e| format!("ERR serialize status failed: {e}\n"))
            }
            ControlTarget::Agent => "ERR status is only supported for `accord up`\n".to_string(),
        },
        _ => "ERR unknown command\n".to_string(),
    }
}

fn apply_pause_transition(
    target: &Arc<ControlTarget>,
    state_file: &Path,
    pause: bool,
    stop_listener: &AtomicBool,
    state_file_gate: &Mutex<()>,
) -> String {
    let ControlTarget::Up { state, hooks, paused, transition_lock } = target.as_ref() else {
        let op = if pause { "pause" } else { "resume" };
        return format!("ERR {op} is only supported for `accord up`\n");
    };
    let _tx_guard = transition_lock.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(h) = hooks {
        let res = if pause { h.on_pause() } else { h.on_resume() };
        if let Err(err) = res {
            return format!("ERR {err}\n");
        }
    }
    paused.store(pause, Ordering::SeqCst);
    if let Ok(mut st) = state.lock() {
        st.paused = pause;
        let _gate = state_file_gate.lock().unwrap_or_else(|e| e.into_inner());
        if !stop_listener.load(Ordering::Acquire) {
            let _ = write_secret_json_0600(state_file, &*st);
        }
    }
    "OK\n".to_string()
}
