//! Bounded agent log ring state, subprocess stderr log pump, and performance summary parser.
//!
//! Role: holds the shared `AgentLogRing` and latest parsed `PerfSummary`, tails subprocess
//! worker stderr files on a dedicated background thread into the ring, and extracts
//! best-effort performance summaries from `--selftest-perf` / `[accord-remote]` /
//! `[accord-wrapper]` output lines.
//! Inputs: worker stderr log file paths, `AgentLogRole`, source labels, and raw log lines.
//! Outputs: `AgentRpcState`, RAII `WorkerLogPump`, and `Option<PerfSummary>`.
//! Invariants: never blocks inference or RPC handlers; line buffers are bounded by
//! `MAX_AGENT_LOG_LINE_BYTES`; `stop_and_drain` flushes trailing lines and unlinks temp files.

use accord_wire::{
    AgentLogRing, AgentLogRole, MAX_AGENT_LOG_LINE_BYTES, PerfSummary, generate_nonce_32,
    hex_encode_32,
};
use anyhow::{Context, Result, bail};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const PUMP_POLL_INTERVAL: Duration = Duration::from_millis(50);
const PUMP_READ_CHUNK_BYTES: usize = 4_096;

/// Shared observability state owned by `ManagedAgentServer` and passed into `agent_rpc`.
#[derive(Clone, Debug, Default)]
pub struct AgentRpcState {
    log_ring: AgentLogRing,
    last_perf_summary: Arc<Mutex<Option<PerfSummary>>>,
}

impl AgentRpcState {
    /// Create a fresh observability state with standard bounded `AgentLogRing` limits.
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrow the underlying bounded `AgentLogRing`.
    pub fn log_ring(&self) -> &AgentLogRing {
        &self.log_ring
    }

    /// Record an agent-lifecycle log line under `AgentLogRole::Agent`.
    pub fn push_agent_log(&self, text: impl AsRef<str>) -> u64 {
        self.log_ring.push_now(AgentLogRole::Agent, "agent", text)
    }

    /// Record a worker output line under `role` and opportunistically update `last_perf_summary`.
    pub fn push_worker_line(&self, role: AgentLogRole, source: &str, line: &str) -> u64 {
        let ts_ms = now_unix_ms();
        let seq = self.log_ring.push(role, source, ts_ms, line);
        if let Some(summary) = parse_perf_summary_line(line, ts_ms) {
            self.set_perf_summary(summary);
        }
        seq
    }

    /// Return the most recently captured `PerfSummary`, if any.
    pub fn last_perf_summary(&self) -> Option<PerfSummary> {
        self.last_perf_summary
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Replace the cached `PerfSummary` snapshot.
    pub fn set_perf_summary(&self, summary: PerfSummary) {
        *self
            .last_perf_summary
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(summary);
    }
}

fn verify_private_dir_meta(dir: &Path, meta: &fs::Metadata) -> Result<()> {
    if meta.file_type().is_symlink() || !meta.is_dir() {
        bail!(
            "refusing non-directory or symlink log directory {}",
            dir.display()
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        unsafe extern "C" {
            fn geteuid() -> u32;
        }
        if meta.uid() != unsafe { geteuid() } {
            bail!(
                "refusing log directory {} not owned by current user",
                dir.display()
            );
        }
        if (meta.mode() & 0o077) != 0 {
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
                .with_context(|| format!("failed to chmod 0700 {}", dir.display()))?;
        }
    }
    Ok(())
}

fn ensure_private_dir_no_symlink(dir: &Path) -> Result<()> {
    let meta = match fs::symlink_metadata(dir) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::DirBuilderExt;
                let mut builder = fs::DirBuilder::new();
                builder.mode(0o700);
                match builder.create(dir) {
                    Ok(()) => {}
                    Err(ce) if ce.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(ce) => {
                        return Err(ce).with_context(|| {
                            format!("failed to create private log directory {}", dir.display())
                        });
                    }
                }
            }
            #[cfg(not(unix))]
            {
                match fs::create_dir(dir) {
                    Ok(()) => {}
                    Err(ce) if ce.kind() == std::io::ErrorKind::AlreadyExists => {}
                    Err(ce) => {
                        return Err(ce).with_context(|| {
                            format!("failed to create log directory {}", dir.display())
                        });
                    }
                }
            }
            fs::symlink_metadata(dir)
                .with_context(|| format!("failed to inspect log directory {}", dir.display()))?
        }
        Err(e) => {
            return Err(e)
                .with_context(|| format!("failed to inspect log directory {}", dir.display()));
        }
    };
    verify_private_dir_meta(dir, &meta)
}

fn resolve_private_worker_log_dir() -> Result<PathBuf> {
    if let Ok(base) = crate::keystore::accord_data_dir() {
        let run_dir = base.join("run");
        ensure_private_dir_no_symlink(&run_dir)?;
        let logs_dir = run_dir.join("logs");
        ensure_private_dir_no_symlink(&logs_dir)?;
        return Ok(logs_dir);
    }
    static FALLBACK_LOG_DIR: OnceLock<PathBuf> = OnceLock::new();
    if let Some(existing) = FALLBACK_LOG_DIR.get() {
        ensure_private_dir_no_symlink(existing)?;
        return Ok(existing.clone());
    }
    let nonce = generate_nonce_32()?;
    let rand_hex = hex_encode_32(&nonce);
    let cand = std::env::temp_dir().join(format!(
        "accord_worker_logs_{}_{}",
        std::process::id(),
        &rand_hex[..16]
    ));
    ensure_private_dir_no_symlink(&cand)?;
    let _ = FALLBACK_LOG_DIR.set(cand.clone());
    Ok(cand)
}

/// Unique temporary stderr capture path in a private `0700` directory with an unpredictable
/// OS-CSPRNG hex suffix (defending against symlink and filename-prediction attacks).
pub(crate) fn worker_stderr_log_path(tag: &str) -> Result<PathBuf> {
    let dir = resolve_private_worker_log_dir()?;
    let nonce = generate_nonce_32()?;
    let rand_hex = hex_encode_32(&nonce);
    let safe_tag: String = tag
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    Ok(dir.join(format!(
        "accord_worker_stderr_{}_{}_{}.log",
        std::process::id(),
        safe_tag,
        &rand_hex[..32]
    )))
}

/// Background thread tailing a subprocess worker's stderr log file into `AgentRpcState`.
pub(crate) struct WorkerLogPump {
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
    path: PathBuf,
    cleanup_on_drop: bool,
}

impl WorkerLogPump {
    /// Start pumping appended lines from `path` into `state` under `role` and `source`.
    pub(crate) fn start(
        path: PathBuf,
        role: AgentLogRole,
        source: String,
        state: AgentRpcState,
        cleanup_on_drop: bool,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let path_bg = path.clone();
        let join = std::thread::Builder::new()
            .name("accord-worker-log-pump".into())
            .spawn(move || pump_stderr_file_loop(path_bg, role, source, state, stop_bg))
            .ok();
        Self {
            stop,
            join,
            path,
            cleanup_on_drop,
        }
    }

    /// Stop the pump thread, wait for its final EOF drain pass, and optionally unlink the file.
    pub(crate) fn stop_and_drain(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
        if self.cleanup_on_drop {
            let _ = fs::remove_file(&self.path);
        }
    }
}

impl Drop for WorkerLogPump {
    fn drop(&mut self) {
        self.stop_and_drain();
    }
}

fn pump_stderr_file_loop(
    path: PathBuf,
    role: AgentLogRole,
    source: String,
    state: AgentRpcState,
    stop: Arc<AtomicBool>,
) {
    let mut file: Option<File> = None;
    let mut pending: Vec<u8> = Vec::with_capacity(512);
    let mut chunk = [0u8; PUMP_READ_CHUNK_BYTES];

    loop {
        if file.is_none() {
            file = File::open(&path).ok();
        }
        let mut read_any = false;
        if let Some(ref mut f) = file {
            loop {
                match f.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => {
                        read_any = true;
                        consume_bytes(&chunk[..n], &mut pending, role, &source, &state);
                    }
                    Err(_) => break,
                }
            }
        }
        if stop.load(Ordering::Acquire) {
            if file.is_none() {
                file = File::open(&path).ok();
            }
            if let Some(ref mut f) = file {
                loop {
                    match f.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => consume_bytes(&chunk[..n], &mut pending, role, &source, &state),
                    }
                }
            }
            flush_pending_line(&mut pending, role, &source, &state);
            break;
        }
        if !read_any {
            std::thread::sleep(PUMP_POLL_INTERVAL);
        }
    }
}

fn consume_bytes(
    bytes: &[u8],
    pending: &mut Vec<u8>,
    role: AgentLogRole,
    source: &str,
    state: &AgentRpcState,
) {
    for &b in bytes {
        if b == b'\n' {
            flush_pending_line(pending, role, source, state);
        } else {
            if pending.len() < MAX_AGENT_LOG_LINE_BYTES {
                pending.push(b);
            }
        }
    }
}

fn flush_pending_line(
    pending: &mut Vec<u8>,
    role: AgentLogRole,
    source: &str,
    state: &AgentRpcState,
) {
    while matches!(pending.last(), Some(b'\r' | b'\n')) {
        pending.pop();
    }
    if pending.is_empty() {
        return;
    }
    let text = String::from_utf8_lossy(pending);
    if !text.trim().is_empty() {
        state.push_worker_line(role, source, &text);
    }
    pending.clear();
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Best-effort parser extracting a `PerfSummary` from `--selftest-perf`, `[accord-remote]`,
/// or `[accord-wrapper]` diagnostic summary lines.
pub(crate) fn parse_perf_summary_line(line: &str, ts_ms: u64) -> Option<PerfSummary> {
    let trimmed = line.trim();
    let (prefix, rest) = if let Some(r) = trimmed.strip_prefix("[SELFTEST-PERF]") {
        ("selftest-perf", r.trim())
    } else if let Some(r) = trimmed.strip_prefix("[accord-remote]") {
        ("accord-remote", r.trim())
    } else if let Some(r) = trimmed.strip_prefix("[accord-wrapper]") {
        ("accord-wrapper", r.trim())
    } else {
        return None;
    };

    let eff_bw_gbs = extract_key_f32(rest, "eff_bw=")
        .or_else(|| extract_key_f32(rest, "bw="))
        .or_else(|| extract_unit_f32(rest, "GB/s"));
    let median_us = extract_key_f32(rest, "median_us=")
        .or_else(|| extract_key_f32(rest, "p50_us="))
        .or_else(|| extract_key_f32(rest, "median="))
        .or_else(|| extract_key_f32(rest, "p50="))
        .or_else(|| extract_key_f32(rest, "total="))
        .or_else(|| extract_key_f32(rest, "median_ms=").map(|ms| ms * 1_000.0))
        .or_else(|| extract_key_f32(rest, "p50_ms=").map(|ms| ms * 1_000.0));

    if eff_bw_gbs.is_none() && median_us.is_none() {
        return None;
    }

    let label = if prefix == "selftest-perf" {
        match rest.split_whitespace().next() {
            Some(tok) if !tok.contains('=') && tok != "PASS" && tok != "FAIL" => {
                format!("{prefix}:{tok}")
            }
            _ => prefix.to_string(),
        }
    } else {
        prefix.to_string()
    };

    Some(PerfSummary {
        label,
        eff_bw_gbs,
        median_us,
        ts_ms: Some(ts_ms),
    })
}

fn extract_key_f32(text: &str, key: &str) -> Option<f32> {
    let idx = text.find(key)?;
    let tail = &text[idx + key.len()..];
    parse_leading_nonneg_f32(tail)
}

fn extract_unit_f32(text: &str, unit: &str) -> Option<f32> {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    for pair in tokens.windows(2) {
        let rhs = pair[1].trim_end_matches([',', ';', ')', ']']);
        if rhs.eq_ignore_ascii_case(unit) {
            let lhs = pair[0].trim_start_matches(['(', '[']);
            if let Some(v) = parse_leading_nonneg_f32(lhs) {
                return Some(v);
            }
        }
    }
    None
}

fn parse_leading_nonneg_f32(s: &str) -> Option<f32> {
    let mut end = 0usize;
    let mut saw_digit = false;
    let mut saw_dot = false;
    for (i, ch) in s.char_indices() {
        if ch.is_ascii_digit() {
            saw_digit = true;
            end = i + ch.len_utf8();
        } else if ch == '.' && !saw_dot {
            saw_dot = true;
            end = i + 1;
        } else {
            break;
        }
    }
    if !saw_digit {
        return None;
    }
    let val = s[..end].parse::<f32>().ok()?;
    (val.is_finite() && val >= 0.0).then_some(val)
}
