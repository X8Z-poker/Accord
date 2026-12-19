//! Worker slot supervision, slice sidecar cache verification, upload state, and readiness probes.
//!
//! Role: manages `.sha256` sidecar fast cache checks, `SupervisedWorkerSlot` reaping and busy
//! locking, `ActiveSliceUpload` RAII cleanup, ephemeral port allocation, trace-log paths, and
//! authenticated `Ping` readiness polling for spawned workers.
//! Inputs: cache directories, worker slot mutexes, child process handles, and stage endpoints.
//! Outputs: `SupervisedWorkerSlot`, `ActiveSliceUpload`, cache check results, and readiness status.
//! Invariants: stale exited children are reaped before busy checks; uncommitted `.part` upload
//! files are deleted on drop; `wait_for_worker_ready` requires an exact authenticated `Ping` echo.

use super::log_pump::WorkerLogPump;
use crate::agent_cmd::HandoffSecretFile;
use crate::inprocess_worker::InProcessWorkerHandle;
use accord_engine::{SupervisedProcess, parse_hex_sha256, verify_file_digest_streaming};
use accord_wire::{
    AuthenticatedChannel, EdgeKind, FrameBounds, Sha256, StageRole, WireOp, ct_eq_32,
};
use anyhow::{Context, Result, bail, ensure};
use std::fs::{self, File};
use std::io::BufWriter;
use std::net::{IpAddr, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::AtomicU64;
use std::time::{Duration, Instant, UNIX_EPOCH};

pub(super) static UPLOAD_NONCE: AtomicU64 = AtomicU64::new(1);

pub(super) fn slice_sidecar_path(cache_dir: &Path, slice_sha256_lower: &str) -> PathBuf {
    cache_dir.join(format!("{slice_sha256_lower}.sha256"))
}

pub(super) fn file_stamp(path: &Path) -> Result<(u64, u128)> {
    let md = fs::metadata(path).with_context(|| format!("failed to stat {}", path.display()))?;
    let mtime_ns = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Ok((md.len(), mtime_ns))
}

pub(super) fn write_slice_sidecar_atomic(
    cache_dir: &Path,
    slice_sha256_lower: &str,
    len: u64,
    mtime_ns: u128,
) -> Result<()> {
    let final_path = slice_sidecar_path(cache_dir, slice_sha256_lower);
    let content = format!("{slice_sha256_lower} {len} {mtime_ns}\n");
    crate::fs_atomic::write_text_atomic(&final_path, &content)
}

/// Sidecar fast cache check: validate `(file_len, mtime_ns)` against an atomically written
/// `.sha256` sidecar to eliminate the redundant first full-file hash on warm boot (the spawned
/// worker still performs 1 full hardware-accelerated SHA-256 verification on the open handle it maps).
/// Falls back to streaming SHA-256 verification and backfills the sidecar if missing or stale.
pub(crate) fn check_slice_cached_fast(
    cache_dir: &Path,
    slice_sha256_lower: &str,
    exp_sha: &[u8; 32],
    expected_bytes: u64,
) -> bool {
    let path = cache_dir.join(format!("{slice_sha256_lower}.gguf"));
    let Ok(md) = fs::metadata(&path) else {
        return false;
    };
    if !md.is_file() || md.len() != expected_bytes {
        return false;
    }
    let cur_mtime_ns = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());

    let sidecar = slice_sidecar_path(cache_dir, slice_sha256_lower);
    if cur_mtime_ns > 0
        && let Ok(raw) = fs::read_to_string(&sidecar)
    {
        let mut parts = raw.split_whitespace();
        if let (Some(hex_tok), Some(len_s), Some(mt_s)) = (parts.next(), parts.next(), parts.next())
            && parts.next().is_none()
            && let Ok(saved_sha) = parse_hex_sha256(hex_tok)
            && ct_eq_32(&saved_sha, exp_sha)
            && len_s.parse::<u64>().ok() == Some(expected_bytes)
            && mt_s.parse::<u128>().ok() == Some(cur_mtime_ns)
        {
            return true;
        }
    }

    if verify_file_digest_streaming(&path, exp_sha).is_ok() {
        if cur_mtime_ns > 0 {
            let _ = write_slice_sidecar_atomic(
                cache_dir,
                slice_sha256_lower,
                expected_bytes,
                cur_mtime_ns,
            );
        }
        true
    } else {
        let _ = fs::remove_file(&sidecar);
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SupervisedWorkerRole {
    Stage,
    Expert,
}

impl SupervisedWorkerRole {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Stage => "stage",
            Self::Expert => "expert",
        }
    }
}

pub(crate) enum SupervisedWorkerKind {
    Subprocess {
        child: SupervisedProcess,
        _handoff: HandoffSecretFile,
        log_pump: Option<WorkerLogPump>,
    },
    InProcess(InProcessWorkerHandle),
}

pub(crate) struct SupervisedWorkerSlot {
    pub kind: SupervisedWorkerKind,
    pub owner_host: String,
    pub worker_gen: u64,
    pub worker_role: SupervisedWorkerRole,
}

impl SupervisedWorkerSlot {
    pub(crate) fn subprocess(
        child: SupervisedProcess,
        owner_host: String,
        worker_gen: u64,
        handoff: HandoffSecretFile,
    ) -> Self {
        Self {
            kind: SupervisedWorkerKind::Subprocess {
                child,
                _handoff: handoff,
                log_pump: None,
            },
            owner_host,
            worker_gen,
            worker_role: SupervisedWorkerRole::Stage,
        }
    }

    pub(crate) fn with_log_pump(mut self, pump: WorkerLogPump) -> Self {
        if let SupervisedWorkerKind::Subprocess {
            ref mut log_pump, ..
        } = self.kind
        {
            *log_pump = Some(pump);
        }
        self
    }

    pub(crate) fn pid(&self) -> Option<u32> {
        match &self.kind {
            SupervisedWorkerKind::Subprocess { child, .. } => Some(child.pid()),
            SupervisedWorkerKind::InProcess(_) => Some(std::process::id()),
        }
    }

    pub(crate) fn in_process(
        handle: InProcessWorkerHandle,
        owner_host: String,
        worker_gen: u64,
    ) -> Self {
        Self {
            kind: SupervisedWorkerKind::InProcess(handle),
            owner_host,
            worker_gen,
            worker_role: SupervisedWorkerRole::Stage,
        }
    }

    pub(crate) fn with_worker_role(mut self, role: SupervisedWorkerRole) -> Self {
        self.worker_role = role;
        self
    }

    /// Non-blocking liveness probe. Returns `true` if the worker has already exited (or cannot be
    /// polled), `false` if still running.
    pub fn has_exited(&mut self) -> bool {
        match &mut self.kind {
            SupervisedWorkerKind::Subprocess { child, .. } => match child.wait_timeout_ms(0) {
                Ok(None) => false,
                Ok(Some(_)) | Err(_) => true,
            },
            SupervisedWorkerKind::InProcess(handle) => handle.has_exited(),
        }
    }

    pub fn stop(&mut self) {
        match &mut self.kind {
            SupervisedWorkerKind::Subprocess {
                child, log_pump, ..
            } => {
                let _ = child.terminate_and_wait();
                if let Some(mut pump) = log_pump.take() {
                    pump.stop_and_drain();
                }
            }
            SupervisedWorkerKind::InProcess(handle) => {
                handle.stop_and_join();
            }
        }
    }
}

impl Drop for SupervisedWorkerSlot {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Automatically reap a crashed or exited worker child so stale slot handles never block
/// recovery or falsely report `BUSY`.
pub(crate) fn reap_if_exited(slot_guard: &mut Option<SupervisedWorkerSlot>) -> bool {
    if let Some(slot) = slot_guard.as_mut()
        && slot.has_exited()
    {
        if let Some(mut dead) = slot_guard.take() {
            dead.stop();
        }
        return true;
    }
    false
}

/// Inspect current worker liveness (reaping any exited child first), returning
/// `(worker_busy, active_owner_host)`.
pub(crate) fn active_worker_status(
    worker_slot: &Mutex<Option<SupervisedWorkerSlot>>,
) -> (bool, Option<String>) {
    let (busy, owner, _) = active_worker_snapshot(worker_slot);
    (busy, owner)
}

/// Inspect current active worker role (`"stage"` or `"expert"`), reaping any exited worker first.
pub(crate) fn active_worker_role(
    worker_slot: &Mutex<Option<SupervisedWorkerSlot>>,
) -> Option<&'static str> {
    active_worker_snapshot(worker_slot).2
}

/// Atomically inspect current worker liveness, owner host, and role (`"stage"` or `"expert"`),
/// reaping any exited worker first.
pub(crate) fn active_worker_snapshot(
    worker_slot: &Mutex<Option<SupervisedWorkerSlot>>,
) -> (bool, Option<String>, Option<&'static str>) {
    let mut guard = worker_slot.lock().unwrap_or_else(|e| e.into_inner());
    reap_if_exited(&mut guard);
    match guard.as_ref() {
        Some(slot) => (true, Some(slot.owner_host.clone()), Some(slot.worker_role.as_str())),
        None => (false, None, None),
    }
}

/// Return active supervised worker PIDs (reaping any exited worker first).
pub(crate) fn active_worker_pids(
    worker_slot: &Mutex<Option<SupervisedWorkerSlot>>,
) -> Vec<u32> {
    let mut guard = worker_slot.lock().unwrap_or_else(|e| e.into_inner());
    reap_if_exited(&mut guard);
    match guard.as_ref().and_then(SupervisedWorkerSlot::pid) {
        Some(pid) if pid > 0 => vec![pid],
        _ => Vec::new(),
    }
}

/// Verify `req_host_id` is allowed to acquire the single active worker slot (reaping any crashed
/// child first). Returns a clear `BUSY` error if another Host currently owns a live worker.
pub(crate) fn check_worker_slot_busy_for_host(
    worker_slot: &Mutex<Option<SupervisedWorkerSlot>>,
    req_host_id: &str,
) -> Result<()> {
    let mut guard = worker_slot.lock().unwrap_or_else(|e| e.into_inner());
    reap_if_exited(&mut guard);
    if let Some(existing) = guard.as_ref()
        && existing.owner_host != req_host_id
    {
        bail!(
            "BUSY: active worker owned by host '{}' (stop it or wait until it finishes before starting host '{}')",
            existing.owner_host,
            req_host_id
        );
    }
    Ok(())
}

pub(crate) const SLICE_UPLOAD_WRITER_BUF_BYTES: usize = 1024 * 1024;

pub(crate) struct ActiveSliceUpload {
    pub slice_sha256: String,
    pub expected_sha: [u8; 32],
    pub expected_bytes: u64,
    pub written_bytes: u64,
    pub hasher: Sha256,
    pub part_path: PathBuf,
    pub file: Option<BufWriter<File>>,
    pub committed: bool,
    pub failed_err: Option<String>,
}

impl Drop for ActiveSliceUpload {
    fn drop(&mut self) {
        self.file.take();
        if !self.committed {
            let _ = fs::remove_file(&self.part_path);
        }
    }
}

pub(crate) fn pick_free_port(ip: IpAddr) -> Result<SocketAddr> {
    let tmp = TcpListener::bind(SocketAddr::new(ip, 0))
        .with_context(|| format!("failed to allocate ephemeral port on {ip}"))?;
    let addr = tmp.local_addr()?;
    drop(tmp);
    Ok(addr)
}

/// Resolve a race-free per-stage trace log path for local stages.
/// When `local_stage_count > 1`, inserts `.s{stage_id}` before the file extension.
pub(crate) fn stage_trace_log_path(
    base: &Path,
    stage_id: u16,
    local_stage_count: usize,
) -> PathBuf {
    if local_stage_count <= 1 {
        return base.to_path_buf();
    }
    let stem = base.file_stem().and_then(|s| s.to_str()).unwrap_or("stage");
    let name = match base.extension().and_then(|e| e.to_str()) {
        Some(ext) if !ext.is_empty() => format!("{stem}.s{stage_id}.{ext}"),
        _ => format!("{stem}.s{stage_id}"),
    };
    match base.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(name),
        _ => PathBuf::from(name),
    }
}

fn probe_worker_ping_once(
    stage_addr: SocketAddr,
    edge_secret: &[u8],
    initiator_host_id: &str,
    responder_id: &str,
    role: StageRole,
) -> bool {
    if let Ok(sock) = TcpStream::connect_timeout(&stage_addr, Duration::from_millis(200)) {
        let _ = sock.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = sock.set_write_timeout(Some(Duration::from_secs(2)));
        if let Ok(mut ch) = AuthenticatedChannel::connect_initiator(
            sock,
            edge_secret,
            EdgeKind::HostToWorker,
            StageRole::Host,
            role,
            initiator_host_id,
            responder_id,
            FrameBounds::handshake_only(),
        ) && ch.send_frame(WireOp::Ping, 0, b"ok").is_ok()
            && matches!(
                ch.recv_frame(),
                Ok(Some((hdr, body))) if hdr.op == WireOp::Ping && body == b"ok"
            )
        {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn wait_for_worker_ready(
    child: &mut SupervisedProcess,
    stage_addr: SocketAddr,
    edge_secret: &[u8],
    initiator_host_id: &str,
    responder_id: &str,
    role: StageRole,
    worker_role: SupervisedWorkerRole,
    timeout: Duration,
) -> Result<()> {
    let role_label = worker_role.as_str();
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(code) = child.wait_timeout_ms(50)? {
            if let Some(tail) = child.read_stderr_tail(20) {
                bail!(
                    "{role_label} worker process (pid={}) exited prematurely with code {code}\nworker stderr:\n{tail}",
                    child.pid()
                );
            }
            bail!(
                "{role_label} worker process (pid={}) exited prematurely with code {code}",
                child.pid()
            );
        }
        if probe_worker_ping_once(stage_addr, edge_secret, initiator_host_id, responder_id, role) {
            return Ok(());
        }
        ensure!(
            Instant::now() < deadline,
            "timed out waiting for {role_label} worker on {stage_addr} to become ready"
        );
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn wait_for_inprocess_worker_ready(
    handle: &mut InProcessWorkerHandle,
    stage_addr: SocketAddr,
    edge_secret: &[u8],
    initiator_host_id: &str,
    responder_id: &str,
    role: StageRole,
    worker_role: SupervisedWorkerRole,
    timeout: Duration,
) -> Result<()> {
    let role_label = worker_role.as_str();
    let deadline = Instant::now() + timeout;
    loop {
        if handle.has_exited() {
            let code = handle.exit_code();
            let err_msg = handle.last_error_message();
            handle.stop_and_join();
            if let Some(msg) = err_msg.filter(|s| !s.trim().is_empty()) {
                bail!("in-process {role_label} worker exited prematurely with code {code}: {msg}");
            }
            bail!("in-process {role_label} worker exited prematurely with code {code}");
        }
        if probe_worker_ping_once(stage_addr, edge_secret, initiator_host_id, responder_id, role) {
            return Ok(());
        }
        if Instant::now() >= deadline {
            handle.stop_and_join();
            bail!("timed out waiting for in-process {role_label} worker on {stage_addr} to become ready");
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}
