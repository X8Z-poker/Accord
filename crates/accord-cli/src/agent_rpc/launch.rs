//! Probe and stage-worker launch helpers for Island Agent RPC dispatch.
//!
//! Role: executes `AgentControlReq::Probe` and the spawn/readiness-wait portion of
//! `AgentControlReq::StartWorker` for both subprocess engine plugins and in-process backends.
//! Inputs: island/host identifiers, derived edge secrets, launch argv, worker slot mutex, and
//! optional `InProcessWorkerBackend`.
//! Outputs: `AgentControlRsp::Probe` or `AgentControlRsp::WorkerStarted` with a registered slot.
//! Invariants: in-process mode never spawns subprocesses or creates `HandoffSecretFile`s; worker
//! slot locking enforces cross-host `BUSY` isolation and reaps exited workers before replacement.

use super::WORKER_GEN_SEQ;
use super::log_pump::{AgentRpcState, WorkerLogPump, worker_stderr_log_path};
use super::supervision::{
    SupervisedWorkerRole, SupervisedWorkerSlot, active_worker_status, reap_if_exited,
    wait_for_inprocess_worker_ready, wait_for_worker_ready,
};
use crate::agent_cmd::{HandoffSecretFile, spawn_with_credential_handoff};
use crate::inprocess_worker::{InProcessWorkerBackend, probe_inprocess_backend};
use crate::keystore::{discover_engine_bin, discover_named_engine_bin};
use crate::probe::{LocalProbeReport, ProbeOptions, run_local_probe_with_options};
use crate::secrets::SecretString;
use accord_engine::{ChildSpawnSpec, parse_hex_sha256};
use accord_wire::{
    AgentControlRsp, AgentLogRole, StageRole, derive_edge_secret, generate_nonce_32,
    hex_encode_32, zeroize_bytes,
};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

const LOCAL_HW_PROBE_CACHE_TTL: Duration = Duration::from_secs(5);
const MAX_HW_PROBE_CACHE_ENTRIES: usize = 8;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct HwProbeCacheKey {
    cache_dir: PathBuf,
    cache_dir_modified: Option<SystemTime>,
    engine_bin: Option<PathBuf>,
    engine_len: Option<u64>,
    engine_modified: Option<SystemTime>,
}

struct CachedHwProbe {
    report: LocalProbeReport,
    inserted_at: Instant,
}

fn hw_probe_cache() -> &'static Mutex<HashMap<HwProbeCacheKey, CachedHwProbe>> {
    static CACHE: OnceLock<Mutex<HashMap<HwProbeCacheKey, CachedHwProbe>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn hw_probe_cache_key(cache_dir: &Path, engine_bin: Option<&Path>) -> HwProbeCacheKey {
    let cache_dir_canon = fs::canonicalize(cache_dir).unwrap_or_else(|_| cache_dir.to_path_buf());
    let cache_dir_modified = fs::metadata(cache_dir).and_then(|m| m.modified()).ok();
    let (engine_canon, engine_len, engine_modified) = match engine_bin {
        Some(bin) => {
            let meta = fs::metadata(bin).ok();
            let canon = fs::canonicalize(bin).unwrap_or_else(|_| bin.to_path_buf());
            (
                Some(canon),
                meta.as_ref().map(fs::Metadata::len),
                meta.and_then(|m| m.modified().ok()),
            )
        }
        None => (None, None, None),
    };
    HwProbeCacheKey {
        cache_dir: cache_dir_canon,
        cache_dir_modified,
        engine_bin: engine_canon,
        engine_len,
        engine_modified,
    }
}

fn run_cached_local_hw_probe_with<F>(
    cache: &Mutex<HashMap<HwProbeCacheKey, CachedHwProbe>>,
    key: HwProbeCacheKey,
    now: Instant,
    ttl: Duration,
    probe_fn: F,
) -> Result<LocalProbeReport>
where
    F: FnOnce() -> Result<LocalProbeReport>,
{
    if let Some(hit) = cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&key)
        .filter(|entry| now.saturating_duration_since(entry.inserted_at) < ttl)
    {
        return Ok(hit.report.clone());
    }
    let report = probe_fn()?;
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    if !guard.contains_key(&key)
        && guard.len() >= MAX_HW_PROBE_CACHE_ENTRIES
        && let Some(oldest) = guard
            .iter()
            .min_by_key(|(_, v)| v.inserted_at)
            .map(|(k, _)| k.clone())
    {
        guard.remove(&oldest);
    }
    guard.insert(
        key,
        CachedHwProbe {
            report: report.clone(),
            inserted_at: now,
        },
    );
    Ok(report)
}

struct ZeroizeString(String);

impl Drop for ZeroizeString {
    fn drop(&mut self) {
        // SAFETY: overwriting UTF-8 bytes with ASCII NUL preserves UTF-8 validity before drop.
        unsafe {
            zeroize_bytes(self.0.as_bytes_mut());
        }
    }
}

struct ZeroizeBytes32([u8; 32]);

impl Drop for ZeroizeBytes32 {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

/// Validate and resolve a remote `StartWorker` model path against optional worker-local
/// `allowed_model_dirs` (plus `cache_dir`). When `allowed_model_dirs` is empty (default),
/// existing `local_model_override` paths are accepted for compatibility.
pub(crate) fn resolve_worker_model_path(
    local_model_override: Option<&str>,
    cache_dir: &Path,
    slice_sha256_hex: &str,
    allowed_model_dirs: &[String],
) -> Result<PathBuf> {
    let default_slice = cache_dir.join(format!("{}.gguf", slice_sha256_hex.to_ascii_lowercase()));
    let Some(ov) = local_model_override.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(default_slice);
    };
    let ov_path = Path::new(ov);
    if !allowed_model_dirs.is_empty() {
        ensure!(
            ov_path.is_file(),
            "local_model_override {} does not exist or is not a regular file",
            ov_path.display()
        );
        let canon_file = fs::canonicalize(ov_path)
            .with_context(|| format!("canonicalize local_model_override {}", ov_path.display()))?;
        let mut allowed = false;
        if let Ok(canon_cache) = fs::canonicalize(cache_dir)
            && canon_file.starts_with(&canon_cache)
        {
            allowed = true;
        }
        if !allowed {
            for root in allowed_model_dirs {
                if let Ok(canon_root) = fs::canonicalize(root)
                    && canon_file.starts_with(&canon_root)
                {
                    allowed = true;
                    break;
                }
            }
        }
        ensure!(
            allowed,
            "local_model_override {} is outside worker [local].allowed_model_dirs (and cache_dir)",
            ov_path.display()
        );
        return Ok(canon_file);
    }
    if ov_path.is_file() {
        Ok(ov_path.to_path_buf())
    } else {
        Ok(default_slice)
    }
}

/// Validate and resolve an optional cached companion draft GGUF slice (`<sha256>.gguf`).
pub(super) fn resolve_cached_draft_slice(
    cache_dir: &Path,
    draft_slice_sha256: Option<&str>,
) -> Result<Option<(PathBuf, String)>> {
    let Some(raw_hex) = draft_slice_sha256.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let _ = parse_hex_sha256(raw_hex)?;
    let lower = raw_hex.to_ascii_lowercase();
    let draft_path = cache_dir.join(format!("{lower}.gguf"));
    ensure!(
        draft_path.is_file(),
        "draft slice {} is not present on disk",
        draft_path.display()
    );
    Ok(Some((draft_path, lower)))
}

/// Handle `AgentControlReq::Probe` for either an in-process backend or subprocess plugins.
pub(super) fn handle_probe_rpc(
    island_id: &str,
    cache_dir: &Path,
    engine_bin_override: Option<&Path>,
    worker_slot: &Mutex<Option<SupervisedWorkerSlot>>,
    inprocess_backend: Option<&Arc<dyn InProcessWorkerBackend>>,
) -> Result<AgentControlRsp> {
    let (worker_busy, active_group) = active_worker_status(worker_slot);

    let (has_engine, hw, plugins_json) = if let Some(backend) = inprocess_backend {
        let (hw, plugins) = probe_inprocess_backend(backend.as_ref(), cache_dir)?;
        (true, hw, serde_json::to_string(&plugins).ok())
    } else {
        let local_cfg = crate::local_cfg::load_local_config().unwrap_or_default();
        let local_engine = (!local_cfg.local.engine.eq_ignore_ascii_case("auto"))
            .then_some(local_cfg.local.engine.as_str());
        let trusted_plugins = crate::plugin_caps::discover_trusted_plugins();
        let discovered_engine = discover_named_engine_bin(engine_bin_override, local_engine)
            .ok()
            .or_else(|| discover_engine_bin(engine_bin_override).ok())
            .or_else(|| trusted_plugins.first().map(|p| p.path.clone()));
        let has_engine = discovered_engine.is_some();
        let hw_key = hw_probe_cache_key(cache_dir, discovered_engine.as_deref());
        let hw = run_cached_local_hw_probe_with(
            hw_probe_cache(),
            hw_key,
            Instant::now(),
            LOCAL_HW_PROBE_CACHE_TTL,
            || {
                let mut report = run_local_probe_with_options(
                    &[cache_dir.to_path_buf()],
                    &[],
                    Duration::from_secs(1),
                    &ProbeOptions {
                        engine_bin: discovered_engine.clone(),
                        ..Default::default()
                    },
                )?;
                let reclaimable = crate::auto_up_prep::dir_existing_gguf_bytes(cache_dir);
                if let Some(d) = report.disks.first_mut() {
                    d.free_bytes = d.free_bytes.saturating_add(reclaimable).min(d.total_bytes);
                }
                Ok(report)
            },
        )?;
        (has_engine, hw, serde_json::to_string(&trusted_plugins).ok())
    };

    Ok(AgentControlRsp::Probe {
        island_id: island_id.to_string(),
        cache_dir: cache_dir.to_string_lossy().into_owned(),
        has_engine_bin: has_engine,
        hardware_json: serde_json::to_string(&hw)?,
        max_active_stages: 1,
        protocol_version: Some("0.6.0".to_string()),
        accord_version: Some(env!("CARGO_PKG_VERSION").to_string()),
        plugins_json,
        worker_busy,
        active_group,
    })
}

/// Parameters for launching an already-validated stage worker into `worker_slot`.
pub(super) struct LaunchWorkerParams<'a> {
    pub host_id: &'a str,
    pub island_secret: &'a [u8],
    pub stage_id: u16,
    pub role: StageRole,
    pub worker_role: SupervisedWorkerRole,
    pub stage_addr: SocketAddr,
    pub responder_id: String,
    pub spawn_args: Vec<String>,
    pub engine_bin: Option<PathBuf>,
    pub secret_env_name: Option<&'a str>,
    pub worker_slot: &'a Mutex<Option<SupervisedWorkerSlot>>,
    pub inprocess_backend: Option<&'a Arc<dyn InProcessWorkerBackend>>,
    pub rpc_state: Option<&'a AgentRpcState>,
}

/// Derive the per-edge secret, acquire the worker slot, start either an in-process thread or
/// subprocess worker, verify authenticated `Ping` readiness, and register the live slot.
pub(super) fn launch_and_register_worker(params: LaunchWorkerParams<'_>) -> Result<AgentControlRsp> {
    let edge_nonce = generate_nonce_32()?;
    let edge_nonce_hex = hex_encode_32(&edge_nonce);
    let edge_secret_raw = ZeroizeBytes32(derive_edge_secret(
        params.island_secret,
        &edge_nonce,
        params.stage_id,
    ));
    let edge_secret_hex = ZeroizeString(hex_encode_32(&edge_secret_raw.0));

    let handoff = if params.inprocess_backend.is_some() {
        None
    } else {
        Some(HandoffSecretFile::create(&SecretString::new(
            edge_secret_hex.0.clone(),
        )?)?)
    };

    // All non-destructive validations succeeded; re-check ownership under lock (reaping
    // any crashed worker) before replacing any same-host worker.
    let mut slot_guard = params
        .worker_slot
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    reap_if_exited(&mut slot_guard);
    if let Some(existing) = slot_guard.as_ref()
        && existing.owner_host != params.host_id
    {
        bail!(
            "BUSY: active worker owned by host '{}' (stop it or wait until it finishes before starting host '{}')",
            existing.owner_host,
            params.host_id
        );
    }
    if let Some(mut prev) = slot_guard.take() {
        prev.stop();
    }

    let worker_gen = WORKER_GEN_SEQ.fetch_add(1, Ordering::Relaxed);
    let (log_role, log_source) = match params.worker_role {
        SupervisedWorkerRole::Stage => (AgentLogRole::Stage, "stage.stderr"),
        SupervisedWorkerRole::Expert => (AgentLogRole::Expert, "expert.stderr"),
    };
    let new_slot = if let Some(backend) = params.inprocess_backend {
        let stop_flag = Arc::new(AtomicU8::new(0));
        let mut handle =
            backend.start_worker(params.spawn_args, edge_secret_hex.0.clone(), stop_flag)?;
        let ready_res = wait_for_inprocess_worker_ready(
            &mut handle,
            params.stage_addr,
            &edge_secret_raw.0,
            params.host_id,
            &params.responder_id,
            params.role,
            params.worker_role,
            crate::auto_up_spawn::resolve_worker_ready_timeout(),
        );
        drop(edge_secret_hex);
        drop(edge_secret_raw);
        if let Err(err) = ready_res {
            if let Some(st) = params.rpc_state {
                st.push_agent_log(format!(
                    "in-process {} worker failed to become ready: {err:#}",
                    params.worker_role.as_str()
                ));
            }
            return Err(err);
        }
        if let Some(st) = params.rpc_state {
            st.push_agent_log(format!(
                "started in-process {} worker (responder={}, addr={}, host={})",
                params.worker_role.as_str(),
                params.responder_id,
                params.stage_addr,
                params.host_id
            ));
        }
        SupervisedWorkerSlot::in_process(handle, params.host_id.to_string(), worker_gen)
            .with_worker_role(params.worker_role)
    } else {
        let engine_bin = params
            .engine_bin
            .ok_or_else(|| anyhow::anyhow!("missing engine binary for subprocess launch"))?;
        let handoff = handoff
            .ok_or_else(|| anyhow::anyhow!("missing handoff secret file for subprocess launch"))?;
        let stderr_path = params
            .rpc_state
            .map(|_| worker_stderr_log_path(&format!("g{worker_gen}")))
            .transpose()?;
        let mut spec = ChildSpawnSpec::new(engine_bin, params.spawn_args);
        if let Some(ref p) = stderr_path {
            spec = spec.with_stderr_log(p);
        }
        let mut child = match spawn_with_credential_handoff(
            &spec,
            Some(handoff.path()),
            params.secret_env_name,
        ) {
            Ok(c) => c,
            Err(err) => {
                if let Some(ref p) = stderr_path {
                    let _ = std::fs::remove_file(p);
                }
                return Err(err);
            }
        };
        let mut log_pump = match (params.rpc_state, stderr_path) {
            (Some(st), Some(p)) => Some(WorkerLogPump::start(
                p,
                log_role,
                log_source.to_string(),
                st.clone(),
                true,
            )),
            _ => None,
        };
        let ready_res = wait_for_worker_ready(
            &mut child,
            params.stage_addr,
            &edge_secret_raw.0,
            params.host_id,
            &params.responder_id,
            params.role,
            params.worker_role,
            crate::auto_up_spawn::resolve_worker_ready_timeout(),
        );
        drop(edge_secret_hex);
        drop(edge_secret_raw);
        if let Err(err) = ready_res {
            let _ = child.terminate_and_wait();
            if let Some(mut pump) = log_pump.take() {
                pump.stop_and_drain();
            }
            if let Some(st) = params.rpc_state {
                st.push_agent_log(format!(
                    "{} worker failed to become ready: {err:#}",
                    params.worker_role.as_str()
                ));
            }
            return Err(err);
        }
        let pid = child.pid();
        if let Some(st) = params.rpc_state {
            st.push_agent_log(format!(
                "started {} worker (pid={pid}, responder={}, addr={}, host={})",
                params.worker_role.as_str(),
                params.responder_id,
                params.stage_addr,
                params.host_id
            ));
        }
        let mut slot = SupervisedWorkerSlot::subprocess(
            child,
            params.host_id.to_string(),
            worker_gen,
            handoff,
        )
        .with_worker_role(params.worker_role);
        if let Some(pump) = log_pump {
            slot = slot.with_log_pump(pump);
        }
        slot
    };

    *slot_guard = Some(new_slot);
    Ok(AgentControlRsp::WorkerStarted {
        stage_addr: params.stage_addr.to_string(),
        responder_id: params.responder_id,
        edge_nonce_hex,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, AtomicUsize};

    fn dummy_report(threads: usize) -> LocalProbeReport {
        LocalProbeReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_threads: threads,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 1024,
            ram_free_bytes: 512,
            disks: vec![],
            gpus: vec![],
            peers: vec![],
        }
    }

    #[test]
    fn hw_probe_cache_reuses_within_ttl_invalidates_on_change_and_skips_errors() {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "accord_hw_probe_cache_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let bin = dir.join("accord-engine-demo");
        fs::write(&bin, b"v1").unwrap();

        let cache = Mutex::new(HashMap::new());
        let calls = AtomicUsize::new(0);
        let t0 = Instant::now();
        let ttl = Duration::from_secs(5);

        let k1 = hw_probe_cache_key(&dir, Some(&bin));
        let r1 = run_cached_local_hw_probe_with(&cache, k1.clone(), t0, ttl, || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(dummy_report(8))
        })
        .unwrap();
        assert_eq!(r1.cpu_threads, 8);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // Within TTL with unchanged key -> cache hit.
        let r2 = run_cached_local_hw_probe_with(&cache, k1.clone(), t0 + Duration::from_secs(4), ttl, || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(dummy_report(16))
        })
        .unwrap();
        assert_eq!(r2.cpu_threads, 8);
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // After TTL expiry -> re-probes.
        let r3 = run_cached_local_hw_probe_with(&cache, k1, t0 + ttl, ttl, || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(dummy_report(12))
        })
        .unwrap();
        assert_eq!(r3.cpu_threads, 12);
        assert_eq!(calls.load(Ordering::SeqCst), 2);

        // Engine binary update changes cache key -> immediate miss.
        fs::write(&bin, b"v2-updated").unwrap();
        let k2 = hw_probe_cache_key(&dir, Some(&bin));
        let r4 = run_cached_local_hw_probe_with(&cache, k2.clone(), t0 + ttl, ttl, || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(dummy_report(20))
        })
        .unwrap();
        assert_eq!(r4.cpu_threads, 20);
        assert_eq!(calls.load(Ordering::SeqCst), 3);

        // Errors are never cached.
        let err_key = hw_probe_cache_key(&dir, None);
        for _ in 0..2 {
            assert!(
                run_cached_local_hw_probe_with(&cache, err_key.clone(), t0, ttl, || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    bail!("probe failed")
                })
                .is_err()
            );
        }
        assert_eq!(calls.load(Ordering::SeqCst), 5);

        let _ = fs::remove_dir_all(&dir);
    }
}
