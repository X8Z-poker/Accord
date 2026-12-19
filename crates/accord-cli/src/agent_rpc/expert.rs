//! `AgentControlReq::StartExpertWorker` validation, argv builder, and launch handler.
//!
//! Role: translates authenticated `StartExpertWorker` RPCs into engine-neutral
//! `--accord-expert-worker` launch arguments and delegates spawn/readiness supervision to
//! `launch::launch_and_register_worker` (supporting both subprocess and in-process backends).
//! Inputs: `StartExpertWorker` fields, island/host credentials, optional port overrides, and worker slot.
//! Outputs: `AgentControlRsp::WorkerStarted` bound to `stage_id = 0` derived edge keys.
//! Invariants: enforces cross-host `BUSY` locking and `[local].accept_remote_engine_args` before
//! touching `worker_slot`; never passes `--allowed-initiator-id` (relies on per-island 32B HMAC key).

use super::launch::{self, LaunchWorkerParams};
use super::log_pump::AgentRpcState;
use super::supervision::{
    SupervisedWorkerRole, SupervisedWorkerSlot, check_worker_slot_busy_for_host, pick_free_port,
};
use super::{guard_remote_engine_args, resolve_worker_effective_backend};
use crate::inprocess_worker::InProcessWorkerBackend;
use accord_config::{is_valid_backend_name, validate_engine_args};
use accord_wire::{AgentControlRsp, StageRole};
use anyhow::{Context, Result, ensure};
use std::net::{IpAddr, SocketAddr};
use std::path::Path;
use std::sync::{Arc, Mutex};

const GIB_BYTES: u64 = 1024 * 1024 * 1024;
/// Canonical responder peer ID shared with `acrd_serve_expert_tcp` and `acrd_expert_client_connect`.
pub(crate) const EXPERT_RESPONDER_ID: &str = "accord-expert-worker";

/// Default expert worker backend when neither the Host RPC nor `local.toml` specifies one.
///
/// iOS/iPadOS devices default to Metal unified memory; other targets default to CPU.
pub(crate) const fn default_expert_backend_for_os(is_ios: bool) -> &'static str {
    if is_ios { "metal" } else { "cpu" }
}

/// Resolve the effective expert worker backend from `[local].backend` and the RPC request.
pub(crate) fn resolve_expert_worker_backend<'a>(
    local_backend: &'a str,
    req_backend: &'a str,
    is_ios: bool,
) -> &'a str {
    let req = req_backend.trim();
    if req.is_empty() || req.eq_ignore_ascii_case("auto") {
        let loc = local_backend.trim();
        if loc.is_empty() || loc.eq_ignore_ascii_case("auto") {
            default_expert_backend_for_os(is_ios)
        } else {
            loc
        }
    } else {
        resolve_worker_effective_backend(local_backend, req)
    }
}

/// Format a positive byte budget as a clean decimal GiB string for `--max-ram-gib`.
pub(crate) fn format_ram_gib_arg(bytes: u64) -> Result<String> {
    ensure!(bytes > 0, "expert worker max_ram_bytes must be > 0");
    if bytes.is_multiple_of(GIB_BYTES) {
        return Ok((bytes / GIB_BYTES).to_string());
    }
    let gib = (bytes as f64) / (GIB_BYTES as f64);
    let formatted = format!("{gib:.3}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "0" {
        Ok("0.001".to_string())
    } else {
        Ok(trimmed.to_string())
    }
}

/// Worker-local SSD cache configuration loaded from `<ACCORD_HOME>/local.toml`.
///
/// Never accepted from remote Host RPC payloads.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct LocalExpertCache<'a> {
    pub cache_dir: Option<&'a str>,
    pub cache_max_gib: Option<f64>,
}

/// Format a positive finite GiB cap as a clean decimal string for `--cache-max-gib`.
pub(crate) fn format_cache_max_gib_arg(max_gib: f64) -> Result<String> {
    ensure!(
        max_gib.is_finite() && max_gib > 0.0,
        "expert worker cache_max_gib must be finite and > 0.0, got {max_gib}"
    );
    let formatted = format!("{max_gib:.3}");
    let trimmed = formatted.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() || trimmed == "0" {
        Ok("0.001".to_string())
    } else {
        Ok(trimmed.to_string())
    }
}

fn engine_args_contains_flag(engine_args: &[String], flag: &str) -> bool {
    engine_args.iter().any(|arg| {
        let trimmed = arg.trim();
        trimmed == flag
            || trimmed
                .strip_prefix(flag)
                .is_some_and(|rest| rest.starts_with('='))
    })
}

pub(super) fn reject_remote_cache_dir_args(engine_args: &[String]) -> Result<()> {
    ensure!(
        !engine_args_contains_flag(engine_args, "--cache-dir"),
        "remote worker engine_args must not pass --cache-dir; configure [local].expert_cache_dir on the worker instead"
    );
    ensure!(
        !engine_args_contains_flag(engine_args, "--mmap-slab-dir"),
        "remote worker engine_args must not pass --mmap-slab-dir; worker manages its local mmap slab directory"
    );
    Ok(())
}

/// Parse explicit left-to-right last-wins `--mmap-slabs` / `--no-mmap-slabs` state in `engine_args`.
fn parse_explicit_mmap_slabs_flag(engine_args: &[String]) -> Option<bool> {
    let mut explicit = None;
    for arg in engine_args {
        let trimmed = arg.trim();
        if trimmed == "--no-mmap-slabs" {
            explicit = Some(false);
        } else if trimmed == "--mmap-slabs" {
            explicit = Some(true);
        } else if let Some(val) = trimmed.strip_prefix("--mmap-slabs=") {
            let norm = val.trim().to_ascii_lowercase();
            explicit = Some(matches!(norm.as_str(), "1" | "true" | "on" | "yes"));
        }
    }
    explicit
}

/// Append default read-only `--mmap-slabs` (and optional `--mmap-slab-dir`) flags for iOS/iPadOS
/// Metal expert workers so Metal weights stay off Jetsam `phys_footprint`.
///
/// Desktop (Windows/Linux/macOS), Android, and non-Metal backends are left untouched.
pub(crate) fn append_ios_default_mmap_args(
    argv: &mut Vec<String>,
    is_ios: bool,
    backend: &str,
    default_mmap_slab_dir: Option<&Path>,
    engine_args: &[String],
) -> Result<()> {
    if !is_ios || !backend.eq_ignore_ascii_case("metal") {
        return Ok(());
    }
    let explicit = parse_explicit_mmap_slabs_flag(engine_args);
    if explicit == Some(false) {
        return Ok(());
    }
    let has_slab_dir = engine_args_contains_flag(engine_args, "--mmap-slab-dir");
    if explicit.is_none() && !has_slab_dir {
        argv.push("--mmap-slabs".to_string());
    }
    if !has_slab_dir
        && let Some(dir) = default_mmap_slab_dir
    {
        let dir_str = dir.to_string_lossy();
        let trimmed = dir_str.trim();
        if !trimmed.is_empty() {
            ensure!(
                !trimmed.chars().any(char::is_control),
                "expert worker mmap_slab_dir must not contain control characters or NUL"
            );
            argv.push("--mmap-slab-dir".to_string());
            argv.push(trimmed.to_string());
        }
    }
    Ok(())
}

/// Build the engine-neutral `--accord-expert-worker` argument list.
///
/// Never emits `--allowed-initiator-id`; relies on the per-island 32-byte derived HMAC secret.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_expert_worker_argv(
    bind_addr: SocketAddr,
    responder_id: &str,
    backend: &str,
    device: usize,
    threads: Option<usize>,
    max_ram_bytes: Option<u64>,
    io_timeout_secs: Option<u32>,
    local_cache: LocalExpertCache<'_>,
    engine_args: &[String],
) -> Result<Vec<String>> {
    let backend = backend.trim();
    ensure!(
        is_valid_backend_name(backend),
        "invalid expert worker backend {backend:?}"
    );
    ensure!(
        !responder_id.trim().is_empty(),
        "expert worker responder_id must not be empty"
    );
    validate_engine_args("expert engine_args", engine_args)?;
    reject_remote_cache_dir_args(engine_args)?;

    let formatted_cache_max_gib = match local_cache.cache_max_gib {
        Some(max_gib) => Some(format_cache_max_gib_arg(max_gib)?),
        None => None,
    };

    let mut argv = vec![
        "--accord-expert-worker".to_string(),
        "--listen".to_string(),
        format!("tcp://{bind_addr}"),
        "--backend".to_string(),
        backend.to_string(),
        "--worker-id".to_string(),
        responder_id.to_string(),
    ];
    if !backend.eq_ignore_ascii_case("cpu") {
        argv.push("--gpu".to_string());
        argv.push(device.to_string());
    }
    if let Some(t) = threads {
        ensure!(t > 0, "expert worker threads must be > 0");
        argv.push("--threads".to_string());
        argv.push(t.to_string());
    }
    if let Some(bytes) = max_ram_bytes {
        argv.push("--max-ram-gib".to_string());
        argv.push(format_ram_gib_arg(bytes)?);
    }
    if let Some(secs) = io_timeout_secs {
        ensure!(secs > 0, "expert worker io_timeout_secs must be > 0");
        argv.push("--io-timeout-secs".to_string());
        argv.push(secs.to_string());
    }
    if let Some(raw_dir) = local_cache.cache_dir {
        let dir = raw_dir.trim();
        ensure!(!dir.is_empty(), "expert worker cache_dir must not be empty");
        ensure!(
            !dir.chars().any(char::is_control),
            "expert worker cache_dir must not contain control characters or NUL"
        );
        argv.push("--cache-dir".to_string());
        argv.push(dir.to_string());
        if let Some(max_gib_str) = formatted_cache_max_gib
            && !engine_args_contains_flag(engine_args, "--cache-max-gib")
        {
            argv.push("--cache-max-gib".to_string());
            argv.push(max_gib_str);
        }
    }
    argv.extend(engine_args.iter().cloned());
    Ok(argv)
}

pub(super) struct StartExpertWorkerInput<'a> {
    pub host_id: &'a str,
    pub island_secret: &'a [u8],
    pub local_conn_ip: IpAddr,
    pub engine_bin_override: Option<&'a Path>,
    pub secret_env_name: Option<&'a str>,
    pub expert_port_override: Option<u16>,
    pub worker_slot: &'a Mutex<Option<SupervisedWorkerSlot>>,
    pub inprocess_backend: Option<&'a Arc<dyn InProcessWorkerBackend>>,
    pub rpc_state: Option<&'a AgentRpcState>,
    pub backend: String,
    pub device: usize,
    pub threads: Option<usize>,
    pub max_ram_bytes: Option<u64>,
    pub io_timeout_secs: Option<u32>,
    pub engine: Option<String>,
    pub engine_args: Vec<String>,
}

/// Apply worker-local `[local.tune]` precedence over host RPC parameters for expert workers.
///
/// Matches stage worker precedence (`worker local.toml [local.tune]` > host RPC, with more
/// specific `cpu_cores` taking precedence over `threads`), while keeping
/// `local.toml [local].expert_threads` as a fallback when the host sends `threads: None`.
/// Stage-only keys (`max_chunk`, `max_window`, `output_owner`, `spill_budget`) and probe-dependent
/// reserves (`ram_keep_mib`, `vram_reserve_mib`) are intentionally ignored.
fn resolve_expert_tune_params(
    worker_tune: &crate::local_cfg::KnownTuneOverrides,
    eff_backend: &str,
    rpc_threads: Option<usize>,
    rpc_max_ram_bytes: Option<u64>,
    rpc_io_timeout_secs: Option<u32>,
    local_expert_threads: Option<usize>,
) -> (Option<usize>, Option<u64>, Option<u32>) {
    let eff_threads = worker_tune
        .cpu_cores
        .as_deref()
        .and_then(crate::local_cfg::parse_threads_from_cpu_cores)
        .or(worker_tune.threads)
        .or(rpc_threads)
        .or(local_expert_threads);
    let eff_io_timeout = worker_tune.io_timeout_secs.or(rpc_io_timeout_secs);
    let tune_ram = if eff_backend.eq_ignore_ascii_case("cpu") {
        worker_tune.ram_budget_bytes
    } else {
        worker_tune.vram_budget_bytes.or(worker_tune.ram_budget_bytes)
    }
    .filter(|&b| b > 0);
    let eff_max_ram_bytes = tune_ram.or(rpc_max_ram_bytes);
    (eff_threads, eff_max_ram_bytes, eff_io_timeout)
}

pub(super) fn handle_start_expert_worker(
    input: StartExpertWorkerInput<'_>,
) -> Result<AgentControlRsp> {
    check_worker_slot_busy_for_host(input.worker_slot, input.host_id)?;
    let local_cfg =
        crate::local_cfg::load_local_config().context("failed to load worker local.toml")?;
    let worker_tune = crate::local_cfg::KnownTuneOverrides::from_map(&local_cfg.local.tune)
        .context("invalid worker local.toml [local.tune]")?;
    guard_remote_engine_args(
        local_cfg.local.accept_remote_engine_args,
        &input.engine_args,
        input.host_id,
    )?;
    // Do not merge stage-only `[local].engine_args` (e.g. `--flash-attn`, `--batch-size`)
    // into `--accord-expert-worker`; forward only validated `StartExpertWorker.engine_args`.
    validate_engine_args("expert engine_args", &input.engine_args)?;
    reject_remote_cache_dir_args(&input.engine_args)?;

    let eff_backend = resolve_expert_worker_backend(
        &local_cfg.local.backend,
        &input.backend,
        cfg!(target_os = "ios"),
    );
    ensure!(
        is_valid_backend_name(eff_backend),
        "invalid expert worker backend {eff_backend:?}"
    );

    let local_engine = (!local_cfg.local.engine.eq_ignore_ascii_case("auto"))
        .then_some(local_cfg.local.engine.as_str());
    let engine_bin = if input.inprocess_backend.is_some() {
        None
    } else {
        Some(crate::plugin_resolve::resolve_expert_engine_bin(
            input.engine_bin_override,
            input.engine.as_deref(),
            local_engine,
            Some(eff_backend),
        )?)
    };

    let expert_addr = match input.expert_port_override.or(local_cfg.local.expert_port) {
        Some(port) => {
            ensure!(port > 0, "expert_port must be in 1..=65535, got 0");
            SocketAddr::new(input.local_conn_ip, port)
        }
        None => pick_free_port(input.local_conn_ip)?,
    };

    let responder_id = EXPERT_RESPONDER_ID.to_string();
    let (eff_threads, eff_max_ram_bytes, eff_io_timeout) = resolve_expert_tune_params(
        &worker_tune,
        eff_backend,
        input.threads,
        input.max_ram_bytes,
        input.io_timeout_secs,
        local_cfg.local.expert_threads,
    );
    let local_cache = LocalExpertCache {
        cache_dir: local_cfg.local.expert_cache_dir.as_deref(),
        cache_max_gib: local_cfg.local.expert_cache_max_gib,
    };
    let mut spawn_args = build_expert_worker_argv(
        expert_addr,
        &responder_id,
        eff_backend,
        input.device,
        eff_threads,
        eff_max_ram_bytes,
        eff_io_timeout,
        local_cache,
        &input.engine_args,
    )?;
    let ios_mmap_dir = if cfg!(target_os = "ios") && eff_backend.eq_ignore_ascii_case("metal") {
        crate::keystore::accord_data_dir().ok().map(|d| {
            let p = d.join("ep-mmap-slabs");
            let _ = std::fs::create_dir_all(&p);
            p
        })
    } else {
        None
    };
    append_ios_default_mmap_args(
        &mut spawn_args,
        cfg!(target_os = "ios"),
        eff_backend,
        ios_mmap_dir.as_deref(),
        &input.engine_args,
    )?;

    launch::launch_and_register_worker(LaunchWorkerParams {
        host_id: input.host_id,
        island_secret: input.island_secret,
        stage_id: 0,
        role: StageRole::Stage,
        worker_role: SupervisedWorkerRole::Expert,
        stage_addr: expert_addr,
        responder_id,
        spawn_args,
        engine_bin,
        secret_env_name: input.secret_env_name,
        worker_slot: input.worker_slot,
        inprocess_backend: input.inprocess_backend,
        rpc_state: input.rpc_state,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local_cfg::KnownTuneOverrides;

    #[test]
    fn worker_local_tune_overrides_rpc_and_preserves_expert_threads_fallback() {
        let empty = KnownTuneOverrides::default();
        assert_eq!(
            resolve_expert_tune_params(&empty, "cpu", None, Some(8 * GIB_BYTES), Some(300), Some(6)),
            (Some(6), Some(8 * GIB_BYTES), Some(300))
        );
        assert_eq!(
            resolve_expert_tune_params(&empty, "cpu", Some(4), Some(8 * GIB_BYTES), Some(300), Some(6)),
            (Some(4), Some(8 * GIB_BYTES), Some(300))
        );

        let cores_only = KnownTuneOverrides {
            cpu_cores: Some("0-3,8,10-11".into()),
            io_timeout_secs: Some(900),
            ram_budget_bytes: Some(0),
            ..Default::default()
        };
        assert_eq!(
            resolve_expert_tune_params(&cores_only, "cpu", Some(4), Some(12 * GIB_BYTES), Some(300), Some(6)),
            (Some(7), Some(12 * GIB_BYTES), Some(900))
        );

        let full = KnownTuneOverrides {
            threads: Some(12),
            cpu_cores: Some("0-7".into()),
            ram_budget_bytes: Some(16 * GIB_BYTES),
            vram_budget_bytes: Some(10 * GIB_BYTES),
            io_timeout_secs: Some(1200),
            ..Default::default()
        };
        // `cpu_cores` ("0-7" -> 8 threads) is more specific and takes precedence over `threads`.
        assert_eq!(
            resolve_expert_tune_params(&full, "cpu", Some(4), Some(8 * GIB_BYTES), Some(300), Some(6)),
            (Some(8), Some(16 * GIB_BYTES), Some(1200))
        );
        assert_eq!(
            resolve_expert_tune_params(&full, "metal", Some(4), Some(8 * GIB_BYTES), Some(300), Some(6)),
            (Some(8), Some(10 * GIB_BYTES), Some(1200))
        );

        let threads_only = KnownTuneOverrides {
            threads: Some(12),
            ..Default::default()
        };
        assert_eq!(
            resolve_expert_tune_params(&threads_only, "cpu", Some(4), Some(8 * GIB_BYTES), Some(300), Some(6)),
            (Some(12), Some(8 * GIB_BYTES), Some(300))
        );

        let ram_only_gpu = KnownTuneOverrides {
            ram_budget_bytes: Some(6 * GIB_BYTES),
            ..Default::default()
        };
        assert_eq!(
            resolve_expert_tune_params(&ram_only_gpu, "cuda", None, Some(4 * GIB_BYTES), None, None),
            (None, Some(6 * GIB_BYTES), None)
        );
    }
}
