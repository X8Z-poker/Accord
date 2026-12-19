//! Island Agent RPC execution (`Probe`, `HasSlice`, streaming `SliceChunk` commits,
//! `StartWorker` / `StopWorker` supervision, and worker-initiated `--join` handshake).
//!
//! Role: dispatches authenticated `AgentControlReq` operations, resolves effective worker
//! backends without crossing compute classes, and forwards worker-initiated join handshakes.
//! Inputs: decoded `AgentControlReq`, host/island identity, cache directory, and worker slot lock.
//! Outputs: `AgentControlRsp`, re-exported supervision helpers, and `join_host_from_worker`.
//! Invariants: `StartWorker` validates engine, digests, slice presence, and argv before locking
//! `worker_slot` or stopping any existing same-host worker; cross-host worker ownership is enforced.

mod expert;
mod launch;
mod log_pump;
mod supervision;
pub mod telemetry;
mod telemetry_os;
#[cfg(any(target_os = "linux", target_os = "android"))]
mod telemetry_unix;
#[cfg(target_os = "windows")]
mod telemetry_win;

pub(crate) use launch::resolve_worker_model_path;
pub use log_pump::AgentRpcState;
pub(crate) use log_pump::worker_stderr_log_path;
pub use telemetry::collect_local_telemetry;

#[cfg(test)]
pub(crate) use expert::{
    EXPERT_RESPONDER_ID, append_ios_default_mmap_args, build_expert_worker_argv,
    default_expert_backend_for_os, format_ram_gib_arg, resolve_expert_worker_backend,
};

pub(crate) use supervision::{
    ActiveSliceUpload, SupervisedWorkerRole, SupervisedWorkerSlot, active_worker_pids,
    active_worker_role, active_worker_snapshot, active_worker_status, check_slice_cached_fast,
    check_worker_slot_busy_for_host, pick_free_port, reap_if_exited, stage_trace_log_path,
    wait_for_worker_ready,
};
#[cfg(test)]
pub(crate) use supervision::SupervisedWorkerKind;
use supervision::{
    SLICE_UPLOAD_WRITER_BUF_BYTES, UPLOAD_NONCE, file_stamp, write_slice_sidecar_atomic,
};

use crate::inprocess_worker::InProcessWorkerBackend;
use crate::keystore::{AgentState, resolve_engine_with_precedence};
use accord_engine::parse_hex_sha256;
use accord_wire::{
    AgentControlReq, AgentControlRsp, AgentLogRing, Sha256, ct_eq_32, hex_encode_32,
};
use anyhow::{Context, Result, bail, ensure};
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::net::IpAddr;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub(super) static WORKER_GEN_SEQ: AtomicU64 = AtomicU64::new(1);

/// Resolve worker's effective backend from `local.toml` without crossing compute classes
/// (`"cpu"` <-> GPU), preventing a GPU `local.toml` pin from overriding a `by = "cpu"` stage
/// or a `"cpu"` pin from overriding a GPU/Head stage.
pub(crate) fn resolve_worker_effective_backend<'a>(
    local_backend: &'a str,
    planner_backend: &'a str,
) -> &'a str {
    let loc = local_backend.trim();
    if loc.is_empty() || loc.eq_ignore_ascii_case("auto") {
        return planner_backend;
    }
    let plan = planner_backend.trim();
    if plan.is_empty() || plan.eq_ignore_ascii_case("auto") {
        return loc;
    }
    let loc_cpu = loc.eq_ignore_ascii_case("cpu");
    let plan_cpu = plan.eq_ignore_ascii_case("cpu");
    if loc_cpu != plan_cpu {
        planner_backend
    } else {
        loc
    }
}

/// Clamp worker-local `ResourceBox` over the host-requested `ResourceBox`, ensuring a worker's
/// `[local.tune].max_window` can tighten (`min`) but never enlarge the host's requested window.
pub(crate) fn clamp_worker_resource_box(
    host_box: &accord_wire::ResourceBox,
    worker_box: &accord_wire::ResourceBox,
) -> accord_wire::ResourceBox {
    let mut eff = crate::worker_launch::overlay_resource_box(host_box, worker_box);
    eff.max_window = match (host_box.max_window, worker_box.max_window) {
        (Some(h), Some(w)) => Some(h.min(w)),
        (h, w) => h.or(w),
    };
    eff
}

/// Enforce worker-local `[local].accept_remote_engine_args` policy before merging remote args.
pub(crate) fn guard_remote_engine_args(
    accept_remote_engine_args: bool,
    remote_args: &[String],
    host_id: &str,
) -> Result<()> {
    if !accept_remote_engine_args && !remote_args.is_empty() {
        bail!(
            "remote engine_args rejected by worker [local].accept_remote_engine_args = false \
             (received {} arg(s) from host '{host_id}')",
            remote_args.len()
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn dispatch_agent_rpc(
    req: AgentControlReq,
    island_id: &str,
    host_id: &str,
    island_secret: &[u8],
    cache_dir: &Path,
    local_conn_ip: IpAddr,
    engine_bin_override: Option<&Path>,
    secret_env_name: Option<&str>,
    worker_slot: &Mutex<Option<SupervisedWorkerSlot>>,
    active_upload: &mut Option<ActiveSliceUpload>,
) -> Result<AgentControlRsp> {
    dispatch_agent_rpc_with_stage_port(
        req,
        island_id,
        host_id,
        island_secret,
        cache_dir,
        local_conn_ip,
        engine_bin_override,
        secret_env_name,
        None,
        worker_slot,
        active_upload,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn dispatch_agent_rpc_with_stage_port(
    req: AgentControlReq,
    island_id: &str,
    host_id: &str,
    island_secret: &[u8],
    cache_dir: &Path,
    local_conn_ip: IpAddr,
    engine_bin_override: Option<&Path>,
    secret_env_name: Option<&str>,
    stage_port_override: Option<u16>,
    worker_slot: &Mutex<Option<SupervisedWorkerSlot>>,
    active_upload: &mut Option<ActiveSliceUpload>,
    inprocess_backend: Option<&Arc<dyn InProcessWorkerBackend>>,
) -> Result<AgentControlRsp> {
    dispatch_agent_rpc_with_ports(
        req,
        island_id,
        host_id,
        island_secret,
        cache_dir,
        local_conn_ip,
        engine_bin_override,
        secret_env_name,
        stage_port_override,
        None,
        worker_slot,
        active_upload,
        inprocess_backend,
    )
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(crate) fn dispatch_agent_rpc_with_ports(
    req: AgentControlReq,
    island_id: &str,
    host_id: &str,
    island_secret: &[u8],
    cache_dir: &Path,
    local_conn_ip: IpAddr,
    engine_bin_override: Option<&Path>,
    secret_env_name: Option<&str>,
    stage_port_override: Option<u16>,
    expert_port_override: Option<u16>,
    worker_slot: &Mutex<Option<SupervisedWorkerSlot>>,
    active_upload: &mut Option<ActiveSliceUpload>,
    inprocess_backend: Option<&Arc<dyn InProcessWorkerBackend>>,
) -> Result<AgentControlRsp> {
    dispatch_agent_rpc_with_state(
        req,
        island_id,
        host_id,
        island_secret,
        cache_dir,
        local_conn_ip,
        engine_bin_override,
        secret_env_name,
        stage_port_override,
        expert_port_override,
        worker_slot,
        active_upload,
        inprocess_backend,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_agent_rpc_with_state(
    req: AgentControlReq,
    island_id: &str,
    host_id: &str,
    island_secret: &[u8],
    cache_dir: &Path,
    local_conn_ip: IpAddr,
    engine_bin_override: Option<&Path>,
    secret_env_name: Option<&str>,
    stage_port_override: Option<u16>,
    expert_port_override: Option<u16>,
    worker_slot: &Mutex<Option<SupervisedWorkerSlot>>,
    active_upload: &mut Option<ActiveSliceUpload>,
    inprocess_backend: Option<&Arc<dyn InProcessWorkerBackend>>,
    rpc_state: Option<&AgentRpcState>,
) -> Result<AgentControlRsp> {
    match req {
        AgentControlReq::Probe => launch::handle_probe_rpc(
            island_id,
            cache_dir,
            engine_bin_override,
            worker_slot,
            inprocess_backend,
        ),
        AgentControlReq::HasSlice {
            slice_sha256,
            expected_bytes,
        } => {
            check_worker_slot_busy_for_host(worker_slot, host_id)?;
            let exp_sha = parse_hex_sha256(&slice_sha256)?;
            let lower = slice_sha256.to_ascii_lowercase();
            let cached = check_slice_cached_fast(cache_dir, &lower, &exp_sha, expected_bytes);
            Ok(AgentControlRsp::SliceStatus { cached })
        }
        AgentControlReq::BeginSliceUpload {
            slice_sha256,
            expected_bytes,
        } => {
            check_worker_slot_busy_for_host(worker_slot, host_id)?;
            ensure!(expected_bytes > 0, "BeginSliceUpload expected_bytes must be > 0");
            ensure!(
                active_upload.is_none(),
                "BeginSliceUpload rejected: a slice upload is already in progress"
            );
            let exp_sha = parse_hex_sha256(&slice_sha256)?;
            let lower = slice_sha256.to_ascii_lowercase();
            let (_, mut free_disk) = crate::probe::probe_disk_space(cache_dir)?;
            if expected_bytes > free_disk {
                let _ = crate::auto_up_prep::reclaim_stale_slices_until_fit(
                    cache_dir,
                    expected_bytes,
                    free_disk,
                    &lower,
                );
                free_disk = crate::probe::probe_disk_space(cache_dir)?.1;
            }
            ensure!(
                expected_bytes <= free_disk,
                "insufficient disk space in {} ({} B required, {} B free)",
                cache_dir.display(),
                expected_bytes,
                free_disk
            );
            let nonce = UPLOAD_NONCE.fetch_add(1, Ordering::Relaxed);
            let part_path = cache_dir.join(format!(".part.{}.{nonce}", std::process::id()));
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&part_path)
                .with_context(|| format!("failed to create {}", part_path.display()))?;
            *active_upload = Some(ActiveSliceUpload {
                slice_sha256: lower,
                expected_sha: exp_sha,
                expected_bytes,
                written_bytes: 0,
                hasher: Sha256::new(),
                part_path,
                file: Some(BufWriter::with_capacity(SLICE_UPLOAD_WRITER_BUF_BYTES, file)),
                committed: false,
                failed_err: None,
            });
            Ok(AgentControlRsp::UploadAck)
        }
        AgentControlReq::CommitSliceUpload { slice_sha256 } => {
            check_worker_slot_busy_for_host(worker_slot, host_id)?;
            let mut up = active_upload
                .take()
                .context("CommitSliceUpload without active BeginSliceUpload")?;
            if let Some(err_msg) = up.failed_err.take() {
                bail!("{err_msg}");
            }
            ensure!(
                up.slice_sha256 == slice_sha256.to_ascii_lowercase(),
                "CommitSliceUpload digest does not match active upload"
            );
            ensure!(
                up.written_bytes == up.expected_bytes,
                "incomplete slice upload: received {} B, expected {} B",
                up.written_bytes,
                up.expected_bytes
            );
            let mut bw = up.file.take().context("upload file missing")?;
            bw.flush()?;
            let f = bw
                .into_inner()
                .map_err(|e| anyhow::anyhow!("failed to flush uploaded slice: {}", e.error()))?;
            f.sync_all()?;
            drop(f);
            let actual = up.hasher.clone().finalize();
            ensure!(
                ct_eq_32(&actual, &up.expected_sha),
                "uploaded slice SHA-256 mismatch (expected {}, got {})",
                up.slice_sha256,
                hex_encode_32(&actual)
            );
            let final_path = cache_dir.join(format!("{}.gguf", up.slice_sha256));
            fs::rename(&up.part_path, &final_path)?;
            if let Ok((len, mtime_ns)) = file_stamp(&final_path)
                && mtime_ns > 0
            {
                let _ = write_slice_sidecar_atomic(cache_dir, &up.slice_sha256, len, mtime_ns);
            }
            up.committed = true;
            Ok(AgentControlRsp::UploadAck)
        }
        AgentControlReq::StartWorker {
            stage_id,
            role,
            first_layer,
            end_layer,
            manifest_id_hex,
            slice_sha256_hex,
            local_model_override,
            plan_epoch,
            backend,
            device,
            devices,
            device_vram_budgets,
            device_splits,
            wire_quant,
            ctx_len,
            tap_layers,
            drafter,
            draft_slice_sha256,
            adapter_id: _adapter_id,
            kv_cache,
            resource_box,
            engine_args,
            trace_stage,
            engine,
            group: _group,
        } => {
            check_worker_slot_busy_for_host(worker_slot, host_id)?;
            let local_cfg =
                crate::local_cfg::load_local_config().context("failed to load worker local.toml")?;
            let worker_tune = crate::local_cfg::KnownTuneOverrides::from_map(&local_cfg.local.tune)
                .context("invalid worker local.toml [local.tune]")?;
            let eff_box = clamp_worker_resource_box(&resource_box, &worker_tune.to_resource_box());
            guard_remote_engine_args(
                local_cfg.local.accept_remote_engine_args,
                &engine_args,
                host_id,
            )?;
            expert::reject_remote_cache_dir_args(&engine_args)?;
            let eff_engine_args = crate::worker_launch::merge_engine_args(
                &[],
                &local_cfg.local.engine_args,
                &engine_args,
                &[],
            )?;
            let local_engine = (!local_cfg.local.engine.eq_ignore_ascii_case("auto"))
                .then_some(local_cfg.local.engine.as_str());
            let engine_bin = if inprocess_backend.is_some() {
                None
            } else {
                Some(resolve_engine_with_precedence(
                    engine_bin_override,
                    engine.as_deref(),
                    local_engine,
                )?)
            };
            let effective_backend =
                resolve_worker_effective_backend(&local_cfg.local.backend, &backend);
            let _ = parse_hex_sha256(&manifest_id_hex)?;
            let _ = parse_hex_sha256(&slice_sha256_hex)?;

            let model_path = resolve_worker_model_path(
                local_model_override.as_deref(),
                cache_dir,
                &slice_sha256_hex,
                &local_cfg.local.allowed_model_dirs,
            )?;
            ensure!(
                model_path.is_file(),
                "stage slice {} is not present on disk",
                model_path.display()
            );

            let draft_model_resolved =
                launch::resolve_cached_draft_slice(cache_dir, draft_slice_sha256.as_deref())?;

            let stage_addr = match stage_port_override.or(local_cfg.local.stage_port) {
                Some(port) => {
                    ensure!(port > 0, "stage_port must be in 1..=65535, got 0");
                    std::net::SocketAddr::new(local_conn_ip, port)
                }
                None => pick_free_port(local_conn_ip)?,
            };
            let responder_id = format!("{island_id}.stage_{stage_id}");

            let spawn_args = crate::worker_launch::build_worker_argv(
                &crate::worker_launch::WorkerLaunchSpec {
                    stage_addr,
                    responder_id: &responder_id,
                    model_path: &model_path,
                    stage_id,
                    role,
                    head_output: false,
                    first_layer,
                    end_layer,
                    manifest_id_hex: &manifest_id_hex,
                    slice_sha256_hex: &slice_sha256_hex,
                    plan_epoch,
                    backend: effective_backend,
                    device,
                    devices: &devices,
                    device_vram_budgets: &device_vram_budgets,
                    device_splits: &device_splits,
                    wire_quant: &wire_quant,
                    ctx_len,
                    kv_cache: kv_cache.as_deref(),
                    tap_layers: &tap_layers,
                    drafter: drafter.as_deref(),
                    draft_model: draft_model_resolved
                        .as_ref()
                        .map(|(p, h)| (p.as_path(), h.as_str())),
                    resource_box: &eff_box,
                    engine_args: &eff_engine_args,
                    trace_stage: trace_stage.unwrap_or(false),
                    trace_stage_log: None,
                    io_timeout_secs: worker_tune.io_timeout_secs,
                },
            )?;
            launch::launch_and_register_worker(launch::LaunchWorkerParams {
                host_id,
                island_secret,
                stage_id,
                role,
                worker_role: SupervisedWorkerRole::Stage,
                stage_addr,
                responder_id,
                spawn_args,
                engine_bin,
                secret_env_name,
                worker_slot,
                inprocess_backend,
                rpc_state,
            })
        }
        AgentControlReq::StartExpertWorker {
            backend,
            device,
            threads,
            max_ram_bytes,
            io_timeout_secs,
            engine,
            engine_args,
            group: _group,
        } => expert::handle_start_expert_worker(expert::StartExpertWorkerInput {
            host_id,
            island_secret,
            local_conn_ip,
            engine_bin_override,
            secret_env_name,
            expert_port_override,
            worker_slot,
            inprocess_backend,
            rpc_state,
            backend,
            device,
            threads,
            max_ram_bytes,
            io_timeout_secs,
            engine,
            engine_args,
        }),
        AgentControlReq::StopWorker => {
            let mut slot_guard = worker_slot.lock().unwrap_or_else(|e| e.into_inner());
            reap_if_exited(&mut slot_guard);
            if let Some(existing) = slot_guard.as_ref()
                && existing.owner_host != host_id
            {
                bail!(
                    "BUSY: active worker owned by host '{}' cannot be stopped by host '{}'",
                    existing.owner_host,
                    host_id
                );
            }
            if let Some(mut prev) = slot_guard.take() {
                let role_str = prev.worker_role.as_str();
                let pid = prev.pid();
                prev.stop();
                if let Some(st) = rpc_state {
                    st.push_agent_log(format!(
                        "stopped {role_str} worker (pid={pid:?}, host={host_id})"
                    ));
                }
            }
            Ok(AgentControlRsp::WorkerStopped)
        }
        AgentControlReq::ShutdownAgent => {
            check_worker_slot_busy_for_host(worker_slot, host_id)?;
            let mut slot_guard = worker_slot.lock().unwrap_or_else(|e| e.into_inner());
            reap_if_exited(&mut slot_guard);
            if let Some(existing) = slot_guard.as_ref()
                && existing.owner_host != host_id
            {
                bail!(
                    "BUSY: active worker owned by host '{}' cannot be shut down by host '{}'",
                    existing.owner_host,
                    host_id
                );
            }
            if let Some(mut prev) = slot_guard.take() {
                prev.stop();
            }
            if let Some(st) = rpc_state {
                st.push_agent_log(format!("ShutdownAgent requested by host '{host_id}'"));
            }
            Ok(AgentControlRsp::AgentShuttingDown)
        }
        AgentControlReq::RevokeLink { .. } => {
            bail!("RevokeLink must be handled by the agent daemon session")
        }
        AgentControlReq::GetLogs(logs_req) => {
            check_worker_slot_busy_for_host(worker_slot, host_id)?;
            let rsp = match rpc_state {
                Some(st) => st.log_ring().query(&logs_req),
                None => AgentLogRing::new().query(&logs_req),
            };
            Ok(AgentControlRsp::Logs(rsp))
        }
        AgentControlReq::GetTelemetry(tel_req) => {
            check_worker_slot_busy_for_host(worker_slot, host_id)?;
            let last_perf = rpc_state.and_then(AgentRpcState::last_perf_summary);
            let rsp = if let Some(mut custom) =
                inprocess_backend.and_then(|b| b.collect_telemetry(&tel_req))
            {
                if custom.last_perf_summary.is_none() {
                    custom.last_perf_summary = last_perf;
                }
                custom
            } else {
                let pids = active_worker_pids(worker_slot);
                collect_local_telemetry(&tel_req, &pids, last_perf)
            };
            Ok(AgentControlRsp::Telemetry(rsp))
        }
    }
}

pub(crate) fn join_host_from_worker(
    join_target: &str,
    join_code_arg: Option<&str>,
    join_code_stdin: bool,
    island_override: Option<&str>,
    listen_port: u16,
    cache_dir: &Path,
) -> Result<AgentState> {
    crate::link_cmd::join_host_from_worker_with_retry(
        join_target,
        join_code_arg,
        join_code_stdin,
        island_override,
        None,
        listen_port,
        cache_dir,
        Duration::from_secs(0),
    )
}

#[cfg(test)]
mod tests;
