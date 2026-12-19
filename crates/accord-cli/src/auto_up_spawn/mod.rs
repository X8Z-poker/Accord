//! Parallel multi-island stage worker spawning & RAII fleet supervision for `accord up`.
//!
//! Spawns independent islands (local host stage(s) + each remote Island Agent) concurrently
//! via `std::thread::scope` while strictly preserving:
//! - Per-island RPC channel ordering (multiple stages on the same remote island run sequentially
//!   on that island's authenticated channel)
//! - Deterministic `connect_targets` ordering matching `manifest.body.stages`
//! - Active control-channel heartbeat service across idle islands ([`fleet`])
//! - Full RAII cleanup of any already-spawned local/remote workers on partial startup failure
//! - Per-island runtime overrides and engine binary precedence ([`overrides`]).

mod expert;
mod fleet;
mod overrides;
#[cfg(test)]
mod tests;

use crate::agent_cmd::{HandoffSecretFile, spawn_with_credential_handoff_and_extra_env};
use crate::agent_rpc::{
    SupervisedWorkerRole, pick_free_port, stage_trace_log_path, wait_for_worker_ready,
    worker_stderr_log_path,
};
pub(crate) use fleet::{LiveWorkerFleet, RemoteAgentSession};
#[cfg(test)]
use fleet::probe_session_heartbeat;
pub(crate) use overrides::{
    IslandSpawnOverrides, attach_resolved_budgets, budget_overrides_map,
    resolve_cluster_island_overrides, resolve_coordinator_io_timeout,
    resolve_coordinator_max_chunk, resolve_local_stage_engine_bin, resolve_stage_config_engine,
    resolve_stages_max_window, resolve_worker_ready_timeout,
};
#[cfg(test)]
pub(crate) use overrides::{derive_stage_box_for_island, resolve_island_max_chunk};
use crate::auto_up_prep::{
    agent_rpc_call, resolve_draft_owner_stage_idx, resolve_stage_launch_binding_with_island,
};
use crate::secrets::SecretString;
use crate::stage_coalesce::CoalescedStageLaunch;
use crate::worker_launch::{WorkerLaunchSpec, build_worker_argv};
use accord_config::NormalizedIsland;
use accord_engine::{
    ChildSpawnSpec, ClusterManifest, StageConnectTarget, SupervisedProcess, parse_hex_sha256,
};
use accord_planner::StageAssignment;
use accord_wire::{
    AgentControlReq, AgentControlRsp, derive_edge_secret, generate_nonce_32, hex_encode_32,
    zeroize_bytes,
};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

struct ZeroizeBytes32([u8; 32]);

impl Drop for ZeroizeBytes32 {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

pub(crate) struct ParallelSpawnContext<'a> {
    pub(crate) host_island: &'a str,
    pub(crate) group: Option<&'a str>,
    pub(crate) islands: &'a BTreeMap<String, NormalizedIsland>,
    pub(crate) manifest: &'a ClusterManifest,
    pub(crate) manifest_id_hex: &'a str,
    pub(crate) planned_stages: &'a [StageAssignment],
    pub(crate) coalesced_stages: &'a [CoalescedStageLaunch],
    pub(crate) local_slice_paths: &'a BTreeMap<u16, PathBuf>,
    pub(crate) island_engines: &'a BTreeMap<String, String>,
    pub(crate) engine_bin_override: Option<&'a Path>,
    pub(crate) local_engine_default: Option<&'a str>,
    pub(crate) backend_override: Option<&'a str>,
    pub(crate) secret_env: Option<&'a str>,
    pub(crate) wire_quant_str: &'a str,
    pub(crate) head_output: bool,
    pub(crate) ctx_len: usize,
    pub(crate) required_max_window: Option<u32>,
    pub(crate) owner_drafter_str: Option<&'a str>,
    pub(crate) other_drafter_str: Option<&'a str>,
    pub(crate) draft_info: Option<(&'a Path, &'a str)>,
    pub(crate) kv_cache: Option<&'a str>,
    pub(crate) trace_stage_log: Option<&'a Path>,
}

fn pick_unique_local_port(reserved: &Mutex<BTreeSet<u16>>) -> Result<SocketAddr> {
    for _ in 0..32 {
        let addr = pick_free_port(IpAddr::V4(Ipv4Addr::LOCALHOST))?;
        let mut guard = reserved.lock().unwrap_or_else(|e| e.into_inner());
        if guard.insert(addr.port()) {
            return Ok(addr);
        }
    }
    bail!("failed to allocate unique local stage port after 32 attempts")
}

/// Pin remote stage connections to the authenticated agent's `peer_ip` while validating the
/// reported port, preventing a compromised agent from redirecting the Host to arbitrary IPs.
pub(crate) fn resolve_remote_stage_addr(
    peer_ip: IpAddr,
    reported_stage_addr: &str,
) -> Result<SocketAddr> {
    let parsed: SocketAddr = reported_stage_addr
        .parse()
        .with_context(|| format!("invalid remote stage_addr {reported_stage_addr:?}"))?;
    ensure!(
        parsed.port() != 0,
        "remote worker reported invalid stage port 0 in {reported_stage_addr:?}"
    );
    if !parsed.ip().is_unspecified() && parsed.ip() != peer_ip {
        eprintln!(
            "accord: ignoring remote stage IP {} and pinning to authenticated agent peer {}",
            parsed.ip(),
            peer_ip
        );
    }
    Ok(SocketAddr::new(peer_ip, parsed.port()))
}

/// Execute per-stage tasks across independent islands in parallel using `std::thread::scope`,
/// keeping multiple stages on the SAME remote island sequential (preserving per-channel RPC
/// ordering) while always returning results in exact deterministic `0..stage_islands.len()` order.
pub(crate) fn run_grouped_island_tasks<T, F>(
    stage_islands: &[(&str, bool)],
    task_fn: F,
) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    let n = stage_islands.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![task_fn(0)?]);
    }

    let mut buckets: Vec<Vec<usize>> = Vec::new();
    let mut remote_groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (idx, &(island_id, is_local)) in stage_islands.iter().enumerate() {
        if is_local {
            buckets.push(vec![idx]);
        } else {
            remote_groups.entry(island_id).or_default().push(idx);
        }
    }
    for indices in remote_groups.into_values() {
        buckets.push(indices);
    }

    let results: Vec<Mutex<Option<Result<T>>>> = (0..n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        let task_ref = &task_fn;
        let results_ref = &results;
        for bucket in buckets {
            scope.spawn(move || {
                for idx in bucket {
                    let res = task_ref(idx);
                    *results_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                }
            });
        }
    });

    let mut ordered = Vec::with_capacity(n);
    let mut first_err: Option<anyhow::Error> = None;
    for (idx, slot) in results.into_iter().enumerate() {
        match slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some(Ok(v)) => ordered.push(v),
            Some(Err(e)) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            None => {
                if first_err.is_none() {
                    first_err = Some(anyhow::anyhow!(
                        "missing spawn outcome for stage index {idx}"
                    ));
                }
            }
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }
    Ok(ordered)
}

/// Spawn all local and remote stage workers across independent islands concurrently, wait for
/// authenticated readiness on every stage, attach all spawned local children to `fleet` for RAII
/// cleanup, and return `connect_targets` in exact manifest stage order.
#[cfg(test)]
pub(crate) fn spawn_cluster_workers_parallel(
    ctx: &ParallelSpawnContext<'_>,
    fleet: &mut LiveWorkerFleet,
) -> Result<Vec<StageConnectTarget>> {
    spawn_cluster_workers_parallel_with_overrides(ctx, &BTreeMap::new(), fleet)
}

/// Like [`spawn_cluster_workers_parallel`], applying per-island [`IslandSpawnOverrides`]
/// (such as per-island `max_chunk`) when spawning local and remote stage workers.
pub(crate) fn spawn_cluster_workers_parallel_with_overrides(
    ctx: &ParallelSpawnContext<'_>,
    island_overrides: &BTreeMap<String, IslandSpawnOverrides>,
    fleet: &mut LiveWorkerFleet,
) -> Result<Vec<StageConnectTarget>> {
    let draft_owner_idx =
        resolve_draft_owner_stage_idx(ctx.planned_stages, ctx.host_island, ctx.head_output);

    let local_stage_count = ctx
        .manifest
        .body
        .stages
        .iter()
        .filter(|s| s.island_id == ctx.host_island)
        .count();
    let mut local_stage_engines: Vec<Option<PathBuf>> =
        Vec::with_capacity(ctx.manifest.body.stages.len());
    for (idx, spec) in ctx.manifest.body.stages.iter().enumerate() {
        if spec.island_id == ctx.host_island {
            let cs = ctx.coalesced_stages.get(idx);
            if let Some(bin) = cs.and_then(|c| c.engine.local_bin.clone()) {
                local_stage_engines.push(Some(bin));
            } else {
                let compute_id = cs
                    .and_then(|c| c.constituent_stages.first())
                    .map(|s| s.compute_id.as_str())
                    .or_else(|| ctx.planned_stages.get(idx).map(|s| s.compute_id.as_str()))
                    .unwrap_or(spec.unit_id.as_str());
                local_stage_engines.push(Some(resolve_local_stage_engine_bin(
                    ctx,
                    &spec.island_id,
                    compute_id,
                )?));
            }
        } else {
            local_stage_engines.push(None);
        }
    }

    let stage_islands: Vec<(&str, bool)> = ctx
        .manifest
        .body
        .stages
        .iter()
        .map(|s| (s.island_id.as_str(), s.island_id == ctx.host_island))
        .collect();

    overrides::warn_remote_stage_io_timeouts(&stage_islands, island_overrides);

    // Launch all enabled remote `role = "expert"` islands BEFORE spawning Host/remote stage workers
    // so Host Stage receives ready EP addresses + a separate 0600 multi-key secret handoff file.
    let host_ep_env =
        expert::launch_and_attach_expert_workers(ctx, local_stage_count, island_overrides, fleet)?;

    let reserved_ports = Mutex::new(BTreeSet::<u16>::new());
    let spawned_local: Mutex<Vec<(SupervisedProcess, HandoffSecretFile)>> =
        Mutex::new(Vec::new());
    let remote_agents = Arc::clone(&fleet.remote_agents);
    let host_ep_env_ref = host_ep_env.as_ref();

    let res = run_grouped_island_tasks(&stage_islands, |idx| {
        let spec = &ctx.manifest.body.stages[idx];
        let planned_stage = &ctx.planned_stages[idx];
        let cs = ctx.coalesced_stages.get(idx);
        let island_cfg = ctx.islands.get(&spec.island_id);
        let launch = resolve_stage_launch_binding_with_island(
            planned_stage,
            island_cfg,
            ctx.host_island,
            ctx.backend_override,
        );
        let eff_backend = cs.map_or(launch.backend.as_str(), |c| c.resolved_backend.as_str());
        let primary_device = cs
            .and_then(|c| c.devices.first().copied())
            .unwrap_or(launch.device_index);
        let stage_devices = cs.map_or(&[][..], |c| c.devices.as_slice());
        let stage_vram_budgets = cs.map_or(&[][..], |c| c.device_vram_budgets.as_slice());
        let stage_splits = cs.map_or(&[][..], |c| c.device_splits.as_slice());
        let constituents = cs
            .map(|c| c.constituent_stages.as_slice())
            .filter(|s| !s.is_empty())
            .unwrap_or(std::slice::from_ref(planned_stage));
        let isl_ov = island_overrides.get(&spec.island_id);
        let mut stage_box =
            overrides::derive_stage_box_for_island(island_cfg, constituents, isl_ov);
        if isl_ov.and_then(|o| o.resource_box.ram_budget_bytes).is_none()
            && let (Some(c), Some(b)) = (cs, stage_box.ram_budget_bytes)
            && b > 0
            && c.stage.ram_cap_bytes > 0
        {
            stage_box.ram_budget_bytes = Some(b.min(c.stage.ram_cap_bytes));
        }
        let stage_engine_args: &[String] = isl_ov.map_or(&[], |o| o.engine_args.as_slice());

        let stage_drafter_str = if idx == draft_owner_idx {
            ctx.owner_drafter_str
        } else {
            ctx.other_drafter_str
        };
        if stage_box.max_window.is_none() {
            stage_box.max_window = ctx
                .required_max_window
                .or_else(|| (stage_drafter_str == Some("none")).then_some(1));
        }

        if spec.island_id == ctx.host_island {
            let engine_bin = local_stage_engines[idx]
                .as_ref()
                .context("local stage engine binary missing")?
                .clone();
            let stage_addr = pick_unique_local_port(&reserved_ports)?;
            let responder_id = format!("{}.stage_{}", spec.island_id, spec.stage_id);
            let mut edge_secret_raw = ZeroizeBytes32(generate_nonce_32()?);
            let handoff = {
                let edge_secret_hex = SecretString::new(hex_encode_32(&edge_secret_raw.0))?;
                HandoffSecretFile::create(&edge_secret_hex)?
            };
            let slice_path = ctx
                .local_slice_paths
                .get(&spec.stage_id)
                .context("missing local slice path")?;

            let stage_draft_arg = if idx == draft_owner_idx {
                ctx.draft_info
            } else {
                None
            };
            let stage_log_path = ctx
                .trace_stage_log
                .map(|p| stage_trace_log_path(p, spec.stage_id, local_stage_count));
            let spawn_args = build_worker_argv(&WorkerLaunchSpec {
                stage_addr,
                responder_id: &responder_id,
                model_path: slice_path,
                stage_id: spec.stage_id,
                role: spec.role,
                head_output: ctx.head_output && idx == 0,
                first_layer: spec.first_layer,
                end_layer: spec.end_layer,
                manifest_id_hex: ctx.manifest_id_hex,
                slice_sha256_hex: &spec.slice_sha256,
                plan_epoch: 1,
                backend: eff_backend,
                device: primary_device,
                devices: stage_devices,
                device_vram_budgets: stage_vram_budgets,
                device_splits: stage_splits,
                wire_quant: ctx.wire_quant_str,
                ctx_len: ctx.ctx_len,
                kv_cache: ctx.kv_cache,
                tap_layers: &spec.owned_tap_layers,
                drafter: stage_drafter_str,
                draft_model: stage_draft_arg,
                resource_box: &stage_box,
                engine_args: stage_engine_args,
                trace_stage: false,
                trace_stage_log: stage_log_path.as_deref(),
                io_timeout_secs: isl_ov.and_then(|o| o.io_timeout_secs),
            })?;
            let stderr_log = worker_stderr_log_path(&format!("s{}", spec.stage_id))?;
            let ep_pairs = host_ep_env_ref.map(expert::HostEpEnv::as_env_pairs);
            let extra_env = ep_pairs.as_ref().map_or(&[][..], |p| p.as_slice());
            let mut child = spawn_with_credential_handoff_and_extra_env(
                &ChildSpawnSpec::new(engine_bin, spawn_args).with_stderr_log(&stderr_log),
                Some(handoff.path()),
                ctx.secret_env,
                extra_env,
            )
            .inspect_err(|_| {
                let _ = std::fs::remove_file(&stderr_log);
            })?;
            if let Err(err) = wait_for_worker_ready(
                &mut child,
                stage_addr,
                &edge_secret_raw.0,
                ctx.host_island,
                &responder_id,
                spec.role,
                SupervisedWorkerRole::Stage,
                resolve_worker_ready_timeout(),
            ) {
                let _ = child.terminate_and_wait();
                let _ = std::fs::remove_file(&stderr_log);
                return Err(err);
            }
            if let Some(tail) = child.read_stderr_tail(32) {
                for line in tail.lines() {
                    if line.contains("[accord-wrapper:") {
                        eprintln!("{line}");
                    }
                }
            }
            spawned_local
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((child, handoff));
            let edge_secret = edge_secret_raw.0.to_vec();
            zeroize_bytes(&mut edge_secret_raw.0);
            Ok(StageConnectTarget::tcp(
                spec.stage_id,
                spec.island_id.clone(),
                responder_id,
                spec.role,
                stage_addr,
                edge_secret,
            ))
        } else {
            ensure!(
                !(ctx.head_output && idx == 0),
                "HeadOutput requires Stage 0 to run on the local Host island '{}'",
                ctx.host_island
            );
            let rem_mtx = remote_agents
                .get(&spec.island_id)
                .context("missing remote agent session")?;
            let mut rem = rem_mtx.lock().unwrap_or_else(|e| e.into_inner());
            rem.ensure_healthy()?;
            let primary_compute_id = constituents
                .first()
                .map(|s| s.compute_id.as_str())
                .unwrap_or(&planned_stage.compute_id);
            let remote_engine = resolve_stage_config_engine(
                ctx.islands,
                ctx.island_engines,
                &spec.island_id,
                primary_compute_id,
            )
            .map(str::to_string)
            .or_else(|| {
                cs.filter(|c| c.engine.engine_identity.contains(":auto:"))
                    .map(|c| c.engine.engine_label.clone())
            });
            let remote_draft_sha = if idx == draft_owner_idx {
                ctx.draft_info.map(|(_, sha)| sha.to_string())
            } else {
                None
            };
            let rsp = match agent_rpc_call(
                &mut rem.channel,
                &AgentControlReq::StartWorker {
                    stage_id: spec.stage_id,
                    role: spec.role,
                    first_layer: spec.first_layer,
                    end_layer: spec.end_layer,
                    manifest_id_hex: ctx.manifest_id_hex.to_string(),
                    slice_sha256_hex: spec.slice_sha256.clone(),
                    local_model_override: None,
                    plan_epoch: 1,
                    backend: eff_backend.to_string(),
                    device: primary_device,
                    devices: stage_devices.to_vec(),
                    device_vram_budgets: stage_vram_budgets.to_vec(),
                    device_splits: stage_splits.to_vec(),
                    wire_quant: ctx.wire_quant_str.to_string(),
                    ctx_len: ctx.ctx_len,
                    tap_layers: spec.owned_tap_layers.clone(),
                    drafter: stage_drafter_str.map(str::to_string),
                    draft_slice_sha256: remote_draft_sha,
                    adapter_id: launch.adapter_id.clone(),
                    kv_cache: ctx.kv_cache.map(str::to_string),
                    resource_box: stage_box,
                    engine_args: stage_engine_args.to_vec(),
                    trace_stage: ctx.trace_stage_log.is_some().then_some(true),
                    engine: remote_engine,
                    group: ctx.group.map(str::to_string),
                },
            ) {
                Ok(r) => r,
                Err(err) => {
                    if rem.channel.is_poisoned() {
                        rem.mark_broken(&spec.island_id, format!("StartWorker RPC failed: {err:#}"));
                    }
                    return Err(err);
                }
            };
            let AgentControlRsp::WorkerStarted {
                stage_addr,
                responder_id,
                edge_nonce_hex,
            } = rsp
            else {
                bail!("unexpected StartWorker reply from '{}'", spec.island_id);
            };
            let edge_nonce = parse_hex_sha256(&edge_nonce_hex)?;
            let sock_addr = resolve_remote_stage_addr(rem.peer_addr.ip(), &stage_addr)?;
            let mut edge_secret_raw =
                derive_edge_secret(&rem.island_secret, &edge_nonce, spec.stage_id);
            let edge_secret = edge_secret_raw.to_vec();
            zeroize_bytes(&mut edge_secret_raw);
            Ok(StageConnectTarget::tcp(
                spec.stage_id,
                spec.island_id.clone(),
                responder_id,
                spec.role,
                sock_addr,
                edge_secret,
            ))
        }
    });

    // Always attach any successfully spawned local workers to `fleet` BEFORE propagating an error
    // so `LiveWorkerFleet::drop` terminates every child cleanly.
    let children = spawned_local
        .into_inner()
        .unwrap_or_else(|e| e.into_inner());
    fleet.local_children.extend(children);
    res
}
