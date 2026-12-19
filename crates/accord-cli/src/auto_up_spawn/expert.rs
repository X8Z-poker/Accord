//! Parallel remote Expert Fabric (`role = "expert"`) worker launching and Host env handoff.
//!
//! Role: extracts engine-neutral EP launch parameters from `role = "expert"` island configs,
//! launches all enabled remote expert islands concurrently via `StartExpertWorker` BEFORE local
//! Host stage launch, derives per-island 32-byte edge keys (`stage_id = 0`), writes a single
//! `0600` multi-line `HandoffSecretFile`, and prepares Host Stage EP environment variables.
//! Inputs: `ParallelSpawnContext`, per-island overrides, and `LiveWorkerFleet` remote agents.
//! Outputs: `HostEpEnv` (`ACCORD_REMOTE_EXPERTS`, `ACCORD_REMOTE_EXPERTS_SECRET_FILE`,
//! `ACCORD_REMOTE_EXPERTS_QUANT`) and attached `HandoffSecretFile` owned by `LiveWorkerFleet`.
//! Invariants: strict engine neutrality (zero engine-specific env vars); raw derived 32B keys
//! and intermediate 64-hex buffers are zeroized immediately after writing the `0600` key file.

use super::{
    IslandSpawnOverrides, LiveWorkerFleet, ParallelSpawnContext, resolve_remote_stage_addr,
};
use crate::agent_cmd::HandoffSecretFile;
use crate::auto_up_prep::agent_rpc_call;
use crate::local_cfg::parse_threads_from_cpu_cores;
use crate::plugin_caps::{PluginCapabilities, plugin_supports_role};
use crate::probe::LocalProbeReport;
use accord_config::{BudgetSpec, ByBinding, IslandRole, NormalizedIsland, UnitKind, WireQuant};
use accord_engine::parse_hex_sha256;
use accord_wire::{
    AgentControlReq, AgentControlRsp, derive_edge_secret, hex_encode_32, zeroize_bytes,
};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

struct ZeroizeHexString(String);

impl Drop for ZeroizeHexString {
    fn drop(&mut self) {
        // SAFETY: overwriting ASCII hex bytes with NUL keeps UTF-8 valid before drop.
        unsafe {
            zeroize_bytes(self.0.as_bytes_mut());
        }
    }
}

/// Extracted launch parameters for a single `role = "expert"` island.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ExpertWorkerLaunchPlan {
    pub(crate) island_id: String,
    pub(crate) backend: String,
    pub(crate) device: usize,
    pub(crate) threads: Option<usize>,
    pub(crate) max_ram_bytes: Option<u64>,
    pub(crate) io_timeout_secs: Option<u32>,
    pub(crate) engine: Option<String>,
    pub(crate) engine_args: Vec<String>,
}

/// Engine-neutral environment handoff passed to Host Stage process(es) after remote EP launch.
#[derive(Clone, Debug)]
pub(crate) struct HostEpEnv {
    pub(crate) addrs_csv: String,
    pub(crate) secret_file_path: PathBuf,
    pub(crate) wire_quant: String,
}

impl HostEpEnv {
    pub(crate) fn as_env_pairs(&self) -> [(&'static str, &OsStr); 3] {
        [
            ("ACCORD_REMOTE_EXPERTS", OsStr::new(self.addrs_csv.as_str())),
            (
                "ACCORD_REMOTE_EXPERTS_SECRET_FILE",
                self.secret_file_path.as_os_str(),
            ),
            (
                "ACCORD_REMOTE_EXPERTS_QUANT",
                OsStr::new(self.wire_quant.as_str()),
            ),
        ]
    }
}

/// Normalize `ACCORD_REMOTE_EXPERTS_QUANT` to canonical wire quant names (`q8_0`, `bf16`, `f16`, `f32`).
pub(super) fn normalize_ep_wire_quant(raw: &str) -> Result<String> {
    let q: WireQuant = raw
        .trim()
        .parse()
        .with_context(|| format!("invalid remote expert wire_quant {raw:?}"))?;
    Ok(q.to_string())
}

/// Fail closed when multiple `role = "expert"` islands are configured for a host engine plugin
/// whose capabilities only support a single remote expert worker (or a lower `max_remote_experts`).
pub(super) fn validate_host_engine_multi_expert(
    expert_count: usize,
    host_caps: Option<&PluginCapabilities>,
    host_engine_label: &str,
) -> Result<()> {
    if expert_count <= 1 {
        return Ok(());
    }
    let Some(caps) = host_caps else {
        return Ok(());
    };
    if let Some(limit) = caps.max_remote_experts {
        ensure!(
            limit > 0 && expert_count <= limit as usize,
            "host engine '{}' supports at most {} remote role = \"expert\" island(s) \
             (max_remote_experts = {}), but {} are configured",
            host_engine_label,
            limit,
            limit,
            expert_count
        );
        return Ok(());
    }
    if plugin_supports_role(caps, "expert") {
        bail!(
            "host engine '{}' currently supports at most 1 remote role = \"expert\" island \
             (configured: {}); disable extra expert islands or use a host engine advertising \
             `max_remote_experts >= {}` in --accord-capabilities",
            host_engine_label,
            expert_count,
            expert_count
        );
    }
    Ok(())
}

fn parse_vram_device_index(compute_id: &str) -> usize {
    compute_id
        .strip_prefix("gpu")
        .and_then(|s| s.parse::<usize>().ok())
        .and_then(|idx_1| idx_1.checked_sub(1))
        .unwrap_or(0)
}

fn resolve_unit_budget_bytes(
    budget: BudgetSpec,
    total_bytes: Option<u64>,
    free_bytes: Option<u64>,
) -> Option<u64> {
    match budget {
        BudgetSpec::Bytes(b) => (b > 0).then_some(b),
        other => {
            let total = total_bytes?;
            let free = free_bytes.unwrap_or(total);
            let resolved = other.resolve_live(total, free);
            (resolved > 0).then_some(resolved)
        }
    }
}

/// Derive engine-neutral `StartExpertWorker` launch parameters from a `role = "expert"` island.
pub(crate) fn extract_expert_launch_plan(
    island_id: &str,
    isl: &NormalizedIsland,
    probe: Option<&LocalProbeReport>,
    island_engines: &BTreeMap<String, String>,
    isl_override: Option<&IslandSpawnOverrides>,
) -> ExpertWorkerLaunchPlan {
    // Prefer an enabled discrete VRAM unit if declared, otherwise an enabled SysRam unit.
    let vram_unit = isl
        .units
        .values()
        .find(|u| u.use_unit && matches!(u.kind, UnitKind::Vram { .. }));
    let ram_unit = isl
        .units
        .values()
        .find(|u| u.use_unit && u.kind == UnitKind::SysRam);
    let primary_unit = vram_unit.or(ram_unit);

    let device = match primary_unit.map(|u| &u.kind) {
        Some(UnitKind::Vram { compute_id }) => parse_vram_device_index(compute_id),
        _ => 0,
    };

    let backend = primary_unit
        .and_then(|u| u.backend.as_deref())
        .or(isl.backend.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
        .map(str::to_string)
        .unwrap_or_else(|| match primary_unit.map(|u| (&u.kind, &u.by)) {
            Some((UnitKind::SysRam, ByBinding::Cpu)) => "cpu".to_string(),
            Some((UnitKind::SysRam, ByBinding::Metal)) => "metal".to_string(),
            Some((UnitKind::SysRam, ByBinding::Igpu)) => "vulkan".to_string(),
            Some((UnitKind::Vram { compute_id }, _)) if compute_id == "metal" => {
                "metal".to_string()
            }
            Some((UnitKind::Vram { .. }, _)) => "auto".to_string(),
            _ => "cpu".to_string(),
        });

    let is_cpu = backend.eq_ignore_ascii_case("cpu");
    let is_ios_metal = probe.is_some_and(|p| {
        p.os.eq_ignore_ascii_case("ios") || p.os.eq_ignore_ascii_case("ipados")
    }) && backend.eq_ignore_ascii_case("metal");
    let override_budget = if is_cpu {
        isl_override
            .and_then(|o| o.resource_box.ram_budget_bytes)
            .filter(|&b| b > 0)
    } else {
        isl_override
            .and_then(|o| o.resource_box.vram_budget_bytes.or(o.resource_box.ram_budget_bytes))
            .filter(|&b| b > 0)
    };
    let max_ram_bytes = override_budget.or_else(|| {
        let unit = primary_unit?;
        let budget = unit.budget?;
        match &unit.kind {
            UnitKind::Vram { compute_id } => {
                let gpu = probe.and_then(|p| {
                    if compute_id == "metal" {
                        p.gpus
                            .iter()
                            .find(|g| {
                                g.backend.eq_ignore_ascii_case("metal")
                                    || g.vendor == crate::probe::GpuVendor::Apple
                            })
                            .or_else(|| p.gpus.get(device))
                    } else {
                        let discrete: Vec<_> =
                            p.gpus.iter().filter(|g| !g.is_unified_memory).collect();
                        discrete.get(device).copied().or_else(|| p.gpus.get(device))
                    }
                });
                let resolved = resolve_unit_budget_bytes(
                    budget,
                    gpu.map(|g| g.vram_total_bytes),
                    gpu.map(|g| g.vram_free_bytes),
                )?;
                if is_ios_metal
                    && accord_planner::ios_metal_budget_uses_auto_headroom(Some(budget))
                    && let Some(g) = gpu
                {
                    let cap = g
                        .vram_free_bytes
                        .saturating_sub(accord_planner::IOS_METAL_VRAM_HEADROOM_BYTES);
                    return (cap > 0).then_some(resolved.min(cap));
                }
                Some(resolved)
            }
            UnitKind::SysRam => resolve_unit_budget_bytes(
                budget,
                probe.map(|p| p.ram_total_bytes),
                probe.map(|p| p.ram_free_bytes),
            ),
            _ => None,
        }
    });

    let threads = isl_override
        .and_then(|o| o.resource_box.cpu_cores.as_deref())
        .or_else(|| isl.tune.get("cpu_cores").map(String::as_str))
        .and_then(parse_threads_from_cpu_cores)
        .or_else(|| {
            isl.tune
                .get("threads")
                .and_then(|v| v.trim().parse::<usize>().ok())
                .filter(|&n| n > 0)
        });

    let io_timeout_secs = isl_override.and_then(|o| o.io_timeout_secs).or_else(|| {
        isl.tune
            .get("io_timeout_secs")
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|&n| n > 0)
    });

    let engine = primary_unit
        .and_then(|u| u.engine.as_deref())
        .or(isl.engine.as_deref())
        .or_else(|| island_engines.get(island_id).map(String::as_str))
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let engine_args = isl_override
        .map(|o| o.engine_args.clone())
        .unwrap_or_else(|| isl.engine_args.clone());

    ExpertWorkerLaunchPlan {
        island_id: island_id.to_string(),
        backend,
        device,
        threads,
        max_ram_bytes,
        io_timeout_secs,
        engine,
        engine_args,
    }
}

/// Launch all enabled remote `role = "expert"` islands concurrently via `StartExpertWorker`,
/// write a single `0600` multi-line `HandoffSecretFile` attached to `fleet.extra_handoff_files`,
/// and return the Host Stage EP environment handoff (`None` when no expert islands are active).
pub(super) fn launch_and_attach_expert_workers(
    ctx: &ParallelSpawnContext<'_>,
    local_stage_count: usize,
    island_overrides: &BTreeMap<String, IslandSpawnOverrides>,
    fleet: &mut LiveWorkerFleet,
) -> Result<Option<HostEpEnv>> {
    let expert_islands: Vec<(&str, &NormalizedIsland)> = ctx
        .islands
        .iter()
        .filter(|(id, isl)| {
            id.as_str() != ctx.host_island
                && isl.enabled
                && isl.role == IslandRole::Expert
                && fleet.remote_agents.contains_key(id.as_str())
        })
        .map(|(id, isl)| (id.as_str(), isl))
        .collect();
    if expert_islands.is_empty() {
        return Ok(None);
    }
    if local_stage_count == 0 {
        eprintln!(
            "accord: warning: skipping {} remote role = \"expert\" island(s) because this cluster plan has 0 local Host stages",
            expert_islands.len()
        );
        return Ok(None);
    }
    if local_stage_count > 1 {
        bail!(
            "remote role = \"expert\" islands currently require a single local Host stage \
             (found {local_stage_count} local stages); coalesce Host devices or disable expert islands"
        );
    }
    let canonical_quant = normalize_ep_wire_quant(ctx.wire_quant_str)?;
    if let Some(host_stage) = ctx
        .coalesced_stages
        .iter()
        .find(|cs| cs.stage.island_id == ctx.host_island)
    {
        validate_host_engine_multi_expert(
            expert_islands.len(),
            host_stage.engine.capabilities.as_ref(),
            &host_stage.engine.engine_label,
        )?;
    }

    let n = expert_islands.len();
    let results: Vec<Mutex<Option<Result<(String, SocketAddr, ZeroizeHexString)>>>> =
        (0..n).map(|_| Mutex::new(None)).collect();
    let remote_agents = Arc::clone(&fleet.remote_agents);

    std::thread::scope(|scope| {
        let results_ref = &results;
        let agents_ref = &remote_agents;
        for (idx, (island_id, isl)) in expert_islands.iter().enumerate() {
            let island_id = *island_id;
            let isl = *isl;
            scope.spawn(move || {
                let outcome = (|| -> Result<(String, SocketAddr, ZeroizeHexString)> {
                    let rem_mtx = agents_ref
                        .get(island_id)
                        .with_context(|| format!("missing remote agent session for expert island '{island_id}'"))?;
                    let mut rem = rem_mtx.lock().unwrap_or_else(|e| e.into_inner());
                    rem.ensure_healthy()?;
                    let plan = extract_expert_launch_plan(
                        island_id,
                        isl,
                        Some(&rem.probe),
                        ctx.island_engines,
                        island_overrides.get(island_id),
                    );
                    let rsp = match agent_rpc_call(
                        &mut rem.channel,
                        &AgentControlReq::StartExpertWorker {
                            backend: plan.backend,
                            device: plan.device,
                            threads: plan.threads,
                            max_ram_bytes: plan.max_ram_bytes,
                            io_timeout_secs: plan.io_timeout_secs,
                            engine: plan.engine,
                            engine_args: plan.engine_args,
                            group: ctx.group.map(str::to_string),
                        },
                    ) {
                        Ok(r) => r,
                        Err(err) => {
                            if rem.channel.is_poisoned() {
                                rem.mark_broken(
                                    island_id,
                                    format!("StartExpertWorker RPC failed: {err:#}"),
                                );
                            }
                            return Err(err);
                        }
                    };
                    let AgentControlRsp::WorkerStarted {
                        stage_addr,
                        responder_id: _,
                        edge_nonce_hex,
                    } = rsp
                    else {
                        bail!("unexpected StartExpertWorker reply from '{island_id}'");
                    };
                    let edge_nonce = parse_hex_sha256(&edge_nonce_hex)?;
                    let sock_addr = resolve_remote_stage_addr(rem.peer_addr.ip(), &stage_addr)?;
                    let mut secret_raw = derive_edge_secret(&rem.island_secret, &edge_nonce, 0);
                    let secret_hex = ZeroizeHexString(hex_encode_32(&secret_raw));
                    zeroize_bytes(&mut secret_raw);
                    Ok((island_id.to_string(), sock_addr, secret_hex))
                })();
                *results_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(outcome);
            });
        }
    });

    let mut addrs: Vec<String> = Vec::with_capacity(n);
    let mut keys: Vec<ZeroizeHexString> = Vec::with_capacity(n);
    let mut first_err: Option<anyhow::Error> = None;
    for (idx, slot) in results.into_iter().enumerate() {
        match slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some(Ok((_id, addr, hex))) => {
                addrs.push(addr.to_string());
                keys.push(hex);
            }
            Some(Err(err)) => {
                if first_err.is_none() {
                    first_err = Some(err);
                }
            }
            None => {
                if first_err.is_none() {
                    first_err = Some(anyhow::anyhow!(
                        "missing StartExpertWorker outcome for index {idx}"
                    ));
                }
            }
        }
    }
    if let Some(err) = first_err {
        return Err(err);
    }

    let raw_key_strings: Vec<String> = keys.iter().map(|k| k.0.clone()).collect();
    let secret_file = HandoffSecretFile::create_multiline_hex(&raw_key_strings)?;
    drop(keys);
    for mut s in raw_key_strings {
        // SAFETY: overwriting ASCII hex bytes with NUL keeps UTF-8 valid before drop.
        unsafe {
            zeroize_bytes(s.as_bytes_mut());
        }
    }

    let secret_file_path = secret_file.path().to_path_buf();
    let addrs_csv = addrs.join(",");
    eprintln!(
        "accord: launched {} remote expert worker(s): {}",
        addrs.len(),
        addrs_csv
    );
    fleet.extra_handoff_files.push(secret_file);

    Ok(Some(HostEpEnv {
        addrs_csv,
        secret_file_path,
        wire_quant: canonical_quant,
    }))
}
