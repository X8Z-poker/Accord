//! Dry-run, remote island probing, stage planning, and multi-GPU coalescing helpers for
//! `accord up`.
//!
//! - **Inputs**: [`AutoUpArgs`], local model summary/shards, validated cluster config, local
//!   hardware probe map, and keystore credentials.
//! - **Outputs**: [`ProbedCluster`] (filtered cluster, hardware map, authenticated remote agents)
//!   and [`PlannedClusterStages`] (planner output, coalesced launches, effective stages).
//! - **Invariants**: manual layer pins are resolved before dialing remotes so unused remote
//!   islands are never contacted; offline unpinned remotes soft-skip unless `--strict` is set.

use super::output_owner::{resolve_effective_head_output, should_plan_output_at_head};
use super::AutoUpArgs;
use crate::auto_up_prep::{probe_to_island_hw_with_overrides, resolve_or_synthesize_cluster};
use crate::auto_up_spawn::RemoteAgentSession;
use crate::keystore::{PairedIslandEntry, accord_default_cache_dir};
use crate::manual_plan::{
    ManualFootprintOverhead, ManualLayerPin, build_manual_cluster_plan_with_budgets,
};
use crate::pair_cmd::{DEFAULT_AGENT_PORT, parse_peer_socket_addr, synthesize_host_config_toml};
use crate::pause_fleet::authenticate_and_probe_remote_agent;
use crate::plugin_caps::{DiscoveredPlugin, PluginCapabilities};
use crate::probe::LocalProbeReport;
use crate::secrets::SecretString;
use crate::stage_coalesce::{
    CoalesceStagesContext, CoalescedStageLaunch, coalesce_planned_stages,
    format_coalesced_stage_plan_line,
};
use crate::term_style::Style;
use crate::up_cluster_filter::{
    OfflineDecision, finalize_island_filter_outcome, format_safe_auto_split_notice,
    format_skipped_unused_notice, handle_offline_remote_island, plan_remote_probes,
    resolve_manual_pins, should_use_safe_auto_split,
};
use accord_config::{ClusterConfig, NormalizedCluster};
use accord_gguf::{ModelSummary, ParsedShard};
use accord_planner::{
    DetailedPlanOptions, IslandHardwareReport, MemoryBudgetOverrides, StageAssignment, StagePlan,
    estimate_device_base_scratch_bytes, estimate_snapshot_bytes_per_layer,
    plan_cluster_stages_with_budgets,
};
use accord_wire::{FrameBounds, zeroize_bytes};
use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

fn scale_kv_bytes_for_format(f16_bytes: u64, kv_fmt: Option<&str>) -> u64 {
    match kv_fmt.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("q8" | "q8_0") => f16_bytes / 2,
        Some("q4" | "q4_0" | "turbo4" | "tq4") => f16_bytes / 4,
        Some("f32") => f16_bytes.saturating_mul(2),
        _ => f16_bytes,
    }
}

pub(crate) fn estimate_kv_per_visit_bytes(ctx: usize, kv_fmt: Option<&str>) -> u64 {
    let base = (16 * 1024 * 1024_u64).saturating_mul(ctx as u64) / 4096;
    scale_kv_bytes_for_format(base, kv_fmt).max(1024 * 1024)
}

/// Architecture-aware per-layer KV + hybrid recurrent state byte estimate derived from
/// `ModelSummary` (`n_kv_heads`, `head_dim_k`, `head_dim_v`, `full_attention_interval`,
/// `recurrent_layer_count`), falling back to [`estimate_kv_per_visit_bytes`] when geometry
/// metadata is absent.
pub(crate) fn estimate_model_kv_per_visit_bytes(
    model: &ModelSummary,
    ctx: usize,
    kv_fmt: Option<&str>,
) -> u64 {
    if model.n_kv_heads == 0 || (model.head_dim_k == 0 && model.head_dim_v == 0) {
        return estimate_kv_per_visit_bytes(ctx, kv_fmt);
    }
    let dk = model.head_dim_k as u64;
    let dv = if model.head_dim_v > 0 {
        model.head_dim_v as u64
    } else {
        dk
    };
    let full_attn_f16 = (model.n_kv_heads as u64)
        .saturating_mul(dk.saturating_add(dv))
        .saturating_mul(2)
        .saturating_mul(ctx as u64);
    let full_attn_scaled = scale_kv_bytes_for_format(full_attn_f16, kv_fmt);

    let n_layers = model.n_layers.max(1) as u64;
    let rec_layers = if model.recurrent_layer_count > 0 && model.recurrent_layer_count < model.n_layers
    {
        model.recurrent_layer_count as u64
    } else if let Some(iv) = model.full_attention_interval
        && iv > 1
        && model.n_layers > 0
    {
        n_layers.saturating_sub((n_layers / (iv as u64)).max(1))
    } else {
        0
    };
    let full_layers = n_layers.saturating_sub(rec_layers);
    const RECURRENT_STATE_BYTES_PER_LAYER: u64 = 4 * 1024 * 1024;
    let total_kv_and_rec = full_layers
        .saturating_mul(full_attn_scaled)
        .saturating_add(rec_layers.saturating_mul(RECURRENT_STATE_BYTES_PER_LAYER));
    total_kv_and_rec.div_ceil(n_layers).max(256 * 1024)
}

pub(super) struct ProbedCluster {
    pub(super) norm: NormalizedCluster,
    pub(super) hw_map: BTreeMap<String, IslandHardwareReport>,
    pub(super) remote_agents: BTreeMap<String, RemoteAgentSession>,
    pub(super) manual_pins: Vec<ManualLayerPin>,
    pub(super) skipped_offline: Vec<(String, String)>,
}

pub(super) struct PlanStagesInput<'a> {
    pub(super) args: &'a AutoUpArgs,
    pub(super) sum: &'a ModelSummary,
    pub(super) shards: &'a [ParsedShard],
    pub(super) norm: &'a NormalizedCluster,
    pub(super) hw_map: &'a BTreeMap<String, IslandHardwareReport>,
    pub(super) remote_agents: &'a BTreeMap<String, RemoteAgentSession>,
    pub(super) manual_pins: Vec<ManualLayerPin>,
    pub(super) skipped_offline: &'a [(String, String)],
    pub(super) island_engines: &'a BTreeMap<String, String>,
    pub(super) host_preferred_engine: Option<&'a str>,
    pub(super) resolved_local_engine: Option<&'a Path>,
    pub(super) local_engine_caps: Option<&'a PluginCapabilities>,
    pub(super) effective_max_chunk: u32,
    pub(super) external_drafter_bytes: u64,
    pub(super) budget_overrides: &'a BTreeMap<String, MemoryBudgetOverrides>,
}

pub(super) struct PlannedClusterStages {
    pub(super) use_auto_dp: bool,
    pub(super) plan: StagePlan,
    pub(super) coalesced_stages: Vec<CoalescedStageLaunch>,
    pub(super) effective_stages: Vec<StageAssignment>,
    pub(super) resolved_auto_local_engine: Option<PathBuf>,
    pub(super) head_output: bool,
}

pub(super) fn resolve_dry_run_cluster_and_hw<F>(
    candidates: &[PathBuf],
    cache_dir_override: Option<&Path>,
    probe_fn: F,
) -> Result<(NormalizedCluster, LocalProbeReport)>
where
    F: FnOnce(&[PathBuf]) -> Result<LocalProbeReport>,
{
    if let Some(cfg_path) = candidates.iter().find(|p| p.is_file()) {
        let (norm, _) = resolve_or_synthesize_cluster(Some(cfg_path))?;
        return Ok((norm, probe_fn(&[])?));
    }
    let cache_dir = match cache_dir_override {
        Some(dir) => dir.to_path_buf(),
        None => accord_default_cache_dir()?,
    };
    let hw = probe_fn(std::slice::from_ref(&cache_dir))?;
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), DEFAULT_AGENT_PORT);
    let doc = synthesize_host_config_toml("host_main", addr, &hw, &cache_dir)?;
    Ok((ClusterConfig::parse_accord_toml(&doc)?.validate()?, hw))
}

pub(super) fn run_auto_up_dry_run(
    args: AutoUpArgs,
    selection: crate::up_cluster_filter::IslandSelectionFilter,
) -> Result<()> {
    super::summary::run_auto_up_dry_run(args, selection)
}

fn resolve_probe_peer_addr(
    config_address: &str,
    paired_address: Option<SocketAddr>,
) -> Result<SocketAddr> {
    if !config_address.trim().is_empty() {
        return parse_peer_socket_addr(config_address, DEFAULT_AGENT_PORT);
    }
    if let Some(addr) = paired_address {
        return Ok(addr);
    }
    parse_peer_socket_addr(config_address, DEFAULT_AGENT_PORT)
}

pub(super) fn probe_remote_islands(
    norm: NormalizedCluster,
    mut hw_map: BTreeMap<String, IslandHardwareReport>,
    stage_layers: &[String],
    group_islands: &BTreeMap<String, PairedIslandEntry>,
    cluster_secret: Option<&SecretString>,
    strict: bool,
    budget_overrides: &BTreeMap<String, MemoryBudgetOverrides>,
) -> Result<ProbedCluster> {
    // Resolve manual layer pins before dialing remotes so unused remote islands are never dialed.
    let manual_pins = resolve_manual_pins(&norm, stage_layers)?;
    let probe_plan = plan_remote_probes(&norm, &manual_pins);
    if let Some(unused_notice) = format_skipped_unused_notice(&probe_plan.skipped_unused) {
        eprintln!("{unused_notice}");
    }

    let mut remote_agents: BTreeMap<String, RemoteAgentSession> = BTreeMap::new();
    let mut skipped_offline: Vec<(String, String)> = Vec::new();
    let mut version_warnings: Vec<String> = Vec::new();
    let agent_bounds = FrameBounds::new(8192, 4, 4096, 16, 64)?;

    // Resolve credentials & addresses upfront in deterministic order (fail fast on unpaired).
    struct RemoteProbeTarget<'a> {
        island_id: &'a str,
        peer_addr: SocketAddr,
        secret_bytes: Vec<u8>,
    }
    let mut targets: Vec<RemoteProbeTarget<'_>> =
        Vec::with_capacity(probe_plan.required_remotes.len());
    let mut target_meta: Vec<(&str, bool, SocketAddr)> =
        Vec::with_capacity(probe_plan.required_remotes.len());
    for island_id in &probe_plan.required_remotes {
        let Some(isl) = norm.islands.get(island_id) else {
            continue;
        };
        let (peer_addr, secret_bytes) = if let Some(entry) = group_islands.get(island_id) {
            (
                resolve_probe_peer_addr(&isl.address, Some(entry.address))?,
                entry.secret_bytes()?.to_vec(),
            )
        } else if let Some(sec) = cluster_secret {
            let addr = resolve_probe_peer_addr(&isl.address, None)?;
            (addr, sec.as_bytes().to_vec())
        } else {
            bail!(
                "remote island '{island_id}' ({}) is not paired yet — run `accord link open` on Host and `accord link into <host-ip>` on the worker first",
                isl.address
            );
        };
        targets.push(RemoteProbeTarget {
            island_id,
            peer_addr,
            secret_bytes,
        });
        target_meta.push((island_id, probe_plan.is_pinned_remote(island_id), peer_addr));
    }

    enum ProbeOutcome {
        Connected(crate::pause_fleet::ProbedRemoteAgent),
        ConnectErr(String),
        AuthOrProbeErr(anyhow::Error),
    }

    let host_island = &norm.host_island;
    let outcomes: Vec<Mutex<Option<ProbeOutcome>>> =
        (0..targets.len()).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        let outcomes_ref = &outcomes;
        for (idx, mut target) in targets.into_iter().enumerate() {
            let island_id = target.island_id;
            let peer_addr = target.peer_addr;
            scope.spawn(move || {
                let res = match TcpStream::connect_timeout(&peer_addr, Duration::from_secs(10)) {
                    Ok(sock) => match authenticate_and_probe_remote_agent(
                        sock,
                        peer_addr,
                        host_island,
                        island_id,
                        target.secret_bytes,
                        agent_bounds,
                    ) {
                        Ok(probed) => ProbeOutcome::Connected(probed),
                        Err(err) => ProbeOutcome::AuthOrProbeErr(err),
                    },
                    Err(err) => {
                        zeroize_bytes(&mut target.secret_bytes);
                        ProbeOutcome::ConnectErr(err.to_string())
                    }
                };
                *outcomes_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
            });
        }
    });

    // Apply outcomes in exact deterministic `probe_plan.required_remotes` order.
    let default_ov = MemoryBudgetOverrides::default();
    for ((island_id, is_pinned, peer_addr), slot) in target_meta.into_iter().zip(outcomes) {
        let isl = &norm.islands[island_id];
        match slot.into_inner().unwrap_or_else(|e| e.into_inner()) {
            Some(ProbeOutcome::Connected(probed)) => {
                if let Some(warn) = probed.version_warning {
                    eprintln!("{warn}");
                    version_warnings.push(warn);
                }
                let isl_ov = budget_overrides.get(island_id).unwrap_or(&default_ov);
                hw_map.insert(
                    island_id.to_string(),
                    probe_to_island_hw_with_overrides(
                        isl,
                        &probed.session.probe,
                        false,
                        Some(probed.max_active_stages),
                        isl_ov,
                    )?,
                );
                remote_agents.insert(island_id.to_string(), probed.session);
            }
            Some(ProbeOutcome::ConnectErr(err_str)) => {
                let OfflineDecision::SkipWithWarning(warn) = handle_offline_remote_island(
                    island_id,
                    &peer_addr.to_string(),
                    &err_str,
                    is_pinned,
                    strict,
                )?;
                eprintln!("{warn}");
                skipped_offline.push((island_id.to_string(), err_str));
            }
            Some(ProbeOutcome::AuthOrProbeErr(err)) => return Err(err),
            None => bail!("missing remote probe result for island '{island_id}'"),
        }
    }

    let filter_outcome = finalize_island_filter_outcome(
        &norm,
        probe_plan.skipped_unused,
        skipped_offline,
        version_warnings,
    );
    Ok(ProbedCluster {
        norm: filter_outcome.filtered_cluster,
        hw_map,
        remote_agents,
        manual_pins,
        skipped_offline: filter_outcome.skipped_offline,
    })
}

pub(super) fn plan_and_coalesce_stages(input: PlanStagesInput<'_>) -> Result<PlannedClusterStages> {
    let has_manual_pins = !input.manual_pins.is_empty();
    let use_auto_dp = should_use_safe_auto_split(has_manual_pins, input.args.auto_plan);
    let plan_mode = if use_auto_dp {
        super::summary::AUTO_SPLIT_POLICY_LABEL
    } else {
        super::summary::MANUAL_SPLIT_POLICY_LABEL
    };

    let remote_plugins: BTreeMap<String, Vec<DiscoveredPlugin>> = input
        .remote_agents
        .iter()
        .map(|(id, sess)| (id.clone(), sess.plugins.clone()))
        .collect();
    let coalesce_ctx = CoalesceStagesContext {
        norm: input.norm,
        island_engines: input.island_engines,
        cli_engine: input.args.engine_bin.as_deref(),
        host_preferred_engine: input.host_preferred_engine,
        host_engine_bin: input.resolved_local_engine,
        host_engine_caps: input.local_engine_caps,
        local_engine_default: input.args.local_engine.as_deref(),
        arch: &input.sum.arch,
        cli_backend_override: input.args.backend.as_deref(),
        local_backend_default: input.args.local_backend.as_deref(),
        remote_plugins: &remote_plugins,
        is_manual_plan: !use_auto_dp,
        no_coalesce_devices: input.args.no_coalesce_devices,
    };

    let run_plan_pass = |output_at_head: bool| -> Result<(
        StagePlan,
        Vec<CoalescedStageLaunch>,
        Option<PathBuf>,
    )> {
        let plan = if !use_auto_dp {
            build_manual_cluster_plan_with_budgets(
                input.sum,
                input.norm,
                input.hw_map,
                input.manual_pins.clone(),
                output_at_head,
                ManualFootprintOverhead::default(),
                input.budget_overrides,
            )?
        } else {
            let kv_per_visit = estimate_model_kv_per_visit_bytes(
                input.sum,
                input.args.ctx,
                input.args.kv.as_deref(),
            );
            let device_scratch_bytes = estimate_device_base_scratch_bytes(
                input.sum,
                input.args.ctx,
                input.effective_max_chunk,
            );
            let per_layer_snapshot_bytes = estimate_snapshot_bytes_per_layer(input.sum);
            let plan_opts = DetailedPlanOptions {
                per_visit_kv_bytes: kv_per_visit,
                device_scratch_and_snapshot_bytes: device_scratch_bytes,
                per_layer_snapshot_bytes,
                host_staging_and_snapshot_bytes: 0,
                external_drafter_bytes: input.external_drafter_bytes,
                external_drafter_required: false,
                output_at_head,
                offline_estimate: false,
            };
            plan_cluster_stages_with_budgets(
                input.sum,
                Some(input.shards),
                input.norm,
                input.hw_map,
                &plan_opts,
                input.budget_overrides,
            )?
        };
        let (coalesced, auto_bin) = coalesce_planned_stages(&plan, &coalesce_ctx)?;
        Ok((plan, coalesced, auto_bin))
    };

    let initial_output_at_head = should_plan_output_at_head(
        input.args.output_owner,
        input.norm,
        input.local_engine_caps,
        &input.manual_pins,
    );
    let (mut plan, mut coalesced_stages, mut resolved_auto_local_engine) =
        run_plan_pass(initial_output_at_head)?;
    let mut head_output = resolve_effective_head_output(
        input.args.output_owner,
        &coalesced_stages,
        &input.norm.host_island,
    )?;
    if coalesced_stages.len() >= 2 && head_output != initial_output_at_head {
        let (re_plan, re_coalesced, re_auto_bin) = run_plan_pass(head_output)?;
        head_output = resolve_effective_head_output(
            input.args.output_owner,
            &re_coalesced,
            &input.norm.host_island,
        )?;
        plan = re_plan;
        coalesced_stages = re_coalesced;
        resolved_auto_local_engine = re_auto_bin;
    }

    if use_auto_dp
        && let Some(notice) =
            format_safe_auto_split_notice(plan.stages.len(), input.skipped_offline)
    {
        println!("{notice}");
    }
    let effective_stages: Vec<StageAssignment> =
        coalesced_stages.iter().map(|c| c.stage.clone()).collect();

    let output_label = if head_output {
        "head-output"
    } else {
        "tail-output"
    };
    let style = Style::for_stdout(false);
    println!(
        "{} ({} layers, active tier {}):",
        style.bold(&format!(
            "Planned {} stage(s) [{plan_mode}, {output_label}] for {}",
            coalesced_stages.len(),
            input.sum.arch,
        )),
        input.sum.n_layers,
        plan.active_max_tier
    );
    for (idx, cs) in coalesced_stages.iter().enumerate() {
        println!("{}", format_coalesced_stage_plan_line(idx, cs));
    }
    if !use_auto_dp {
        crate::manual_plan::emit_manual_budget_warnings_with_hw(&plan, input.hw_map);
    }

    Ok(PlannedClusterStages {
        use_auto_dp,
        plan,
        coalesced_stages,
        effective_stages,
        resolved_auto_local_engine,
        head_output,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::{GpuDeviceReport, GpuGenId, GpuVendor};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    fn sample_hw() -> LocalProbeReport {
        LocalProbeReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_threads: 8,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 32 * 1024 * 1024 * 1024,
            ram_free_bytes: 24 * 1024 * 1024 * 1024,
            disks: vec![],
            gpus: vec![GpuDeviceReport {
                id: "gpu0".into(),
                name: "Test GPU".into(),
                vram_total_bytes: 16 * 1024 * 1024 * 1024,
                vram_free_bytes: 12 * 1024 * 1024 * 1024,
                adapter_id: "vulkan:0".into(),
                backend: "vulkan".into(),
                device_index: 0,
                vendor: GpuVendor::Nvidia,
                gen_id: GpuGenId::Unknown(String::new()),
                is_unified_memory: false,
                est_bw_bps: 500_000_000_000,
                ..Default::default()
            }],
            peers: vec![],
        }
    }

    #[test]
    fn dry_run_cluster_resolution_runs_local_probe_once_with_and_without_config() {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let dir = std::env::temp_dir().join(format!(
            "accord_dry_run_probe_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let cache_dir = dir.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();

        // Missing config synthesizes host cluster and reuses the single local probe.
        let calls = AtomicUsize::new(0);
        let (norm, hw) = resolve_dry_run_cluster_and_hw(
            &[dir.join("missing.accord")],
            Some(&cache_dir),
            |disks| {
                calls.fetch_add(1, Ordering::SeqCst);
                assert_eq!(disks, std::slice::from_ref(&cache_dir));
                Ok(sample_hw())
            },
        )
        .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(norm.host_island, "host_main");
        assert_eq!(hw.cpu_threads, 8);

        // Existing config loads file and still runs local probe exactly once.
        let cfg_path = dir.join("cluster.accord");
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), DEFAULT_AGENT_PORT);
        let doc = synthesize_host_config_toml("host_main", addr, &sample_hw(), &cache_dir).unwrap();
        std::fs::write(&cfg_path, doc).unwrap();
        let calls_existing = AtomicUsize::new(0);
        let (norm2, _) = resolve_dry_run_cluster_and_hw(&[cfg_path], Some(&cache_dir), |disks| {
            calls_existing.fetch_add(1, Ordering::SeqCst);
            assert!(disks.is_empty());
            Ok(sample_hw())
        })
        .unwrap();
        assert_eq!(calls_existing.load(Ordering::SeqCst), 1);
        assert_eq!(norm2.host_island, "host_main");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_probe_peer_addr_prefers_explicit_config_address_over_keystore() {
        let old_keystore_addr: SocketAddr = "192.0.2.30:30550".parse().unwrap();

        // Explicit `cluster.toml` address overrides stale `host_keystore` IP.
        let resolved = resolve_probe_peer_addr("127.0.0.1:30550", Some(old_keystore_addr)).unwrap();
        assert_eq!(resolved, "127.0.0.1:30550".parse::<SocketAddr>().unwrap());

        // Host-only `cluster.toml` address applies `DEFAULT_AGENT_PORT` and still overrides.
        let resolved_default_port =
            resolve_probe_peer_addr("127.0.0.1", Some(old_keystore_addr)).unwrap();
        assert_eq!(
            resolved_default_port,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), DEFAULT_AGENT_PORT)
        );

        // Empty or whitespace-only config address falls back to `entry.address`.
        assert_eq!(
            resolve_probe_peer_addr("", Some(old_keystore_addr)).unwrap(),
            old_keystore_addr
        );
        assert_eq!(
            resolve_probe_peer_addr("   ", Some(old_keystore_addr)).unwrap(),
            old_keystore_addr
        );

        // Unpaired fallback requires a non-empty valid config address.
        assert_eq!(
            resolve_probe_peer_addr("127.0.0.1:30550", None).unwrap(),
            "127.0.0.1:30550".parse::<SocketAddr>().unwrap()
        );
        assert!(resolve_probe_peer_addr("", None).is_err());
    }
}
