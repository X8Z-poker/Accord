//! Per-island runtime overrides and stage engine binary precedence resolution for `accord up`.
//!
//! - **Inputs**: validated [`accord_config::NormalizedCluster`], machine-local
//!   [`accord_config::LocalConfig`], CLI `--tune` pairs, common [`ResourceBox`] flags, and raw
//!   engine arguments.
//! - **Outputs**: per-island [`IslandSpawnOverrides`] and resolved local/config stage engine
//!   selectors.
//! - **Invariants**: host-only CLI resource overrides and raw `engine_args` apply strictly to the
//!   host island so host OS/WDDM settings never leak onto remote islands.

use super::ParallelSpawnContext;
use crate::keystore::resolve_engine_with_precedence;
use crate::worker_launch::{
    derive_coalesced_stage_resource_box, merge_engine_args, overlay_resource_box,
};
use crate::stage_coalesce::{
    CoalescedStageLaunch, ram_budget::derive_coalesced_stage_resource_box_from_budget,
};
use accord_config::{NormalizedCluster, NormalizedIsland};
use accord_planner::{
    IslandHardwareReport, MemoryBudgetOverrides, ResolvedIslandBudget, StageAssignment,
    resolve_island_budget,
};
use accord_wire::ResourceBox;
use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Duration;

/// Optional per-island runtime overrides resolved from `[islands.<id>.tune]`,
/// `[islands.<id>].engine_args`, `local.toml`, and CLI flags.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IslandSpawnOverrides {
    pub(crate) resource_box: ResourceBox,
    pub(crate) engine_args: Vec<String>,
    pub(crate) io_timeout_secs: Option<u32>,
    pub(crate) resolved_budget: Option<ResolvedIslandBudget>,
}

impl IslandSpawnOverrides {
    /// Extract engine-neutral memory budget overrides for `accord-planner`.
    pub(crate) fn to_memory_budget_overrides(&self) -> MemoryBudgetOverrides {
        let rb = &self.resource_box;
        MemoryBudgetOverrides {
            vram_budget_bytes: rb.vram_budget_bytes,
            vram_reserve_mib: rb.vram_reserve_mib,
            ram_budget_bytes: rb.ram_budget_bytes,
            ram_keep_mib: rb.ram_keep_mib,
            spill_budget_bytes: rb.spill_budget_bytes,
        }
    }
}

/// Convert per-island spawn overrides into a map of [`MemoryBudgetOverrides`].
pub(crate) fn budget_overrides_map(
    island_overrides: &BTreeMap<String, IslandSpawnOverrides>,
) -> BTreeMap<String, MemoryBudgetOverrides> {
    island_overrides
        .iter()
        .map(|(id, ov)| (id.clone(), ov.to_memory_budget_overrides()))
        .collect()
}

/// Populate `resolved_budget` on each entry in `island_overrides` using probed hardware reports.
pub(crate) fn attach_resolved_budgets(
    island_overrides: &mut BTreeMap<String, IslandSpawnOverrides>,
    norm: &NormalizedCluster,
    hw_map: &BTreeMap<String, IslandHardwareReport>,
    budget_overrides: &BTreeMap<String, MemoryBudgetOverrides>,
) {
    let default_ov = MemoryBudgetOverrides::default();
    for (id, hw) in hw_map {
        let Some(isl) = norm.islands.get(id) else {
            continue;
        };
        let ov = budget_overrides.get(id).unwrap_or(&default_ov);
        if let Some(entry) = island_overrides.get_mut(id) {
            entry.resolved_budget = resolve_island_budget(isl, hw, ov, false).ok();
        }
    }
}

/// Resolve the effective `io_timeout_secs` for `ClusterCoordinator::connect` across active stage
/// islands, taking the maximum configured value and falling back to `default_secs`.
pub(crate) fn resolve_coordinator_io_timeout(
    default_secs: u32,
    active_stage_islands: &[&str],
    island_overrides: &BTreeMap<String, IslandSpawnOverrides>,
) -> Duration {
    let secs = active_stage_islands
        .iter()
        .map(|id| {
            island_overrides
                .get(*id)
                .and_then(|o| o.io_timeout_secs)
                .unwrap_or(default_secs)
        })
        .max()
        .unwrap_or(default_secs)
        .max(1);
    Duration::from_secs(u64::from(secs))
}

/// Warn once per remote stage island when `[islands.<id>.tune].io_timeout_secs` is set, since
/// `StartWorker` does not transmit `io_timeout_secs` (the remote worker's `local.toml` controls it).
pub(crate) fn warn_remote_stage_io_timeouts(
    stage_islands: &[(&str, bool)],
    island_overrides: &BTreeMap<String, IslandSpawnOverrides>,
) {
    let mut warned = BTreeSet::new();
    for &(island_id, is_local) in stage_islands {
        if is_local || !warned.insert(island_id) {
            continue;
        }
        if let Some(secs) = island_overrides.get(island_id).and_then(|o| o.io_timeout_secs) {
            eprintln!(
                "accord: warning: [islands.{island_id}.tune].io_timeout_secs = {secs} is not pushed \
                 to remote Stage PP workers over StartWorker; set io_timeout_secs in that worker's \
                 local.toml [local.tune] (EP workers already receive it)"
            );
        }
    }
}

/// Derive a stage's runtime [`ResourceBox`], using `resolved_budget` when available and falling
/// back to [`derive_coalesced_stage_resource_box`] otherwise.
pub(crate) fn derive_stage_box_for_island(
    island: Option<&NormalizedIsland>,
    constituents: &[StageAssignment],
    isl_ov: Option<&IslandSpawnOverrides>,
) -> ResourceBox {
    let default_box = ResourceBox::default();
    let ov_box = isl_ov.map_or(&default_box, |o| &o.resource_box);
    if constituents.is_empty() {
        return ov_box.clone();
    }
    let Some(budget) = isl_ov.and_then(|o| o.resolved_budget.as_ref()) else {
        return derive_coalesced_stage_resource_box(island, constituents, ov_box);
    };
    derive_coalesced_stage_resource_box_from_budget(island, budget, constituents, ov_box)
}

/// Resolve the effective `max_chunk` for a specific island, falling back to `default_max_chunk`.
pub(crate) fn resolve_island_max_chunk(
    island_id: &str,
    default_max_chunk: u32,
    island_overrides: &BTreeMap<String, IslandSpawnOverrides>,
) -> u32 {
    island_overrides
        .get(island_id)
        .and_then(|o| o.resource_box.max_chunk)
        .unwrap_or(default_max_chunk)
}

/// Resolve the effective `max_chunk` ceiling for `ClusterCoordinator::connect` across all active
/// stage islands, honoring per-island `tune.max_chunk` and CLI overrides without silently clamping
/// unconfigured GPU workers to 1024 tokens.
pub(crate) fn resolve_coordinator_max_chunk(
    default_max_chunk: u32,
    active_stage_islands: &[&str],
    island_overrides: &BTreeMap<String, IslandSpawnOverrides>,
) -> u32 {
    active_stage_islands
        .iter()
        .map(|id| resolve_island_max_chunk(id, default_max_chunk, island_overrides))
        .max()
        .unwrap_or(default_max_chunk)
        .max(16)
}

/// Resolve the effective `max_window` for a specific island, falling back to `default_max_window`.
pub(crate) fn resolve_island_max_window(
    island_id: &str,
    default_max_window: u32,
    island_overrides: &BTreeMap<String, IslandSpawnOverrides>,
) -> u32 {
    island_overrides
        .get(island_id)
        .and_then(|o| o.resource_box.max_window)
        .unwrap_or(default_max_window)
}

/// Resolve the effective `max_window` for `ClusterCoordinator::connect` and unconfigured sibling
/// stages across all active stage islands.
///
/// Each participating island contributes its explicit `tune.max_window` override (when set) or
/// `default_max_window` otherwise. The result is the minimum across participating stages, clamped
/// to `>= 1` and capped by `stage_verify_ceiling` when advertised by stage plugins.
pub(crate) fn resolve_coordinator_max_window(
    default_max_window: u32,
    active_stage_islands: &[&str],
    island_overrides: &BTreeMap<String, IslandSpawnOverrides>,
    stage_verify_ceiling: Option<u32>,
) -> u32 {
    let mut win = active_stage_islands
        .iter()
        .map(|id| resolve_island_max_window(id, default_max_window, island_overrides))
        .min()
        .unwrap_or(default_max_window)
        .max(1);
    if let Some(cap) = stage_verify_ceiling
        && cap > 0
        && win > cap
    {
        win = cap;
    }
    win
}

/// Derive active stage islands and minimum plugin `max_verify_rows` ceiling from coalesced
/// stages, then compute the coordinator `max_window` via [`resolve_coordinator_max_window`].
pub(crate) fn resolve_stages_max_window(
    default_max_window: u32,
    coalesced_stages: &[CoalescedStageLaunch],
    island_overrides: &BTreeMap<String, IslandSpawnOverrides>,
) -> u32 {
    let active_islands: Vec<&str> = coalesced_stages
        .iter()
        .map(|cs| cs.stage.island_id.as_str())
        .collect();
    let verify_ceiling = coalesced_stages
        .iter()
        .filter_map(|cs| cs.engine.capabilities.as_ref()?.max_verify_rows)
        .filter(|&cap| cap > 0)
        .min();
    resolve_coordinator_max_window(
        default_max_window,
        &active_islands,
        island_overrides,
        verify_ceiling,
    )
}

/// Build per-island [`IslandSpawnOverrides`] from a validated cluster configuration, machine-local
/// `LocalConfig`, CLI `--tune` pairs, CLI common [`ResourceBox`] flags, and CLI raw `engine_args`.
///
/// Host-only CLI resource overrides and raw `engine_args` are scoped strictly to the Host island
/// so Host OS/WDDM settings never leak onto remote islands.
pub(crate) fn resolve_cluster_island_overrides(
    cluster: &accord_config::NormalizedCluster,
    host_local: &accord_config::LocalConfig,
    cli_tune_pairs: &[String],
    host_cli_box: &ResourceBox,
    host_cli_engine_args: &[String],
) -> Result<BTreeMap<String, IslandSpawnOverrides>> {
    let empty_map = BTreeMap::new();
    let empty_slice: &[String] = &[];
    let mut out = BTreeMap::new();
    for (island_id, isl) in &cluster.islands {
        let is_host = island_id == &cluster.host_island;
        let (
            cluster_local_tune,
            cluster_local_args,
            worker_tune,
            worker_args,
            cli_tune,
            cli_box,
            cli_args,
        ) = if is_host {
            (
                &cluster.local.tune,
                cluster.local.engine_args.as_slice(),
                &host_local.local.tune,
                host_local.local.engine_args.as_slice(),
                cli_tune_pairs,
                host_cli_box,
                host_cli_engine_args,
            )
        } else {
            (
                &empty_map,
                empty_slice,
                &empty_map,
                empty_slice,
                empty_slice,
                &ResourceBox::default(),
                empty_slice,
            )
        };
        let eff_tune = crate::local_cfg::merge_island_tune_overrides(
            cluster_local_tune,
            worker_tune,
            &isl.tune,
            cli_tune,
        )?;
        let eff_box = overlay_resource_box(&eff_tune.to_resource_box(), cli_box);
        let eff_args = merge_engine_args(
            cluster_local_args,
            worker_args,
            &isl.engine_args,
            cli_args,
        )?;
        out.insert(
            island_id.clone(),
            IslandSpawnOverrides {
                resource_box: eff_box,
                engine_args: eff_args,
                io_timeout_secs: eff_tune.io_timeout_secs,
                resolved_budget: None,
            },
        );
    }
    Ok(out)
}

/// Resolve the declarative config engine name (`unit.engine` > `island.engine`) for a stage.
pub(crate) fn resolve_stage_config_engine<'a>(
    islands: &'a BTreeMap<String, NormalizedIsland>,
    island_engines: &'a BTreeMap<String, String>,
    island_id: &str,
    compute_id: &str,
) -> Option<&'a str> {
    let unit_engine = islands
        .get(island_id)
        .and_then(|isl| isl.unit_engine_for_compute(compute_id))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    unit_engine.or_else(|| {
        island_engines
            .get(island_id)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                islands
                    .get(island_id)
                    .and_then(|isl| isl.engine.as_deref())
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
    })
}

/// Resolve a local stage's engine plugin binary using strict precedence:
/// `CLI --engine` (`ctx.engine_bin_override`) > `unit.engine` > `island.engine` > `ctx.local_engine_default` (auto).
pub(crate) fn resolve_local_stage_engine_bin(
    ctx: &ParallelSpawnContext<'_>,
    island_id: &str,
    compute_id: &str,
) -> Result<PathBuf> {
    let config_engine =
        resolve_stage_config_engine(ctx.islands, ctx.island_engines, island_id, compute_id);
    resolve_engine_with_precedence(
        ctx.engine_bin_override,
        config_engine,
        ctx.local_engine_default,
    )
}

/// Resolve the local stage worker startup timeout from `ACCORD_WORKER_READY_TIMEOUT_SECS`
/// (default `600`, clamped to `30..=3600` seconds).
pub(crate) fn resolve_worker_ready_timeout() -> Duration {
    resolve_worker_ready_timeout_from(std::env::var("ACCORD_WORKER_READY_TIMEOUT_SECS").ok().as_deref())
}

fn resolve_worker_ready_timeout_from(raw: Option<&str>) -> Duration {
    const DEFAULT_SECS: u64 = 600;
    let secs = raw
        .and_then(|s| s.trim().parse::<u64>().ok())
        .map(|v| v.clamp(30, 3600))
        .unwrap_or(DEFAULT_SECS);
    Duration::from_secs(secs)
}

#[cfg(test)]
mod timeout_tests {
    use super::*;

    #[test]
    fn worker_ready_timeout_defaults_and_clamps() {
        assert_eq!(resolve_worker_ready_timeout_from(None), Duration::from_secs(600));
        assert_eq!(resolve_worker_ready_timeout_from(Some("bad")), Duration::from_secs(600));
        assert_eq!(resolve_worker_ready_timeout_from(Some("5")), Duration::from_secs(30));
        assert_eq!(resolve_worker_ready_timeout_from(Some("1200")), Duration::from_secs(1200));
        assert_eq!(resolve_worker_ready_timeout_from(Some("99999")), Duration::from_secs(3600));
    }

    #[test]
    fn coordinator_max_chunk_honors_island_tune_without_1024_clamping() {
        let mut overrides = BTreeMap::new();
        // Unconfigured islands inherit the high default (e.g. 8192) instead of 1024.
        assert_eq!(
            resolve_coordinator_max_chunk(8192, &["host_pc"], &overrides),
            8192
        );

        // Explicit tune.max_chunk = 4096 wires directly through to ClusterCoordinator.
        overrides.insert(
            "host_pc".to_string(),
            IslandSpawnOverrides {
                resource_box: ResourceBox {
                    max_chunk: Some(4096),
                    ..ResourceBox::default()
                },
                ..Default::default()
            },
        );
        assert_eq!(
            resolve_coordinator_max_chunk(8192, &["host_pc"], &overrides),
            4096
        );

        // Multi-island stage mix keeps the max bound across active islands.
        overrides.insert(
            "edge_box".to_string(),
            IslandSpawnOverrides {
                resource_box: ResourceBox {
                    max_chunk: Some(256),
                    ..ResourceBox::default()
                },
                ..Default::default()
            },
        );
        assert_eq!(
            resolve_coordinator_max_chunk(8192, &["host_pc", "edge_box"], &overrides),
            4096
        );
        assert_eq!(
            resolve_coordinator_max_chunk(8192, &["edge_box"], &overrides),
            256
        );
        // Tiny values clamp safely to 16.
        assert_eq!(
            resolve_coordinator_max_chunk(4, &["unknown"], &BTreeMap::new()),
            16
        );
    }

    #[test]
    fn coordinator_max_window_clamps_from_local_and_island_tune_and_matches_ready_ack() {
        use crate::plugin_caps::PluginCapabilities;
        use crate::stage_coalesce::ResolvedStageEngine;
        use accord_config::{ClusterConfig, LocalConfig};
        use accord_planner::{
            ComputeBacking, FourPoolUsage, StageAssignment, StageRole as PlannerStageRole,
        };

        let mk_stage = |island: &str, max_verify_rows: Option<u32>| {
            let stage = StageAssignment {
                stage_id: format!("{island}.gpu1"),
                island_id: island.into(),
                compute_id: "gpu1".into(),
                address: "192.0.2.10:30550".into(),
                role: PlannerStageRole::Leader,
                backing: ComputeBacking::DiscreteVram,
                tier: 1,
                is_uma: false,
                device_id: None,
                adapter_id: None,
                backend: Some("cuda".into()),
                device_index: 0,
                est_bw_bps: 500_000_000_000,
                first_layer: 0,
                end_layer: 24,
                pools: FourPoolUsage::default(),
                vram_used_bytes: 0,
                ram_used_bytes: 0,
                vram_cap_bytes: 0,
                ram_cap_bytes: 0,
                cache_cap_bytes: None,
                compute_work: 1,
            };
            CoalescedStageLaunch {
                constituent_stages: vec![stage.clone()],
                stage,
                resolved_backend: "cuda".into(),
                devices: Vec::new(),
                device_vram_budgets: Vec::new(),
                device_splits: Vec::new(),
                manual_device_ranges: Vec::new(),
                engine: ResolvedStageEngine {
                    engine_identity: format!("{island}:test"),
                    engine_label: "test".into(),
                    local_bin: None,
                    capabilities: Some(PluginCapabilities {
                        plugin: "test".into(),
                        protocol: "acrd-0.6".into(),
                        backends: vec!["cuda".into()],
                        roles: vec!["head".into(), "tail".into()],
                        architectures: vec![],
                        drafters: vec!["none".into(), "mtp".into()],
                        modalities: vec!["text".into()],
                        virtual_slice: true,
                        head_output: false,
                        max_verify_rows,
                        multi_device_backends: vec![],
                        max_remote_experts: None,
                    }),
                },
            }
        };

        // 1. Lowering via [local.tune] clamps draft_plan.max_window (8 -> 4) so ReadyAck (4 >= 4) passes.
        let norm_local = ClusterConfig::parse_accord_toml(
            r#"
            [cluster]
            host = "host_pc"
            leader = "host_pc.gpu1"

            [local.tune]
            max_window = "4"

            [islands.host_pc]
            address = "192.0.2.10:30550"
            [islands.host_pc.units]
            gpu1_vram = { use = true, budget = "14GiB" }

            [islands.mini_pc]
            address = "192.0.2.11:30550"
            [islands.mini_pc.units]
            sys_ram = { use = true, budget = "8GiB", by = "cpu" }
            "#,
        )
        .unwrap()
        .validate()
        .unwrap();
        let ov_local = resolve_cluster_island_overrides(
            &norm_local,
            &LocalConfig::default(),
            &[],
            &ResourceBox::default(),
            &[],
        )
        .unwrap();
        let stages_two = vec![mk_stage("host_pc", Some(16)), mk_stage("mini_pc", Some(16))];
        let win_local = resolve_stages_max_window(8, &stages_two, &ov_local);
        assert_eq!(win_local, 4);
        let host_ready_win = resolve_island_max_window("host_pc", win_local, &ov_local);
        let mini_ready_win = resolve_island_max_window("mini_pc", win_local, &ov_local);
        assert!(host_ready_win >= win_local && mini_ready_win >= win_local);

        // 2. Lowering via [islands.<id>.tune] clamps across participating stages only (expert ignored).
        let norm_island = ClusterConfig::parse_accord_toml(
            r#"
            [cluster]
            host = "host_pc"
            leader = "host_pc.gpu1"

            [islands.host_pc]
            address = "192.0.2.10:30550"
            [islands.host_pc.units]
            gpu1_vram = { use = true, budget = "14GiB" }

            [islands.mini_pc]
            address = "192.0.2.11:30550"
            [islands.mini_pc.units]
            sys_ram = { use = true, budget = "8GiB", by = "cpu" }
            [islands.mini_pc.tune]
            max_window = "3"

            [islands.ep_box]
            address = "192.0.2.12:30550"
            role = "expert"
            [islands.ep_box.units]
            sys_ram = { use = true, budget = "16GiB", by = "cpu" }
            [islands.ep_box.tune]
            max_window = "2"
            "#,
        )
        .unwrap()
        .validate()
        .unwrap();
        let ov_island = resolve_cluster_island_overrides(
            &norm_island,
            &LocalConfig::default(),
            &[],
            &ResourceBox::default(),
            &[],
        )
        .unwrap();
        let win_island = resolve_stages_max_window(8, &stages_two, &ov_island);
        assert_eq!(win_island, 3);
        assert_eq!(resolve_island_max_window("mini_pc", win_island, &ov_island), 3);

        // 3. Raising works when all participating stages opt in and respects max_verify_rows cap.
        let ov_raised = resolve_cluster_island_overrides(
            &norm_local,
            &LocalConfig::default(),
            &["max_window=8".to_string()],
            &ResourceBox::default(),
            &[],
        )
        .unwrap();
        let single_uncapped = vec![mk_stage("host_pc", Some(16))];
        assert_eq!(resolve_stages_max_window(4, &single_uncapped, &ov_raised), 8);
        let single_capped = vec![mk_stage("host_pc", Some(6))];
        assert_eq!(resolve_stages_max_window(4, &single_capped, &ov_raised), 6);
        // Unconfigured sibling stage keeps default_max_window (4), preventing ReadyAck mismatch.
        assert_eq!(resolve_stages_max_window(4, &stages_two, &ov_raised), 4);
        // Zero default clamps safely to 1.
        assert_eq!(
            resolve_coordinator_max_window(0, &["unknown"], &BTreeMap::new(), None),
            1
        );
    }

    #[test]
    fn coordinator_io_timeout_takes_max_and_defaults_to_600() {
        let mut overrides = BTreeMap::new();
        assert_eq!(
            resolve_coordinator_io_timeout(600, &["host_pc"], &overrides),
            Duration::from_secs(600)
        );
        overrides.insert(
            "host_pc".to_string(),
            IslandSpawnOverrides {
                io_timeout_secs: Some(900),
                ..Default::default()
            },
        );
        overrides.insert(
            "edge_box".to_string(),
            IslandSpawnOverrides {
                io_timeout_secs: Some(300),
                ..Default::default()
            },
        );
        assert_eq!(
            resolve_coordinator_io_timeout(600, &["host_pc", "edge_box"], &overrides),
            Duration::from_secs(900)
        );
        assert_eq!(
            resolve_coordinator_io_timeout(600, &["edge_box"], &overrides),
            Duration::from_secs(300)
        );
        assert_eq!(
            resolve_coordinator_io_timeout(600, &["edge_box", "unconfigured"], &overrides),
            Duration::from_secs(600)
        );
        assert_eq!(
            resolve_coordinator_io_timeout(0, &[], &overrides),
            Duration::from_secs(1)
        );
    }
}
