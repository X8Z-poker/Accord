//! Per-stage backend resolution, capability validation, and same-host multi-GPU coalescing.
//!
//! Responsibilities:
//! - Coalesce adjacent discrete-GPU stages on the same island into one worker launch whenever
//!   engine identity, backend, distinct device indices, contiguous layers, and plugin
//!   `multi_device_backends` support all match.
//! - Aggregate four-pool usage and shared `sys_ram`/`nvme_cache` budgets without double-counting.
//! - Format concise human-readable plan summary lines (`split=auto` vs manual split ranges).
//! - Per-stage backend/engine resolution and capability checks live in [`resolve`].

pub(crate) mod ram_budget;
mod resolve;

use ram_budget::{coalesced_ram_cap_bytes, has_shared_auto_unit};

#[allow(unused_imports)]
pub(crate) use resolve::{
    ResolvedStageEngine, resolve_remote_stage_engine, resolve_stage_effective_backend,
    resolve_stage_effective_backend_with_local_default, validate_stage_backend_against_caps,
};

use crate::plugin_caps::{
    DiscoveredPlugin, PluginCapabilities, plugin_supports_multi_device_backend,
};
use accord_config::{
    NormalizedCluster, NormalizedIsland, UnitKind, format_bytes_human as format_bytes,
};
use accord_planner::{
    ComputeBacking, FourPoolUsage, IslandPoolSummary, StageAssignment, StagePlan,
    StageRole as PlannerStageRole,
};
use anyhow::Result;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// One effective worker launch specification produced from 1 or more coalesced planned stages.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct CoalescedStageLaunch {
    /// Representative stage covering `[first_layer..end_layer)` and summed VRAM/RAM budgets.
    pub stage: StageAssignment,
    /// Original planner stages merged into this worker launch, in ascending layer order.
    pub constituent_stages: Vec<StageAssignment>,
    /// Effective resolved backend (e.g. `"cuda"`, `"vulkan"`, `"hip"`, `"cpu"`, `"auto"`).
    pub resolved_backend: String,
    /// Ordered device indices in ascending layer order (Tail/Main GPU last); empty when uncoalesced.
    pub devices: Vec<usize>,
    /// Per-device VRAM budget caps in bytes aligned 1:1 with `devices`; empty when uncoalesced.
    pub device_vram_budgets: Vec<u64>,
    /// Explicit internal split layer boundaries (`end_layer as u32` for all but last constituent).
    /// Empty when uncoalesced or when auto-planned (`split=auto`).
    pub device_splits: Vec<u32>,
    /// Explicit manual `(first_layer, end_layer)` ranges per device; empty when `split=auto` or uncoalesced.
    pub manual_device_ranges: Vec<(usize, usize)>,
    /// Resolved engine identity, binary path (host), and capabilities.
    pub engine: ResolvedStageEngine,
}

/// Inputs required to resolve engines/capabilities and coalesce planned stages for `accord up`.
pub(crate) struct CoalesceStagesContext<'a> {
    pub norm: &'a NormalizedCluster,
    pub island_engines: &'a BTreeMap<String, String>,
    pub cli_engine: Option<&'a Path>,
    pub host_preferred_engine: Option<&'a str>,
    pub host_engine_bin: Option<&'a Path>,
    pub host_engine_caps: Option<&'a PluginCapabilities>,
    pub local_engine_default: Option<&'a str>,
    pub arch: &'a str,
    pub cli_backend_override: Option<&'a str>,
    pub local_backend_default: Option<&'a str>,
    pub remote_plugins: &'a BTreeMap<String, Vec<DiscoveredPlugin>>,
    pub is_manual_plan: bool,
    pub no_coalesce_devices: bool,
}

fn stage_has_explicit_unit_layers(
    st: &StageAssignment,
    island: Option<&NormalizedIsland>,
) -> bool {
    let Some(isl) = island else {
        return false;
    };
    isl.units.values().any(|u| {
        if !u.use_unit || u.layers.is_none() {
            return false;
        }
        match &u.kind {
            UnitKind::Vram { compute_id } => compute_id == &st.compute_id,
            UnitKind::SysRam => u.by.target_compute_id() == Some(st.compute_id.as_str()),
            _ => false,
        }
    })
}

fn sum_four_pools(stages: &[StageAssignment]) -> FourPoolUsage {
    let mut out = FourPoolUsage::default();
    for s in stages {
        out.resident_mandatory_bytes = out
            .resident_mandatory_bytes
            .saturating_add(s.pools.resident_mandatory_bytes);
        out.external_drafter_bytes = out
            .external_drafter_bytes
            .saturating_add(s.pools.external_drafter_bytes);
        out.host_staging_bytes = out
            .host_staging_bytes
            .saturating_add(s.pools.host_staging_bytes);
        out.moe_experts_vram_bytes = out
            .moe_experts_vram_bytes
            .saturating_add(s.pools.moe_experts_vram_bytes);
        out.moe_experts_ram_bytes = out
            .moe_experts_ram_bytes
            .saturating_add(s.pools.moe_experts_ram_bytes);
        out.dictionary_vram_bytes = out
            .dictionary_vram_bytes
            .saturating_add(s.pools.dictionary_vram_bytes);
        out.dictionary_ram_bytes = out
            .dictionary_ram_bytes
            .saturating_add(s.pools.dictionary_ram_bytes);
        out.persistent_cache_bytes = out
            .persistent_cache_bytes
            .saturating_add(s.pools.persistent_cache_bytes);
        out.disk_spill_bytes = out
            .disk_spill_bytes
            .saturating_add(s.pools.disk_spill_bytes);
    }
    out
}

fn finalize_coalesced_group(
    group: Vec<StageAssignment>,
    resolved_backend: String,
    engine: ResolvedStageEngine,
    island: Option<&NormalizedIsland>,
    island_pool: Option<&IslandPoolSummary>,
    is_manual_plan: bool,
) -> CoalescedStageLaunch {
    if group.len() == 1 {
        let mut stage = group[0].clone();
        stage.backend = Some(resolved_backend.clone());
        return CoalescedStageLaunch {
            stage,
            constituent_stages: group,
            resolved_backend,
            devices: Vec::new(),
            device_vram_budgets: Vec::new(),
            device_splits: Vec::new(),
            manual_device_ranges: Vec::new(),
            engine,
        };
    }

    let first = &group[0];
    let last = &group[group.len() - 1];
    let combined_compute_id = group
        .iter()
        .map(|s| s.compute_id.as_str())
        .collect::<Vec<_>>()
        .join("+");
    let role = if group.iter().any(|s| s.role == PlannerStageRole::Leader) {
        PlannerStageRole::Leader
    } else {
        first.role
    };
    let devices: Vec<usize> = group.iter().map(|s| s.device_index).collect();
    let device_vram_budgets: Vec<u64> = group.iter().map(|s| s.vram_cap_bytes).collect();
    let use_manual_splits =
        is_manual_plan || group.iter().all(|s| stage_has_explicit_unit_layers(s, island));
    let (device_splits, manual_device_ranges) = if use_manual_splits {
        let splits = group[..group.len() - 1]
            .iter()
            .map(|s| s.end_layer as u32)
            .collect();
        let ranges = group
            .iter()
            .map(|s| (s.first_layer, s.end_layer))
            .collect();
        (splits, ranges)
    } else {
        (Vec::new(), Vec::new())
    };

    let cache_cap_bytes = if has_shared_auto_unit(island, UnitKind::CacheStorage) {
        group.iter().filter_map(|s| s.cache_cap_bytes).max()
    } else {
        group
            .iter()
            .filter_map(|s| s.cache_cap_bytes)
            .reduce(u64::saturating_add)
    };
    let ram_cap_bytes = coalesced_ram_cap_bytes(&group, island, island_pool);
    let merged_stage = StageAssignment {
        stage_id: format!("{}.{}", first.island_id, combined_compute_id),
        island_id: first.island_id.clone(),
        compute_id: combined_compute_id,
        address: first.address.clone(),
        role,
        backing: ComputeBacking::DiscreteVram,
        tier: first.tier,
        is_uma: false,
        device_id: first.device_id.clone(),
        adapter_id: first.adapter_id.clone(),
        backend: Some(resolved_backend.clone()),
        device_index: first.device_index,
        est_bw_bps: group
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.est_bw_bps)),
        first_layer: first.first_layer,
        end_layer: last.end_layer,
        pools: sum_four_pools(&group),
        vram_used_bytes: group
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.vram_used_bytes)),
        ram_used_bytes: group
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.ram_used_bytes)),
        vram_cap_bytes: group
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.vram_cap_bytes)),
        ram_cap_bytes,
        cache_cap_bytes,
        compute_work: group
            .iter()
            .fold(0u64, |acc, s| acc.saturating_add(s.compute_work)),
    };

    CoalescedStageLaunch {
        stage: merged_stage,
        constituent_stages: group,
        resolved_backend,
        devices,
        device_vram_budgets,
        device_splits,
        manual_device_ranges,
        engine,
    }
}

/// Core coalescing engine parameterized by a stage engine resolver (enabling pure unit tests
/// without spawning external plugin binaries).
#[cfg(test)]
pub(crate) fn coalesce_planned_stages_with_resolver<F>(
    plan: &StagePlan,
    norm: &NormalizedCluster,
    cli_backend_override: Option<&str>,
    is_manual_plan: bool,
    no_coalesce_devices: bool,
    resolve_engine: F,
) -> Result<Vec<CoalescedStageLaunch>>
where
    F: FnMut(&StageAssignment, &str) -> Result<ResolvedStageEngine>,
{
    coalesce_planned_stages_with_resolver_and_local_backend(
        plan,
        norm,
        cli_backend_override,
        None,
        is_manual_plan,
        no_coalesce_devices,
        resolve_engine,
    )
}

fn coalesce_planned_stages_with_resolver_and_local_backend<F>(
    plan: &StagePlan,
    norm: &NormalizedCluster,
    cli_backend_override: Option<&str>,
    local_backend_default: Option<&str>,
    is_manual_plan: bool,
    no_coalesce_devices: bool,
    mut resolve_engine: F,
) -> Result<Vec<CoalescedStageLaunch>>
where
    F: FnMut(&StageAssignment, &str) -> Result<ResolvedStageEngine>,
{
    struct ResolvedEntry {
        stage: StageAssignment,
        backend: String,
        engine: ResolvedStageEngine,
    }

    let mut resolved = Vec::with_capacity(plan.stages.len());
    for st in &plan.stages {
        let island = norm.islands.get(&st.island_id);
        let backend = resolve_stage_effective_backend_with_local_default(
            st,
            island,
            &norm.host_island,
            cli_backend_override,
            local_backend_default,
        );
        let engine = resolve_engine(st, &backend)?;
        validate_stage_backend_against_caps(
            &st.stage_id,
            &engine.engine_label,
            &backend,
            engine.capabilities.as_ref(),
        )?;
        resolved.push(ResolvedEntry {
            stage: st.clone(),
            backend,
            engine,
        });
    }

    let mut out: Vec<CoalescedStageLaunch> = Vec::with_capacity(resolved.len());
    let mut cur_group: Vec<StageAssignment> = Vec::new();
    let mut cur_backend = String::new();
    let mut cur_engine: Option<ResolvedStageEngine> = None;

    for entry in resolved {
        let can_merge = if no_coalesce_devices || cur_group.is_empty() {
            false
        } else {
            let prev = cur_group.last().unwrap();
            let eng = cur_engine.as_ref().unwrap();
            prev.island_id == entry.stage.island_id
                && prev.backing == ComputeBacking::DiscreteVram
                && entry.stage.backing == ComputeBacking::DiscreteVram
                && !cur_group
                    .iter()
                    .any(|s| s.device_index == entry.stage.device_index)
                && eng.engine_identity == entry.engine.engine_identity
                && cur_backend.eq_ignore_ascii_case(&entry.backend)
                && eng
                    .capabilities
                    .as_ref()
                    .is_some_and(|c| plugin_supports_multi_device_backend(c, &cur_backend))
                && prev.end_layer == entry.stage.first_layer
        };

        if can_merge {
            cur_group.push(entry.stage);
        } else {
            if !cur_group.is_empty() {
                let isl_id = &cur_group[0].island_id;
                let island = norm.islands.get(isl_id);
                let island_pool = plan.island_pools.get(isl_id);
                out.push(finalize_coalesced_group(
                    std::mem::take(&mut cur_group),
                    std::mem::take(&mut cur_backend),
                    cur_engine.take().unwrap(),
                    island,
                    island_pool,
                    is_manual_plan,
                ));
            }
            cur_group.push(entry.stage);
            cur_backend = entry.backend;
            cur_engine = Some(entry.engine);
        }
    }

    if !cur_group.is_empty() {
        let isl_id = &cur_group[0].island_id;
        let island = norm.islands.get(isl_id);
        let island_pool = plan.island_pools.get(isl_id);
        out.push(finalize_coalesced_group(
            cur_group,
            cur_backend,
            cur_engine.unwrap(),
            island,
            island_pool,
            is_manual_plan,
        ));
    }

    Ok(out)
}

/// Resolve per-stage engines/capabilities across local Host and remote islands, validate every
/// stage's effective backend, and coalesce eligible adjacent same-island GPUs.
///
/// Also returns any auto-resolved local Host engine binary for downstream fallback metadata.
pub(crate) fn coalesce_planned_stages(
    plan: &StagePlan,
    ctx: &CoalesceStagesContext<'_>,
) -> Result<(Vec<CoalescedStageLaunch>, Option<PathBuf>)> {
    let mut local_cache: BTreeMap<(Option<String>, String), (PathBuf, Option<PluginCapabilities>)> =
        BTreeMap::new();
    let mut auto_fallback_bin = if ctx.cli_engine.is_none() && ctx.host_preferred_engine.is_none() {
        ctx.host_engine_bin.map(Path::to_path_buf)
    } else {
        None
    };

    let coalesced = coalesce_planned_stages_with_resolver_and_local_backend(
        plan,
        ctx.norm,
        ctx.cli_backend_override,
        ctx.local_backend_default,
        ctx.is_manual_plan,
        ctx.no_coalesce_devices,
        |st, backend| {
            resolve::resolve_stage_engine_for_context(
                ctx,
                st,
                backend,
                &mut local_cache,
                &mut auto_fallback_bin,
            )
        },
    )?;

    Ok((coalesced, auto_fallback_bin))
}

/// Format a concise single-line summary for a coalesced or single-device stage launch.
pub(crate) fn format_coalesced_stage_plan_line(
    idx: usize,
    launch: &CoalescedStageLaunch,
) -> String {
    if launch.constituent_stages.len() >= 2 {
        let devs = launch
            .constituent_stages
            .iter()
            .map(|s| s.compute_id.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let split_str = if launch.manual_device_ranges.is_empty() {
            "auto".to_string()
        } else {
            launch
                .manual_device_ranges
                .iter()
                .map(|(a, b)| format!("{a}..{b}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!(
            "  [{idx}] {} [{}] layers {}..{} (split={}) | backend={} vram={}/{} ram={}/{} disk_spill={}",
            launch.stage.island_id,
            devs,
            launch.stage.first_layer,
            launch.stage.end_layer,
            split_str,
            launch.resolved_backend,
            format_bytes(launch.stage.vram_used_bytes),
            format_bytes(launch.stage.vram_cap_bytes),
            format_bytes(launch.stage.ram_used_bytes),
            format_bytes(launch.stage.ram_cap_bytes),
            format_bytes(launch.stage.disk_spill_bytes()),
        )
    } else {
        format!(
            "  [{idx}] {:<18} layers {:>3}..{:<3} | backend={} vram={}/{} ram={}/{} disk_spill={}",
            launch.stage.stage_id,
            launch.stage.first_layer,
            launch.stage.end_layer,
            launch.resolved_backend,
            format_bytes(launch.stage.vram_used_bytes),
            format_bytes(launch.stage.vram_cap_bytes),
            format_bytes(launch.stage.ram_used_bytes),
            format_bytes(launch.stage.ram_cap_bytes),
            format_bytes(launch.stage.disk_spill_bytes()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_config::ClusterConfig;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn mk_caps(name: &str, backends: &[&str], multi: &[&str]) -> PluginCapabilities {
        PluginCapabilities {
            plugin: name.into(),
            protocol: "acrd-0.6".into(),
            backends: backends.iter().map(|s| (*s).into()).collect(),
            roles: vec!["head".into(), "stage".into(), "tail".into()],
            architectures: vec!["qwen4exp".into()],
            drafters: vec!["none".into()],
            modalities: vec!["text".into()],
            virtual_slice: true,
            head_output: false,
            max_verify_rows: Some(16),
            multi_device_backends: multi.iter().map(|s| (*s).into()).collect(),
            max_remote_experts: None,
        }
    }

    fn mk_stage(
        island: &str,
        compute: &str,
        backing: ComputeBacking,
        device_index: usize,
        backend: Option<&str>,
        first_layer: usize,
        end_layer: usize,
        vram_cap_gib: u64,
        ram_cap_gib: u64,
    ) -> StageAssignment {
        StageAssignment {
            stage_id: format!("{island}.{compute}"),
            island_id: island.into(),
            compute_id: compute.into(),
            address: "192.0.2.20:30550".into(),
            role: if first_layer == 0 {
                PlannerStageRole::Leader
            } else {
                PlannerStageRole::Worker
            },
            backing,
            tier: 1,
            is_uma: backing != ComputeBacking::DiscreteVram,
            device_id: None,
            adapter_id: backend.map(|b| format!("{b}:{device_index}")),
            backend: backend.map(str::to_string),
            device_index,
            est_bw_bps: 500_000_000_000,
            first_layer,
            end_layer,
            pools: FourPoolUsage::default(),
            vram_used_bytes: vram_cap_gib.saturating_sub(2) * GIB,
            ram_used_bytes: 0,
            vram_cap_bytes: vram_cap_gib * GIB,
            ram_cap_bytes: ram_cap_gib * GIB,
            cache_cap_bytes: None,
            compute_work: 1,
        }
    }

    fn mk_plan(stages: Vec<StageAssignment>) -> StagePlan {
        let total = stages.iter().map(|s| s.end_layer).max().unwrap_or(0);
        StagePlan {
            arch: "qwen4exp".into(),
            total_layers: total,
            loop_range: None,
            loop_visits: 1,
            active_max_tier: 1,
            stages,
            island_pools: BTreeMap::new(),
            bypassed_stages: Vec::new(),
            bypassed_islands: Vec::new(),
            output_at_head: false,
        }
    }

    fn dual_gpu_cluster(extra_units: &str, island_backend: &str) -> NormalizedCluster {
        let toml = format!(
            r#"
            [cluster]
            host = "rtx_box"
            leader = "rtx_box.gpu1"

            [islands.rtx_box]
            address = "192.0.2.20:30550"
            {island_backend}
            [islands.rtx_box.units]
            {extra_units}
            "#
        );
        ClusterConfig::parse_accord_toml(&toml)
            .unwrap()
            .validate()
            .unwrap()
    }

    #[test]
    fn resolve_stage_effective_backend_follows_strict_precedence_and_auto_skip() {
        let norm = dual_gpu_cluster(
            r#"
            gpu1_vram = { use = true, budget = "14GiB", backend = "cuda" }
            gpu2_vram = { use = true, budget = "10GiB", backend = "auto" }
            gpu3_vram = { use = true, budget = "10GiB" }
            "#,
            r#"backend = "vulkan""#,
        );
        let isl = norm.islands.get("rtx_box");
        let st1 = mk_stage("rtx_box", "gpu1", ComputeBacking::DiscreteVram, 0, Some("hip"), 0, 16, 14, 0);
        let st2 = mk_stage("rtx_box", "gpu2", ComputeBacking::DiscreteVram, 1, Some("cuda"), 16, 32, 10, 0);
        let st3 = mk_stage("rtx_box", "gpu3", ComputeBacking::DiscreteVram, 2, Some("cuda"), 32, 48, 10, 0);

        // 1. CLI --backend overrides host unit/island backend (except when CLI is "auto").
        assert_eq!(resolve_stage_effective_backend(&st1, isl, "rtx_box", Some("vulkan")), "vulkan");
        assert_eq!(resolve_stage_effective_backend(&st1, isl, "rtx_box", Some("auto")), "cuda");

        // 2. Remote island ignores host CLI --backend override.
        assert_eq!(resolve_stage_effective_backend(&st1, isl, "other_host", Some("vulkan")), "cuda");

        // 3. unit.backend = "auto" explicitly skips island.backend ("vulkan") -> probe default ("cuda").
        assert_eq!(resolve_stage_effective_backend(&st2, isl, "rtx_box", None), "cuda");

        // 4. Unset unit.backend inherits island.backend ("vulkan").
        assert_eq!(resolve_stage_effective_backend(&st3, isl, "rtx_box", None), "vulkan");

        // 5. Island backend "auto" is ignored -> probe default or backing fallback ("cpu" / "auto").
        let norm_auto = dual_gpu_cluster(
            r#"
            gpu1_vram = { use = true, budget = "12GiB" }
            sys_ram = { use = true, budget = "24GiB", by = "cpu" }
            "#,
            r#"backend = "auto""#,
        );
        let isl_auto = norm_auto.islands.get("rtx_box");
        let st_cpu = mk_stage("rtx_box", "cpu", ComputeBacking::CpuRam, 0, None, 0, 8, 0, 24);
        let st_gpu_none = mk_stage("rtx_box", "gpu1", ComputeBacking::DiscreteVram, 0, None, 8, 16, 12, 0);
        assert_eq!(resolve_stage_effective_backend(&st_cpu, isl_auto, "rtx_box", None), "cpu");
        assert_eq!(resolve_stage_effective_backend(&st_gpu_none, isl_auto, "rtx_box", None), "auto");
    }

    #[test]
    fn coalesces_auto_planned_gpus_in_ascending_layer_order_with_split_auto() {
        let norm = dual_gpu_cluster(
            r#"
            gpu1_vram = { use = true, budget = "10GiB" }
            gpu2_vram = { use = true, budget = "14GiB" }
            "#,
            "",
        );
        // gpu1 (dev 1) has layers 0..18, gpu2 (dev 0, Tail/Main) has layers 18..48 -> devices = [1, 0].
        let plan = mk_plan(vec![
            mk_stage("rtx_box", "gpu1", ComputeBacking::DiscreteVram, 1, Some("cuda"), 0, 18, 10, 0),
            mk_stage("rtx_box", "gpu2", ComputeBacking::DiscreteVram, 0, Some("cuda"), 18, 48, 14, 16),
        ]);
        let caps = mk_caps("accord-engine-strata", &["cuda"], &["cuda"]);
        let out = coalesce_planned_stages_with_resolver(&plan, &norm, None, false, false, |_, _| {
            Ok(ResolvedStageEngine {
                engine_identity: "host:/bin/accord-engine-strata".into(),
                engine_label: "accord-engine-strata".into(),
                local_bin: Some(PathBuf::from("/bin/accord-engine-strata")),
                capabilities: Some(caps.clone()),
            })
        })
        .unwrap();

        assert_eq!(out.len(), 1);
        let c = &out[0];
        assert_eq!(c.stage.first_layer, 0);
        assert_eq!(c.stage.end_layer, 48);
        assert_eq!(c.stage.compute_id, "gpu1+gpu2");
        assert_eq!(c.stage.device_index, 1);
        assert_eq!(c.devices, vec![1, 0]);
        assert_eq!(c.device_vram_budgets, vec![10 * GIB, 14 * GIB]);
        assert!(c.device_splits.is_empty(), "auto-plan must leave device_splits empty");
        assert!(c.manual_device_ranges.is_empty());
        assert_eq!(c.resolved_backend, "cuda");
        assert_eq!(c.constituent_stages.len(), 2);

        let line = format_coalesced_stage_plan_line(0, c);
        assert!(line.contains("rtx_box [gpu1, gpu2] layers 0..48 (split=auto)"), "line={line}");
        assert!(line.contains("backend=cuda"), "line={line}");
    }

    #[test]
    fn coalesces_manual_pinned_gpus_with_explicit_device_splits_and_formatted_ranges() {
        let norm = dual_gpu_cluster(
            r#"
            gpu1_vram = { use = true, budget = "10GiB", layers = "0..18" }
            gpu2_vram = { use = true, budget = "14GiB", layers = "18..48" }
            "#,
            "",
        );
        let plan = mk_plan(vec![
            mk_stage("rtx_box", "gpu1", ComputeBacking::DiscreteVram, 0, Some("cuda"), 0, 18, 10, 0),
            mk_stage("rtx_box", "gpu2", ComputeBacking::DiscreteVram, 1, Some("cuda"), 18, 48, 14, 0),
        ]);
        let caps = mk_caps("accord-engine-strata", &["cuda"], &["cuda"]);
        let out = coalesce_planned_stages_with_resolver(&plan, &norm, None, true, false, |_, _| {
            Ok(ResolvedStageEngine {
                engine_identity: "host:/bin/accord-engine-strata".into(),
                engine_label: "accord-engine-strata".into(),
                local_bin: Some(PathBuf::from("/bin/accord-engine-strata")),
                capabilities: Some(caps.clone()),
            })
        })
        .unwrap();

        assert_eq!(out.len(), 1);
        let c = &out[0];
        assert_eq!(c.devices, vec![0, 1]);
        assert_eq!(c.device_splits, vec![18]);
        assert_eq!(c.manual_device_ranges, vec![(0, 18), (18, 48)]);

        let line = format_coalesced_stage_plan_line(0, c);
        assert!(
            line.contains("rtx_box [gpu1, gpu2] layers 0..48 (split=0..18, 18..48)"),
            "line={line}"
        );
        assert!(line.contains("backend=cuda"), "line={line}");
    }

    #[test]
    fn splits_on_different_backend_engine_unsupported_multi_flag_non_contiguous_or_dup_device() {
        let norm = dual_gpu_cluster(
            r#"
            gpu1_vram = { use = true, budget = "10GiB" }
            gpu2_vram = { use = true, budget = "14GiB" }
            "#,
            "",
        );
        let caps_multi = mk_caps("accord-engine-strata", &["cuda", "vulkan"], &["cuda"]);
        let caps_single = mk_caps("accord-engine-example", &["cuda", "vulkan"], &[]);
        let base_stages = vec![
            mk_stage("rtx_box", "gpu1", ComputeBacking::DiscreteVram, 0, Some("cuda"), 0, 18, 10, 0),
            mk_stage("rtx_box", "gpu2", ComputeBacking::DiscreteVram, 1, Some("cuda"), 18, 48, 14, 0),
        ];

        // 1. Different backend -> must stay 2 stages.
        let diff_backend_plan = mk_plan(vec![
            mk_stage("rtx_box", "gpu1", ComputeBacking::DiscreteVram, 0, Some("cuda"), 0, 18, 10, 0),
            mk_stage("rtx_box", "gpu2", ComputeBacking::DiscreteVram, 1, Some("vulkan"), 18, 48, 14, 0),
        ]);
        let res_backend =
            coalesce_planned_stages_with_resolver(&diff_backend_plan, &norm, None, false, false, |_, _| {
                Ok(ResolvedStageEngine {
                    engine_identity: "host:/bin/accord-engine-strata".into(),
                    engine_label: "accord-engine-strata".into(),
                    local_bin: None,
                    capabilities: Some(caps_multi.clone()),
                })
            })
            .unwrap();
        assert_eq!(res_backend.len(), 2);
        assert!(res_backend[0].devices.is_empty());
        assert!(format_coalesced_stage_plan_line(0, &res_backend[0]).contains("rtx_box.gpu1"));

        // 2. Different engine -> must stay 2 stages.
        let res_engine = coalesce_planned_stages_with_resolver(
            &mk_plan(base_stages.clone()),
            &norm,
            None,
            false,
            false,
            |st, _| {
                let id = if st.compute_id == "gpu1" {
                    "host:/bin/a"
                } else {
                    "host:/bin/b"
                };
                Ok(ResolvedStageEngine {
                    engine_identity: id.into(),
                    engine_label: id.into(),
                    local_bin: None,
                    capabilities: Some(caps_multi.clone()),
                })
            },
        )
        .unwrap();
        assert_eq!(res_engine.len(), 2);

        // 3. Engine does not advertise backend in multi_device_backends -> must stay 2 stages.
        let res_no_cap = coalesce_planned_stages_with_resolver(
            &mk_plan(base_stages.clone()),
            &norm,
            None,
            false,
            false,
            |_, _| {
                Ok(ResolvedStageEngine {
                    engine_identity: "host:/bin/accord-engine-example".into(),
                    engine_label: "accord-engine-example".into(),
                    local_bin: None,
                    capabilities: Some(caps_single.clone()),
                })
            },
        )
        .unwrap();
        assert_eq!(res_no_cap.len(), 2);

        // 4. --no-coalesce-devices -> must stay 2 stages.
        let res_flag = coalesce_planned_stages_with_resolver(
            &mk_plan(base_stages.clone()),
            &norm,
            None,
            false,
            true,
            |_, _| {
                Ok(ResolvedStageEngine {
                    engine_identity: "host:/bin/accord-engine-strata".into(),
                    engine_label: "accord-engine-strata".into(),
                    local_bin: None,
                    capabilities: Some(caps_multi.clone()),
                })
            },
        )
        .unwrap();
        assert_eq!(res_flag.len(), 2);

        // 5. Non-contiguous layers -> must stay 2 stages.
        let non_contig = mk_plan(vec![
            mk_stage("rtx_box", "gpu1", ComputeBacking::DiscreteVram, 0, Some("cuda"), 0, 18, 10, 0),
            mk_stage("rtx_box", "gpu2", ComputeBacking::DiscreteVram, 1, Some("cuda"), 20, 48, 14, 0),
        ]);
        let res_nc = coalesce_planned_stages_with_resolver(&non_contig, &norm, None, false, false, |_, _| {
            Ok(ResolvedStageEngine {
                engine_identity: "host:/bin/accord-engine-strata".into(),
                engine_label: "accord-engine-strata".into(),
                local_bin: None,
                capabilities: Some(caps_multi.clone()),
            })
        })
        .unwrap();
        assert_eq!(res_nc.len(), 2);

        // 6. Duplicate device index in 3-stage chain ([0, 1, 0]) -> merges [0, 1] and splits duplicate 0.
        let dup_dev = mk_plan(vec![
            mk_stage("rtx_box", "gpu1", ComputeBacking::DiscreteVram, 0, Some("cuda"), 0, 16, 10, 0),
            mk_stage("rtx_box", "gpu2", ComputeBacking::DiscreteVram, 1, Some("cuda"), 16, 32, 10, 0),
            mk_stage("rtx_box", "gpu3", ComputeBacking::DiscreteVram, 0, Some("cuda"), 32, 48, 10, 0),
        ]);
        let res_dup = coalesce_planned_stages_with_resolver(&dup_dev, &norm, None, false, false, |_, _| {
            Ok(ResolvedStageEngine {
                engine_identity: "host:/bin/accord-engine-strata".into(),
                engine_label: "accord-engine-strata".into(),
                local_bin: None,
                capabilities: Some(caps_multi.clone()),
            })
        })
        .unwrap();
        assert_eq!(res_dup.len(), 2);
        assert_eq!(res_dup[0].devices, vec![0, 1]);
        assert!(res_dup[1].devices.is_empty());
    }

    #[test]
    fn rejects_unsupported_backend_against_engine_capabilities() {
        let norm = dual_gpu_cluster(
            r#"
            gpu1_vram = { use = true, budget = "14GiB", backend = "hip" }
            "#,
            "",
        );
        let plan = mk_plan(vec![mk_stage(
            "rtx_box",
            "gpu1",
            ComputeBacking::DiscreteVram,
            0,
            Some("cuda"),
            0,
            24,
            14,
            0,
        )]);
        let caps = mk_caps("accord-engine-strata", &["cuda", "cpu"], &["cuda"]);
        let err = coalesce_planned_stages_with_resolver(&plan, &norm, None, false, false, |_, _| {
            Ok(ResolvedStageEngine {
                engine_identity: "host:/bin/accord-engine-strata".into(),
                engine_label: "accord-engine-strata".into(),
                local_bin: None,
                capabilities: Some(caps.clone()),
            })
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("hip"), "err={err}");
        assert!(err.contains("cuda"), "err={err}");
        assert!(err.contains("cpu"), "err={err}");
    }

    #[test]
    fn coalesces_remote_island_gpus_using_probed_remote_plugin_capabilities() {
        let toml = r#"
        [cluster]
        host = "host_pc"
        leader = "host_pc.gpu1"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.remote_rig]
        address = "192.0.2.20:30550"
        engine = "accord-engine-strata"
        [islands.remote_rig.units]
        gpu1_vram = { use = true, budget = "10GiB" }
        gpu2_vram = { use = true, budget = "14GiB" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let island_engines: BTreeMap<String, String> = norm
            .islands
            .iter()
            .filter_map(|(id, isl)| isl.engine.clone().map(|e| (id.clone(), e)))
            .collect();
        let host_caps = mk_caps("accord-engine-example", &["cuda"], &[]);
        let remote_caps = mk_caps("accord-engine-strata", &["cuda"], &["cuda"]);
        let remote_plugins = BTreeMap::from([(
            "remote_rig".to_string(),
            vec![DiscoveredPlugin {
                name: "accord-engine-strata".into(),
                path: PathBuf::from("/opt/accord-engine-strata"),
                capabilities: Some(remote_caps),
                note: None,
            }],
        )]);
        let plan = mk_plan(vec![
            mk_stage("host_pc", "gpu1", ComputeBacking::DiscreteVram, 0, Some("cuda"), 0, 16, 12, 0),
            mk_stage("remote_rig", "gpu1", ComputeBacking::DiscreteVram, 0, Some("cuda"), 16, 32, 10, 0),
            mk_stage("remote_rig", "gpu2", ComputeBacking::DiscreteVram, 1, Some("cuda"), 32, 48, 14, 0),
        ]);
        let host_bin = PathBuf::from("/opt/accord-engine-example");
        let (coalesced, _) = coalesce_planned_stages(
            &plan,
            &CoalesceStagesContext {
                norm: &norm,
                island_engines: &island_engines,
                cli_engine: None,
                host_preferred_engine: None,
                host_engine_bin: Some(&host_bin),
                host_engine_caps: Some(&host_caps),
                local_engine_default: None,
                arch: "qwen4exp",
                cli_backend_override: None,
                local_backend_default: None,
                remote_plugins: &remote_plugins,
                is_manual_plan: false,
                no_coalesce_devices: false,
            },
        )
        .unwrap();

        assert_eq!(coalesced.len(), 2);
        assert_eq!(coalesced[0].stage.island_id, "host_pc");
        assert!(coalesced[0].devices.is_empty());
        assert_eq!(coalesced[1].stage.island_id, "remote_rig");
        assert_eq!(coalesced[1].devices, vec![0, 1]);
        assert_eq!(coalesced[1].device_vram_budgets, vec![10 * GIB, 14 * GIB]);
        assert_eq!(coalesced[1].stage.first_layer, 16);
        assert_eq!(coalesced[1].stage.end_layer, 48);
        assert!(coalesced[1].device_splits.is_empty());

        // Remote default plugin (no island/unit engine set) also coalesces when default plugin supports multi-device.
        let toml_def = r#"
        [cluster]
        host = "host_pc"
        leader = "host_pc.gpu1"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.remote_rig]
        address = "192.0.2.20:30550"
        [islands.remote_rig.units]
        gpu1_vram = { use = true, budget = "10GiB" }
        gpu2_vram = { use = true, budget = "14GiB" }
        "#;
        let norm_def = ClusterConfig::parse_accord_toml(toml_def)
            .unwrap()
            .validate()
            .unwrap();
        let empty_eng = BTreeMap::new();
        let (coalesced_def, _) = coalesce_planned_stages(
            &plan,
            &CoalesceStagesContext {
                norm: &norm_def,
                island_engines: &empty_eng,
                cli_engine: None,
                host_preferred_engine: None,
                host_engine_bin: Some(&host_bin),
                host_engine_caps: Some(&host_caps),
                local_engine_default: None,
                arch: "qwen4exp",
                cli_backend_override: None,
                local_backend_default: None,
                remote_plugins: &remote_plugins,
                is_manual_plan: false,
                no_coalesce_devices: false,
            },
        )
        .unwrap();
        assert_eq!(coalesced_def.len(), 2);
        assert_eq!(coalesced_def[1].devices, vec![0, 1]);
    }

    #[test]
    fn coalesced_stage_caps_avoid_double_counting_shared_auto_ram_and_cache_and_clamp_phys_ram() {
        use accord_planner::IslandPoolSummary;

        // 1. Default `sys_ram` (`by = "auto"`) and `nvme_cache` (`by = "auto"`):
        //    both GPUs report the full 48 GiB RAM cap and 100 GiB cache cap; must NOT double to 96/200 GiB!
        let norm_auto = dual_gpu_cluster(
            r#"
            gpu1_vram  = { use = true, budget = "10GiB" }
            gpu2_vram  = { use = true, budget = "14GiB" }
            sys_ram    = { use = true, budget = "-16GiB" }
            nvme_cache = { use = true, cache_dir = "/tmp/accord_coalesce_shared_cache", max = "100GiB" }
            "#,
            "",
        );
        let mut s1 = mk_stage("rtx_box", "gpu1", ComputeBacking::DiscreteVram, 0, Some("cuda"), 0, 18, 10, 48);
        let mut s2 = mk_stage("rtx_box", "gpu2", ComputeBacking::DiscreteVram, 1, Some("cuda"), 18, 48, 14, 48);
        s1.cache_cap_bytes = Some(100 * GIB);
        s2.cache_cap_bytes = Some(100 * GIB);
        let mut plan_auto = mk_plan(vec![s1, s2]);
        plan_auto.island_pools.insert(
            "rtx_box".into(),
            IslandPoolSummary {
                island_id: "rtx_box".into(),
                is_uma: false,
                physical_ram_peak_bytes: 20 * GIB,
                physical_ram_cap_bytes: 30 * GIB,
                session_cache_reserved_bytes: 0,
                ram_unit_caps_bytes: BTreeMap::new(),
            },
        );
        let caps = mk_caps("accord-engine-strata", &["cuda"], &["cuda"]);
        let out_auto = coalesce_planned_stages_with_resolver(&plan_auto, &norm_auto, None, false, false, |_, _| {
            Ok(ResolvedStageEngine {
                engine_identity: "host:/bin/accord-engine-strata".into(),
                engine_label: "accord-engine-strata".into(),
                local_bin: None,
                capabilities: Some(caps.clone()),
            })
        })
        .unwrap();
        assert_eq!(out_auto.len(), 1);
        assert_eq!(out_auto[0].stage.vram_cap_bytes, 24 * GIB);
        assert_eq!(
            out_auto[0].stage.ram_cap_bytes,
            30 * GIB,
            "shared sys_ram must use max and clamp by island_pools.physical_ram_cap_bytes"
        );
        assert_eq!(
            out_auto[0].stage.cache_cap_bytes,
            Some(100 * GIB),
            "shared by=auto cache must not double-count"
        );

        // Without island_pools entry, shared by=auto sys_ram still uses max (48 GiB, not 96 GiB).
        plan_auto.island_pools.clear();
        let out_no_pool = coalesce_planned_stages_with_resolver(&plan_auto, &norm_auto, None, false, false, |_, _| {
            Ok(ResolvedStageEngine {
                engine_identity: "host:/bin/accord-engine-strata".into(),
                engine_label: "accord-engine-strata".into(),
                local_bin: None,
                capabilities: Some(caps.clone()),
            })
        })
        .unwrap();
        assert_eq!(out_no_pool[0].stage.ram_cap_bytes, 48 * GIB);

        // 2. Distinct bound RAM units (`by = "gpu1"` + `by = "gpu2"`) sum cleanly (clamped by phys cap if set).
        let norm_distinct = dual_gpu_cluster(
            r#"
            gpu1_vram = { use = true, budget = "10GiB" }
            gpu2_vram = { use = true, budget = "14GiB" }
            gpu1_ram  = { use = true, budget = "16GiB", by = "gpu1" }
            gpu2_ram  = { use = true, budget = "8GiB", by = "gpu2" }
            "#,
            "",
        );
        let plan_distinct = mk_plan(vec![
            mk_stage("rtx_box", "gpu1", ComputeBacking::DiscreteVram, 0, Some("cuda"), 0, 18, 10, 16),
            mk_stage("rtx_box", "gpu2", ComputeBacking::DiscreteVram, 1, Some("cuda"), 18, 48, 14, 8),
        ]);
        let out_distinct =
            coalesce_planned_stages_with_resolver(&plan_distinct, &norm_distinct, None, false, false, |_, _| {
                Ok(ResolvedStageEngine {
                    engine_identity: "host:/bin/accord-engine-strata".into(),
                    engine_label: "accord-engine-strata".into(),
                    local_bin: None,
                    capabilities: Some(caps.clone()),
                })
            })
            .unwrap();
        assert_eq!(out_distinct[0].stage.ram_cap_bytes, 24 * GIB);

        // 3. Mixed `by = "auto"` (16 GiB) + dedicated `r1` (8 GiB, gpu1) + `r2` (8 GiB, gpu2):
        //    each GPU sees 24 GiB, and the deduplicated coalesced cap MUST be 16+8+8 = 32 GiB (not max 24).
        let norm_mixed = dual_gpu_cluster(
            r#"
            gpu1_vram = { use = true, budget = "10GiB" }
            gpu2_vram = { use = true, budget = "10GiB" }
            auto_ram  = { use = true, budget = "16GiB", by = "auto" }
            r1_ram    = { use = true, budget = "8GiB", by = "gpu1" }
            r2_ram    = { use = true, budget = "8GiB", by = "gpu2" }
            "#,
            "",
        );
        let mut plan_mixed = mk_plan(vec![
            mk_stage("rtx_box", "gpu1", ComputeBacking::DiscreteVram, 0, Some("cuda"), 0, 18, 10, 24),
            mk_stage("rtx_box", "gpu2", ComputeBacking::DiscreteVram, 1, Some("cuda"), 18, 48, 10, 24),
        ]);
        plan_mixed.island_pools.insert(
            "rtx_box".into(),
            IslandPoolSummary {
                island_id: "rtx_box".into(),
                is_uma: false,
                physical_ram_peak_bytes: 32 * GIB,
                physical_ram_cap_bytes: 40 * GIB,
                session_cache_reserved_bytes: 0,
                ram_unit_caps_bytes: BTreeMap::from([
                    ("auto_ram".into(), 16 * GIB),
                    ("r1_ram".into(), 8 * GIB),
                    ("r2_ram".into(), 8 * GIB),
                ]),
            },
        );
        let out_mixed = coalesce_planned_stages_with_resolver(&plan_mixed, &norm_mixed, None, false, false, |_, _| {
            Ok(ResolvedStageEngine {
                engine_identity: "host:/bin/accord-engine-strata".into(),
                engine_label: "accord-engine-strata".into(),
                local_bin: None,
                capabilities: Some(caps.clone()),
            })
        })
        .unwrap();
        assert_eq!(out_mixed[0].stage.ram_cap_bytes, 32 * GIB);
    }
}
