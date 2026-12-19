//! Hardware resolution orchestrator, resolved island/stage specs, and host RAM headroom accounting.
//!
//! - **Inputs**: [`NormalizedCluster`], per-island [`IslandHardwareReport`] map, and
//!   [`DetailedPlanOptions`].
//! - **Outputs**: Sorted `Vec<ResolvedIslandSpec>` ready for the DP stage planner, delegating
//!   unit/volume resolution to `units` and compute-stage assembly to `stages`.
//! - **Invariants**: Enforces exactly one enabled Leader compute stage, single-pass island
//!   headroom reserve clamping, and deduplicated RAM/cache backing pools.

mod stages;
mod units;
pub(crate) use units::resolve_unit_hw;

use crate::budget_resolve::{
    IslandBudgetResolution, MemoryBudgetOverrides, resolve_island_budget_inner,
};
use crate::types::{ComputeBacking, DetailedPlanOptions, IslandHardwareReport};
use accord_config::{
    BudgetSpec, ByBinding, IslandRole, NormalizedCluster, NormalizedIsland, UnitKind, WeightSpec,
};
use anyhow::{bail, ensure};
use std::collections::BTreeMap;

pub(crate) const DEFAULT_DISCRETE_BW_BPS: u64 = 400_000_000_000;
pub(crate) const DEFAULT_UMA_BW_BPS: u64 = 100_000_000_000;
pub(crate) const DEFAULT_HOST_RAM_BW_BPS: u64 = 45_000_000_000;

/// Metal working-set headroom reserved on iOS/iPadOS (`640 MiB`).
///
/// File-backed read-only `mmap` weights mounted on iOS Metal do not consume Jetsam
/// `os_proc_available_memory()`, so iOS Metal stages are bounded by Metal working-set free
/// memory minus this headroom rather than being clamped to `shared_ram_free_bytes - reserve`.
pub const IOS_METAL_VRAM_HEADROOM_BYTES: u64 = 640 * 1024 * 1024;

/// Default per-stage file-backed `mmap` ceiling on iOS/iPadOS (`5.0 GiB`) without extended
/// virtual addressing entitlements.
pub const IOS_DEFAULT_MAX_MMAP_FILE_BYTES: u64 = 5 * 1024 * 1024 * 1024;

/// Returns `true` when an iOS/iPadOS Metal unit budget should apply the automatic `640 MiB`
/// working-set headroom floor (`None`, `FreePercent`, or `TotalPercent`), while honoring
/// explicit `Bytes` and `LeaveMargin` overrides verbatim.
pub const fn ios_metal_budget_uses_auto_headroom(budget: Option<BudgetSpec>) -> bool {
    matches!(
        budget,
        None | Some(BudgetSpec::FreePercent(_) | BudgetSpec::TotalPercent(_))
    )
}

/// Resolved logical RAM unit on an Island (prevents double-spending shared `by="auto"` units).
#[derive(Clone, Debug)]
pub(crate) struct ResolvedRamUnit {
    pub unit_id: String,
    pub cap_bytes: u64,
    pub bw_bps: u64,
    pub by: ByBinding,
}

/// Resolved logical cache unit (`max`) linked to a deduplicated backing volume (`live_free`).
#[derive(Clone, Debug)]
pub(crate) struct ResolvedCacheUnit {
    pub max_cap_bytes: u64,
    pub spill_cap_bytes: u64,
    pub volume_idx: usize,
    pub by: ByBinding,
}

/// Deduplicated physical storage volume backing one or more `cache_dir` units on an Island.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedCacheVolume {
    pub live_free_bytes: u64,
}

/// Internal resolved compute stage ready for the DP solver.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedStageSpec {
    pub stage_id: String,
    pub island_id: String,
    pub compute_id: String,
    pub address: String,
    pub is_leader: bool,
    pub backing: ComputeBacking,
    pub tier: u32,
    pub device_id: Option<String>,
    pub adapter_id: Option<String>,
    pub backend: Option<String>,
    pub device_index: usize,
    pub vram_cap_bytes: u64,
    pub has_vram_unit: bool,
    /// True on iOS/iPadOS Metal VRAM stages where read-only file-backed `mmap` weights do not
    /// charge Jetsam `os_proc_available_memory()` (`physical_ram_cap_bytes`).
    pub file_backed_vram: bool,
    /// Eligible RAM unit indices (exact-bound first, then `by = "auto"`).
    pub eligible_ram_units: Vec<usize>,
    pub bound_ram_cap_bytes: u64,
    pub cache_unit_idx: Option<usize>,
    pub cache_cap_bytes: Option<u64>,
    pub cache_spill_cap_bytes: u64,
    /// Optional per-stage file-backed `mmap` ceiling in bytes (e.g. `5 GiB` default on iOS/iPadOS).
    pub max_mmap_file_bytes: Option<u64>,
    /// Probed or fallback compute device memory bandwidth in **bytes/sec**.
    pub est_bw_bps: u64,
    /// Host RAM bandwidth in **bytes/sec** used for slow-pool spill timing.
    pub ram_bw_bps: u64,
}

/// Internal resolved Island grouping all its compute stages and shared physical pools.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedIslandSpec {
    pub island_id: String,
    pub tier: u32,
    pub weight_spec: WeightSpec,
    pub is_leader_island: bool,
    pub any_uma_stage: bool,
    pub physical_ram_cap_bytes: u64,
    pub session_cache_reserved_bytes: u64,
    pub can_activate: bool,
    pub max_active_stages: Option<u32>,
    pub ram_units: Vec<ResolvedRamUnit>,
    pub cache_units: Vec<ResolvedCacheUnit>,
    pub cache_volumes: Vec<ResolvedCacheVolume>,
    pub stages: Vec<ResolvedStageSpec>,
}

pub(crate) const DEFAULT_OFFLINE_VRAM: u64 = 16 * 1024 * 1024 * 1024;
pub(crate) const DEFAULT_OFFLINE_RAM: u64 = 32 * 1024 * 1024 * 1024;
pub(super) const DEFAULT_OFFLINE_DISK: u64 = 256 * 1024 * 1024 * 1024;

#[allow(dead_code)]
pub(crate) fn resolve_cluster_hardware(
    cluster: &NormalizedCluster,
    hw_map: &BTreeMap<String, IslandHardwareReport>,
    opts: &DetailedPlanOptions,
) -> anyhow::Result<Vec<ResolvedIslandSpec>> {
    resolve_cluster_hardware_with_overrides(cluster, hw_map, opts, &BTreeMap::new())
}

pub(crate) fn resolve_cluster_hardware_with_overrides(
    cluster: &NormalizedCluster,
    hw_map: &BTreeMap<String, IslandHardwareReport>,
    opts: &DetailedPlanOptions,
    budget_overrides: &BTreeMap<String, MemoryBudgetOverrides>,
) -> anyhow::Result<Vec<ResolvedIslandSpec>> {
    let default_ov = MemoryBudgetOverrides::default();
    let mut islands_out = Vec::new();

    for (island_id, isl) in &cluster.islands {
        if !isl.enabled || isl.role == IslandRole::Expert || !island_has_compute_units(isl) {
            continue;
        }
        let (hw, island_report_supplied) = match hw_map.get(island_id) {
            Some(h) => (h.clone(), true),
            None if opts.offline_estimate => (IslandHardwareReport::default(), false),
            None => bail!(
                "missing live hardware report for enabled compute island {island_id:?} \
                 (set offline_estimate = true for offline planning)"
            ),
        };
        let overrides = budget_overrides.get(island_id).unwrap_or(&default_ov);
        let resolved = resolve_one_island(
            cluster,
            isl,
            &hw,
            overrides,
            island_report_supplied,
            opts.offline_estimate,
        )?;
        islands_out.push(resolved);
    }

    let leader_stage_count: usize = islands_out
        .iter()
        .flat_map(|i| i.stages.iter())
        .filter(|s| s.is_leader)
        .count();
    ensure!(
        leader_stage_count == 1,
        "expected exactly 1 enabled Leader compute stage for {:?}, found {leader_stage_count}",
        cluster.leader_id()
    );

    islands_out.sort_by(|a, b| {
        b.is_leader_island
            .cmp(&a.is_leader_island)
            .then_with(|| a.tier.cmp(&b.tier))
            .then_with(|| a.island_id.cmp(&b.island_id))
    });

    Ok(islands_out)
}

fn island_has_compute_units(isl: &NormalizedIsland) -> bool {
    isl.units.values().any(|u| {
        u.use_unit
            && match &u.kind {
                UnitKind::Vram { .. } => true,
                UnitKind::SysRam => u.by.is_uma_compute(),
                _ => false,
            }
    })
}

fn resolve_one_island(
    cluster: &NormalizedCluster,
    isl: &NormalizedIsland,
    hw: &IslandHardwareReport,
    overrides: &MemoryBudgetOverrides,
    island_report_supplied: bool,
    offline_estimate: bool,
) -> anyhow::Result<ResolvedIslandSpec> {
    let is_leader_island = isl.island_id == cluster.leader_island;

    // 1. Resolve all VRAM/SysRam pool caps, reserves, iOS Metal headroom, and WDDM guard once.
    let IslandBudgetResolution {
        budget: resolved_budget,
        phys_ram_total: phys_ram_total_opt,
        phys_ram_free: phys_ram_free_opt,
    } = resolve_island_budget_inner(isl, hw, overrides, island_report_supplied, offline_estimate)?;

    // 2. Build resolved SysRam units and track per-unit totals for RAM-backed compute stages.
    let units::ResolvedSysRam {
        ram_units,
        unit_totals: sys_ram_unit_totals,
    } = units::resolve_sys_ram_units(isl, hw, &resolved_budget, offline_estimate)?;

    // 3. Resolve enabled CacheStorage units with reconciled directory & backing volume keys.
    let (cache_units, cache_volumes) = units::resolve_cache_units(isl, hw, offline_estimate)?;

    // 4. Collect compute stages with per-unit ComputeBacking, real `est_bw_bps`, & adapter binding.
    let raw_stages = stages::collect_raw_stages(
        isl,
        hw,
        &resolved_budget,
        &sys_ram_unit_totals,
        offline_estimate,
    )?;

    let any_uma_stage = raw_stages
        .iter()
        .any(|s| s.backing == ComputeBacking::UmaUnified);
    let physical_ram_cap_bytes = resolved_budget.physical_ram_cap_bytes;

    // 5. Resolve `[cluster].session_cache_ram` against physical RAM (unclamped requirement first).
    let (session_cache_reserved_bytes, session_can_activate) =
        units::resolve_session_cache_reservation(
            cluster.session_cache_ram,
            phys_ram_total_opt,
            phys_ram_free_opt,
            physical_ram_cap_bytes,
        );
    let can_activate = session_can_activate && hw.max_active_stages != Some(0);

    // 6. Build resolved compute stages.
    let stages = stages::build_resolved_stages(
        cluster,
        isl,
        is_leader_island,
        raw_stages,
        &ram_units,
        &cache_units,
        &cache_volumes,
        physical_ram_cap_bytes,
        hw.effective_max_mmap_file_bytes(),
    );

    Ok(ResolvedIslandSpec {
        island_id: isl.island_id.clone(),
        tier: isl.tier,
        weight_spec: isl.weight,
        is_leader_island,
        any_uma_stage,
        physical_ram_cap_bytes,
        session_cache_reserved_bytes,
        can_activate,
        max_active_stages: hw.max_active_stages,
        ram_units,
        cache_units,
        cache_volumes,
        stages,
    })
}
