//! Unified unit-ID-deduplicated `SysRam` aggregation helpers for coalesced multi-GPU stages.
//!
//! Role: guarantees identical RAM ceiling calculation across planner stage coalescing
//! (`stage_coalesce`), resolved-budget launch derivation (`auto_up_spawn::overrides`), and
//! budget-free fallback derivation (`worker_launch`) when an island mixes shared `by = "auto"`
//! and dedicated `by = "gpuN"` `SysRam` units.
//! Inputs: optional [`NormalizedIsland`], constituent [`StageAssignment`]s, and optional
//! [`IslandPoolSummary`] or [`ResolvedIslandBudget`].
//! Outputs: deduplicated RAM caps in bytes and coalesced [`ResourceBox`] values.
//! Invariants: each enabled `SysRam` unit ID contributes at most once per coalesced worker, and
//! multi-unit sums never exceed the island's `physical_ram_cap_bytes` when known.

use accord_config::{BudgetSpec, ByBinding, NormalizedIsland, UnitKind};
use accord_planner::{IslandPoolSummary, ResolvedIslandBudget, StageAssignment};
use accord_wire::ResourceBox;

/// Return true when a unit's `by` binding applies to `compute_id`.
pub(crate) fn unit_matches_compute(by: &ByBinding, compute_id: &str) -> bool {
    match by {
        ByBinding::Auto => true,
        ByBinding::None => false,
        other => other.target_compute_id() == Some(compute_id),
    }
}

/// Return true when a unit's `by` binding applies to any stage in `stages`.
pub(crate) fn unit_matches_any_stage(by: &ByBinding, stages: &[StageAssignment]) -> bool {
    match by {
        ByBinding::Auto => true,
        ByBinding::None => false,
        other => stages
            .iter()
            .any(|s| other.target_compute_id() == Some(s.compute_id.as_str())),
    }
}

/// Return true when `island` has an enabled `by = "auto"` unit of `kind` (or when `island` is absent).
pub(crate) fn has_shared_auto_unit(island: Option<&NormalizedIsland>, kind: UnitKind) -> bool {
    let Some(isl) = island else {
        return true;
    };
    isl.units
        .values()
        .any(|u| u.use_unit && u.kind == kind && u.by == ByBinding::Auto)
}

/// Sum explicit byte budgets across all unique enabled `SysRam` units matching `stages` when
/// every matching `SysRam` unit specifies `BudgetSpec::Bytes`. Returns `None` if no matching
/// `SysRam` units exist or any matching unit uses a relative/margin budget.
pub(crate) fn coalesced_explicit_sys_ram_bytes(
    island: Option<&NormalizedIsland>,
    stages: &[StageAssignment],
) -> Option<u64> {
    let isl = island?;
    let mut sum = 0u64;
    let mut matched = false;
    for u in isl.units.values() {
        if !u.use_unit || u.kind != UnitKind::SysRam || !unit_matches_any_stage(&u.by, stages) {
            continue;
        }
        matched = true;
        match u.budget {
            Some(BudgetSpec::Bytes(b)) => sum = sum.saturating_add(b),
            _ => return None,
        }
    }
    matched.then_some(sum)
}

/// Deduplicate `SysRam` caps across constituent stages by unit ID when per-unit caps (or explicit
/// byte budgets) are available, clamped by the island's `physical_ram_cap_bytes`.
pub(crate) fn coalesced_ram_cap_bytes(
    group: &[StageAssignment],
    island: Option<&NormalizedIsland>,
    island_pool: Option<&IslandPoolSummary>,
) -> u64 {
    let raw = if let (Some(isl), Some(pool)) = (island, island_pool)
        && !pool.ram_unit_caps_bytes.is_empty()
    {
        isl.units
            .values()
            .filter(|u| {
                u.use_unit && u.kind == UnitKind::SysRam && unit_matches_any_stage(&u.by, group)
            })
            .fold(0u64, |acc, u| {
                acc.saturating_add(pool.ram_unit_caps_bytes.get(&u.unit_id).copied().unwrap_or(0))
            })
    } else if let Some(explicit) = coalesced_explicit_sys_ram_bytes(island, group) {
        explicit
    } else if has_shared_auto_unit(island, UnitKind::SysRam) {
        group.iter().map(|s| s.ram_cap_bytes).max().unwrap_or(0)
    } else {
        group.iter().fold(0u64, |acc, s| acc.saturating_add(s.ram_cap_bytes))
    };
    match island_pool {
        Some(pool) => raw.min(pool.physical_ram_cap_bytes),
        None => raw,
    }
}

/// Derive a single or coalesced stage's [`ResourceBox`] from a pre-resolved [`ResolvedIslandBudget`],
/// deduplicating `budget.sys_ram` entries by unit ID across all `constituents` so mixed
/// `by = "auto"` + `by = "gpuN"` units neither double-count nor collapse to `max`.
pub(crate) fn derive_coalesced_stage_resource_box_from_budget(
    island: Option<&NormalizedIsland>,
    budget: &ResolvedIslandBudget,
    constituents: &[StageAssignment],
    overrides: &ResourceBox,
) -> ResourceBox {
    let mut derived = ResourceBox {
        cpu_cores: overrides.cpu_cores.clone(),
        max_chunk: overrides.max_chunk,
        max_window: overrides.max_window,
        spill_budget_bytes: budget.spill_budget_bytes.or(overrides.spill_budget_bytes),
        ..ResourceBox::default()
    };
    let (mut vram_sum, mut all_vram_capped, mut any_vram_stage) = (0u64, true, false);
    for st in constituents {
        if st.vram_cap_bytes > 0 {
            any_vram_stage = true;
        }
        if let Some(vp) = budget.vram.get(&st.compute_id) {
            if let Some(v) = vp.emit_budget_bytes {
                vram_sum = vram_sum.saturating_add(v);
            } else if st.vram_cap_bytes > 0 {
                all_vram_capped = false;
            }
            if let Some(r) = vp.emit_reserve_mib {
                derived.vram_reserve_mib = Some(derived.vram_reserve_mib.map_or(r, |c| c.max(r)));
            }
        } else if st.vram_cap_bytes > 0 {
            all_vram_capped = false;
        }
    }
    if vram_sum > 0 && all_vram_capped {
        derived.vram_budget_bytes = Some(vram_sum);
    }

    let (mut ram_sum, mut any_ram_nz, mut any_ram_zero) = (0u64, false, false);
    for (uid, rp) in &budget.sys_ram {
        let matches = island.is_none_or(|i| {
            i.units
                .get(uid)
                .is_some_and(|u| u.use_unit && unit_matches_any_stage(&u.by, constituents))
        });
        if !matches {
            continue;
        }
        if let Some(k) = rp.emit_reserve_mib {
            derived.ram_keep_mib = Some(derived.ram_keep_mib.map_or(k, |c| c.max(k)));
        }
        match rp.emit_budget_bytes {
            Some(0) => any_ram_zero = true,
            Some(b) => {
                any_ram_nz = true;
                ram_sum = ram_sum.saturating_add(b);
            }
            None => {}
        }
    }
    if any_ram_nz {
        if constituents.len() > 1 && budget.physical_ram_cap_bytes > 0 {
            ram_sum = ram_sum.min(budget.physical_ram_cap_bytes);
        }
        derived.ram_budget_bytes = Some(ram_sum);
    } else if any_ram_zero
        || (derived.ram_keep_mib.is_none()
            && (any_vram_stage || derived.vram_budget_bytes.is_some_and(|v| v > 0)))
    {
        derived.ram_budget_bytes = Some(0);
    }
    derived
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auto_up_spawn::{IslandSpawnOverrides, derive_stage_box_for_island};
    use accord_config::ClusterConfig;
    use accord_planner::{
        ComputeBacking, FourPoolUsage, IslandHardwareReport, MemoryBudgetOverrides,
        StageRole as PlannerStageRole, UnitHardwareReport, resolve_island_budget,
    };
    use std::collections::BTreeMap;

    #[test]
    fn mixed_auto_and_dedicated_sys_ram_coalescing_agrees_across_all_three_paths() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let toml = r#"
[cluster]
host = "pc"
leader = "pc.gpu1"

[islands.pc]
address = "127.0.0.1:30550"
[islands.pc.units]
gpu1_vram = { use = true, budget = "12GiB" }
gpu2_vram = { use = true, budget = "12GiB" }
shared_ram = { use = true, by = "auto", budget = "8GiB" }
g1_ram = { use = true, by = "gpu1", budget = "4GiB" }
g2_ram = { use = true, by = "gpu2", budget = "6GiB" }
"#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let isl = &norm.islands["pc"];
        let hw = IslandHardwareReport {
            units: BTreeMap::from([
                ("gpu1_vram".into(), UnitHardwareReport::new(16 * GIB, 14 * GIB)),
                ("gpu2_vram".into(), UnitHardwareReport::new(16 * GIB, 14 * GIB)),
                ("shared_ram".into(), UnitHardwareReport::new(64 * GIB, 48 * GIB)),
                ("g1_ram".into(), UnitHardwareReport::new(64 * GIB, 48 * GIB)),
                ("g2_ram".into(), UnitHardwareReport::new(64 * GIB, 48 * GIB)),
            ]),
            shared_ram_total_bytes: Some(64 * GIB),
            shared_ram_free_bytes: Some(48 * GIB),
            ..Default::default()
        };
        let resolved =
            resolve_island_budget(isl, &hw, &MemoryBudgetOverrides::default(), false).unwrap();

        let make_stage = |compute_id: &str, dev: usize, ram_cap: u64| StageAssignment {
            stage_id: format!("pc.{compute_id}"),
            island_id: "pc".into(),
            compute_id: compute_id.into(),
            address: "127.0.0.1:30550".into(),
            role: PlannerStageRole::Leader,
            backing: ComputeBacking::DiscreteVram,
            tier: 0,
            is_uma: false,
            device_id: None,
            adapter_id: None,
            backend: Some("cuda".into()),
            device_index: dev,
            est_bw_bps: 500_000_000_000,
            first_layer: 0,
            end_layer: 4,
            pools: FourPoolUsage::default(),
            vram_used_bytes: 0,
            ram_used_bytes: 0,
            vram_cap_bytes: 12 * GIB,
            ram_cap_bytes: ram_cap,
            cache_cap_bytes: None,
            compute_work: 0,
        };
        // Per-stage caps each include shared 8 GiB + dedicated unit (12 GiB and 14 GiB).
        let stages = vec![
            make_stage("gpu1", 0, 12 * GIB),
            make_stage("gpu2", 1, 14 * GIB),
        ];

        let pool = IslandPoolSummary {
            island_id: "pc".into(),
            is_uma: false,
            physical_ram_peak_bytes: 0,
            physical_ram_cap_bytes: 48 * GIB,
            session_cache_reserved_bytes: 0,
            ram_unit_caps_bytes: BTreeMap::from([
                ("shared_ram".into(), 8 * GIB),
                ("g1_ram".into(), 4 * GIB),
                ("g2_ram".into(), 6 * GIB),
            ]),
        };
        // Path 1: stage_coalesce::ram_budget::coalesced_ram_cap_bytes -> 8 + 4 + 6 = 18 GiB.
        assert_eq!(
            coalesced_ram_cap_bytes(&stages, Some(isl), Some(&pool)),
            18 * GIB
        );

        // Path 2: derive_coalesced_stage_resource_box_from_budget -> 18 GiB (same via overrides).
        let ov = IslandSpawnOverrides {
            resolved_budget: Some(resolved),
            ..Default::default()
        };
        let box_from_budget = derive_stage_box_for_island(Some(isl), &stages, Some(&ov));
        assert_eq!(box_from_budget.ram_budget_bytes, Some(18 * GIB));
        assert_eq!(box_from_budget.vram_budget_bytes, Some(24 * GIB));

        // Path 3: worker_launch::derive_coalesced_stage_resource_box -> 18 GiB.
        let box_fallback = crate::worker_launch::derive_coalesced_stage_resource_box(
            Some(isl),
            &stages,
            &ResourceBox::default(),
        );
        assert_eq!(box_fallback.ram_budget_bytes, Some(18 * GIB));
        assert_eq!(box_fallback.vram_budget_bytes, Some(24 * GIB));
    }
}
