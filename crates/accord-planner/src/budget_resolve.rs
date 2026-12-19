//! Unified per-island and per-pool memory budget resolver shared by planner and CLI runtime.
//!
//! - **Inputs**: [`NormalizedIsland`], [`IslandHardwareReport`], plain [`MemoryBudgetOverrides`]
//!   (no dependency on the wire crate, preserving the crate DAG), and offline-estimate flags.
//! - **Outputs**: [`ResolvedIslandBudget`] and per-pool [`ResolvedMemoryPool`] breakdowns
//!   (including `binding_source` and runtime emission fields for `--dry-run` and worker launch).
//! - **Invariants**: Applies explicit caps, headroom reserves, Windows WDDM guards, and iOS Metal
//!   auto-headroom once against the same raw `free_bytes.min(total_bytes)` with no double deduction.

use crate::hardware::{
    DEFAULT_OFFLINE_RAM, DEFAULT_OFFLINE_VRAM, IOS_METAL_VRAM_HEADROOM_BYTES,
    ios_metal_budget_uses_auto_headroom, resolve_unit_hw,
};
use crate::types::{ComputeBacking, IslandHardwareReport, UnitHardwareReport};
use crate::wddm_guard::{WddmGuardConfig, apply_wddm_guard_to_island};
use accord_config::{BudgetSpec, ByBinding, NormalizedIsland, UnitKind};
use anyhow::ensure;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

const MIB: u64 = 1024 * 1024;

/// Engine-neutral memory budget overrides supplied from CLI flags or `[local.tune]` / island tune.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct MemoryBudgetOverrides {
    pub vram_budget_bytes: Option<u64>,
    pub vram_reserve_mib: Option<u64>,
    pub ram_budget_bytes: Option<u64>,
    pub ram_keep_mib: Option<u64>,
    pub spill_budget_bytes: Option<u64>,
}

impl MemoryBudgetOverrides {
    /// Returns `true` when no override field is set.
    pub const fn is_empty(&self) -> bool {
        self.vram_budget_bytes.is_none()
            && self.vram_reserve_mib.is_none()
            && self.ram_budget_bytes.is_none()
            && self.ram_keep_mib.is_none()
            && self.spill_budget_bytes.is_none()
    }
}

/// Inputs for resolving a single memory pool (VRAM or `SysRam`) against raw capacity.
#[derive(Clone, Copy, Debug, Default)]
pub struct PoolResolveInput {
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub clamp_free: bool,
    pub config_budget: Option<BudgetSpec>,
    pub override_budget_bytes: Option<u64>,
    pub override_reserve_mib: Option<u64>,
    pub ios_metal_auto_headroom: bool,
}

/// Resolved budget breakdown for a single memory pool, used by planner, `--dry-run`, and launch.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ResolvedMemoryPool {
    pub raw_total_bytes: u64,
    pub raw_free_bytes: u64,
    pub config_budget: Option<String>,
    pub config_cap_bytes: Option<u64>,
    pub override_budget_bytes: Option<u64>,
    pub override_reserve_mib: Option<u64>,
    pub reserve_cap_bytes: Option<u64>,
    pub wddm_cap_bytes: Option<u64>,
    pub ios_metal_headroom_bytes: u64,
    pub effective_cap_bytes: u64,
    pub binding_source: String,
    pub emit_budget_bytes: Option<u64>,
    pub emit_reserve_mib: Option<u64>,
}

/// Complete resolved memory budget breakdown for one island.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ResolvedIslandBudget {
    pub island_id: String,
    pub is_uma: bool,
    pub os: Option<String>,
    pub vram: BTreeMap<String, ResolvedMemoryPool>,
    pub sys_ram: BTreeMap<String, ResolvedMemoryPool>,
    pub physical_ram_cap_bytes: u64,
    pub wddm_ram_cap_bytes: Option<u64>,
    pub wddm_reserve_bytes: u64,
    pub wddm_everyday_ceiling_enforced: bool,
    pub spill_budget_bytes: Option<u64>,
}

/// Internal bundle pairing [`ResolvedIslandBudget`] with physical RAM totals for session-cache checks.
pub(crate) struct IslandBudgetResolution {
    pub budget: ResolvedIslandBudget,
    pub phys_ram_total: Option<u64>,
    pub phys_ram_free: Option<u64>,
}

/// Returns `true` when `isl` or `overrides` supplies an explicit absolute or margin host RAM cap.
///
/// When `true`, the Windows WDDM `<= 64 GiB` 50% everyday pinned ceiling is lifted while the
/// WDDM shared-segment reserve floor (`2048 MiB` base) remains enforced.
pub fn has_explicit_ram_override(isl: &NormalizedIsland, overrides: &MemoryBudgetOverrides) -> bool {
    overrides.ram_budget_bytes.is_some()
        || overrides.ram_keep_mib.is_some()
        || isl.units.values().any(|u| {
            u.use_unit
                && u.kind == UnitKind::SysRam
                && matches!(
                    u.budget,
                    Some(BudgetSpec::Bytes(_) | BudgetSpec::LeaveMargin(_))
                )
        })
}

/// Resolve a single memory pool once against raw `free_bytes.min(total_bytes)` with optional WDDM cap.
pub fn resolve_memory_pool(
    input: PoolResolveInput,
    wddm_cap_bytes: Option<u64>,
) -> ResolvedMemoryPool {
    let eff_free = input.free_bytes.min(input.total_bytes);
    let config_budget_str = input.config_budget.map(|b| b.to_string());

    let (reserve_cap_bytes, reserve_source, emit_reserve_mib) =
        if let Some(r_mib) = input.override_reserve_mib {
            let r_bytes = r_mib.saturating_mul(MIB);
            let cap = input.total_bytes.saturating_sub(r_bytes).min(eff_free.saturating_sub(r_bytes));
            (Some(cap), Some("override_reserve"), Some(r_mib))
        } else if let Some(BudgetSpec::LeaveMargin(m)) = input.config_budget {
            let cap = input.total_bytes.saturating_sub(m).min(eff_free.saturating_sub(m));
            (Some(cap), Some("config_margin"), (m > 0).then(|| m.div_ceil(MIB)))
        } else {
            (None, None, None)
        };

    let config_cap_bytes = match input.config_budget {
        Some(b) if !matches!(b, BudgetSpec::LeaveMargin(_)) => {
            Some(b.resolve(input.total_bytes, input.free_bytes, input.clamp_free))
        }
        _ => None,
    };

    let (ios_metal_headroom_bytes, ios_cap) = if input.ios_metal_auto_headroom
        && input.clamp_free
        && input.override_budget_bytes.is_none()
        && input.override_reserve_mib.is_none()
        && ios_metal_budget_uses_auto_headroom(input.config_budget)
    {
        (IOS_METAL_VRAM_HEADROOM_BYTES, Some(eff_free.saturating_sub(IOS_METAL_VRAM_HEADROOM_BYTES)))
    } else {
        (0, None)
    };

    let mut best: Option<(u64, &'static str)> = None;
    let mut consider = |val: u64, src: &'static str| {
        if best.is_none_or(|(cur, _)| val < cur) {
            best = Some((val, src));
        }
    };

    if let Some(ov) = input.override_budget_bytes {
        consider(ov, "override_budget");
    } else if let Some(cfg) = config_cap_bytes {
        consider(cfg, "config_budget");
    }
    if let (Some(rcap), Some(rsrc)) = (reserve_cap_bytes, reserve_source) {
        consider(rcap, rsrc);
    }
    if let Some(icap) = ios_cap {
        consider(icap, "ios_metal_headroom");
    }
    if let Some(wcap) = wddm_cap_bytes {
        consider(wcap, "wddm_guard");
    }
    if input.clamp_free {
        consider(eff_free, "live_free");
    }

    let (effective_cap_bytes, binding_source) = match best {
        Some((v, s)) => (v, s.to_string()),
        None => (0, "none".to_string()),
    };

    let explicit_cap = input.override_budget_bytes.or(config_cap_bytes);
    let guard_cap = match (wddm_cap_bytes, ios_cap) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    let emit_budget_bytes = match (explicit_cap, guard_cap) {
        (Some(c), Some(g)) => Some(c.min(g)),
        (Some(c), None) => Some(c),
        (None, Some(g)) => reserve_cap_bytes.is_none_or(|r| g < r).then_some(g),
        (None, None) => None,
    };

    ResolvedMemoryPool {
        raw_total_bytes: input.total_bytes,
        raw_free_bytes: input.free_bytes,
        config_budget: config_budget_str,
        config_cap_bytes,
        override_budget_bytes: input.override_budget_bytes,
        override_reserve_mib: input.override_reserve_mib,
        reserve_cap_bytes,
        wddm_cap_bytes,
        ios_metal_headroom_bytes,
        effective_cap_bytes,
        binding_source,
        emit_budget_bytes,
        emit_reserve_mib,
    }
}

pub(crate) fn has_separate_uma_unit(isl: &NormalizedIsland) -> bool {
    isl.units.values().any(|u| {
        u.use_unit
            && match &u.kind {
                UnitKind::Vram { compute_id } => compute_id == "igpu" || compute_id == "metal",
                UnitKind::SysRam => matches!(u.by, ByBinding::Igpu | ByBinding::Metal),
                _ => false,
            }
    })
}

pub(crate) fn infer_vram_backing(
    compute_id: &str,
    u_hw: &UnitHardwareReport,
    hw: &IslandHardwareReport,
    has_separate_uma: bool,
) -> ComputeBacking {
    if let Some(explicit) = u_hw.backing {
        explicit
    } else if compute_id == "igpu" || compute_id == "metal" {
        ComputeBacking::UmaUnified
    } else if hw.is_uma && !has_separate_uma {
        ComputeBacking::UmaUnified
    } else {
        ComputeBacking::DiscreteVram
    }
}

pub(crate) fn is_ios_metal_unit(
    hw: &IslandHardwareReport,
    backing: ComputeBacking,
    compute_id: &str,
    u_hw: &UnitHardwareReport,
) -> bool {
    hw.is_ios()
        && backing == ComputeBacking::UmaUnified
        && (compute_id == "metal"
            || u_hw
                .backend
                .as_deref()
                .is_some_and(|b| b.eq_ignore_ascii_case("metal")))
}

fn resolve_wddm_state(
    isl: &NormalizedIsland,
    hw: &IslandHardwareReport,
    overrides: &MemoryBudgetOverrides,
    island_report_supplied: bool,
) -> (Option<u64>, u64, bool) {
    let is_windows = hw.os.as_deref().is_some_and(|o| o.eq_ignore_ascii_case("windows"));
    let has_ram_ov = overrides.ram_budget_bytes.is_some() || overrides.ram_keep_mib.is_some();
    let mut cfg = WddmGuardConfig::for_os("windows");
    if let Some(custom_base) = hw.wddm_shared_reserve_bytes {
        cfg.shared_reserve_bytes = custom_base;
    }
    if let Some(pre) = hw.wddm_ram_cap_bytes
        && (!is_windows || !has_ram_ov)
    {
        if !is_windows {
            return (Some(pre), 0, false);
        }
        let mut tmp = hw.clone();
        let assess = apply_wddm_guard_to_island(&isl.island_id, &mut tmp, &cfg);
        let enforced = assess.everyday_64gib_guard_active && !has_explicit_ram_override(isl, overrides);
        return (Some(pre), assess.wddm_reserve_bytes, enforced);
    }
    if is_windows && island_report_supplied {
        let explicit = has_explicit_ram_override(isl, overrides);
        cfg.enforce_everyday_pin_ceiling = !explicit;
        let mut tmp = hw.clone();
        let assess = apply_wddm_guard_to_island(&isl.island_id, &mut tmp, &cfg);
        return (tmp.wddm_ram_cap_bytes, assess.wddm_reserve_bytes, assess.everyday_64gib_guard_active && !explicit);
    }
    (hw.wddm_ram_cap_bytes, 0, false)
}

/// Resolve all VRAM and `SysRam` memory pools and physical host RAM ceiling for a single island.
pub fn resolve_island_budget(
    isl: &NormalizedIsland,
    hw: &IslandHardwareReport,
    overrides: &MemoryBudgetOverrides,
    offline_estimate: bool,
) -> anyhow::Result<ResolvedIslandBudget> {
    Ok(resolve_island_budget_inner(isl, hw, overrides, true, offline_estimate)?.budget)
}

pub(crate) fn resolve_island_budget_inner(
    isl: &NormalizedIsland,
    hw: &IslandHardwareReport,
    overrides: &MemoryBudgetOverrides,
    island_report_supplied: bool,
    offline_estimate: bool,
) -> anyhow::Result<IslandBudgetResolution> {
    if let (Some(tot), Some(free)) = (hw.shared_ram_total_bytes, hw.shared_ram_free_bytes) {
        ensure!(
            free <= tot,
            "island {:?}: shared_ram_free_bytes ({free}) exceeds shared_ram_total_bytes ({tot})",
            isl.island_id
        );
    }

    let (wddm_ram_cap_bytes, wddm_reserve_bytes, wddm_everyday_ceiling_enforced) =
        resolve_wddm_state(isl, hw, overrides, island_report_supplied);

    let offline_ram_tot = hw.shared_ram_total_bytes.unwrap_or(DEFAULT_OFFLINE_RAM);
    let offline_ram_free = hw
        .shared_ram_free_bytes
        .unwrap_or(offline_ram_tot)
        .min(offline_ram_tot);

    let mut sys_ram = BTreeMap::new();
    let mut sys_ram_totals = Vec::new();
    let mut headroom_caps = Vec::new();
    let mut has_zero_spill = false;

    for unit in isl.units.values().filter(|u| u.use_unit) {
        if matches!(unit.kind, UnitKind::SysRam | UnitKind::CacheStorage) && unit.spill.is_guaranteed_zero() {
            has_zero_spill = true;
        }
        if unit.kind != UnitKind::SysRam { continue; }
        let (u_hw, supplied) = resolve_unit_hw(&isl.island_id, &unit.unit_id, hw, offline_estimate, offline_ram_tot, offline_ram_free)?;
        if let Some(st) = hw.shared_ram_total_bytes {
            ensure!(u_hw.free_bytes <= st, "island {:?} unit {:?}: free_bytes ({}) exceeds shared_ram_total_bytes ({st})", isl.island_id, unit.unit_id, u_hw.free_bytes);
        }
        let pool = resolve_memory_pool(PoolResolveInput {
            total_bytes: u_hw.total_bytes,
            free_bytes: u_hw.free_bytes,
            clamp_free: supplied || !offline_estimate,
            config_budget: Some(unit.budget.unwrap_or(BudgetSpec::Bytes(0))),
            override_budget_bytes: overrides.ram_budget_bytes,
            override_reserve_mib: overrides.ram_keep_mib,
            ios_metal_auto_headroom: false,
        }, wddm_ram_cap_bytes);
        if let Some(rcap) = pool.reserve_cap_bytes { headroom_caps.push(rcap); }
        if overrides.ram_budget_bytes.is_none()
            && matches!(unit.budget, Some(BudgetSpec::FreePercent(_)))
            && let Some(cc) = pool.config_cap_bytes
        {
            headroom_caps.push(cc);
        }
        sys_ram_totals.push((u_hw.total_bytes, u_hw.free_bytes));
        sys_ram.insert(unit.unit_id.clone(), pool);
    }

    let has_separate_uma = has_separate_uma_unit(isl);
    let (mut vram, mut seen_vram_ids) = (BTreeMap::new(), BTreeSet::new());
    let (mut any_uma_stage, mut any_shared_pool_uma_stage, mut max_uma_vram_cap) = (false, false, 0u64);
    let (mut max_uma_total, mut max_uma_free): (Option<u64>, Option<u64>) = (None, None);

    for unit in isl.units.values().filter(|u| u.use_unit) {
        let UnitKind::Vram { ref compute_id } = unit.kind else { continue; };
        let (u_hw, supplied) = resolve_unit_hw(&isl.island_id, &unit.unit_id, hw, offline_estimate, DEFAULT_OFFLINE_VRAM, DEFAULT_OFFLINE_VRAM)?;
        let backing = infer_vram_backing(compute_id, &u_hw, hw, has_separate_uma);
        if backing == ComputeBacking::UmaUnified && let Some(st) = hw.shared_ram_total_bytes {
            ensure!(u_hw.free_bytes <= st, "island {:?} UMA unit {:?}: free_bytes ({}) exceeds shared_ram_total_bytes ({st})", isl.island_id, unit.unit_id, u_hw.free_bytes);
        }
        ensure!(seen_vram_ids.insert(compute_id.clone()), "island {:?}: duplicate compute stage id {compute_id:?}", isl.island_id);
        let is_ios_metal = is_ios_metal_unit(hw, backing, compute_id, &u_hw);
        let pool = resolve_memory_pool(PoolResolveInput {
            total_bytes: u_hw.total_bytes,
            free_bytes: u_hw.free_bytes,
            clamp_free: supplied || !offline_estimate,
            config_budget: Some(unit.budget.unwrap_or(BudgetSpec::Bytes(0))),
            override_budget_bytes: overrides.vram_budget_bytes,
            override_reserve_mib: overrides.vram_reserve_mib,
            ios_metal_auto_headroom: is_ios_metal,
        }, None);
        if backing == ComputeBacking::UmaUnified {
            any_uma_stage = true;
            max_uma_total = Some(max_uma_total.map_or(u_hw.total_bytes, |m| m.max(u_hw.total_bytes)));
            let pf = u_hw.free_bytes.min(u_hw.total_bytes);
            max_uma_free = Some(max_uma_free.map_or(pf, |m| m.max(pf)));
            if !is_ios_metal {
                any_shared_pool_uma_stage = true;
                max_uma_vram_cap = max_uma_vram_cap.max(pool.effective_cap_bytes);
            }
        }
        vram.insert(compute_id.clone(), pool);
    }

    for unit in isl.units.values() {
        if unit.use_unit
            && unit.kind == UnitKind::SysRam
            && let Some(cid) = unit.by.target_compute_id()
            && unit.by.is_uma_compute()
            && !seen_vram_ids.contains(cid)
            && unit.by != ByBinding::Cpu
        {
            any_uma_stage = true;
            any_shared_pool_uma_stage = true;
        }
    }

    let phys_ram_total = hw
        .shared_ram_total_bytes
        .or_else(|| sys_ram_totals.iter().map(|x| x.0).max())
        .or(max_uma_total)
        .or_else(|| (!island_report_supplied && offline_estimate).then_some(DEFAULT_OFFLINE_RAM));
    let phys_ram_free = hw
        .shared_ram_free_bytes
        .or_else(|| sys_ram_totals.iter().map(|x| x.1).min())
        .or(max_uma_free)
        .or_else(|| (!island_report_supplied && offline_estimate).then_some(DEFAULT_OFFLINE_RAM))
        .map(|f| phys_ram_total.map_or(f, |t| f.min(t)));

    let sys_ram_sum = sys_ram
        .values()
        .fold(0u64, |acc, p| acc.saturating_add(p.effective_cap_bytes));
    let base_phys = if any_shared_pool_uma_stage {
        let single_pool = max_uma_vram_cap.max(sys_ram_sum);
        phys_ram_free.map_or(single_pool, |pf| single_pool.min(pf))
    } else {
        phys_ram_free.unwrap_or(sys_ram_sum)
    };
    let mut physical_ram_cap_bytes = headroom_caps
        .into_iter()
        .min()
        .map_or(base_phys, |h| base_phys.min(h));
    if let Some(wcap) = wddm_ram_cap_bytes {
        physical_ram_cap_bytes = physical_ram_cap_bytes.min(wcap);
    }
    for pool in sys_ram.values_mut() {
        pool.effective_cap_bytes = pool.effective_cap_bytes.min(physical_ram_cap_bytes);
    }

    let spill_budget_bytes = overrides
        .spill_budget_bytes
        .or_else(|| has_zero_spill.then_some(0));

    Ok(IslandBudgetResolution {
        budget: ResolvedIslandBudget {
            island_id: isl.island_id.clone(),
            is_uma: any_uma_stage || hw.is_uma,
            os: hw.os.clone(),
            vram,
            sys_ram,
            physical_ram_cap_bytes,
            wddm_ram_cap_bytes,
            wddm_reserve_bytes,
            wddm_everyday_ceiling_enforced,
            spill_budget_bytes,
        },
        phys_ram_total,
        phys_ram_free,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PlanOptions, plan_cluster_stages_with_budgets};
    use accord_config::ClusterConfig;
    use accord_gguf::{LayerFootprint, ModelSummary};

    const GIB: u64 = 1024 * 1024 * 1024;

    #[test]
    fn leave_margin_and_override_reserve_replace_without_double_deduction() {
        let base = resolve_memory_pool(
            PoolResolveInput {
                total_bytes: 16 * GIB,
                free_bytes: 14 * GIB,
                clamp_free: true,
                config_budget: Some(BudgetSpec::LeaveMargin(1728 * MIB)),
                override_budget_bytes: None,
                override_reserve_mib: None,
                ios_metal_auto_headroom: false,
            },
            None,
        );
        assert_eq!(base.effective_cap_bytes, 14 * GIB - 1728 * MIB);
        assert_eq!(base.binding_source, "config_margin");
        assert_eq!(base.emit_budget_bytes, None);
        assert_eq!(base.emit_reserve_mib, Some(1728));

        let ov = resolve_memory_pool(
            PoolResolveInput {
                total_bytes: 16 * GIB,
                free_bytes: 14 * GIB,
                clamp_free: true,
                config_budget: Some(BudgetSpec::LeaveMargin(1728 * MIB)),
                override_budget_bytes: None,
                override_reserve_mib: Some(2048),
                ios_metal_auto_headroom: false,
            },
            None,
        );
        assert_eq!(ov.effective_cap_bytes, 14 * GIB - 2048 * MIB);
        assert_eq!(ov.binding_source, "override_reserve");
        assert_eq!(ov.emit_budget_bytes, None);
        assert_eq!(ov.emit_reserve_mib, Some(2048));
    }

    #[test]
    fn explicit_cap_and_override_reserve_keep_stricter_and_emit_both() {
        let cap_tighter = resolve_memory_pool(
            PoolResolveInput {
                total_bytes: 16 * GIB,
                free_bytes: 14 * GIB,
                clamp_free: true,
                config_budget: Some(BudgetSpec::Bytes(10 * GIB)),
                override_budget_bytes: None,
                override_reserve_mib: Some(2048),
                ios_metal_auto_headroom: false,
            },
            None,
        );
        assert_eq!(cap_tighter.effective_cap_bytes, 10 * GIB);
        assert_eq!(cap_tighter.binding_source, "config_budget");
        assert_eq!(cap_tighter.emit_budget_bytes, Some(10 * GIB));
        assert_eq!(cap_tighter.emit_reserve_mib, Some(2048));

        let res_tighter = resolve_memory_pool(
            PoolResolveInput {
                total_bytes: 16 * GIB,
                free_bytes: 14 * GIB,
                clamp_free: true,
                config_budget: Some(BudgetSpec::FreePercent(90.0)),
                override_budget_bytes: None,
                override_reserve_mib: Some(4096),
                ios_metal_auto_headroom: false,
            },
            None,
        );
        assert_eq!(res_tighter.effective_cap_bytes, 10 * GIB);
        assert_eq!(res_tighter.binding_source, "override_reserve");
        assert!(res_tighter.emit_budget_bytes.is_some());
        assert_eq!(res_tighter.emit_reserve_mib, Some(4096));

        let zero_ov = resolve_memory_pool(
            PoolResolveInput {
                total_bytes: 16 * GIB,
                free_bytes: 14 * GIB,
                clamp_free: true,
                config_budget: Some(BudgetSpec::Bytes(10 * GIB)),
                override_budget_bytes: Some(0),
                override_reserve_mib: None,
                ios_metal_auto_headroom: false,
            },
            None,
        );
        assert_eq!(zero_ov.effective_cap_bytes, 0);
        assert_eq!(zero_ov.binding_source, "override_budget");
        assert_eq!(zero_ov.emit_budget_bytes, Some(0));

        let higher_ov = resolve_memory_pool(
            PoolResolveInput {
                total_bytes: 16 * GIB,
                free_bytes: 14 * GIB,
                clamp_free: true,
                config_budget: Some(BudgetSpec::Bytes(8 * GIB)),
                override_budget_bytes: Some(12 * GIB),
                override_reserve_mib: None,
                ios_metal_auto_headroom: false,
            },
            None,
        );
        assert_eq!(higher_ov.effective_cap_bytes, 12 * GIB);
        assert_eq!(higher_ov.binding_source, "override_budget");
    }

    #[test]
    fn wddm_guard_lifts_50pct_ceiling_on_override_while_keeping_reserve_floor() {
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        sys_ram   = { use = true, budget = "free:65%", by = "gpu1" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let isl = &norm.islands["pc"];
        let hw = IslandHardwareReport {
            units: BTreeMap::from([
                (
                    "gpu1_vram".into(),
                    UnitHardwareReport::new(16 * GIB, 14 * GIB)
                        .with_device("0000:01:00.0", 500.0)
                        .with_backing(ComputeBacking::DiscreteVram),
                ),
                ("sys_ram".into(), UnitHardwareReport::new(64 * GIB, 60 * GIB)),
            ]),
            os: Some("windows".into()),
            shared_ram_total_bytes: Some(64 * GIB),
            shared_ram_free_bytes: Some(60 * GIB),
            ..Default::default()
        };

        let def = resolve_island_budget(isl, &hw, &MemoryBudgetOverrides::default(), false).unwrap();
        assert!(def.wddm_everyday_ceiling_enforced);
        assert_eq!(def.wddm_ram_cap_bytes, Some(30 * GIB));
        assert_eq!(def.sys_ram["sys_ram"].effective_cap_bytes, 30 * GIB);
        assert_eq!(def.sys_ram["sys_ram"].binding_source, "wddm_guard");

        let ov_budget = resolve_island_budget(
            isl,
            &hw,
            &MemoryBudgetOverrides {
                ram_budget_bytes: Some(40 * GIB),
                ..Default::default()
            },
            false,
        )
        .unwrap();
        assert!(!ov_budget.wddm_everyday_ceiling_enforced);
        assert_eq!(ov_budget.wddm_ram_cap_bytes, Some(58 * GIB));
        assert_eq!(ov_budget.sys_ram["sys_ram"].effective_cap_bytes, 40 * GIB);
        assert_eq!(ov_budget.sys_ram["sys_ram"].binding_source, "override_budget");

        let ov_over_floor = resolve_island_budget(
            isl,
            &hw,
            &MemoryBudgetOverrides {
                ram_budget_bytes: Some(59 * GIB),
                ..Default::default()
            },
            false,
        )
        .unwrap();
        assert_eq!(ov_over_floor.sys_ram["sys_ram"].effective_cap_bytes, 58 * GIB);
        assert_eq!(ov_over_floor.sys_ram["sys_ram"].binding_source, "wddm_guard");

        let ov_keep = resolve_island_budget(
            isl,
            &hw,
            &MemoryBudgetOverrides {
                ram_keep_mib: Some(4096),
                ..Default::default()
            },
            false,
        )
        .unwrap();
        assert!(!ov_keep.wddm_everyday_ceiling_enforced);
        assert_eq!(ov_keep.wddm_ram_cap_bytes, Some(58 * GIB));
        assert_eq!(ov_keep.sys_ram["sys_ram"].effective_cap_bytes, 39 * GIB);
        assert_eq!(ov_keep.sys_ram["sys_ram"].binding_source, "config_budget");
    }

    #[test]
    fn uma_single_pool_and_ios_metal_auto_headroom_and_planner_entry() {
        let uma_toml = r#"
        [cluster]
        host = "apu"
        leader = "apu.igpu"
        [islands.apu]
        address = "192.0.2.20:30550"
        [islands.apu.units]
        igpu_vram = { use = true, budget = "12GiB" }
        sys_ram   = { use = true, budget = "16GiB", by = "igpu" }
        "#;
        let uma_norm = ClusterConfig::parse_accord_toml(uma_toml).unwrap().validate().unwrap();
        let uma_hw = IslandHardwareReport {
            units: BTreeMap::from([
                ("igpu_vram".into(), UnitHardwareReport::new(32 * GIB, 24 * GIB)),
                ("sys_ram".into(), UnitHardwareReport::new(32 * GIB, 24 * GIB)),
            ]),
            is_uma: true,
            shared_ram_total_bytes: Some(32 * GIB),
            shared_ram_free_bytes: Some(24 * GIB),
            ..Default::default()
        };
        let uma_res = resolve_island_budget(
            &uma_norm.islands["apu"],
            &uma_hw,
            &MemoryBudgetOverrides::default(),
            false,
        )
        .unwrap();
        assert_eq!(uma_res.physical_ram_cap_bytes, 16 * GIB);

        let ios_toml = r#"
        [cluster]
        host = "ipad"
        leader = "ipad.metal"
        [islands.ipad]
        address = "192.0.2.30:30550"
        [islands.ipad.units]
        metal_vram = { use = true, budget = "total:100%" }
        "#;
        let ios_norm = ClusterConfig::parse_accord_toml(ios_toml).unwrap().validate().unwrap();
        let ios_hw = IslandHardwareReport {
            units: BTreeMap::from([(
                "metal_vram".into(),
                UnitHardwareReport::new(5461 * MIB, 5461 * MIB)
                    .with_adapter("metal:0", "metal", 0)
                    .with_backing(ComputeBacking::UmaUnified),
            )]),
            is_uma: true,
            os: Some("ios".into()),
            ..Default::default()
        };
        let ios_res = resolve_island_budget(
            &ios_norm.islands["ipad"],
            &ios_hw,
            &MemoryBudgetOverrides::default(),
            false,
        )
        .unwrap();
        assert_eq!(ios_res.vram["metal"].effective_cap_bytes, 4821 * MIB);
        assert_eq!(ios_res.vram["metal"].binding_source, "ios_metal_headroom");
        assert_eq!(ios_res.vram["metal"].ios_metal_headroom_bytes, 640 * MIB);

        let model = ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 1,
            head_and_embed_bytes: GIB,
            layers: vec![LayerFootprint {
                layer: 0,
                dense_bytes: 3 * GIB,
                routed_expert_bytes: 0,
            }],
            hidden_dim: 4096,
            hc_n: 1,
            loop_visits: 1,
            ..Default::default()
        };
        let hw_map = BTreeMap::from([("ipad".into(), ios_hw)]);
        let opts = PlanOptions::default().into();
        let tight = BTreeMap::from([(
            "ipad".into(),
            MemoryBudgetOverrides {
                vram_budget_bytes: Some(2 * GIB),
                ..Default::default()
            },
        )]);
        assert!(plan_cluster_stages_with_budgets(&model, None, &ios_norm, &hw_map, &opts, &tight).is_err());
        assert!(plan_cluster_stages_with_budgets(&model, None, &ios_norm, &hw_map, &opts, &BTreeMap::new()).is_ok());
    }

    #[test]
    fn custom_wddm_shared_reserve_survives_ram_budget_and_ram_keep_overrides() {
        const MIB: u64 = 1024 * 1024;
        const GIB: u64 = 1024 * MIB;
        let toml = r#"
[cluster]
host = "pc"
leader = "pc.gpu1"

[islands.pc]
address = "127.0.0.1:30550"
[islands.pc.units]
gpu1_vram = { use = true, budget = "90%" }
sys_ram = { use = true, by = "auto", budget = "90%" }
"#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let mut hw = IslandHardwareReport {
            units: BTreeMap::from([
                ("gpu1_vram".into(), UnitHardwareReport::new(16 * GIB, 14 * GIB)),
                ("sys_ram".into(), UnitHardwareReport::new(64 * GIB, 50 * GIB)),
            ]),
            os: Some("windows".into()),
            shared_ram_total_bytes: Some(64 * GIB),
            shared_ram_free_bytes: Some(50 * GIB),
            ..Default::default()
        };
        let mut cfg = WddmGuardConfig::for_os("windows");
        cfg.shared_reserve_bytes = 4096 * MIB;
        apply_wddm_guard_to_island("pc", &mut hw, &cfg);
        assert_eq!(hw.wddm_shared_reserve_bytes, Some(4096 * MIB));
        assert_eq!(hw.wddm_ram_cap_bytes, Some(28 * GIB));

        // 1. Without CLI overrides, reserve stays 4096 MiB (not reset to 2048 MiB).
        let def = resolve_island_budget(&norm.islands["pc"], &hw, &MemoryBudgetOverrides::default(), false).unwrap();
        assert_eq!(def.wddm_reserve_bytes, 4096 * MIB);
        assert_eq!(def.wddm_ram_cap_bytes, Some(28 * GIB));

        // 2. With `--ram-budget`, 64 GiB everyday ceiling lifts while preserving the 4096 MiB reserve.
        let ov_budget = resolve_island_budget(
            &norm.islands["pc"],
            &hw,
            &MemoryBudgetOverrides { ram_budget_bytes: Some(48 * GIB), ..Default::default() },
            false,
        )
        .unwrap();
        assert_eq!(ov_budget.wddm_reserve_bytes, 4096 * MIB);
        assert_eq!(ov_budget.wddm_ram_cap_bytes, Some(46 * GIB));

        // 3. With `--ram-keep`, 4096 MiB reserve is likewise preserved.
        let ov_keep = resolve_island_budget(
            &norm.islands["pc"],
            &hw,
            &MemoryBudgetOverrides { ram_keep_mib: Some(2048), ..Default::default() },
            false,
        )
        .unwrap();
        assert_eq!(ov_keep.wddm_reserve_bytes, 4096 * MIB);
        assert_eq!(ov_keep.wddm_ram_cap_bytes, Some(46 * GIB));

        // 4. Explicit 0 MiB reserve (`ACCORD_WDDM_SHARED_RESERVE_MIB=0`) stays 0 under overrides.
        cfg.shared_reserve_bytes = 0;
        apply_wddm_guard_to_island("pc", &mut hw, &cfg);
        assert_eq!(hw.wddm_shared_reserve_bytes, Some(0));
        assert_eq!(hw.wddm_ram_cap_bytes, None);
        let ov_zero = resolve_island_budget(
            &norm.islands["pc"],
            &hw,
            &MemoryBudgetOverrides { ram_budget_bytes: Some(48 * GIB), ..Default::default() },
            false,
        )
        .unwrap();
        assert_eq!(ov_zero.wddm_reserve_bytes, 0);
        assert_eq!(ov_zero.wddm_ram_cap_bytes, None);
    }
}
