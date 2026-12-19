//! SysRam, CacheStorage volume deduplication, session-cache reservation, and unit hardware helpers.
//!
//! - **Inputs**: [`NormalizedIsland`], [`IslandHardwareReport`], `BudgetSpec`, and offline flags.
//! - **Outputs**: Resolved RAM units with island headroom caps, deduplicated cache units/volumes,
//!   session-cache RAM reservations, and validated per-unit bandwidth/capacity figures.
//! - **Invariants**: Never double-counts shared cache volumes across units, validates `free <= total`
//!   and positive finite bandwidths, and preserves offline fallback semantics.

use super::{
    DEFAULT_HOST_RAM_BW_BPS, DEFAULT_OFFLINE_DISK, DEFAULT_OFFLINE_RAM, ResolvedCacheUnit,
    ResolvedCacheVolume, ResolvedRamUnit,
};
use crate::budget_resolve::ResolvedIslandBudget;
use crate::types::{IslandHardwareReport, UnitHardwareReport};
use accord_config::{BudgetSpec, ByBinding, NormalizedIsland, UnitKind, normalize_path_key};
use anyhow::{bail, ensure};
use std::collections::BTreeMap;

pub(super) struct ResolvedSysRam {
    pub ram_units: Vec<ResolvedRamUnit>,
    pub unit_totals: Vec<(u64, u64)>,
}

pub(super) fn resolve_sys_ram_units(
    isl: &NormalizedIsland,
    hw: &IslandHardwareReport,
    resolved_budget: &ResolvedIslandBudget,
    offline_estimate: bool,
) -> anyhow::Result<ResolvedSysRam> {
    let offline_ram_default_tot = hw.shared_ram_total_bytes.unwrap_or(DEFAULT_OFFLINE_RAM);
    let offline_ram_default_free = hw
        .shared_ram_free_bytes
        .unwrap_or(offline_ram_default_tot)
        .min(offline_ram_default_tot);

    let mut ram_units: Vec<ResolvedRamUnit> = Vec::new();
    let mut unit_totals: Vec<(u64, u64)> = Vec::new();
    for unit in isl.units.values() {
        if !unit.use_unit || unit.kind != UnitKind::SysRam {
            continue;
        }
        let (u_hw, _) = resolve_unit_hw(
            &isl.island_id,
            &unit.unit_id,
            hw,
            offline_estimate,
            offline_ram_default_tot,
            offline_ram_default_free,
        )?;
        let cap = resolved_budget
            .sys_ram
            .get(&unit.unit_id)
            .map_or(0, |p| p.effective_cap_bytes);
        let ram_bw = resolve_bw_bps(&isl.island_id, &unit.unit_id, &u_hw, DEFAULT_HOST_RAM_BW_BPS)?;
        unit_totals.push((u_hw.total_bytes, u_hw.free_bytes));
        ram_units.push(ResolvedRamUnit {
            unit_id: unit.unit_id.clone(),
            cap_bytes: cap,
            bw_bps: ram_bw,
            by: unit.by.clone(),
        });
    }

    Ok(ResolvedSysRam {
        ram_units,
        unit_totals,
    })
}

pub(super) fn resolve_cache_units(
    isl: &NormalizedIsland,
    hw: &IslandHardwareReport,
    offline_estimate: bool,
) -> anyhow::Result<(Vec<ResolvedCacheUnit>, Vec<ResolvedCacheVolume>)> {
    let mut raw_cache_entries: Vec<(String, Option<String>, u64, u64, u64, ByBinding)> = Vec::new();
    let mut dir_to_vol: BTreeMap<String, String> = BTreeMap::new();
    for unit in isl.units.values() {
        if !unit.use_unit || unit.kind != UnitKind::CacheStorage {
            continue;
        }
        let (u_hw, _) = resolve_unit_hw(
            &isl.island_id,
            &unit.unit_id,
            hw,
            offline_estimate,
            DEFAULT_OFFLINE_DISK,
            DEFAULT_OFFLINE_DISK,
        )?;
        let eff_free = u_hw.free_bytes.min(u_hw.total_bytes);
        let max_cap = match unit.max {
            Some(max_spec) => max_spec.resolve(u_hw.total_bytes, eff_free, true),
            None => eff_free,
        };
        let spill_cap = unit.spill.resolve(u_hw.total_bytes, eff_free, true);
        let norm_dir = normalize_path_key(
            unit.cache_dir
                .as_deref()
                .expect("CacheStorage unit must have cache_dir"),
        )?;
        let vol_norm = u_hw
            .volume_id
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(|v| format!("vol:{}", v.to_ascii_lowercase()));
        if let Some(ref vk) = vol_norm
            && let Some(prev) = dir_to_vol.insert(norm_dir.clone(), vk.clone())
        {
            ensure!(
                prev == *vk,
                "island {:?}: conflicting volume_id ({prev:?} vs {vk:?}) for directory {norm_dir:?}",
                isl.island_id
            );
        }
        raw_cache_entries.push((norm_dir, vol_norm, max_cap, spill_cap, eff_free, unit.by.clone()));
    }

    let multiple_live_caches = !offline_estimate && raw_cache_entries.len() > 1;
    let any_unresolved_live_vol = multiple_live_caches
        && raw_cache_entries
            .iter()
            .any(|(norm_dir, vol_norm, _, _, _, _)| {
                vol_norm.is_none() && !dir_to_vol.contains_key(norm_dir)
            });
    let mut cache_units: Vec<ResolvedCacheUnit> = Vec::new();
    let mut cache_volumes: Vec<ResolvedCacheVolume> = Vec::new();
    let mut volume_key_to_idx: BTreeMap<String, usize> = BTreeMap::new();

    for (norm_dir, vol_norm, max_cap, spill_cap, eff_free, by) in raw_cache_entries {
        let vol_key = if any_unresolved_live_vol {
            "vol:__shared_unknown_fs__".to_string()
        } else if let Some(vk) = vol_norm {
            vk
        } else if let Some(inherited) = dir_to_vol.get(&norm_dir) {
            inherited.clone()
        } else {
            format!("dir:{norm_dir}")
        };
        let volume_idx = if let Some(&idx) = volume_key_to_idx.get(&vol_key) {
            cache_volumes[idx].live_free_bytes = cache_volumes[idx].live_free_bytes.min(eff_free);
            idx
        } else {
            let idx = cache_volumes.len();
            cache_volumes.push(ResolvedCacheVolume {
                live_free_bytes: eff_free,
            });
            volume_key_to_idx.insert(vol_key, idx);
            idx
        };
        cache_units.push(ResolvedCacheUnit {
            max_cap_bytes: max_cap,
            spill_cap_bytes: spill_cap,
            volume_idx,
            by,
        });
    }
    Ok((cache_units, cache_volumes))
}

pub(super) fn resolve_session_cache_reservation(
    spec: BudgetSpec,
    phys_ram_total_opt: Option<u64>,
    phys_ram_free_opt: Option<u64>,
    physical_ram_cap_bytes: u64,
) -> (u64, bool) {
    if spec.is_guaranteed_zero() {
        return (0, true);
    }
    let Some(phys_free) = phys_ram_free_opt else {
        return (0, false);
    };
    let phys_total = phys_ram_total_opt.unwrap_or(phys_free);
    match spec {
        BudgetSpec::Bytes(req) => {
            if req > phys_free || req > physical_ram_cap_bytes {
                (req, false)
            } else {
                (req, true)
            }
        }
        BudgetSpec::TotalPercent(_) => {
            if phys_total == 0 {
                return (0, false);
            }
            let required = spec.resolve(phys_total, phys_free, false);
            if required == 0 || required > phys_free || required > physical_ram_cap_bytes {
                (required, false)
            } else {
                (required, true)
            }
        }
        BudgetSpec::FreePercent(_) | BudgetSpec::LeaveMargin(_) => {
            if phys_total == 0 {
                return (0, false);
            }
            let resolved = spec.resolve(phys_total, phys_free, true);
            if resolved == 0 || resolved > physical_ram_cap_bytes {
                (resolved, false)
            } else {
                (resolved, true)
            }
        }
    }
}

pub(super) fn resolve_bw_bps(
    island_id: &str,
    unit_id: &str,
    u_hw: &UnitHardwareReport,
    default_bps: u64,
) -> anyhow::Result<u64> {
    if let Some(bps) = u_hw.est_bw_bps {
        ensure!(
            bps > 0,
            "island {island_id:?} unit {unit_id:?}: est_bw_bps must be > 0, got 0"
        );
        return Ok(bps);
    }
    if let Some(gbps) = u_hw.bw_gbps {
        ensure!(
            gbps.is_finite() && gbps > 0.0,
            "island {island_id:?} unit {unit_id:?}: bw_gbps must be finite and > 0.0, got {gbps}"
        );
        let bps = (gbps * 1_000_000_000.0).round();
        ensure!(
            bps.is_finite() && bps >= 1.0 && bps <= (u64::MAX as f64),
            "island {island_id:?} unit {unit_id:?}: bw_gbps {gbps} out of u64 bytes/sec range"
        );
        return Ok(bps as u64);
    }
    Ok(default_bps)
}

pub(crate) fn resolve_unit_hw(
    island_id: &str,
    unit_id: &str,
    hw: &IslandHardwareReport,
    offline_estimate: bool,
    default_total: u64,
    default_free: u64,
) -> anyhow::Result<(UnitHardwareReport, bool)> {
    if let Some(rep) = hw.units.get(unit_id) {
        ensure!(
            rep.free_bytes <= rep.total_bytes,
            "island {island_id:?} unit {unit_id:?}: free_bytes ({}) exceeds total_bytes ({})",
            rep.free_bytes,
            rep.total_bytes
        );
        return Ok((rep.clone(), true));
    }
    if offline_estimate {
        return Ok((
            UnitHardwareReport::new(default_total, default_free.min(default_total)),
            false,
        ));
    }
    bail!("island {island_id:?}: missing live hardware report for enabled unit {unit_id:?}")
}
