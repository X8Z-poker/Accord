//! Per-island compute stage collection and final [`ResolvedStageSpec`] assembly.
//!
//! - **Inputs**: [`NormalizedCluster`], [`NormalizedIsland`], [`IslandHardwareReport`], resolved
//!   RAM/cache units, and physical island RAM ceiling.
//! - **Outputs**: Validated [`RawStage`] entries (VRAM and UMA/CPU-RAM stages) and deterministic
//!   sorted `Vec<ResolvedStageSpec>` entries bound to eligible RAM and cache units.
//! - **Invariants**: Rejects duplicate compute stage IDs and conflicting device IDs, preserves
//!   exact-bound-before-`auto` RAM/cache priority, and sorts Leader stage first.

use super::units::{resolve_bw_bps, resolve_unit_hw};
use super::{
    DEFAULT_DISCRETE_BW_BPS, DEFAULT_HOST_RAM_BW_BPS, DEFAULT_OFFLINE_VRAM, DEFAULT_UMA_BW_BPS,
    ResolvedCacheUnit, ResolvedCacheVolume, ResolvedRamUnit, ResolvedStageSpec,
};
use crate::budget_resolve::{
    ResolvedIslandBudget, has_separate_uma_unit, infer_vram_backing, is_ios_metal_unit,
};
use crate::device_id::resolve_device_id;
use crate::types::{ComputeBacking, IslandHardwareReport, UnitHardwareReport};
use accord_config::{ByBinding, NormalizedCluster, NormalizedIsland, UnitKind};
use anyhow::ensure;
use std::collections::BTreeSet;

pub(super) struct RawStage {
    pub compute_id: String,
    pub device_id: Option<String>,
    pub adapter_id: Option<String>,
    pub backend: Option<String>,
    pub device_index: usize,
    pub backing: ComputeBacking,
    pub has_vram_unit: bool,
    pub file_backed_vram: bool,
    pub vram_cap: u64,
    pub est_bw_bps: u64,
}

pub(super) fn collect_raw_stages(
    isl: &NormalizedIsland,
    hw: &IslandHardwareReport,
    resolved_budget: &ResolvedIslandBudget,
    sys_ram_unit_totals: &[(u64, u64)],
    offline_estimate: bool,
) -> anyhow::Result<Vec<RawStage>> {
    let has_separate_uma = has_separate_uma_unit(isl);

    let mut seen_compute_ids: BTreeSet<String> = BTreeSet::new();
    let mut raw_stages: Vec<RawStage> = Vec::new();
    let mut seen_device_ids: BTreeSet<String> = BTreeSet::new();

    for unit in isl.units.values() {
        if !unit.use_unit {
            continue;
        }
        if let UnitKind::Vram { ref compute_id } = unit.kind {
            let (u_hw, _) = resolve_unit_hw(
                &isl.island_id,
                &unit.unit_id,
                hw,
                offline_estimate,
                DEFAULT_OFFLINE_VRAM,
                DEFAULT_OFFLINE_VRAM,
            )?;
            let backing = infer_vram_backing(compute_id, &u_hw, hw, has_separate_uma);
            let dev_id = resolve_device_id(
                &isl.island_id,
                compute_id,
                backing,
                &u_hw,
                hw,
                offline_estimate,
                &mut seen_device_ids,
            )?;
            let is_ios_metal = is_ios_metal_unit(hw, backing, compute_id, &u_hw);
            let vram_cap = resolved_budget
                .vram
                .get(compute_id)
                .map_or(0, |p| p.effective_cap_bytes);
            let default_bw = match backing {
                ComputeBacking::DiscreteVram => DEFAULT_DISCRETE_BW_BPS,
                ComputeBacking::UmaUnified => DEFAULT_UMA_BW_BPS,
                ComputeBacking::CpuRam => DEFAULT_HOST_RAM_BW_BPS,
            };
            let est_bw_bps = resolve_bw_bps(&isl.island_id, &unit.unit_id, &u_hw, default_bw)?;
            let device_index = u_hw
                .device_index
                .unwrap_or_else(|| default_device_index_from_compute_id(compute_id));
            ensure!(
                seen_compute_ids.insert(compute_id.clone()),
                "island {:?}: duplicate compute stage id {compute_id:?}",
                isl.island_id
            );
            raw_stages.push(RawStage {
                compute_id: compute_id.clone(),
                device_id: dev_id,
                adapter_id: u_hw.adapter_id.clone(),
                backend: u_hw.backend.clone(),
                device_index,
                backing,
                has_vram_unit: true,
                file_backed_vram: is_ios_metal,
                vram_cap,
                est_bw_bps,
            });
        }
    }

    for (idx, unit) in isl
        .units
        .values()
        .filter(|u| u.use_unit && u.kind == UnitKind::SysRam)
        .enumerate()
    {
        if let Some(cid) = unit.by.target_compute_id()
            && unit.by.is_uma_compute()
            && !seen_compute_ids.contains(cid)
        {
            let backing = match unit.by {
                ByBinding::Cpu => ComputeBacking::CpuRam,
                _ => ComputeBacking::UmaUnified,
            };
            let (total_b, free_b) = sys_ram_unit_totals[idx];
            let u_hw = hw.units.get(&unit.unit_id);
            let default_bw = match backing {
                ComputeBacking::CpuRam => DEFAULT_HOST_RAM_BW_BPS,
                _ => DEFAULT_UMA_BW_BPS,
            };
            let est_bw_bps = match u_hw {
                Some(h) => resolve_bw_bps(&isl.island_id, &unit.unit_id, h, default_bw)?,
                None => default_bw,
            };
            let synth_hw = UnitHardwareReport {
                total_bytes: total_b,
                free_bytes: free_b,
                device_id: u_hw.and_then(|h| h.device_id.clone()),
                bw_gbps: None,
                est_bw_bps: Some(est_bw_bps),
                adapter_id: u_hw.and_then(|h| h.adapter_id.clone()),
                backend: u_hw.and_then(|h| h.backend.clone()),
                device_index: u_hw.and_then(|h| h.device_index),
                volume_id: None,
                backing: Some(backing),
            };
            let dev_id = resolve_device_id(
                &isl.island_id,
                cid,
                backing,
                &synth_hw,
                hw,
                offline_estimate,
                &mut seen_device_ids,
            )?;
            let device_index = synth_hw
                .device_index
                .unwrap_or_else(|| default_device_index_from_compute_id(cid));
            ensure!(
                seen_compute_ids.insert(cid.to_string()),
                "island {:?}: duplicate RAM compute stage id {cid:?}",
                isl.island_id
            );
            raw_stages.push(RawStage {
                compute_id: cid.to_string(),
                device_id: dev_id,
                adapter_id: synth_hw.adapter_id,
                backend: synth_hw.backend,
                device_index,
                backing,
                has_vram_unit: false,
                file_backed_vram: false,
                vram_cap: 0,
                est_bw_bps,
            });
        }
    }

    ensure!(
        !raw_stages.is_empty(),
        "island {:?} resolved 0 compute stages",
        isl.island_id
    );

    Ok(raw_stages)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn build_resolved_stages(
    cluster: &NormalizedCluster,
    isl: &NormalizedIsland,
    is_leader_island: bool,
    raw_stages: Vec<RawStage>,
    ram_units: &[ResolvedRamUnit],
    cache_units: &[ResolvedCacheUnit],
    cache_volumes: &[ResolvedCacheVolume],
    physical_ram_cap_bytes: u64,
    max_mmap_file_bytes: Option<u64>,
) -> Vec<ResolvedStageSpec> {
    let mut stages = Vec::with_capacity(raw_stages.len());
    for rs in raw_stages {
        let is_leader = is_leader_island && rs.compute_id == cluster.leader_compute_id;
        let mut eligible_ram_units = Vec::new();
        for (idx, ru) in ram_units.iter().enumerate() {
            if matches_compute_exact(&ru.by, &rs.compute_id) {
                eligible_ram_units.push(idx);
            }
        }
        for (idx, ru) in ram_units.iter().enumerate() {
            if ru.by == ByBinding::Auto {
                eligible_ram_units.push(idx);
            }
        }
        let bound_ram_cap = eligible_ram_units
            .iter()
            .fold(0u64, |acc, &idx| acc.saturating_add(ram_units[idx].cap_bytes))
            .min(physical_ram_cap_bytes);
        let ram_bw_bps = eligible_ram_units
            .first()
            .map(|&idx| ram_units[idx].bw_bps)
            .unwrap_or(DEFAULT_HOST_RAM_BW_BPS);

        let cache_match = cache_units
            .iter()
            .enumerate()
            .find(|(_, cu)| matches_compute_exact(&cu.by, &rs.compute_id))
            .or_else(|| {
                cache_units
                    .iter()
                    .enumerate()
                    .find(|(_, cu)| cu.by == ByBinding::Auto)
            });
        let (cache_unit_idx, cache_cap_bytes, cache_spill_cap_bytes) = match cache_match {
            Some((idx, cu)) => {
                let eff_cap = cu
                    .max_cap_bytes
                    .min(cache_volumes[cu.volume_idx].live_free_bytes);
                let eff_spill = cu.spill_cap_bytes.min(eff_cap);
                (Some(idx), Some(eff_cap), eff_spill)
            }
            None => (None, None, 0),
        };

        stages.push(ResolvedStageSpec {
            stage_id: format!("{}.{}", isl.island_id, rs.compute_id),
            island_id: isl.island_id.clone(),
            compute_id: rs.compute_id,
            address: isl.address.clone(),
            is_leader,
            backing: rs.backing,
            tier: isl.tier,
            device_id: rs.device_id,
            adapter_id: rs.adapter_id,
            backend: rs.backend,
            device_index: rs.device_index,
            vram_cap_bytes: rs.vram_cap,
            has_vram_unit: rs.has_vram_unit,
            file_backed_vram: rs.file_backed_vram,
            eligible_ram_units,
            bound_ram_cap_bytes: bound_ram_cap,
            cache_unit_idx,
            cache_cap_bytes,
            cache_spill_cap_bytes,
            max_mmap_file_bytes,
            est_bw_bps: rs.est_bw_bps,
            ram_bw_bps,
        });
    }

    stages.sort_by(|a, b| {
        b.is_leader
            .cmp(&a.is_leader)
            .then_with(|| a.compute_id.cmp(&b.compute_id))
    });

    stages
}

fn default_device_index_from_compute_id(compute_id: &str) -> usize {
    compute_id
        .strip_prefix("gpu")
        .and_then(|s| s.parse::<usize>().ok())
        .and_then(|n| n.checked_sub(1))
        .unwrap_or(0)
}

fn matches_compute_exact(by: &ByBinding, compute_id: &str) -> bool {
    match by {
        ByBinding::Auto | ByBinding::None => false,
        ByBinding::Named(s) => s == compute_id,
        ByBinding::Igpu => compute_id == "igpu",
        ByBinding::Metal => compute_id == "metal",
        ByBinding::Cpu => compute_id == "cpu",
    }
}
