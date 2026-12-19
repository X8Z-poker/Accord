//! Explicit manual stage layer-range planning (`layers = "0..38"` / `--stage-layers`).
//!
//! When explicit layer ranges are supplied either via CLI `--stage-layers` or per-unit `layers`
//! entries in `.accord`, Accord bypasses the experimental automatic DP planner and builds
//! deterministic `StageAssignment` entries directly.

use accord_config::{
    ByBinding, IslandRole, NormalizedCluster, NormalizedUnit, UnitKind, format_bytes_human,
    parse_layer_range,
};
use accord_gguf::ModelSummary;
use accord_planner::{
    ComputeBacking, FourPoolUsage, IslandHardwareReport, IslandPoolSummary, MemoryBudgetOverrides,
    ResolvedIslandBudget, StageAssignment, StagePlan, StageRole, UnitHardwareReport,
    resolve_island_budget,
};
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// One explicit `<island>.<compute_id>=<start>..<end>` layer range pin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ManualLayerPin {
    pub island_id: String,
    pub compute_id: String,
    pub first_layer: usize,
    pub end_layer: usize,
}

/// Parse CLI `--stage-layers` specs like `"host_main.gpu1=0..38,worker_3.igpu=38..48"`.
pub(crate) fn parse_cli_stage_layers(raw_list: &[String]) -> Result<Vec<ManualLayerPin>> {
    let mut pins = Vec::new();
    for raw in raw_list {
        for part in raw.split(',') {
            let entry = part.trim();
            if entry.is_empty() { continue; }
            let Some((target, range_str)) = entry.split_once('=') else {
                bail!("invalid --stage-layers entry {entry:?} (expected `<island>.<compute>=<start>..<end>`, e.g. `host_main.gpu1=0..38`)");
            };
            let Some((island_id, compute_id)) = target.trim().split_once('.') else {
                bail!("invalid --stage-layers target {target:?} (expected `<island>.<compute>`, e.g. `host_main.gpu1`)");
            };
            let (island_id, compute_id) = (island_id.trim(), compute_id.trim());
            ensure!(!island_id.is_empty() && !compute_id.is_empty(), "empty target in {entry:?}");
            let (first_layer, end_layer) = parse_layer_range(range_str)?;
            pins.push(ManualLayerPin {
                island_id: island_id.to_string(),
                compute_id: compute_id.to_string(),
                first_layer,
                end_layer,
            });
        }
    }
    Ok(pins)
}

/// Extract explicit `layers = "start..end"` pins declared on enabled compute units in `.accord`.
pub(crate) fn extract_config_layer_pins(norm: &NormalizedCluster) -> Result<Vec<ManualLayerPin>> {
    let mut pins = Vec::new();
    for (island_id, isl) in &norm.islands {
        if !isl.enabled || isl.role == IslandRole::Expert { continue; }
        for unit in isl.units.values() {
            if !unit.use_unit { continue; }
            let Some((first_layer, end_layer)) = unit.layers else { continue; };
            let compute_id = match &unit.kind {
                UnitKind::Vram { compute_id } => compute_id.clone(),
                UnitKind::SysRam => unit.by.target_compute_id().map(str::to_string).ok_or_else(|| {
                    anyhow::anyhow!("island {island_id:?} unit {:?}: `layers` on sys_ram requires explicit `by = \"igpu\" | \"metal\" | \"cpu\" | \"<gpu>\"`", unit.unit_id)
                })?,
                _ => bail!("island {island_id:?} unit {:?}: `layers` is only valid on compute VRAM or UMA sys_ram units", unit.unit_id),
            };
            pins.push(ManualLayerPin { island_id: island_id.clone(), compute_id, first_layer, end_layer });
        }
    }
    Ok(pins)
}

fn find_compute_unit_and_hw<'a>(
    isl: &'a accord_config::NormalizedIsland,
    hw: &'a IslandHardwareReport,
    compute_id: &str,
    is_uma: bool,
) -> (Option<&'a NormalizedUnit>, Option<&'a UnitHardwareReport>) {
    if !is_uma {
        for (uid, u) in &isl.units {
            if u.use_unit && matches!(&u.kind, UnitKind::Vram { compute_id: cid } if cid == compute_id) {
                return (Some(u), hw.units.get(uid));
            }
        }
    }
    for (uid, u) in &isl.units {
        if u.use_unit && u.kind == UnitKind::SysRam && u.by.target_compute_id() == Some(compute_id) {
            return (Some(u), hw.units.get(uid));
        }
    }
    (isl.units.get("sys_ram").filter(|u| u.use_unit), hw.units.get("sys_ram"))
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

/// Runtime KV cache, compute scratch, snapshot, and external drafter overhead accounted into
/// manual stage plans so `disk_spill` reflects real resident memory rather than weights alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ManualFootprintOverhead {
    pub per_visit_kv_bytes: u64,
    pub device_base_scratch_bytes: u64,
    pub per_layer_snapshot_bytes: u64,
    pub external_drafter_bytes: u64,
}

fn compute_stage_overhead_bytes(
    summary: &ModelSummary,
    first_layer: usize,
    end_layer: usize,
    backing: ComputeBacking,
    owns_output: bool,
    overhead: ManualFootprintOverhead,
) -> (u64, u64) {
    let stage_layers = (end_layer.saturating_sub(first_layer)) as u64;
    let total_visits: u64 = (first_layer..end_layer)
        .map(|il| match summary.loop_range {
            Some((ls, le)) if il >= ls && il < le => summary.loop_visits.max(1) as u64,
            _ => 1,
        })
        .sum();
    let kv = overhead.per_visit_kv_bytes.saturating_mul(total_visits);
    let base = if backing == ComputeBacking::CpuRam {
        overhead.device_base_scratch_bytes.div_ceil(4)
    } else {
        overhead.device_base_scratch_bytes
    };
    let scratch = base.saturating_add(overhead.per_layer_snapshot_bytes.saturating_mul(stage_layers));
    let drafter = if owns_output { overhead.external_drafter_bytes } else { 0 };
    (kv.saturating_add(scratch).saturating_add(drafter), drafter)
}

/// Apply runtime KV/scratch/drafter overhead onto a weight-only manual plan after coalescing so
/// `stage_uses_disk_spill` and launch metadata include non-weight memory.
pub(crate) fn apply_overhead_to_manual_stages(
    coalesced: &mut [crate::stage_coalesce::CoalescedStageLaunch],
    effective: &mut [StageAssignment],
    plan: &mut StagePlan,
    summary: &ModelSummary,
    overhead: ManualFootprintOverhead,
    head_output: bool,
) {
    let total = plan.stages.len();
    for (idx, st) in plan.stages.iter_mut().enumerate() {
        let owns_output = if head_output { idx == 0 } else { idx + 1 == total };
        let (extra, drafter) = compute_stage_overhead_bytes(
            summary, st.first_layer, st.end_layer, st.backing, owns_output, overhead,
        );
        add_overhead_to_stage(st, extra, drafter);
    }
    let mut flat = 0usize;
    for (ci, cs) in coalesced.iter_mut().enumerate() {
        let (mut vu, mut ru, mut ds, mut ed) = (0u64, 0u64, 0u64, 0u64);
        for part in &mut cs.constituent_stages {
            if let Some(src) = plan.stages.get(flat) {
                part.vram_used_bytes = src.vram_used_bytes;
                part.ram_used_bytes = src.ram_used_bytes;
                part.pools.disk_spill_bytes = src.pools.disk_spill_bytes;
                part.pools.external_drafter_bytes = src.pools.external_drafter_bytes;
            }
            vu = vu.saturating_add(part.vram_used_bytes);
            ru = ru.saturating_add(part.ram_used_bytes);
            ds = ds.saturating_add(part.pools.disk_spill_bytes);
            ed = ed.saturating_add(part.pools.external_drafter_bytes);
            flat += 1;
        }
        cs.stage.vram_used_bytes = vu;
        cs.stage.ram_used_bytes = ru;
        cs.stage.pools.disk_spill_bytes = ds;
        cs.stage.pools.external_drafter_bytes = ed;
        if let Some(eff) = effective.get_mut(ci) {
            *eff = cs.stage.clone();
        }
    }
}

fn add_overhead_to_stage(st: &mut StageAssignment, extra: u64, drafter: u64) {
    let total = st.vram_used_bytes.saturating_add(st.ram_used_bytes).saturating_add(extra);
    if st.vram_cap_bytes == 0 && st.vram_used_bytes == 0 {
        st.ram_used_bytes = total;
    } else {
        st.vram_used_bytes = total.min(st.vram_cap_bytes);
        st.ram_used_bytes = total.saturating_sub(st.vram_cap_bytes);
    }
    st.pools.external_drafter_bytes = drafter;
    st.pools.disk_spill_bytes = st.ram_used_bytes.saturating_sub(st.ram_cap_bytes);
}

fn resolve_manual_island_budget(
    isl: &accord_config::NormalizedIsland,
    hw: &IslandHardwareReport,
    overrides: &MemoryBudgetOverrides,
    ram_total: u64,
    ram_free: u64,
) -> Result<ResolvedIslandBudget> {
    let missing = |u: &NormalizedUnit| u.use_unit && !hw.units.contains_key(&u.unit_id) && matches!(u.kind, UnitKind::SysRam | UnitKind::Vram { .. });
    if !isl.units.values().any(missing) {
        return resolve_island_budget(isl, hw, overrides, false);
    }
    let mut filled = hw.clone();
    for u in isl.units.values().filter(|u| missing(u)) {
        let rep = if u.kind == UnitKind::SysRam { UnitHardwareReport::new(ram_total, ram_free.min(ram_total)) } else { UnitHardwareReport::new(0, 0) };
        filled.units.insert(u.unit_id.clone(), rep);
    }
    resolve_island_budget(isl, &filled, overrides, false)
}

fn resolve_manual_ram_caps(
    isl: &accord_config::NormalizedIsland,
    resolved: &ResolvedIslandBudget,
    compute_id: &str,
) -> (u64, u64, BTreeMap<String, u64>) {
    let phys_cap = resolved.physical_ram_cap_bytes;
    let unit_caps = resolved.sys_ram.iter().map(|(id, p)| (id.clone(), p.effective_cap_bytes)).collect();
    let stage_ram_cap = isl.units.values()
        .filter(|u| u.use_unit && u.kind == UnitKind::SysRam && (matches_compute_exact(&u.by, compute_id) || u.by == ByBinding::Auto))
        .filter_map(|u| resolved.sys_ram.get(&u.unit_id).map(|p| p.effective_cap_bytes))
        .fold(0u64, u64::saturating_add)
        .min(phys_cap);
    (stage_ram_cap, phys_cap, unit_caps)
}

/// Build a deterministic [`StagePlan`] from explicit manual layer pins, bypassing the DP planner.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn build_manual_cluster_plan(
    summary: &ModelSummary,
    norm: &NormalizedCluster,
    hw_map: &BTreeMap<String, IslandHardwareReport>,
    pins: Vec<ManualLayerPin>,
) -> Result<StagePlan> {
    build_manual_cluster_plan_with_output_owner(summary, norm, hw_map, pins, false)
}

/// Build a deterministic [`StagePlan`] from explicit manual layer pins with explicit
/// `output_at_head` accounting (`true` charges `output_head_bytes` to Stage 0 instead of Stage N-1).
pub(crate) fn build_manual_cluster_plan_with_output_owner(
    summary: &ModelSummary,
    norm: &NormalizedCluster,
    hw_map: &BTreeMap<String, IslandHardwareReport>,
    pins: Vec<ManualLayerPin>,
    output_at_head: bool,
) -> Result<StagePlan> {
    build_manual_cluster_plan_with_overhead(
        summary, norm, hw_map, pins, output_at_head, ManualFootprintOverhead::default(),
    )
}

/// Build a deterministic [`StagePlan`] from explicit manual layer pins including runtime KV,
/// compute scratch, and external drafter overhead in each stage's resident footprint.
pub(crate) fn build_manual_cluster_plan_with_overhead(
    summary: &ModelSummary,
    norm: &NormalizedCluster,
    hw_map: &BTreeMap<String, IslandHardwareReport>,
    pins: Vec<ManualLayerPin>,
    output_at_head: bool,
    overhead: ManualFootprintOverhead,
) -> Result<StagePlan> {
    build_manual_cluster_plan_with_budgets(
        summary, norm, hw_map, pins, output_at_head, overhead, &BTreeMap::new(),
    )
}

/// Build a deterministic [`StagePlan`] from explicit manual layer pins with per-island
/// [`MemoryBudgetOverrides`] applied through [`accord_planner::resolve_island_budget`].
pub(crate) fn build_manual_cluster_plan_with_budgets(
    summary: &ModelSummary,
    norm: &NormalizedCluster,
    hw_map: &BTreeMap<String, IslandHardwareReport>,
    mut pins: Vec<ManualLayerPin>,
    output_at_head: bool,
    overhead: ManualFootprintOverhead,
    budget_overrides: &BTreeMap<String, MemoryBudgetOverrides>,
) -> Result<StagePlan> {
    ensure!(!pins.is_empty(), "manual layer plan requires at least one layer range");
    pins.sort_by_key(|p| (p.first_layer, p.end_layer));
    let total_layers = summary.n_layers;
    let mut cursor = 0usize;
    let mut seen_targets = BTreeSet::new();
    for pin in &pins {
        ensure!(
            pin.first_layer == cursor,
            "manual layer ranges must contiguously cover 0..{total_layers} with no gaps or overlaps (expected start {cursor}, got {}..{} on {}.{})",
            pin.first_layer, pin.end_layer, pin.island_id, pin.compute_id
        );
        ensure!(
            pin.end_layer <= total_layers,
            "manual layer range {}..{} on {}.{} exceeds model n_layers ({total_layers})",
            pin.first_layer, pin.end_layer, pin.island_id, pin.compute_id
        );
        let key = format!("{}.{}", pin.island_id, pin.compute_id);
        ensure!(seen_targets.insert(key.clone()), "duplicate manual layer assignment for compute unit {key:?}");
        cursor = pin.end_layer;
    }
    ensure!(cursor == total_layers, "manual layer ranges end at {cursor}, expected complete coverage 0..{total_layers}");
    ensure!(
        pins[0].island_id == norm.leader_island && pins[0].compute_id == norm.leader_compute_id,
        "layer 0..{} must be assigned to cluster leader {}.{} (got {}.{})",
        pins[0].end_layer, norm.leader_island, norm.leader_compute_id, pins[0].island_id, pins[0].compute_id
    );

    let mut stages = Vec::with_capacity(pins.len());
    let mut island_pools: BTreeMap<String, IslandPoolSummary> = BTreeMap::new();
    let mut island_stage_counts: BTreeMap<String, u32> = BTreeMap::new();
    let mut resolved_budgets: BTreeMap<String, ResolvedIslandBudget> = BTreeMap::new();
    let default_ov = MemoryBudgetOverrides::default();

    for (idx, pin) in pins.iter().enumerate() {
        let isl = norm.islands.get(&pin.island_id).with_context(|| format!("manual stage references unknown island {:?}", pin.island_id))?;
        ensure!(isl.enabled, "manual stage references disabled island {:?}", pin.island_id);
        ensure!(isl.role != IslandRole::Expert, "manual stage references island {:?} which has role = \"expert\" (cannot host pipeline stages)", pin.island_id);
        let hw = hw_map.get(&pin.island_id).with_context(|| format!("missing hardware probe for manual stage island {:?}", pin.island_id))?;
        let count_entry = island_stage_counts.entry(pin.island_id.clone()).or_insert(0);
        *count_entry = count_entry.saturating_add(1);
        if let Some(max_stages) = hw.max_active_stages {
            ensure!(*count_entry <= max_stages, "manual stage plan assigns {} stage(s) to island {:?}, exceeding max_active_stages ({max_stages})", *count_entry, pin.island_id);
        }
        let has_vram_unit = isl.units.values().any(|u| u.use_unit && matches!(&u.kind, UnitKind::Vram { compute_id } if compute_id == &pin.compute_id));
        let ram_only_compute = !has_vram_unit && isl.units.values().any(|u| {
            u.use_unit && u.kind == UnitKind::SysRam && u.by.is_uma_compute() && u.by.target_compute_id() == Some(pin.compute_id.as_str())
        });
        let has_separate_uma = isl.units.values().any(|u| u.use_unit && match &u.kind {
            UnitKind::Vram { compute_id } => compute_id == "igpu" || compute_id == "metal",
            UnitKind::SysRam => matches!(u.by, ByBinding::Igpu | ByBinding::Metal),
            _ => false,
        });
        let (_, unit_hw) = find_compute_unit_and_hw(isl, hw, &pin.compute_id, ram_only_compute);
        let backing = unit_hw.and_then(|u| u.backing).unwrap_or_else(|| {
            if ram_only_compute && pin.compute_id.eq_ignore_ascii_case("cpu") {
                ComputeBacking::CpuRam
            } else if ram_only_compute || pin.compute_id == "igpu" || pin.compute_id == "metal" || (hw.is_uma && !has_separate_uma) {
                ComputeBacking::UmaUnified
            } else {
                ComputeBacking::DiscreteVram
            }
        });
        let is_uma = backing == ComputeBacking::UmaUnified;
        let layer_bytes: u64 = summary.layers[pin.first_layer..pin.end_layer].iter().map(|l| l.total_bytes()).sum();
        let (is_head, is_tail) = (idx == 0, idx + 1 == pins.len());
        let owns_output = if output_at_head { is_head } else { is_tail };
        let mut slice_bytes = layer_bytes;
        if is_head {
            slice_bytes = slice_bytes.saturating_add(summary.effective_embed_bytes()).saturating_add(summary.dictionary_table_bytes);
        }
        if owns_output {
            slice_bytes = slice_bytes.saturating_add(summary.effective_tail_output_bytes(is_head));
        }
        let (overhead_bytes, ext_drafter) = compute_stage_overhead_bytes(summary, pin.first_layer, pin.end_layer, backing, owns_output, overhead);
        let total_mem = slice_bytes.saturating_add(overhead_bytes);
        let ram_total = hw.shared_ram_total_bytes.or_else(|| hw.units.get("sys_ram").map(|u| u.total_bytes)).unwrap_or(0);
        let ram_free = hw.shared_ram_free_bytes.or_else(|| hw.units.get("sys_ram").map(|u| u.free_bytes)).unwrap_or(0);
        if !resolved_budgets.contains_key(&pin.island_id) {
            let ov = budget_overrides.get(&pin.island_id).unwrap_or(&default_ov);
            let rb = resolve_manual_island_budget(isl, hw, ov, ram_total, ram_free)?;
            resolved_budgets.insert(pin.island_id.clone(), rb);
        }
        let resolved_budget = &resolved_budgets[&pin.island_id];
        let vram_cap = if ram_only_compute {
            0
        } else {
            resolved_budget.vram.get(&pin.compute_id).map_or(0, |p| p.effective_cap_bytes)
        };
        let (ram_cap, phys_ram_cap, ram_unit_caps) =
            resolve_manual_ram_caps(isl, resolved_budget, &pin.compute_id);
        let (vram_used, ram_used) = if ram_only_compute {
            (0, total_mem)
        } else {
            (total_mem.min(vram_cap), total_mem.saturating_sub(vram_cap))
        };
        let role = if idx == 0 { StageRole::Leader } else { StageRole::Worker };
        let est_bw = unit_hw.and_then(|u| u.est_bw_bps.or_else(|| u.bw_gbps.map(|g| (g * 1e9) as u64))).unwrap_or(0);
        stages.push(StageAssignment {
            stage_id: format!("{}.{}", pin.island_id, pin.compute_id),
            island_id: pin.island_id.clone(),
            compute_id: pin.compute_id.clone(),
            address: isl.address.clone(),
            role,
            backing,
            tier: isl.tier,
            is_uma,
            device_id: unit_hw.and_then(|u| u.device_id.clone()).or_else(|| hw.compute_devices.get(&pin.compute_id).cloned()),
            adapter_id: unit_hw.and_then(|u| u.adapter_id.clone()),
            backend: unit_hw.and_then(|u| u.backend.clone()),
            device_index: unit_hw.and_then(|u| u.device_index).unwrap_or(0),
            est_bw_bps: est_bw,
            first_layer: pin.first_layer,
            end_layer: pin.end_layer,
            pools: FourPoolUsage {
                external_drafter_bytes: ext_drafter,
                persistent_cache_bytes: slice_bytes,
                disk_spill_bytes: ram_used.saturating_sub(ram_cap),
                ..FourPoolUsage::default()
            },
            vram_used_bytes: vram_used,
            ram_used_bytes: ram_used,
            vram_cap_bytes: vram_cap,
            ram_cap_bytes: ram_cap,
            cache_cap_bytes: None,
            compute_work: 0,
        });
        island_pools
            .entry(pin.island_id.clone())
            .and_modify(|pool| {
                pool.is_uma |= is_uma;
                pool.physical_ram_peak_bytes = pool.physical_ram_peak_bytes.saturating_add(ram_used);
            })
            .or_insert_with(|| IslandPoolSummary {
                island_id: pin.island_id.clone(),
                is_uma,
                physical_ram_peak_bytes: ram_used,
                physical_ram_cap_bytes: phys_ram_cap,
                session_cache_reserved_bytes: norm.session_cache_ram.resolve(ram_total, ram_free, true).min(phys_ram_cap),
                ram_unit_caps_bytes: ram_unit_caps,
            });
    }

    let active_max_tier = stages.iter().map(|s| s.tier).max().unwrap_or(1);
    let stage_count = stages.len();
    Ok(StagePlan {
        arch: summary.arch.clone(),
        total_layers,
        loop_range: summary.loop_range,
        loop_visits: summary.loop_visits,
        active_max_tier,
        stages,
        island_pools,
        bypassed_stages: Vec::new(),
        bypassed_islands: Vec::new(),
        output_at_head: output_at_head && stage_count >= 2,
    })
}

/// Return non-fatal warnings for manual stages whose estimated weight footprint exceeds
/// configured VRAM + RAM budgets (storage spill / OOM notice without blocking launch).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn manual_budget_warnings(plan: &StagePlan) -> Vec<String> {
    manual_budget_warnings_with_hw(plan, &BTreeMap::new())
}

/// Return non-fatal warnings for manual stages whose estimated weight footprint exceeds
/// configured VRAM + RAM budgets OR exceeds a platform's `max_mmap_file_bytes` ceiling
/// (e.g. `5 GiB` default on iOS/iPadOS without extended virtual addressing).
pub(crate) fn manual_budget_warnings_with_hw(
    plan: &StagePlan,
    hw_map: &BTreeMap<String, IslandHardwareReport>,
) -> Vec<String> {
    let mut warnings = Vec::new();
    for st in &plan.stages {
        if st.ram_used_bytes > st.ram_cap_bytes {
            warnings.push(format!(
                "warning: manual stage '{}' estimated RAM {} exceeds configured RAM budget {} (VRAM cap {}); excess weights will rely on storage spill or may OOM if the engine cannot spill.",
                st.stage_id, format_bytes_human(st.ram_used_bytes), format_bytes_human(st.ram_cap_bytes), format_bytes_human(st.vram_cap_bytes),
            ));
        }
        let slice_est = if st.pools.persistent_cache_bytes > 0 { st.pools.persistent_cache_bytes } else { st.vram_used_bytes.saturating_add(st.ram_used_bytes) };
        if let Some(hw) = hw_map.get(&st.island_id)
            && let Some(max_mmap) = hw.effective_max_mmap_file_bytes()
            && slice_est > max_mmap
        {
            warnings.push(format!(
                "warning: manual stage '{}' estimated slice {} exceeds platform mmap ceiling {} (reduce assigned layers on '{}' or enable extended virtual addressing to avoid mmap/Jetsam failure).",
                st.stage_id, format_bytes_human(slice_est), format_bytes_human(max_mmap), st.island_id,
            ));
        }
    }
    warnings
}

/// Emit any non-fatal manual stage budget / mmap warnings to stderr.
pub(crate) fn emit_manual_budget_warnings_with_hw(
    plan: &StagePlan,
    hw_map: &BTreeMap<String, IslandHardwareReport>,
) {
    for warn in manual_budget_warnings_with_hw(plan, hw_map) {
        eprintln!("{warn}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cli_stage_layers_and_rejects_malformed_specs() {
        let pins = parse_cli_stage_layers(&[
            "host_main.gpu1=0..38,worker_3.igpu=38..48".to_string(),
        ])
        .unwrap();
        assert_eq!(pins.len(), 2);
        assert_eq!(pins[0].island_id, "host_main");
        assert_eq!(pins[0].compute_id, "gpu1");
        assert_eq!((pins[0].first_layer, pins[0].end_layer), (0, 38));
        assert_eq!(pins[1].island_id, "worker_3");
        assert_eq!(pins[1].compute_id, "igpu");
        assert_eq!((pins[1].first_layer, pins[1].end_layer), (38, 48));

        assert!(parse_cli_stage_layers(&["host_main=0..38".to_string()]).is_err());
        assert!(parse_cli_stage_layers(&["host_main.gpu1=38..38".to_string()]).is_err());
        assert!(parse_cli_stage_layers(&["host_main.gpu1=40..38".to_string()]).is_err());
    }

    #[test]
    fn manual_plan_resolves_accord_unit_budgets_for_vram_ram_and_memory_cap_bytes() {
        use crate::auto_up_prep::resolve_stage_launch_binding;
        use accord_config::ClusterConfig;
        use accord_gguf::LayerFootprint;

        const GIB: u64 = 1024 * 1024 * 1024;
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "10GiB", layers = "0..3" }
        sys_ram   = { use = true, budget = "free:50%", by = "gpu1" }
        [islands.edge_uma]
        address = "192.0.2.11:30550"
        [islands.edge_uma.units]
        sys_ram = { use = true, budget = "9GiB", by = "igpu", layers = "3..4" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let mut pc_units = BTreeMap::new();
        pc_units.insert(
            "gpu1_vram".to_string(),
            UnitHardwareReport::new(16 * GIB, 14 * GIB)
                .with_adapter("cuda:0", "cuda", 0)
                .with_backing(ComputeBacking::DiscreteVram),
        );
        pc_units.insert(
            "sys_ram".to_string(),
            UnitHardwareReport::new(64 * GIB, 40 * GIB),
        );
        let mut edge_units = BTreeMap::new();
        edge_units.insert(
            "sys_ram".to_string(),
            UnitHardwareReport::new(32 * GIB, 24 * GIB)
                .with_adapter("vulkan:0", "vulkan", 0)
                .with_backing(ComputeBacking::UmaUnified),
        );
        let hw_map = BTreeMap::from([
            (
                "pc".to_string(),
                IslandHardwareReport {
                    units: pc_units,
                    compute_devices: BTreeMap::new(),
                    is_uma: false,
                    os: None,
                    shared_ram_total_bytes: Some(64 * GIB),
                    shared_ram_free_bytes: Some(40 * GIB),
                    max_active_stages: None,
                    ..Default::default()
                },
            ),
            (
                "edge_uma".to_string(),
                IslandHardwareReport {
                    units: edge_units,
                    compute_devices: BTreeMap::new(),
                    is_uma: true,
                    os: None,
                    shared_ram_total_bytes: Some(32 * GIB),
                    shared_ram_free_bytes: Some(24 * GIB),
                    max_active_stages: Some(1),
                    ..Default::default()
                },
            ),
        ]);
        let model = ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 4,
            head_and_embed_bytes: GIB,
            embed_bytes: 0,
            output_head_bytes: 0,
            tied_word_embeddings: false,
            dictionary_table_bytes: 0,
            layers: (0..4)
                .map(|i| LayerFootprint {
                    layer: i,
                    dense_bytes: 2 * GIB,
                    routed_expert_bytes: 0,
                })
                .collect(),
            shard_paths: vec![],
            hidden_dim: 4096,
            hc_n: 1,
            loop_range: None,
            loop_visits: 1,
            has_qsa_indexer: false,
            has_mtp_nextn: false,
            max_ple_layer: None,
            shard_digests: vec![],
            ..Default::default()
        };
        let pins = extract_config_layer_pins(&norm).unwrap();
        let plan = build_manual_cluster_plan(&model, &norm, &hw_map, pins).unwrap();
        assert_eq!(plan.stages.len(), 2);

        // Discrete GPU stage: VRAM budget 10 GiB (not raw 14 GiB free), RAM free:50% = 20 GiB.
        assert_eq!(plan.stages[0].vram_cap_bytes, 10 * GIB);
        assert_eq!(plan.stages[0].ram_cap_bytes, 20 * GIB);
        let b0 = resolve_stage_launch_binding(&plan.stages[0], "pc", None);
        assert_eq!(b0.backend, "cuda");
        let rb0 = crate::worker_launch::derive_stage_resource_box(
            norm.islands.get("pc"),
            &plan.stages[0],
            &accord_wire::ResourceBox::default(),
        );
        assert_eq!(rb0.vram_budget_bytes, Some(10 * GIB));
        assert_eq!(rb0.ram_budget_bytes, Some(20 * GIB));

        // UMA stage: VRAM 0, RAM budget 9 GiB (not raw 24 GiB free) -> ram_budget_bytes = 9 GiB.
        assert_eq!(plan.stages[1].vram_cap_bytes, 0);
        assert_eq!(plan.stages[1].ram_cap_bytes, 9 * GIB);
        let b1 = resolve_stage_launch_binding(&plan.stages[1], "pc", None);
        assert_eq!(b1.backend, "vulkan");
        let rb1 = crate::worker_launch::derive_stage_resource_box(
            norm.islands.get("apu"),
            &plan.stages[1],
            &accord_wire::ResourceBox::default(),
        );
        assert_eq!(rb1.vram_budget_bytes, None);
        assert_eq!(rb1.ram_budget_bytes, Some(9 * GIB));
    }

    #[test]
    fn manual_plan_enforces_max_active_stages_and_accumulates_multi_stage_island_ram() {
        use accord_config::ClusterConfig;
        use accord_gguf::LayerFootprint;

        const GIB: u64 = 1024 * 1024 * 1024;
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "2GiB", layers = "0..2" }
        gpu2_vram = { use = true, budget = "2GiB", layers = "2..4" }
        sys_ram   = { use = true, budget = "32GiB", by = "auto" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let make_hw_map = |max_active: Option<u32>| {
            let mut pc_units = BTreeMap::new();
            pc_units.insert(
                "gpu1_vram".to_string(),
                UnitHardwareReport::new(4 * GIB, 4 * GIB)
                    .with_adapter("cuda:0", "cuda", 0)
                    .with_backing(ComputeBacking::DiscreteVram),
            );
            pc_units.insert(
                "gpu2_vram".to_string(),
                UnitHardwareReport::new(4 * GIB, 4 * GIB)
                    .with_adapter("cuda:1", "cuda", 1)
                    .with_backing(ComputeBacking::DiscreteVram),
            );
            pc_units.insert(
                "sys_ram".to_string(),
                UnitHardwareReport::new(64 * GIB, 48 * GIB),
            );
            BTreeMap::from([(
                "pc".to_string(),
                IslandHardwareReport {
                    units: pc_units,
                    compute_devices: BTreeMap::new(),
                    is_uma: false,
                    os: None,
                    shared_ram_total_bytes: Some(64 * GIB),
                    shared_ram_free_bytes: Some(48 * GIB),
                    max_active_stages: max_active,
                    ..Default::default()
                },
            )])
        };
        let model = ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 4,
            head_and_embed_bytes: GIB,
            embed_bytes: 0,
            output_head_bytes: 0,
            tied_word_embeddings: false,
            dictionary_table_bytes: 0,
            layers: (0..4)
                .map(|i| LayerFootprint {
                    layer: i,
                    dense_bytes: 2 * GIB,
                    routed_expert_bytes: 0,
                })
                .collect(),
            shard_paths: vec![],
            hidden_dim: 4096,
            hc_n: 1,
            loop_range: None,
            loop_visits: 1,
            has_qsa_indexer: false,
            has_mtp_nextn: false,
            max_ple_layer: None,
            shard_digests: vec![],
            ..Default::default()
        };
        let pins = extract_config_layer_pins(&norm).unwrap();

        // 1. max_active_stages = Some(1) rejects 2 stages on island "pc".
        let err = build_manual_cluster_plan(&model, &norm, &make_hw_map(Some(1)), pins.clone())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("max_active_stages"),
            "expected max_active_stages error, got: {err}"
        );

        // 2. max_active_stages = Some(2) succeeds and sums RAM across both stages on "pc".
        // Stage 0: 2 layers (4 GiB) + head/embed (1 GiB) = 5 GiB -> 2 GiB VRAM + 3 GiB RAM.
        // Stage 1: 2 layers (4 GiB) -> 2 GiB VRAM + 2 GiB RAM.
        // Total island physical_ram_peak_bytes MUST be 3 + 2 = 5 GiB!
        let plan = build_manual_cluster_plan(&model, &norm, &make_hw_map(Some(2)), pins).unwrap();
        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages[0].ram_used_bytes, 3 * GIB);
        assert_eq!(plan.stages[1].ram_used_bytes, 2 * GIB);
        assert_eq!(
            plan.island_pools["pc"].physical_ram_peak_bytes,
            5 * GIB,
            "multi-stage island MUST accumulate physical_ram_peak_bytes across all stages"
        );
    }

    #[test]
    fn manual_plan_allows_over_budget_spill_and_emits_clear_warnings() {
        use accord_config::ClusterConfig;
        use accord_gguf::LayerFootprint;

        const GIB: u64 = 1024 * 1024 * 1024;
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "4GiB", layers = "0..3" }
        sys_ram   = { use = true, budget = "0GiB", by = "gpu1" }
        [islands.edge_uma]
        address = "192.0.2.11:30550"
        [islands.edge_uma.units]
        sys_ram = { use = true, budget = "6GiB", by = "igpu", layers = "3..4" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw_map = BTreeMap::from([
            (
                "pc".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([
                        (
                            "gpu1_vram".to_string(),
                            UnitHardwareReport::new(16 * GIB, 14 * GIB)
                                .with_adapter("cuda:0", "cuda", 0)
                                .with_backing(ComputeBacking::DiscreteVram),
                        ),
                        ("sys_ram".to_string(), UnitHardwareReport::new(64 * GIB, 48 * GIB)),
                    ]),
                    compute_devices: BTreeMap::new(),
                    is_uma: false,
                    os: None,
                    shared_ram_total_bytes: Some(64 * GIB),
                    shared_ram_free_bytes: Some(48 * GIB),
                    max_active_stages: None,
                    ..Default::default()
                },
            ),
            (
                "edge_uma".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "sys_ram".to_string(),
                        UnitHardwareReport::new(16 * GIB, 12 * GIB)
                            .with_adapter("vulkan:0", "vulkan", 0)
                            .with_backing(ComputeBacking::UmaUnified),
                    )]),
                    compute_devices: BTreeMap::new(),
                    is_uma: true,
                    os: None,
                    shared_ram_total_bytes: Some(16 * GIB),
                    shared_ram_free_bytes: Some(12 * GIB),
                    max_active_stages: Some(1),
                    ..Default::default()
                },
            ),
        ]);
        let make_model = |per_layer_gib: u64, head_gib: u64| ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 4,
            head_and_embed_bytes: head_gib * GIB,
            embed_bytes: 0,
            output_head_bytes: 0,
            tied_word_embeddings: false,
            dictionary_table_bytes: 0,
            layers: (0..4)
                .map(|i| LayerFootprint {
                    layer: i,
                    dense_bytes: per_layer_gib * GIB,
                    routed_expert_bytes: 0,
                })
                .collect(),
            shard_paths: vec![],
            hidden_dim: 4096,
            hc_n: 1,
            loop_range: None,
            loop_visits: 1,
            has_qsa_indexer: false,
            has_mtp_nextn: false,
            max_ple_layer: None,
            shard_digests: vec![],
            ..Default::default()
        };

        // 1. Over-budget discrete stage (ram_cap = 0, slice = 7 GiB > 4 GiB VRAM) MUST succeed
        //    (preserving NVMe spill workflows) and emit a clear warning naming pc.gpu1.
        //    edge_uma (2 GiB <= 6 GiB) is within budget and must not warn.
        let pins = extract_config_layer_pins(&norm).unwrap();
        let over_plan = build_manual_cluster_plan(&make_model(2, 1), &norm, &hw_map, pins.clone())
            .expect("manual plan must not reject over-budget storage-spill stage");
        assert_eq!(over_plan.stages[0].vram_cap_bytes, 4 * GIB);
        assert_eq!(over_plan.stages[0].ram_cap_bytes, 0);
        assert_eq!(over_plan.stages[0].ram_used_bytes, 3 * GIB);
        let warns = manual_budget_warnings(&over_plan);
        assert_eq!(warns.len(), 1, "expected exactly 1 warning, got: {warns:?}");
        assert!(
            warns[0].contains("pc.gpu1") && warns[0].contains("storage spill"),
            "unexpected warning text: {}",
            warns[0]
        );

        // 2. UMA over-budget stage (8 GiB > 6 GiB) also succeeds and emits a warning.
        let uma_over_plan =
            build_manual_cluster_plan(&make_model(8, 1), &norm, &hw_map, pins.clone()).unwrap();
        assert_eq!(uma_over_plan.stages[1].ram_used_bytes, 8 * GIB);
        let uma_warns = manual_budget_warnings(&uma_over_plan);
        assert_eq!(uma_warns.len(), 2, "expected warnings for both pc.gpu1 and edge_uma.igpu: {uma_warns:?}");
        assert!(uma_warns.iter().any(|w| w.contains("edge_uma.igpu")));

        // 3. When both stages fit within VRAM+RAM budgets, no warnings are returned.
        let fit_plan = build_manual_cluster_plan(&make_model(1, 1), &norm, &hw_map, pins).unwrap();
        assert_eq!(fit_plan.stages[0].ram_used_bytes, 0);
        assert!(
            manual_budget_warnings(&fit_plan).is_empty(),
            "expected no warnings when within budget"
        );
    }

    #[test]
    fn manual_plan_tail_output_splits_embed_to_head_and_output_head_or_tied_embed_to_tail() {
        use accord_config::ClusterConfig;
        use accord_gguf::LayerFootprint;

        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB", layers = "0..2" }
        [islands.edge]
        address = "192.0.2.11:30550"
        [islands.edge.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu", layers = "2..4" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw_map = BTreeMap::from([
            (
                "pc".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "gpu1_vram".to_string(),
                        UnitHardwareReport::new(16 * GIB, 14 * GIB)
                            .with_adapter("cuda:0", "cuda", 0)
                            .with_backing(ComputeBacking::DiscreteVram),
                    )]),
                    compute_devices: BTreeMap::new(),
                    is_uma: false,
                    os: None,
                    shared_ram_total_bytes: Some(64 * GIB),
                    shared_ram_free_bytes: Some(48 * GIB),
                    max_active_stages: Some(1),
                    ..Default::default()
                },
            ),
            (
                "edge".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "sys_ram".to_string(),
                        UnitHardwareReport::new(32 * GIB, 24 * GIB)
                            .with_adapter("cpu:0", "cpu", 0)
                            .with_backing(ComputeBacking::CpuRam),
                    )]),
                    compute_devices: BTreeMap::new(),
                    is_uma: true,
                    os: None,
                    shared_ram_total_bytes: Some(32 * GIB),
                    shared_ram_free_bytes: Some(24 * GIB),
                    max_active_stages: Some(1),
                    ..Default::default()
                },
            ),
        ]);
        let mut model = ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 4,
            head_and_embed_bytes: 1536 * MIB,
            embed_bytes: 512 * MIB,
            output_head_bytes: 1 * GIB,
            tied_word_embeddings: false,
            dictionary_table_bytes: 256 * MIB,
            layers: (0..4)
                .map(|i| LayerFootprint {
                    layer: i,
                    dense_bytes: 1 * GIB,
                    routed_expert_bytes: 0,
                })
                .collect(),
            ..Default::default()
        };
        let pins = extract_config_layer_pins(&norm).unwrap();

        // Untied 2-stage: Head gets embed + dict + 2L; Tail gets output_head + 2L.
        let plan = build_manual_cluster_plan(&model, &norm, &hw_map, pins.clone()).unwrap();
        assert_eq!(plan.stages[0].vram_used_bytes, 2 * GIB + 512 * MIB + 256 * MIB);
        assert_eq!(plan.stages[1].ram_used_bytes, 2 * GIB + 1 * GIB);

        // Tied 2-stage: Tail also charges embed_bytes alongside output_head_bytes.
        model.tied_word_embeddings = true;
        let tied = build_manual_cluster_plan(&model, &norm, &hw_map, pins).unwrap();
        assert_eq!(tied.stages[0].vram_used_bytes, 2 * GIB + 512 * MIB + 256 * MIB);
        assert_eq!(tied.stages[1].ram_used_bytes, 2 * GIB + 1 * GIB + 512 * MIB);
    }

    #[test]
    fn manual_budget_warnings_with_hw_flags_ios_slices_exceeding_default_5gib_mmap_ceiling() {
        use accord_config::ClusterConfig;
        use accord_gguf::LayerFootprint;

        const GIB: u64 = 1024 * 1024 * 1024;
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB", layers = "0..2" }
        [islands.ipad]
        address = "192.0.2.50:30550"
        [islands.ipad.units]
        metal_vram = { use = true, budget = "8GiB", layers = "2..4" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let make_hw = |max_mmap: Option<u64>| {
            BTreeMap::from([
                (
                    "pc".to_string(),
                    IslandHardwareReport {
                        units: BTreeMap::from([(
                            "gpu1_vram".to_string(),
                            UnitHardwareReport::new(16 * GIB, 14 * GIB)
                                .with_adapter("cuda:0", "cuda", 0)
                                .with_backing(ComputeBacking::DiscreteVram),
                        )]),
                        os: Some("windows".into()),
                        ..Default::default()
                    },
                ),
                (
                    "ipad".to_string(),
                    IslandHardwareReport {
                        units: BTreeMap::from([(
                            "metal_vram".to_string(),
                            UnitHardwareReport::new(10 * GIB, 10 * GIB)
                                .with_adapter("metal:0", "metal", 0)
                                .with_backing(ComputeBacking::UmaUnified),
                        )]),
                        is_uma: true,
                        os: Some("ios".into()),
                        max_active_stages: Some(1),
                        max_mmap_file_bytes: max_mmap,
                        ..Default::default()
                    },
                ),
            ])
        };
        // iPad gets 2 layers * 3 GiB = 6 GiB (> 5 GiB default iOS mmap ceiling).
        let model = ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 4,
            head_and_embed_bytes: GIB,
            embed_bytes: GIB,
            layers: (0..4)
                .map(|i| LayerFootprint {
                    layer: i,
                    dense_bytes: 3 * GIB,
                    routed_expert_bytes: 0,
                })
                .collect(),
            ..Default::default()
        };
        let pins = extract_config_layer_pins(&norm).unwrap();
        let hw_default = make_hw(None);
        let plan = build_manual_cluster_plan(&model, &norm, &hw_default, pins).unwrap();
        let warns = manual_budget_warnings_with_hw(&plan, &hw_default);
        assert!(
            warns.iter().any(|w| w.contains("ipad.metal") && w.contains("mmap ceiling")),
            "expected iOS mmap ceiling warning, got: {warns:?}"
        );

        let hw_entitled = make_hw(Some(8 * GIB));
        let warns_ok = manual_budget_warnings_with_hw(&plan, &hw_entitled);
        assert!(
            warns_ok.is_empty(),
            "entitled 8 GiB max_mmap_file_bytes must suppress warning, got: {warns_ok:?}"
        );
        // `metal_vram` UMA stage must set `is_uma = true` (matching accord-planner) and
        // `cpu` stages must set `is_uma = false`.
        assert!(plan.stages[1].is_uma);
    }

    #[test]
    fn manual_plan_with_overhead_accounts_kv_scratch_drafter_and_keeps_slice_size_weights_only() {
        use accord_config::ClusterConfig;
        use accord_gguf::LayerFootprint;

        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "4GiB", layers = "0..2" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = BTreeMap::from([(
            "pc".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([(
                    "gpu1_vram".to_string(),
                    UnitHardwareReport::new(4 * GIB, 4 * GIB).with_backing(ComputeBacking::DiscreteVram),
                )]),
                ..Default::default()
            },
        )]);
        // Weights = 1 GiB head + 2 * 1.4 GiB = 3.8 GiB (fits 4 GiB weights-only by 200 MiB).
        let model = ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 2,
            head_and_embed_bytes: GIB,
            layers: vec![
                LayerFootprint { layer: 0, dense_bytes: 1400 * MIB, routed_expert_bytes: 0 },
                LayerFootprint { layer: 1, dense_bytes: 1400 * MIB, routed_expert_bytes: 0 },
            ],
            loop_visits: 1,
            ..Default::default()
        };
        let pins = extract_config_layer_pins(&norm).unwrap();
        let weights_only = build_manual_cluster_plan(&model, &norm, &hw, pins.clone()).unwrap();
        assert_eq!(weights_only.stages[0].disk_spill_bytes(), 0);

        let overhead = ManualFootprintOverhead {
            per_visit_kv_bytes: 128 * MIB,
            device_base_scratch_bytes: 256 * MIB,
            per_layer_snapshot_bytes: 16 * MIB,
            external_drafter_bytes: 128 * MIB,
        };
        let with_ov = build_manual_cluster_plan_with_overhead(&model, &norm, &hw, pins, false, overhead).unwrap();
        // persistent_cache_bytes remains weights-only (3824 MiB), while total resident exceeds 4096 MiB!
        assert_eq!(with_ov.stages[0].pools.persistent_cache_bytes, 3824 * MIB);
        assert!(with_ov.stages[0].disk_spill_bytes() > 0);
        assert_eq!(with_ov.stages[0].pools.external_drafter_bytes, 128 * MIB);
    }

    #[test]
    fn manual_plan_with_budgets_matches_resolve_island_budget() {
        use accord_config::ClusterConfig;
        use accord_gguf::LayerFootprint;

        const GIB: u64 = 1024 * 1024 * 1024;
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "-1GiB", layers = "0..2" }
        sys_ram   = { use = true, budget = "free:65%", by = "gpu1" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let pc_hw = IslandHardwareReport {
            units: BTreeMap::from([
                (
                    "gpu1_vram".into(),
                    UnitHardwareReport::new(16 * GIB, 14 * GIB).with_backing(ComputeBacking::DiscreteVram),
                ),
                ("sys_ram".into(), UnitHardwareReport::new(64 * GIB, 60 * GIB)),
            ]),
            os: Some("windows".into()),
            shared_ram_total_bytes: Some(64 * GIB),
            shared_ram_free_bytes: Some(60 * GIB),
            ..Default::default()
        };
        let ov = MemoryBudgetOverrides {
            vram_reserve_mib: Some(2048),
            ram_budget_bytes: Some(40 * GIB),
            ..Default::default()
        };
        let expected = resolve_island_budget(&norm.islands["pc"], &pc_hw, &ov, false).unwrap();
        let model = ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 2,
            head_and_embed_bytes: GIB,
            layers: vec![
                LayerFootprint { layer: 0, dense_bytes: GIB, routed_expert_bytes: 0 },
                LayerFootprint { layer: 1, dense_bytes: GIB, routed_expert_bytes: 0 },
            ],
            loop_visits: 1,
            ..Default::default()
        };
        let pins = extract_config_layer_pins(&norm).unwrap();
        let hw_map = BTreeMap::from([("pc".into(), pc_hw)]);
        let ov_map = BTreeMap::from([("pc".into(), ov)]);
        let plan = build_manual_cluster_plan_with_budgets(
            &model,
            &norm,
            &hw_map,
            pins,
            false,
            ManualFootprintOverhead::default(),
            &ov_map,
        )
        .unwrap();
        assert_eq!(plan.stages[0].vram_cap_bytes, expected.vram["gpu1"].effective_cap_bytes);
        assert_eq!(plan.stages[0].ram_cap_bytes, expected.sys_ram["sys_ram"].effective_cap_bytes);
    }
}
