//! Per-island unit validation, logical compute ID indexing, and leader unit checks.
//!
//! Inputs: raw `[islands.<id>.units]` maps and normalized island definitions.
//! Outputs: validated [`NormalizedUnit`] maps and [`IslandComputeIndex`] tables of enabled
//! and disabled logical compute IDs.
//! Invariants: rejects duplicate compute IDs, enforces zero runtime spill, distinguishes
//! discrete VRAM units from UMA/CPU RAM compute bindings, and validates `by` references.

use super::paths::normalize_path_key;
use crate::schema::{
    ByBinding, NormalizedIsland, NormalizedUnit, UnitConfig, UnitKind, is_valid_ident,
};
use anyhow::{bail, ensure};
use std::collections::{BTreeMap, BTreeSet};

/// Authoritative per-island mapping of enabled and disabled compute IDs.
pub(super) struct IslandComputeIndex {
    enabled: BTreeMap<String, String>,
    disabled: BTreeSet<String>,
}

pub(super) fn validate_island_units(
    island_id: &str,
    raw_units: &BTreeMap<String, UnitConfig>,
) -> anyhow::Result<(BTreeMap<String, NormalizedUnit>, IslandComputeIndex)> {
    let mut out = BTreeMap::new();
    let mut seen_vram_compute_ids: BTreeMap<String, String> = BTreeMap::new();
    let mut enabled_computes: BTreeMap<String, String> = BTreeMap::new();
    let mut disabled_computes: BTreeSet<String> = BTreeSet::new();

    for (unit_id, u) in raw_units {
        ensure!(
            is_valid_ident(unit_id),
            "island {island_id:?}: invalid unit id {unit_id:?}"
        );
        u.spill
            .validate()
            .map_err(|e| anyhow::anyhow!("island {island_id:?} unit {unit_id:?} spill: {e}"))?;
        ensure!(
            u.spill.is_guaranteed_zero(),
            "island {island_id:?} unit {unit_id:?}: runtime spill must be \"0\" in Accord (got {})",
            u.spill
        );
        if let Some(b) = u.budget {
            b.validate()
                .map_err(|e| anyhow::anyhow!("island {island_id:?} unit {unit_id:?} budget: {e}"))?;
        }
        if let Some(m) = u.max {
            m.validate()
                .map_err(|e| anyhow::anyhow!("island {island_id:?} unit {unit_id:?} max: {e}"))?;
        }

        let kind = if !u.use_unit {
            if u.cache_dir.is_none() && !is_sys_ram_unit_name(unit_id) {
                let cid = compute_id_from_unit_name(unit_id);
                if let Some(prev) = seen_vram_compute_ids.insert(cid.clone(), unit_id.clone()) {
                    bail!(
                        "island {island_id:?}: duplicate logical compute id {cid:?} declared by units {prev:?} and {unit_id:?}"
                    );
                }
                disabled_computes.insert(cid);
            } else if is_sys_ram_unit_name(unit_id) && u.by.is_uma_compute() {
                if let Some(cid) = u.by.target_compute_id() {
                    disabled_computes.insert(cid.to_string());
                }
            }
            UnitKind::Disabled
        } else if let Some(ref cdir) = u.cache_dir {
            let _ = normalize_path_key(cdir)?;
            UnitKind::CacheStorage
        } else if is_sys_ram_unit_name(unit_id) {
            ensure!(
                u.budget.is_some(),
                "island {island_id:?} unit {unit_id:?}: enabled RAM unit must specify `budget`"
            );
            UnitKind::SysRam
        } else {
            ensure!(
                u.budget.is_some(),
                "island {island_id:?} unit {unit_id:?}: enabled compute/VRAM unit must specify `budget`"
            );
            let compute_id = compute_id_from_unit_name(unit_id);
            if let Some(prev) = seen_vram_compute_ids.insert(compute_id.clone(), unit_id.clone()) {
                bail!(
                    "island {island_id:?}: duplicate logical compute id {compute_id:?} declared by units {prev:?} and {unit_id:?}"
                );
            }
            enabled_computes.insert(compute_id.clone(), unit_id.clone());
            UnitKind::Vram { compute_id }
        };

        if u.max.is_some() && !matches!(kind, UnitKind::CacheStorage | UnitKind::Disabled) {
            bail!(
                "island {island_id:?} unit {unit_id:?}: `max` is only valid on cache storage units (`cache_dir`); use `budget` for VRAM/RAM units"
            );
        }

        let parsed_layers = match u.layers.as_deref() {
            Some(spec) => Some(
                crate::schema::parse_layer_range(spec)
                    .map_err(|e| anyhow::anyhow!("island {island_id:?} unit {unit_id:?}: {e}"))?,
            ),
            None => None,
        };

        let unit_engine =
            crate::schema::validate_unit_engine(island_id, unit_id, &kind, u.engine.as_deref())?;
        let unit_backend =
            crate::schema::validate_unit_backend(island_id, unit_id, &kind, u.backend.as_deref())?;
        out.insert(
            unit_id.clone(),
            NormalizedUnit {
                unit_id: unit_id.clone(),
                kind,
                use_unit: u.use_unit,
                budget: u.budget,
                max: u.max,
                spill: u.spill,
                cache_dir: u.cache_dir.clone(),
                by: u.by.clone(),
                layers: parsed_layers,
                engine: unit_engine,
                backend: unit_backend,
            },
        );
    }

    // Register UMA/CPU RAM-backed compute stages (only `by = "igpu" | "metal" | "cpu"`,
    // NEVER `by = Named("gpu1")` which only attaches host RAM to a discrete GPU!).
    for (unit_id, unit) in &out {
        if unit.use_unit && unit.kind == UnitKind::SysRam && unit.by.is_uma_compute() {
            if let Some(cid) = unit.by.target_compute_id() {
                enabled_computes
                    .entry(cid.to_string())
                    .or_insert_with(|| unit_id.clone());
            }
        }
    }

    // Validate `by = Named(target)` references an ENABLED compute ID on this island.
    for (unit_id, unit) in &out {
        if !unit.use_unit {
            continue;
        }
        if let ByBinding::Named(ref target) = unit.by {
            if !enabled_computes.contains_key(target) {
                if disabled_computes.contains(target) {
                    bail!(
                        "island {island_id:?} unit {unit_id:?}: `by = {target:?}` binds to disabled compute unit (`use = false`)"
                    );
                }
                bail!(
                    "island {island_id:?} unit {unit_id:?}: `by = {target:?}` references unknown compute unit on this island"
                );
            }
        }
    }

    Ok((
        out,
        IslandComputeIndex {
            enabled: enabled_computes,
            disabled: disabled_computes,
        },
    ))
}

pub(super) fn validate_leader_from_index(
    island_id: &str,
    leader_compute: &str,
    idx: &IslandComputeIndex,
) -> anyhow::Result<()> {
    if idx.enabled.contains_key(leader_compute) {
        return Ok(());
    }
    if idx.disabled.contains(leader_compute) {
        bail!(
            "[cluster].leader \"{island_id}.{leader_compute}\" points to a disabled compute unit (`use = false`)"
        );
    }
    bail!(
        "[cluster].leader \"{island_id}.{leader_compute}\" does not match any enabled compute unit on island {island_id:?}"
    );
}

pub(super) fn build_compute_index_from_normalized(isl: &NormalizedIsland) -> IslandComputeIndex {
    let mut enabled = BTreeMap::new();
    let mut disabled = BTreeSet::new();
    for unit in isl.units.values() {
        match &unit.kind {
            UnitKind::Vram { compute_id } if unit.use_unit => {
                enabled.insert(compute_id.clone(), unit.unit_id.clone());
            }
            UnitKind::SysRam if unit.use_unit && unit.by.is_uma_compute() => {
                if let Some(cid) = unit.by.target_compute_id() {
                    enabled
                        .entry(cid.to_string())
                        .or_insert_with(|| unit.unit_id.clone());
                }
            }
            UnitKind::Disabled => {
                if unit.cache_dir.is_none() && !is_sys_ram_unit_name(&unit.unit_id) {
                    disabled.insert(compute_id_from_unit_name(&unit.unit_id));
                } else if is_sys_ram_unit_name(&unit.unit_id) && unit.by.is_uma_compute() {
                    if let Some(cid) = unit.by.target_compute_id() {
                        disabled.insert(cid.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    IslandComputeIndex { enabled, disabled }
}

/// Return `true` when `unit_id` names a host system RAM unit (`sys_ram`, `ram`, or `*_ram`,
/// case-insensitive).
pub fn is_sys_ram_unit_name(unit_id: &str) -> bool {
    let lower = unit_id.to_ascii_lowercase();
    lower == "sys_ram" || lower == "ram" || lower.ends_with("_ram")
}

pub(crate) fn compute_id_from_unit_name(unit_id: &str) -> String {
    if let Some(prefix) = unit_id.strip_suffix("_vram") {
        if !prefix.is_empty() {
            return prefix.to_string();
        }
    }
    unit_id.to_string()
}
