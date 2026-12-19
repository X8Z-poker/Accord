//! Offline `--dry-run` host budget resolution and single-island planning helpers for `accord up`.
//!
//! - **Inputs**: validated [`NormalizedCluster`], [`LocalProbeReport`], model summary/shards,
//!   and CLI / `[local.tune]` resource overrides.
//! - **Outputs**: per-island [`MemoryBudgetOverrides`], host [`ResolvedIslandBudget`] for
//!   `budget_breakdown`, and optional single-island [`StageAssignment`] plans.
//! - **Invariants**: performs no network probes and reuses the shared `accord-planner` budget
//!   resolver so `--dry-run` matches live planner and runtime caps.

use super::plan_probe::estimate_model_kv_per_visit_bytes;
use crate::auto_up_prep::probe_to_island_hw_with_overrides;
use crate::auto_up_spawn::{budget_overrides_map, resolve_cluster_island_overrides};
use accord_config::{LocalConfig, NormalizedCluster};
use accord_gguf::{ModelSummary, ParsedShard};
use accord_planner::{
    DetailedPlanOptions, IslandHardwareReport, MemoryBudgetOverrides, ResolvedIslandBudget,
    StageAssignment, estimate_device_base_scratch_bytes, estimate_snapshot_bytes_per_layer,
    plan_cluster_stages_with_budgets, resolve_island_budget,
};
use accord_wire::ResourceBox;
use anyhow::Result;
use std::collections::BTreeMap;

/// Resolve per-island [`MemoryBudgetOverrides`] from `local.toml`, `cluster.toml`, CLI `--tune`,
/// and CLI common [`ResourceBox`] flags for offline `--dry-run`.
pub(crate) fn resolve_dry_run_budget_overrides(
    norm: &NormalizedCluster,
    cli_tune_pairs: &[String],
    resource_box: &ResourceBox,
) -> Result<BTreeMap<String, MemoryBudgetOverrides>> {
    let local_cfg = crate::local_cfg::load_local_config().unwrap_or_default();
    resolve_dry_run_budget_overrides_with_local(norm, &local_cfg, cli_tune_pairs, resource_box)
}

/// Pure variant of [`resolve_dry_run_budget_overrides`] accepting an explicit [`LocalConfig`].
pub(crate) fn resolve_dry_run_budget_overrides_with_local(
    norm: &NormalizedCluster,
    local_cfg: &LocalConfig,
    cli_tune_pairs: &[String],
    resource_box: &ResourceBox,
) -> Result<BTreeMap<String, MemoryBudgetOverrides>> {
    let island_overrides =
        resolve_cluster_island_overrides(norm, local_cfg, cli_tune_pairs, resource_box, &[])?;
    Ok(budget_overrides_map(&island_overrides))
}

/// Probe and resolve the host island's hardware report and unified [`ResolvedIslandBudget`] for
/// `--dry-run` (also invoked for multi-island configs where `stages` stays `null`).
pub(super) fn resolve_dry_run_host_budget(
    norm: &NormalizedCluster,
    local_hw: &crate::probe::LocalProbeReport,
    budget_overrides: &BTreeMap<String, MemoryBudgetOverrides>,
) -> Option<(String, IslandHardwareReport, ResolvedIslandBudget)> {
    let host_isl = norm.islands.get(&norm.host_island)?;
    let default_ov = MemoryBudgetOverrides::default();
    let ov = budget_overrides.get(&norm.host_island).unwrap_or(&default_ov);
    let isl_hw = probe_to_island_hw_with_overrides(host_isl, local_hw, true, None, ov).ok()?;
    let budget = resolve_island_budget(host_isl, &isl_hw, ov, true).ok()?;
    Some((norm.host_island.clone(), isl_hw, budget))
}

/// Attempt an offline single-island DP stage plan using the resolved host hardware report and
/// unified per-island [`MemoryBudgetOverrides`].
#[allow(clippy::too_many_arguments)]
pub(super) fn try_offline_single_island_plan(
    norm: &NormalizedCluster,
    host_hw: &IslandHardwareReport,
    sum: &ModelSummary,
    shards: &[ParsedShard],
    ctx: usize,
    kv: Option<&str>,
    max_chunk: u32,
    budget_overrides: &BTreeMap<String, MemoryBudgetOverrides>,
) -> Option<Vec<StageAssignment>> {
    if norm.islands.len() != 1 {
        return None;
    }
    let mut hw_map: BTreeMap<String, IslandHardwareReport> = BTreeMap::new();
    hw_map.insert(norm.host_island.clone(), host_hw.clone());
    let opts = DetailedPlanOptions {
        per_visit_kv_bytes: estimate_model_kv_per_visit_bytes(sum, ctx, kv),
        device_scratch_and_snapshot_bytes: estimate_device_base_scratch_bytes(sum, ctx, max_chunk),
        per_layer_snapshot_bytes: estimate_snapshot_bytes_per_layer(sum),
        host_staging_and_snapshot_bytes: 0,
        external_drafter_bytes: 0,
        external_drafter_required: false,
        output_at_head: false,
        offline_estimate: true,
    };
    plan_cluster_stages_with_budgets(sum, Some(shards), norm, &hw_map, &opts, budget_overrides)
        .ok()
        .map(|p| p.stages)
}
