//! Engine-neutral worker launch envelope construction for `accord-cli`.
//!
//! Responsibilities:
//! - Derive a per-stage [`ResourceBox`] from Accord's standard `[islands.<id>.units]` budgets
//!   and planner [`StageAssignment`], then layer explicit common overrides on top.
//! - Merge opaque raw `engine_args` arrays in deterministic precedence order
//!   (`cluster [local]` -> `worker local.toml` -> `cluster [islands.<id>]` -> `CLI`).
//! - Format the unified `accord-worker` argv: ACRD pipeline args, omitted-when-unset
//!   `ResourceBox` flags, and trailing `-- <engine_args...>` pass-through tokens.

use crate::stage_coalesce::ram_budget::unit_matches_compute;
use accord_config::{BudgetSpec, NormalizedIsland, UnitKind, validate_engine_args};
#[cfg(test)]
use accord_planner::ResolvedIslandBudget;
use accord_planner::StageAssignment;
use accord_wire::{ResourceBox, StageRole};
use anyhow::{Result, bail, ensure};
use std::net::SocketAddr;
use std::path::Path;

const MIB: u64 = 1024 * 1024;

/// Unified launch parameters passed from Accord (Host or Island Agent) to any ACRD engine wrapper.
#[derive(Clone, Debug)]
pub(crate) struct WorkerLaunchSpec<'a> {
    pub stage_addr: SocketAddr,
    pub responder_id: &'a str,
    pub model_path: &'a Path,
    pub stage_id: u16,
    pub role: StageRole,
    pub head_output: bool,
    pub first_layer: u32,
    pub end_layer: u32,
    pub manifest_id_hex: &'a str,
    pub slice_sha256_hex: &'a str,
    pub plan_epoch: u64,
    pub backend: &'a str,
    pub device: usize,
    pub devices: &'a [usize],
    pub device_vram_budgets: &'a [u64],
    pub device_splits: &'a [u32],
    pub wire_quant: &'a str,
    pub ctx_len: usize,
    pub kv_cache: Option<&'a str>,
    pub tap_layers: &'a [u32],
    pub drafter: Option<&'a str>,
    pub draft_model: Option<(&'a Path, &'a str)>,
    pub resource_box: &'a ResourceBox,
    pub engine_args: &'a [String],
    pub trace_stage: bool,
    pub trace_stage_log: Option<&'a Path>,
    pub io_timeout_secs: Option<u32>,
}

/// Overlay `higher` over `base` field-by-field (`Some` in `higher` wins).
pub(crate) fn overlay_resource_box(base: &ResourceBox, higher: &ResourceBox) -> ResourceBox {
    ResourceBox {
        vram_budget_bytes: higher.vram_budget_bytes.or(base.vram_budget_bytes),
        vram_reserve_mib: higher.vram_reserve_mib.or(base.vram_reserve_mib),
        ram_budget_bytes: higher.ram_budget_bytes.or(base.ram_budget_bytes),
        ram_keep_mib: higher.ram_keep_mib.or(base.ram_keep_mib),
        spill_budget_bytes: higher.spill_budget_bytes.or(base.spill_budget_bytes),
        cpu_cores: higher.cpu_cores.clone().or_else(|| base.cpu_cores.clone()),
        max_chunk: higher.max_chunk.or(base.max_chunk),
        max_window: higher.max_window.or(base.max_window),
    }
}

/// Derive a stage's [`ResourceBox`] from Accord's standard `[islands.<id>.units]` config
/// and the planner's [`StageAssignment`], then layer explicit common overrides on top.
pub(crate) fn derive_stage_resource_box(
    island: Option<&NormalizedIsland>,
    st: &StageAssignment,
    overrides: &ResourceBox,
) -> ResourceBox {
    let mut derived = ResourceBox::default();
    let mut vram_leave_margin = false;
    let mut ram_leave_margin = false;
    let mut ram_explicit_cap = false;

    if let Some(isl) = island {
        for unit in isl.units.values() {
            if !unit.use_unit {
                continue;
            }
            match &unit.kind {
                UnitKind::Vram { compute_id } if compute_id == &st.compute_id => {
                    if let Some(BudgetSpec::LeaveMargin(m)) = unit.budget {
                        vram_leave_margin = true;
                        if m > 0 {
                            derived.vram_reserve_mib = Some(m.div_ceil(MIB));
                        }
                    }
                }
                UnitKind::SysRam if unit_matches_compute(&unit.by, &st.compute_id) => {
                    match unit.budget {
                        Some(BudgetSpec::LeaveMargin(m)) => {
                            ram_leave_margin = true;
                            if m > 0 {
                                derived.ram_keep_mib = Some(m.div_ceil(MIB));
                            }
                        }
                        Some(BudgetSpec::Bytes(0)) => {
                            ram_explicit_cap = true;
                            derived.ram_budget_bytes = Some(0);
                        }
                        Some(
                            BudgetSpec::Bytes(_)
                            | BudgetSpec::TotalPercent(_)
                            | BudgetSpec::FreePercent(_),
                        ) => {
                            ram_explicit_cap = true;
                        }
                        None => {}
                    }
                    if unit.spill.is_guaranteed_zero() {
                        derived.spill_budget_bytes = Some(0);
                    }
                }
                UnitKind::CacheStorage if unit_matches_compute(&unit.by, &st.compute_id) => {
                    if unit.spill.is_guaranteed_zero() {
                        derived.spill_budget_bytes = Some(0);
                    }
                }
                _ => {}
            }
        }
    }

    if st.vram_cap_bytes > 0 && !vram_leave_margin {
        derived.vram_budget_bytes = Some(st.vram_cap_bytes);
    }

    if derived.ram_budget_bytes.is_none() {
        if st.ram_cap_bytes > 0 {
            if !ram_leave_margin || ram_explicit_cap {
                derived.ram_budget_bytes = Some(st.ram_cap_bytes);
            }
        } else if st.vram_cap_bytes > 0 {
            derived.ram_budget_bytes = Some(0);
        }
    }

    overlay_resource_box(&derived, overrides)
}

/// Derive a stage's [`ResourceBox`] from a pre-resolved [`ResolvedIslandBudget`], taking only
/// non-memory fields (`cpu_cores`, `max_chunk`, `max_window`) from `overrides`.
#[cfg(test)]
pub(crate) fn derive_stage_resource_box_from_budget(
    island: Option<&NormalizedIsland>,
    budget: &ResolvedIslandBudget,
    st: &StageAssignment,
    overrides: &ResourceBox,
) -> ResourceBox {
    crate::stage_coalesce::ram_budget::derive_coalesced_stage_resource_box_from_budget(
        island,
        budget,
        std::slice::from_ref(st),
        overrides,
    )
}

/// Derive a [`ResourceBox`] for a single or coalesced multi-GPU stage launch.
///
/// Delegates directly to [`derive_stage_resource_box`] for single-stage launches; for
/// coalesced multi-GPU stages (`len >= 2`), sums VRAM caps, takes the maximum OS reserves
/// (`vram_reserve_mib`, `ram_keep_mib`), deduplicates explicit `SysRam` units by unit ID (or
/// falls back to `max` when `sys_ram` is shared / `sum` when strictly dedicated), preserves/sums
/// `spill_budget_bytes`, and layers `overrides`.
pub(crate) fn derive_coalesced_stage_resource_box(
    island: Option<&NormalizedIsland>,
    constituent_stages: &[StageAssignment],
    overrides: &ResourceBox,
) -> ResourceBox {
    if constituent_stages.is_empty() {
        return overrides.clone();
    }
    if constituent_stages.len() == 1 {
        return derive_stage_resource_box(island, &constituent_stages[0], overrides);
    }

    let empty_ov = ResourceBox::default();
    let shared_auto_ram =
        crate::stage_coalesce::ram_budget::has_shared_auto_unit(island, UnitKind::SysRam);
    let explicit_dedup_ram =
        crate::stage_coalesce::ram_budget::coalesced_explicit_sys_ram_bytes(
            island,
            constituent_stages,
        );
    let mut derived = ResourceBox::default();
    let mut vram_sum: u64 = 0;
    let mut all_vram_capped = true;
    let mut any_vram_stage = false;
    let mut ram_agg: u64 = 0;
    let mut any_ram_nonzero = false;
    let mut any_ram_leave_margin = false;
    let mut any_ram_zero = false;
    let mut spill_sum: u64 = 0;
    let mut any_spill = false;

    for st in constituent_stages {
        let part = derive_stage_resource_box(island, st, &empty_ov);
        if st.vram_cap_bytes > 0 {
            any_vram_stage = true;
        }
        if let Some(v) = part.vram_budget_bytes {
            vram_sum = vram_sum.saturating_add(v);
        } else if st.vram_cap_bytes > 0 {
            all_vram_capped = false;
        }
        if let Some(r) = part.vram_reserve_mib {
            derived.vram_reserve_mib = Some(derived.vram_reserve_mib.map_or(r, |cur| cur.max(r)));
        }
        if let Some(k) = part.ram_keep_mib {
            derived.ram_keep_mib = Some(derived.ram_keep_mib.map_or(k, |cur| cur.max(k)));
        }
        match part.ram_budget_bytes {
            Some(0) => {
                any_ram_zero = true;
            }
            Some(b) => {
                any_ram_nonzero = true;
                ram_agg = if shared_auto_ram {
                    ram_agg.max(b)
                } else {
                    ram_agg.saturating_add(b)
                };
            }
            None => {
                if part.ram_keep_mib.is_some() {
                    any_ram_leave_margin = true;
                }
            }
        }
        if let Some(sp) = part.spill_budget_bytes {
            any_spill = true;
            spill_sum = spill_sum.saturating_add(sp);
        }
    }

    if vram_sum > 0 && all_vram_capped {
        derived.vram_budget_bytes = Some(vram_sum);
    }
    if let Some(dedup_bytes) = explicit_dedup_ram {
        derived.ram_budget_bytes = Some(dedup_bytes);
    } else if any_ram_nonzero {
        derived.ram_budget_bytes = Some(ram_agg);
    } else if any_ram_leave_margin {
        // LeaveMargin sys_ram relies on `--ram-keep-mib`; omit `--ram-budget-bytes`.
    } else if any_ram_zero || any_vram_stage {
        derived.ram_budget_bytes = Some(0);
    }
    if any_spill {
        derived.spill_budget_bytes = Some(spill_sum);
    }

    overlay_resource_box(&derived, overrides)
}

/// Concatenate opaque raw `engine_args` arrays in deterministic precedence order
/// (later entries appear later on argv so wrappers apply last-wins overrides).
pub(crate) fn merge_engine_args(
    cluster_local: &[String],
    worker_local: &[String],
    island_args: &[String],
    cli_args: &[String],
) -> Result<Vec<String>> {
    let mut merged = Vec::with_capacity(
        cluster_local.len() + worker_local.len() + island_args.len() + cli_args.len(),
    );
    merged.extend(cluster_local.iter().cloned());
    merged.extend(worker_local.iter().cloned());
    merged.extend(island_args.iter().cloned());
    merged.extend(cli_args.iter().cloned());
    validate_engine_args("engine_args", &merged)?;
    Ok(merged)
}

/// Build the unified, engine-neutral `accord-worker` argv.
///
/// Unset `ResourceBox` fields are omitted so engines preserve their own automatic defaults.
/// Non-empty `engine_args` are appended after a literal `--` separator without shell expansion.
pub(crate) fn build_worker_argv(spec: &WorkerLaunchSpec<'_>) -> Result<Vec<String>> {
    validate_engine_args("engine_args", spec.engine_args)?;
    let role_str = match spec.role {
        StageRole::Head => "head",
        StageRole::Stage => "stage",
        StageRole::Tail => "tail",
        StageRole::Host => bail!("StageRole::Host is invalid for accord-worker"),
    };
    if spec.head_output {
        ensure!(
            spec.role == StageRole::Head && spec.first_layer == 0,
            "--head-output requires role=head and first_layer=0 (got role={:?}, first_layer={})",
            spec.role,
            spec.first_layer
        );
    }

    let mut args = vec![
        "accord-worker".to_string(),
        "--listen".to_string(),
        format!("tcp://{}", spec.stage_addr),
        "--worker-id".to_string(),
        spec.responder_id.to_string(),
        "--model".to_string(),
        spec.model_path.to_string_lossy().into_owned(),
        "--stage-id".to_string(),
        spec.stage_id.to_string(),
        "--role".to_string(),
        role_str.to_string(),
        "--first-layer".to_string(),
        spec.first_layer.to_string(),
        "--end-layer".to_string(),
        spec.end_layer.to_string(),
        "--manifest-id".to_string(),
        spec.manifest_id_hex.to_string(),
        "--slice-sha256".to_string(),
        spec.slice_sha256_hex.to_string(),
        "--plan-epoch".to_string(),
        spec.plan_epoch.to_string(),
        "--backend".to_string(),
        spec.backend.to_string(),
        "--device".to_string(),
        spec.device.to_string(),
    ];

    if spec.devices.len() >= 2 {
        if !spec.device_vram_budgets.is_empty() {
            ensure!(
                spec.device_vram_budgets.len() == spec.devices.len(),
                "device_vram_budgets length ({}) must match devices length ({})",
                spec.device_vram_budgets.len(),
                spec.devices.len()
            );
        }
        if !spec.device_splits.is_empty() {
            ensure!(
                spec.device_splits.len() + 1 == spec.devices.len(),
                "device_splits length ({}) must equal devices.len() - 1 ({})",
                spec.device_splits.len(),
                spec.devices.len() - 1
            );
        }
        let dev_csv = spec
            .devices
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(",");
        args.push("--devices".to_string());
        args.push(dev_csv);
        if !spec.device_vram_budgets.is_empty() {
            let budget_csv = spec
                .device_vram_budgets
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            args.push("--device-vram-budgets".to_string());
            args.push(budget_csv);
        }
        if !spec.device_splits.is_empty() {
            let split_csv = spec
                .device_splits
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            args.push("--device-splits".to_string());
            args.push(split_csv);
        }
    }

    if let Some(secs) = spec.io_timeout_secs {
        ensure!(secs > 0, "stage worker io_timeout_secs must be > 0");
    }
    args.extend([
        "--wire-quant".to_string(),
        spec.wire_quant.to_string(),
        "--ctx".to_string(),
        spec.ctx_len.to_string(),
        "--io-timeout-secs".to_string(),
        spec.io_timeout_secs.unwrap_or(600).to_string(),
    ]);

    if spec.head_output {
        args.push("--head-output".to_string());
    }
    if let Some(kv) = spec.kv_cache.map(str::trim).filter(|s| !s.is_empty()) {
        args.push("--kv".to_string());
        args.push(kv.to_string());
    }
    if !spec.tap_layers.is_empty() {
        let csv = spec
            .tap_layers
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        args.push("--tap-layers".to_string());
        args.push(csv);
    }
    if let Some(drafter_name) = spec.drafter.map(str::trim).filter(|s| !s.is_empty()) {
        args.push("--drafter".to_string());
        args.push(drafter_name.to_string());
    }
    if let Some((draft_path, draft_sha256_hex)) = spec.draft_model {
        args.push("--draft-model".to_string());
        args.push(draft_path.to_string_lossy().into_owned());
        args.push("--draft-sha256".to_string());
        args.push(draft_sha256_hex.to_string());
    }

    // Group B: ResourceBox (outer box only; omitted fields leave engine `auto` untouched).
    let rb = spec.resource_box;
    if let Some(v) = rb.vram_budget_bytes {
        args.push("--vram-budget-bytes".to_string());
        args.push(v.to_string());
    }
    if let Some(v) = rb.vram_reserve_mib {
        args.push("--vram-reserve-mib".to_string());
        args.push(v.to_string());
    }
    if let Some(v) = rb.ram_budget_bytes {
        args.push("--ram-budget-bytes".to_string());
        args.push(v.to_string());
    }
    if let Some(v) = rb.ram_keep_mib {
        args.push("--ram-keep-mib".to_string());
        args.push(v.to_string());
    }
    if let Some(v) = rb.spill_budget_bytes {
        args.push("--spill-budget-bytes".to_string());
        args.push(v.to_string());
    }
    if let Some(ref cores) = rb.cpu_cores {
        let trimmed = cores.trim();
        if !trimmed.is_empty() {
            args.push("--cpu-cores".to_string());
            args.push(trimmed.to_string());
        }
    }
    if let Some(v) = rb.max_chunk {
        args.push("--max-chunk".to_string());
        args.push(v.to_string());
    }
    if let Some(v) = rb.max_window {
        args.push("--max-window".to_string());
        args.push(v.to_string());
    }

    if spec.trace_stage {
        args.push("--trace-stage".to_string());
    }
    if let Some(log_path) = spec.trace_stage_log {
        args.push("--trace-stage-log".to_string());
        args.push(log_path.to_string_lossy().into_owned());
    }

    // Group C: Opaque raw engine args passed after `--`.
    if !spec.engine_args.is_empty() {
        args.push("--".to_string());
        args.extend(spec.engine_args.iter().cloned());
    }

    Ok(args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_config::ClusterConfig;
    use accord_planner::{ComputeBacking, FourPoolUsage, StageRole as PlannerStageRole};
    use std::net::{IpAddr, Ipv4Addr};

    fn sample_assignment(compute_id: &str, vram_cap: u64, ram_cap: u64) -> StageAssignment {
        StageAssignment {
            stage_id: format!("rtx_box.{compute_id}"),
            island_id: "rtx_box".into(),
            compute_id: compute_id.into(),
            address: "192.0.2.20:30550".into(),
            role: PlannerStageRole::Leader,
            backing: ComputeBacking::DiscreteVram,
            tier: 1,
            is_uma: false,
            device_id: None,
            adapter_id: Some("cuda:0".into()),
            backend: Some("cuda".into()),
            device_index: 0,
            est_bw_bps: 672_000_000_000,
            first_layer: 0,
            end_layer: 40,
            pools: FourPoolUsage::default(),
            vram_used_bytes: 0,
            ram_used_bytes: 0,
            vram_cap_bytes: vram_cap,
            ram_cap_bytes: ram_cap,
            cache_cap_bytes: None,
            compute_work: 1,
        }
    }

    #[test]
    fn derives_resource_box_from_standard_island_units_and_overlays_overrides() {
        let toml = r#"
        [cluster]
        host = "rtx_box"
        leader = "rtx_box.gpu1"
        [islands.rtx_box]
        address = "192.0.2.20:30550"
        [islands.rtx_box.units]
        gpu1_vram = { use = true, budget = "-1728MiB" }
        sys_ram   = { use = true, budget = "-16GiB", spill = "0", by = "gpu1" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let isl = &norm.islands["rtx_box"];
        let st = sample_assignment("gpu1", 14 * 1024 * MIB, 40 * 1024 * MIB);

        let rb = derive_stage_resource_box(Some(isl), &st, &ResourceBox::default());
        assert_eq!(rb.vram_reserve_mib, Some(1728));
        assert_eq!(
            rb.vram_budget_bytes, None,
            "LeaveMargin VRAM must omit --vram-budget-bytes to avoid double-subtracting desktop VRAM"
        );
        assert_eq!(rb.ram_keep_mib, Some(16 * 1024));
        assert_eq!(
            rb.ram_budget_bytes, None,
            "LeaveMargin sys_ram must omit --ram-budget-bytes to avoid double-subtracting WDDM/OS RAM"
        );
        assert_eq!(rb.spill_budget_bytes, Some(0));
        assert_eq!(rb.max_chunk, None);

        // Explicit cap specs (`Bytes` / `TotalPercent` / `FreePercent`) DO emit `--*-budget-bytes`.
        let toml_explicit = r#"
        [cluster]
        host = "rtx_box"
        leader = "rtx_box.gpu1"
        [islands.rtx_box]
        address = "192.0.2.20:30550"
        [islands.rtx_box.units]
        gpu1_vram = { use = true, budget = "total:85%" }
        sys_ram   = { use = true, budget = "free:65%", spill = "0", by = "gpu1" }
        "#;
        let norm_exp = ClusterConfig::parse_accord_toml(toml_explicit)
            .unwrap()
            .validate()
            .unwrap();
        let rb_exp = derive_stage_resource_box(
            Some(&norm_exp.islands["rtx_box"]),
            &st,
            &ResourceBox::default(),
        );
        assert_eq!(rb_exp.vram_budget_bytes, Some(14 * 1024 * MIB));
        assert_eq!(rb_exp.vram_reserve_mib, None);
        assert_eq!(rb_exp.ram_budget_bytes, Some(40 * 1024 * MIB));
        assert_eq!(rb_exp.ram_keep_mib, None);

        // Explicit CLI/tune overrides replace derived values while preserving others.
        let ov = ResourceBox {
            vram_reserve_mib: Some(2048),
            cpu_cores: Some("0-17".into()),
            max_chunk: Some(1024),
            ..ResourceBox::default()
        };
        let merged = derive_stage_resource_box(Some(isl), &st, &ov);
        assert_eq!(merged.vram_reserve_mib, Some(2048));
        assert_eq!(merged.ram_keep_mib, Some(16 * 1024));
        assert_eq!(merged.cpu_cores.as_deref(), Some("0-17"));
        assert_eq!(merged.max_chunk, Some(1024));
    }

    #[test]
    fn zero_ram_budget_unit_propagates_zero_for_pure_vram_mode() {
        let toml = r#"
        [cluster]
        host = "rtx_box"
        leader = "rtx_box.gpu1"
        [islands.rtx_box]
        address = "192.0.2.20:30550"
        [islands.rtx_box.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        sys_ram   = { use = true, budget = "0", by = "gpu1" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let st = sample_assignment("gpu1", 12 * 1024 * MIB, 0);
        let rb = derive_stage_resource_box(Some(&norm.islands["rtx_box"]), &st, &ResourceBox::default());
        assert_eq!(rb.ram_budget_bytes, Some(0));
    }

    #[test]
    fn vram_only_stage_without_sys_ram_binding_derives_zero_ram_budget_and_allows_override() {
        let toml = r#"
        [cluster]
        host = "dual_box"
        leader = "dual_box.gpu1"
        [islands.dual_box]
        address = "192.0.2.20:30550"
        [islands.dual_box.units]
        gpu1_vram = { use = true, budget = "-1728MiB" }
        gpu2_vram = { use = true, budget = "10GiB" }
        sys_ram   = { use = true, budget = "-16GiB", spill = "0", by = "gpu1" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let isl = &norm.islands["dual_box"];

        // gpu1 owns LeaveMargin sys_ram (vram > 0, ram > 0) -> emits ram_keep_mib only, omits ram_budget_bytes.
        let st1 = sample_assignment("gpu1", 14 * 1024 * MIB, 32 * 1024 * MIB);
        let rb1 = derive_stage_resource_box(Some(isl), &st1, &ResourceBox::default());
        assert_eq!(rb1.vram_reserve_mib, Some(1728));
        assert_eq!(rb1.vram_budget_bytes, None);
        assert_eq!(rb1.ram_keep_mib, Some(16 * 1024));
        assert_eq!(rb1.ram_budget_bytes, None);

        // gpu2 is VRAM-only (vram > 0, ram == 0, no sys_ram bound) -> explicit Some(0).
        let st2 = sample_assignment("gpu2", 10 * 1024 * MIB, 0);
        let rb2 = derive_stage_resource_box(Some(isl), &st2, &ResourceBox::default());
        assert_eq!(rb2.vram_budget_bytes, Some(10 * 1024 * MIB));
        assert_eq!(rb2.ram_budget_bytes, Some(0));

        // Even with island = None, a VRAM-only assignment still gets ram_budget_bytes = Some(0).
        let rb2_no_isl = derive_stage_resource_box(None, &st2, &ResourceBox::default());
        assert_eq!(rb2_no_isl.ram_budget_bytes, Some(0));

        // Explicit CLI/tune override still wins over derived Some(0).
        let ov = ResourceBox {
            ram_budget_bytes: Some(4 * 1024 * MIB),
            ..ResourceBox::default()
        };
        let rb2_ov = derive_stage_resource_box(Some(isl), &st2, &ov);
        assert_eq!(rb2_ov.ram_budget_bytes, Some(4 * 1024 * MIB));

        // build_worker_argv emits `--ram-budget-bytes 0` for VRAM-only stages.
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 30553);
        let argv = build_worker_argv(&WorkerLaunchSpec {
            stage_addr: addr,
            responder_id: "dual_box.stage_1",
            model_path: Path::new("model.gguf"),
            stage_id: 1,
            role: StageRole::Tail,
            head_output: false,
            first_layer: 20,
            end_layer: 40,
            manifest_id_hex: &"aa".repeat(32),
            slice_sha256_hex: &"bb".repeat(32),
            plan_epoch: 1,
            backend: "cuda",
            device: 1,
            devices: &[],
            device_vram_budgets: &[],
            device_splits: &[],
            wire_quant: "q8_0",
            ctx_len: 8192,
            kv_cache: None,
            tap_layers: &[],
            drafter: None,
            draft_model: None,
            resource_box: &rb2,
            engine_args: &[],
            trace_stage: false,
            trace_stage_log: None,
            io_timeout_secs: None,
        })
        .unwrap();
        assert!(argv.windows(2).any(|w| w == ["--ram-budget-bytes", "0"]));
    }

    #[test]
    fn builds_engine_neutral_argv_with_omitted_box_fields_and_passthrough_tail() {
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 30552);
        let rb = ResourceBox {
            vram_reserve_mib: Some(1728),
            ram_budget_bytes: Some(24 * 1024 * MIB),
            cpu_cores: Some("8".into()),
            ..ResourceBox::default()
        };
        let raw = vec!["--adapt-every".to_string(), "64".to_string()];
        let argv = build_worker_argv(&WorkerLaunchSpec {
            stage_addr: addr,
            responder_id: "rtx_box.stage_0",
            model_path: Path::new("model.gguf"),
            stage_id: 0,
            role: StageRole::Head,
            head_output: false,
            first_layer: 0,
            end_layer: 40,
            manifest_id_hex: &"aa".repeat(32),
            slice_sha256_hex: &"bb".repeat(32),
            plan_epoch: 1,
            backend: "cuda",
            device: 0,
            devices: &[],
            device_vram_budgets: &[],
            device_splits: &[],
            wire_quant: "q8_0",
            ctx_len: 65536,
            kv_cache: Some("q8"),
            tap_layers: &[5, 15],
            drafter: Some("dflash2"),
            draft_model: None,
            resource_box: &rb,
            engine_args: &raw,
            trace_stage: false,
            trace_stage_log: None,
            io_timeout_secs: None,
        })
        .unwrap();

        assert!(argv.windows(2).any(|w| w == ["--vram-reserve-mib", "1728"]));
        assert!(argv.windows(2).any(|w| w == ["--cpu-cores", "8"]));
        assert!(!argv.contains(&"--max-chunk".to_string()));
        assert!(!argv.contains(&"--max-window".to_string()));
        assert!(!argv.contains(&"--tuning-profile".to_string()));
        let sep = argv.iter().position(|a| a == "--").unwrap();
        assert_eq!(&argv[sep + 1..], &["--adapt-every", "64"]);
        assert!(!argv.contains(&"--devices".to_string()));
        assert!(!argv.contains(&"--device-vram-budgets".to_string()));
        assert!(!argv.contains(&"--device-splits".to_string()));
    }

    #[test]
    fn builds_multi_device_argv_and_keeps_single_device_byte_identical() {
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 30554);
        let rb = ResourceBox::default();
        let make_spec = |devices: &'static [usize],
                         budgets: &'static [u64],
                         splits: &'static [u32]| WorkerLaunchSpec {
            stage_addr: addr,
            responder_id: "dual_box.stage_0",
            model_path: Path::new("model.gguf"),
            stage_id: 0,
            role: StageRole::Head,
            head_output: false,
            first_layer: 0,
            end_layer: 48,
            manifest_id_hex: "aa",
            slice_sha256_hex: "bb",
            plan_epoch: 1,
            backend: "cuda",
            device: 0,
            devices,
            device_vram_budgets: budgets,
            device_splits: splits,
            wire_quant: "q8_0",
            ctx_len: 8192,
            kv_cache: None,
            tap_layers: &[],
            drafter: None,
            draft_model: None,
            resource_box: &rb,
            engine_args: &[],
            trace_stage: false,
            trace_stage_log: None,
            io_timeout_secs: None,
        };

        // Single-device (`devices` empty or 1-element) emits byte-identical argv without multi-device flags.
        let argv_empty = build_worker_argv(&make_spec(&[], &[], &[])).unwrap();
        let argv_single = build_worker_argv(&make_spec(&[0], &[12 * 1024 * MIB], &[])).unwrap();
        assert_eq!(argv_empty, argv_single);
        assert!(argv_empty.windows(2).any(|w| w == ["--device", "0"]));
        assert!(!argv_empty.contains(&"--devices".to_string()));
        assert!(!argv_empty.contains(&"--device-vram-budgets".to_string()));
        assert!(!argv_empty.contains(&"--device-splits".to_string()));

        // Multi-device auto-split (`device_splits` empty) emits --device, --devices, --device-vram-budgets only.
        let argv_auto = build_worker_argv(&make_spec(
            &[0, 1],
            &[12 * 1024 * MIB, 10 * 1024 * MIB],
            &[],
        ))
        .unwrap();
        assert!(argv_auto.windows(2).any(|w| w == ["--device", "0"]));
        assert!(argv_auto.windows(2).any(|w| w == ["--devices", "0,1"]));
        assert!(argv_auto.windows(2).any(|w| {
            w == [
                "--device-vram-budgets",
                &format!("{},{}", 12 * 1024 * MIB, 10 * 1024 * MIB),
            ]
        }));
        assert!(!argv_auto.contains(&"--device-splits".to_string()));

        // Multi-device manual-split emits --device-splits as well.
        let argv_manual = build_worker_argv(&make_spec(
            &[1, 0],
            &[10 * 1024 * MIB, 14 * 1024 * MIB],
            &[18],
        ))
        .unwrap();
        assert!(argv_manual.windows(2).any(|w| w == ["--device", "0"]));
        assert!(argv_manual.windows(2).any(|w| w == ["--devices", "1,0"]));
        assert!(argv_manual.windows(2).any(|w| w == ["--device-splits", "18"]));

        // Mismatched lengths fail cleanly.
        assert!(build_worker_argv(&make_spec(&[0, 1], &[12 * 1024 * MIB], &[])).is_err());
        assert!(build_worker_argv(&make_spec(&[0, 1], &[], &[10, 20])).is_err());
    }

    #[test]
    fn derives_coalesced_stage_resource_box_for_hybrid_and_pure_vram_groups() {
        let toml = r#"
        [cluster]
        host = "dual_box"
        leader = "dual_box.gpu1"
        [islands.dual_box]
        address = "192.0.2.20:30550"
        [islands.dual_box.units]
        gpu1_vram = { use = true, budget = "-1728MiB" }
        gpu2_vram = { use = true, budget = "-2048MiB" }
        sys_ram   = { use = true, budget = "-16GiB", spill = "0", by = "gpu1" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let isl = &norm.islands["dual_box"];

        let st1 = sample_assignment("gpu1", 14 * 1024 * MIB, 32 * 1024 * MIB);
        let st2 = sample_assignment("gpu2", 10 * 1024 * MIB, 0);

        // Single-stage delegates identically to derive_stage_resource_box.
        assert_eq!(
            derive_coalesced_stage_resource_box(Some(isl), std::slice::from_ref(&st1), &ResourceBox::default()),
            derive_stage_resource_box(Some(isl), &st1, &ResourceBox::default())
        );

        // Coalesced hybrid group (gpu1 has LeaveMargin RAM, gpu2 is VRAM-only): max reserves, omits LeaveMargin budget-bytes, preserves spill=0.
        let rb_hybrid = derive_coalesced_stage_resource_box(
            Some(isl),
            &[st1.clone(), st2.clone()],
            &ResourceBox::default(),
        );
        assert_eq!(rb_hybrid.vram_budget_bytes, None);
        assert_eq!(rb_hybrid.vram_reserve_mib, Some(2048));
        assert_eq!(rb_hybrid.ram_keep_mib, Some(16 * 1024));
        assert_eq!(rb_hybrid.ram_budget_bytes, None);
        assert_eq!(rb_hybrid.spill_budget_bytes, Some(0));

        // Coalesced pure-VRAM group (both RAM == 0): emits ram_budget_bytes = Some(0).
        let st1_vram_only = sample_assignment("gpu1", 14 * 1024 * MIB, 0);
        let rb_pure = derive_coalesced_stage_resource_box(
            Some(isl),
            &[st1_vram_only, st2],
            &ResourceBox::default(),
        );
        assert_eq!(rb_pure.vram_budget_bytes, None);
        assert_eq!(rb_pure.vram_reserve_mib, Some(2048));
        assert_eq!(rb_pure.ram_budget_bytes, Some(0));

        // Explicit overrides still apply on top of coalesced values.
        let ov = ResourceBox {
            ram_budget_bytes: Some(8 * 1024 * MIB),
            max_chunk: Some(512),
            ..ResourceBox::default()
        };
        let rb_ov = derive_coalesced_stage_resource_box(Some(isl), &[st1], &ov);
        assert_eq!(rb_ov.ram_budget_bytes, Some(8 * 1024 * MIB));
        assert_eq!(rb_ov.max_chunk, Some(512));
    }

    #[test]
    fn coalesced_resource_box_avoids_double_counting_shared_auto_sys_ram() {
        // Default `sys_ram` (`by = "auto"`) assigns the full 48 GiB shared pool to BOTH stages.
        let toml_auto = r#"
        [cluster]
        host = "dual_box"
        leader = "dual_box.gpu1"
        [islands.dual_box]
        address = "192.0.2.20:30550"
        [islands.dual_box.units]
        gpu1_vram = { use = true, budget = "14GiB" }
        gpu2_vram = { use = true, budget = "10GiB" }
        sys_ram   = { use = true, budget = "free:75%", spill = "0" }
        "#;
        let norm_auto = ClusterConfig::parse_accord_toml(toml_auto)
            .unwrap()
            .validate()
            .unwrap();
        let isl_auto = &norm_auto.islands["dual_box"];
        let st1 = sample_assignment("gpu1", 14 * 1024 * MIB, 48 * 1024 * MIB);
        let st2 = sample_assignment("gpu2", 10 * 1024 * MIB, 48 * 1024 * MIB);

        let rb_auto = derive_coalesced_stage_resource_box(
            Some(isl_auto),
            &[st1.clone(), st2.clone()],
            &ResourceBox::default(),
        );
        assert_eq!(rb_auto.vram_budget_bytes, Some(24 * 1024 * MIB));
        assert_eq!(
            rb_auto.ram_budget_bytes,
            Some(48 * 1024 * MIB),
            "shared by=auto sys_ram MUST NOT be double-counted to 96 GiB"
        );
        assert_eq!(rb_auto.ram_keep_mib, None);
        assert_eq!(rb_auto.vram_reserve_mib, None);

        // When island config is absent (`None`), also use max rather than double-counting.
        let rb_none = derive_coalesced_stage_resource_box(
            None,
            &[st1, st2],
            &ResourceBox::default(),
        );
        assert_eq!(rb_none.ram_budget_bytes, Some(48 * 1024 * MIB));

        // Distinct explicitly bound RAM units (`by = "gpu1"` + `by = "gpu2"`) still sum cleanly.
        let toml_distinct = r#"
        [cluster]
        host = "dual_box"
        leader = "dual_box.gpu1"
        [islands.dual_box]
        address = "192.0.2.20:30550"
        [islands.dual_box.units]
        gpu1_vram = { use = true, budget = "14GiB" }
        gpu2_vram = { use = true, budget = "10GiB" }
        gpu1_ram  = { use = true, budget = "16GiB", by = "gpu1" }
        gpu2_ram  = { use = true, budget = "8GiB", by = "gpu2" }
        "#;
        let norm_distinct = ClusterConfig::parse_accord_toml(toml_distinct)
            .unwrap()
            .validate()
            .unwrap();
        let st1_d = sample_assignment("gpu1", 14 * 1024 * MIB, 16 * 1024 * MIB);
        let st2_d = sample_assignment("gpu2", 10 * 1024 * MIB, 8 * 1024 * MIB);
        let rb_distinct = derive_coalesced_stage_resource_box(
            Some(&norm_distinct.islands["dual_box"]),
            &[st1_d, st2_d],
            &ResourceBox::default(),
        );
        assert_eq!(rb_distinct.ram_budget_bytes, Some(24 * 1024 * MIB));
    }

    #[test]
    fn leave_margin_argv_emits_reserve_and_keep_only_without_budget_bytes() {
        let toml = r#"
        [cluster]
        host = "win_pc"
        leader = "win_pc.gpu1"
        [islands.win_pc]
        address = "192.0.2.20:30550"
        [islands.win_pc.units]
        gpu1_vram = { use = true, budget = "-1728MiB" }
        sys_ram   = { use = true, budget = "-16GiB", by = "gpu1" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let st = sample_assignment("gpu1", 12 * 1024 * MIB, 40 * 1024 * MIB);
        let rb = derive_stage_resource_box(Some(&norm.islands["win_pc"]), &st, &ResourceBox::default());
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 30555);
        let argv = build_worker_argv(&WorkerLaunchSpec {
            stage_addr: addr,
            responder_id: "win_pc.stage_0",
            model_path: Path::new("model.gguf"),
            stage_id: 0,
            role: StageRole::Head,
            head_output: false,
            first_layer: 0,
            end_layer: 40,
            manifest_id_hex: "aa",
            slice_sha256_hex: "bb",
            plan_epoch: 1,
            backend: "cuda",
            device: 0,
            devices: &[],
            device_vram_budgets: &[],
            device_splits: &[],
            wire_quant: "q8_0",
            ctx_len: 8192,
            kv_cache: None,
            tap_layers: &[],
            drafter: None,
            draft_model: None,
            resource_box: &rb,
            engine_args: &[],
            trace_stage: false,
            trace_stage_log: None,
            io_timeout_secs: None,
        })
        .unwrap();
        assert!(argv.windows(2).any(|w| w == ["--vram-reserve-mib", "1728"]));
        assert!(argv.windows(2).any(|w| w == ["--ram-keep-mib", "16384"]));
        assert!(!argv.contains(&"--vram-budget-bytes".to_string()));
        assert!(!argv.contains(&"--ram-budget-bytes".to_string()));
    }

    #[test]
    fn head_output_argv_emits_flag_on_stage0_and_stage_role_on_remote_tail() {
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 30556);
        let rb = ResourceBox::default();
        let stage0_argv = build_worker_argv(&WorkerLaunchSpec {
            stage_addr: addr,
            responder_id: "pc.stage_0",
            model_path: Path::new("model.gguf"),
            stage_id: 0,
            role: StageRole::Head,
            head_output: true,
            first_layer: 0,
            end_layer: 30,
            manifest_id_hex: "aa",
            slice_sha256_hex: "bb",
            plan_epoch: 1,
            backend: "cuda",
            device: 0,
            devices: &[],
            device_vram_budgets: &[],
            device_splits: &[],
            wire_quant: "q8_0",
            ctx_len: 8192,
            kv_cache: None,
            tap_layers: &[],
            drafter: Some("dflash2"),
            draft_model: Some((Path::new("draft.gguf"), "cc")),
            resource_box: &rb,
            engine_args: &[],
            trace_stage: false,
            trace_stage_log: None,
            io_timeout_secs: None,
        })
        .unwrap();
        assert!(stage0_argv.windows(2).any(|w| w == ["--role", "head"]));
        assert!(stage0_argv.contains(&"--head-output".to_string()));
        assert!(stage0_argv.windows(2).any(|w| w == ["--drafter", "dflash2"]));
        assert!(stage0_argv.windows(2).any(|w| w == ["--draft-model", "draft.gguf"]));

        // Final stage under HeadOutput runs with `--role stage`, no `--head-output`, no draft model.
        let stage1_argv = build_worker_argv(&WorkerLaunchSpec {
            stage_addr: addr,
            responder_id: "edge.stage_1",
            model_path: Path::new("slice_stage.gguf"),
            stage_id: 1,
            role: StageRole::Stage,
            head_output: false,
            first_layer: 30,
            end_layer: 40,
            manifest_id_hex: "aa",
            slice_sha256_hex: "dd",
            plan_epoch: 1,
            backend: "cpu",
            device: 0,
            devices: &[],
            device_vram_budgets: &[],
            device_splits: &[],
            wire_quant: "q8_0",
            ctx_len: 8192,
            kv_cache: None,
            tap_layers: &[35],
            drafter: Some("none"),
            draft_model: None,
            resource_box: &rb,
            engine_args: &[],
            trace_stage: false,
            trace_stage_log: None,
            io_timeout_secs: None,
        })
        .unwrap();
        assert!(stage1_argv.windows(2).any(|w| w == ["--role", "stage"]));
        assert!(!stage1_argv.contains(&"--head-output".to_string()));
        assert!(stage1_argv.windows(2).any(|w| w == ["--drafter", "none"]));
        assert!(!stage1_argv.contains(&"--draft-model".to_string()));
        assert!(stage1_argv.windows(2).any(|w| w == ["--tap-layers", "35"]));

        // `--head-output` on non-Head role or first_layer > 0 MUST fail closed.
        assert!(
            build_worker_argv(&WorkerLaunchSpec {
                stage_addr: addr,
                responder_id: "edge.stage_1",
                model_path: Path::new("slice_stage.gguf"),
                stage_id: 1,
                role: StageRole::Stage,
                head_output: true,
                first_layer: 30,
                end_layer: 40,
                manifest_id_hex: "aa",
                slice_sha256_hex: "dd",
                plan_epoch: 1,
                backend: "cpu",
                device: 0,
                devices: &[],
                device_vram_budgets: &[],
                device_splits: &[],
                wire_quant: "q8_0",
                ctx_len: 8192,
                kv_cache: None,
                tap_layers: &[],
                drafter: None,
                draft_model: None,
                resource_box: &rb,
                engine_args: &[],
                trace_stage: false,
                trace_stage_log: None,
                io_timeout_secs: None,
            })
            .is_err()
        );
    }

    #[test]
    fn derives_stage_resource_box_from_resolved_island_budget() {
        use accord_planner::{
            IslandHardwareReport, MemoryBudgetOverrides, UnitHardwareReport, resolve_island_budget,
        };
        use std::collections::BTreeMap;

        let gib = 1024 * MIB;
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.20:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "-1728MiB" }
        sys_ram   = { use = true, budget = "free:65%", by = "gpu1" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let isl = &norm.islands["pc"];
        let hw = IslandHardwareReport {
            units: BTreeMap::from([
                (
                    "gpu1_vram".into(),
                    UnitHardwareReport::new(16 * gib, 14 * gib)
                        .with_backing(ComputeBacking::DiscreteVram),
                ),
                ("sys_ram".into(), UnitHardwareReport::new(64 * gib, 60 * gib)),
            ]),
            os: Some("windows".into()),
            shared_ram_total_bytes: Some(64 * gib),
            shared_ram_free_bytes: Some(60 * gib),
            ..Default::default()
        };
        let resolved = resolve_island_budget(
            isl,
            &hw,
            &MemoryBudgetOverrides {
                ram_budget_bytes: Some(59 * gib),
                ..Default::default()
            },
            false,
        )
        .unwrap();
        let st = sample_assignment("gpu1", 14 * gib - 1728 * MIB, 58 * gib);
        let ov = ResourceBox {
            ram_budget_bytes: Some(59 * gib),
            cpu_cores: Some("0-17".into()),
            max_chunk: Some(512),
            ..Default::default()
        };
        let rb = derive_stage_resource_box_from_budget(Some(isl), &resolved, &st, &ov);
        assert_eq!(rb.vram_reserve_mib, Some(1728));
        assert_eq!(rb.vram_budget_bytes, None);
        assert_eq!(rb.ram_budget_bytes, Some(58 * gib));
        assert_eq!(rb.cpu_cores.as_deref(), Some("0-17"));
        assert_eq!(rb.max_chunk, Some(512));
    }

    #[test]
    fn worker_argv_emits_default_and_custom_io_timeout_secs() {
        let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 30558);
        let rb = ResourceBox::default();
        let make = |io_timeout_secs| {
            build_worker_argv(&WorkerLaunchSpec {
                stage_addr: addr,
                responder_id: "pc.stage_0",
                model_path: Path::new("model.gguf"),
                stage_id: 0,
                role: StageRole::Head,
                head_output: false,
                first_layer: 0,
                end_layer: 4,
                manifest_id_hex: "aa",
                slice_sha256_hex: "bb",
                plan_epoch: 1,
                backend: "cpu",
                device: 0,
                devices: &[],
                device_vram_budgets: &[],
                device_splits: &[],
                wire_quant: "q8_0",
                ctx_len: 4096,
                kv_cache: None,
                tap_layers: &[],
                drafter: None,
                draft_model: None,
                resource_box: &rb,
                engine_args: &[],
                trace_stage: false,
                trace_stage_log: None,
                io_timeout_secs,
            })
            .unwrap()
        };
        assert!(make(None).windows(2).any(|w| w == ["--io-timeout-secs", "600"]));
        assert!(make(Some(1200)).windows(2).any(|w| w == ["--io-timeout-secs", "1200"]));

        let err_zero = build_worker_argv(&WorkerLaunchSpec {
            stage_addr: addr,
            responder_id: "pc.stage_0",
            model_path: Path::new("model.gguf"),
            stage_id: 0,
            role: StageRole::Head,
            head_output: false,
            first_layer: 0,
            end_layer: 4,
            manifest_id_hex: "aa",
            slice_sha256_hex: "bb",
            plan_epoch: 1,
            backend: "cpu",
            device: 0,
            devices: &[],
            device_vram_budgets: &[],
            device_splits: &[],
            wire_quant: "q8_0",
            ctx_len: 4096,
            kv_cache: None,
            tap_layers: &[],
            drafter: None,
            draft_model: None,
            resource_box: &rb,
            engine_args: &[],
            trace_stage: false,
            trace_stage_log: None,
            io_timeout_secs: Some(0),
        })
        .unwrap_err()
        .to_string();
        assert!(
            err_zero.contains("io_timeout_secs"),
            "io_timeout_secs == Some(0) must be rejected, got: {err_zero}"
        );
    }
}
