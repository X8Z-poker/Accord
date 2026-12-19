//! Output-owner topology (`HeadOutput` vs `TailOutput`) resolution and stage role helpers for
//! `accord up`.
//!
//! - **Inputs**: [`OutputOwnerMode`] (`auto`, `tail`, `head`), validated [`NormalizedCluster`],
//!   local plugin capabilities, manual layer pins, and resolved [`CoalescedStageLaunch`] stages.
//! - **Outputs**: pre-plan `output_at_head` hint, authoritative post-coalesce `head_output`
//!   decision, and per-stage [`StageRole`] / [`SliceRole`] mappings.
//! - **Invariants**:
//!   - Single-stage runs (`N < 2`) never set `head_output = true` (Stage 0 already owns the full
//!     model natively and `--head-output` is invalid when `end_layer == total_layers`).
//!   - Explicit `--output-owner head` on `N >= 2` fails closed if Stage 0 is not on `host_island`
//!     or its plugin does not advertise `head_output: true`.

use crate::cli_args::OutputOwnerMode;
use crate::manual_plan::ManualLayerPin;
use crate::plugin_caps::PluginCapabilities;
use crate::stage_coalesce::CoalescedStageLaunch;
use accord_config::{IslandRole, NormalizedCluster};
use accord_gguf::SliceRole;
use accord_wire::StageRole;
use anyhow::{Result, ensure};

/// Decide whether the stage planner should budget `output_head_bytes` and `external_drafter_bytes`
/// on Stage 0 (`output_at_head = true`) BEFORE running DP or manual footprint estimation.
///
/// Always followed by [`resolve_effective_head_output`] once coalesced stages and per-stage
/// plugin capabilities are finalized; if the post-coalesce decision differs, `plan_and_coalesce`
/// re-runs planning once so VRAM/RAM budgets match the launched topology exactly.
pub(crate) fn should_plan_output_at_head(
    mode: OutputOwnerMode,
    norm: &NormalizedCluster,
    local_engine_caps: Option<&PluginCapabilities>,
    manual_pins: &[ManualLayerPin],
) -> bool {
    match mode {
        OutputOwnerMode::Tail => false,
        OutputOwnerMode::Head => {
            if norm.leader_island != norm.host_island {
                return false;
            }
            if !manual_pins.is_empty() {
                return manual_pins.len() >= 2;
            }
            true
        }
        OutputOwnerMode::Auto => {
            if norm.leader_island != norm.host_island {
                return false;
            }
            if !local_engine_caps.is_some_and(|c| c.head_output) {
                return false;
            }
            if !manual_pins.is_empty() {
                if manual_pins.len() < 2 {
                    return false;
                }
                let mut sorted: Vec<&ManualLayerPin> = manual_pins.iter().collect();
                sorted.sort_by_key(|p| (p.first_layer, p.end_layer));
                return sorted[0].island_id == norm.host_island
                    && sorted[sorted.len() - 1].island_id != norm.host_island;
            }
            norm.islands.iter().any(|(id, isl)| {
                id != &norm.host_island && isl.enabled && isl.role != IslandRole::Expert
            })
        }
    }
}

/// Resolve the authoritative `HeadOutput` vs `TailOutput` flag from coalesced stages and their
/// resolved engine capabilities.
///
/// - `N < 2`: returns `Ok(false)` (single-stage owns embedding + output natively).
/// - `OutputOwnerMode::Tail`: returns `Ok(false)`.
/// - `OutputOwnerMode::Head`: requires Stage 0 on `host_island` with plugin `head_output: true`.
/// - `OutputOwnerMode::Auto`: selects `true` when `N >= 2`, Stage 0 is on `host_island` with
///   plugin `head_output: true`, and Stage `N-1` is on a remote island; otherwise `false`.
pub(crate) fn resolve_effective_head_output(
    mode: OutputOwnerMode,
    coalesced_stages: &[CoalescedStageLaunch],
    host_island: &str,
) -> Result<bool> {
    if coalesced_stages.len() < 2 {
        return Ok(false);
    }
    let stage0 = &coalesced_stages[0];
    let last = &coalesced_stages[coalesced_stages.len() - 1];
    let stage0_is_host = stage0.stage.island_id == host_island;
    let last_is_remote = last.stage.island_id != host_island;
    let stage0_supports_ho = stage0
        .engine
        .capabilities
        .as_ref()
        .is_some_and(|c| c.head_output);

    match mode {
        OutputOwnerMode::Tail => Ok(false),
        OutputOwnerMode::Head => {
            ensure!(
                stage0_is_host,
                "--output-owner head requires Stage 0 ({}) to run on local Host island '{host_island}'",
                stage0.stage.stage_id
            );
            ensure!(
                stage0_supports_ho,
                "--output-owner head requires Stage 0 engine '{}' to advertise `head_output: true` in --accord-capabilities; pass `--output-owner tail` or update the plugin",
                stage0.engine.engine_label
            );
            Ok(true)
        }
        OutputOwnerMode::Auto => Ok(stage0_is_host && last_is_remote && stage0_supports_ho),
    }
}

/// Wire [`StageRole`] for stage `idx` out of `total_stages` under `head_output`.
///
/// Under `HeadOutput` (`head_output == true`), Stage 0 has `StageRole::Head` (with `--head-output`)
/// and every downstream stage `1..total_stages` (including the final stage!) has `StageRole::Stage`.
pub(crate) fn stage_wire_role_for_topology(
    idx: usize,
    total_stages: usize,
    head_output: bool,
) -> StageRole {
    if idx == 0 {
        StageRole::Head
    } else if idx + 1 == total_stages && !head_output {
        StageRole::Tail
    } else {
        StageRole::Stage
    }
}

/// GGUF [`SliceRole`] matching [`stage_wire_role_for_topology`].
pub(crate) fn stage_slice_role_for_topology(
    idx: usize,
    total_stages: usize,
    head_output: bool,
) -> SliceRole {
    match stage_wire_role_for_topology(idx, total_stages, head_output) {
        StageRole::Head if head_output || total_stages <= 1 => SliceRole::Head,
        StageRole::Head => SliceRole::HeadEmbed,
        StageRole::Tail => SliceRole::Tail,
        _ => SliceRole::Stage,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage_coalesce::ResolvedStageEngine;
    use accord_config::ClusterConfig;
    use accord_planner::{
        ComputeBacking, FourPoolUsage, StageAssignment, StageRole as PlannerStageRole,
    };

    fn mk_launch(
        island: &str,
        first: usize,
        end: usize,
        head_output_cap: Option<bool>,
    ) -> CoalescedStageLaunch {
        let stage = StageAssignment {
            stage_id: format!("{island}.gpu1"),
            island_id: island.into(),
            compute_id: "gpu1".into(),
            address: "192.0.2.10:30550".into(),
            role: if first == 0 {
                PlannerStageRole::Leader
            } else {
                PlannerStageRole::Worker
            },
            backing: ComputeBacking::DiscreteVram,
            tier: 1,
            is_uma: false,
            device_id: None,
            adapter_id: Some("cuda:0".into()),
            backend: Some("cuda".into()),
            device_index: 0,
            est_bw_bps: 500_000_000_000,
            first_layer: first,
            end_layer: end,
            pools: FourPoolUsage::default(),
            vram_used_bytes: 0,
            ram_used_bytes: 0,
            vram_cap_bytes: 12 * 1024 * 1024 * 1024,
            ram_cap_bytes: 0,
            cache_cap_bytes: None,
            compute_work: 1,
        };
        CoalescedStageLaunch {
            constituent_stages: vec![stage.clone()],
            stage,
            resolved_backend: "cuda".into(),
            devices: vec![],
            device_vram_budgets: vec![],
            device_splits: vec![],
            manual_device_ranges: vec![],
            engine: ResolvedStageEngine {
                engine_identity: format!("{island}:engine"),
                engine_label: "accord-engine-test".into(),
                local_bin: None,
                capabilities: head_output_cap.map(|ho| PluginCapabilities {
                    plugin: "accord-engine-test".into(),
                    head_output: ho,
                    ..Default::default()
                }),
            },
        }
    }

    #[test]
    fn resolve_effective_head_output_covers_auto_tail_head_and_error_guards() {
        // 1. Single stage always resolves false (already owns output natively).
        let single = vec![mk_launch("host_pc", 0, 40, Some(true))];
        assert!(!resolve_effective_head_output(OutputOwnerMode::Auto, &single, "host_pc").unwrap());
        assert!(!resolve_effective_head_output(OutputOwnerMode::Head, &single, "host_pc").unwrap());
        assert!(!resolve_effective_head_output(OutputOwnerMode::Tail, &single, "host_pc").unwrap());

        // 2. Host Stage 0 (head_output: true) + Remote Stage 1 -> Auto selects HeadOutput; Tail forces false.
        let host_remote = vec![
            mk_launch("host_pc", 0, 30, Some(true)),
            mk_launch("edge_node", 30, 40, Some(false)),
        ];
        assert!(
            resolve_effective_head_output(OutputOwnerMode::Auto, &host_remote, "host_pc").unwrap()
        );
        assert!(
            resolve_effective_head_output(OutputOwnerMode::Head, &host_remote, "host_pc").unwrap()
        );
        assert!(
            !resolve_effective_head_output(OutputOwnerMode::Tail, &host_remote, "host_pc").unwrap()
        );

        // 3. Host Stage 0 lacks head_output: true -> Auto falls back to TailOutput; explicit Head fails closed.
        let host_old_plugin = vec![
            mk_launch("host_pc", 0, 30, Some(false)),
            mk_launch("edge_node", 30, 40, Some(false)),
        ];
        assert!(
            !resolve_effective_head_output(OutputOwnerMode::Auto, &host_old_plugin, "host_pc")
                .unwrap()
        );
        assert!(
            resolve_effective_head_output(OutputOwnerMode::Head, &host_old_plugin, "host_pc")
                .is_err()
        );

        // 4. Dual local GPUs on Host -> Auto keeps TailOutput, explicit Head allows HeadOutput.
        let dual_local = vec![
            mk_launch("host_pc", 0, 20, Some(true)),
            mk_launch("host_pc", 20, 40, Some(true)),
        ];
        assert!(
            !resolve_effective_head_output(OutputOwnerMode::Auto, &dual_local, "host_pc").unwrap()
        );
        assert!(
            resolve_effective_head_output(OutputOwnerMode::Head, &dual_local, "host_pc").unwrap()
        );

        // 5. Remote Stage 0 + Host Stage 1 -> Auto keeps TailOutput; explicit Head fails closed.
        let remote_head = vec![
            mk_launch("edge_node", 0, 10, Some(true)),
            mk_launch("host_pc", 10, 40, Some(true)),
        ];
        assert!(
            !resolve_effective_head_output(OutputOwnerMode::Auto, &remote_head, "host_pc").unwrap()
        );
        assert!(
            resolve_effective_head_output(OutputOwnerMode::Head, &remote_head, "host_pc").is_err()
        );
    }

    #[test]
    fn stage_roles_and_preplan_hint_match_head_output_vs_tail_output() {
        assert_eq!(stage_wire_role_for_topology(0, 3, true), StageRole::Head);
        assert_eq!(stage_wire_role_for_topology(1, 3, true), StageRole::Stage);
        assert_eq!(stage_wire_role_for_topology(2, 3, true), StageRole::Stage);
        assert_eq!(stage_slice_role_for_topology(0, 3, true), SliceRole::Head);
        assert_eq!(stage_slice_role_for_topology(2, 3, true), SliceRole::Stage);

        assert_eq!(stage_wire_role_for_topology(0, 3, false), StageRole::Head);
        assert_eq!(stage_slice_role_for_topology(0, 3, false), SliceRole::HeadEmbed);
        assert_eq!(stage_slice_role_for_topology(0, 1, false), SliceRole::Head);
        assert_eq!(stage_wire_role_for_topology(1, 3, false), StageRole::Stage);
        assert_eq!(stage_wire_role_for_topology(2, 3, false), StageRole::Tail);
        assert_eq!(stage_slice_role_for_topology(2, 3, false), SliceRole::Tail);

        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        [islands.edge]
        address = "192.0.2.11:30550"
        [islands.edge.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let caps_ho = PluginCapabilities {
            plugin: "accord-engine-test".into(),
            head_output: true,
            ..Default::default()
        };
        let caps_no = PluginCapabilities::default();
        assert!(should_plan_output_at_head(
            OutputOwnerMode::Auto,
            &norm,
            Some(&caps_ho),
            &[]
        ));
        assert!(!should_plan_output_at_head(
            OutputOwnerMode::Auto,
            &norm,
            Some(&caps_no),
            &[]
        ));
        assert!(!should_plan_output_at_head(
            OutputOwnerMode::Tail,
            &norm,
            Some(&caps_ho),
            &[]
        ));
        assert!(should_plan_output_at_head(
            OutputOwnerMode::Head,
            &norm,
            Some(&caps_no),
            &[]
        ));
    }
}
