//! Cluster island filtering, offline fallback policy, and 2-tier version checks for `accord up`.
//!
//! - **Inputs**: [`NormalizedCluster`], optional manual [`ManualLayerPin`] specs, `--strict` flag,
//!   and optional remote `Probe` protocol/CLI versions.
//! - **Outputs**: exact remote probe targets ([`RemoteProbePlan`]), [`OfflineDecision`],
//!   filtered [`NormalizedCluster`] ([`IslandFilterOutcome`]), and concise auto-split notices.
//! - **Submodules**: [`selection`] owns `--local`/`--only`/`--exclude`/`-g` island selection and
//!   2-tier protocol/CLI version compatibility checks (re-exported here).
//! - **Invariants**:
//!   - Manual pins skip unused remote islands completely (never dial unpinned remotes).
//!   - [`build_filtered_cluster_excluding`] never removes `norm.host_island`.

mod selection;

#[allow(unused_imports)]
pub use selection::{
    IslandSelectionFilter, IslandSelectionOutcome, LOCAL_ACRD_PROTOCOL_VERSION, LOCAL_CLI_VERSION,
    apply_island_selection_filter, check_remote_protocol_compat,
    check_remote_protocol_compat_with_cli,
};

use crate::manual_plan::{ManualLayerPin, extract_config_layer_pins, parse_cli_stage_layers};
use accord_config::{IslandRole, NormalizedCluster, NormalizedIsland, UnitKind};
use anyhow::{Result, bail};
use std::collections::BTreeSet;

/// Decision returned when a remote island cannot be reached during `accord up`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OfflineDecision {
    /// Soft-skip this unpinned remote island in default mode and emit a single-line warning.
    SkipWithWarning(String),
}

/// Aggregated result of filtering cluster islands for `accord up`.
#[derive(Clone, Debug, PartialEq)]
pub struct IslandFilterOutcome {
    pub filtered_cluster: NormalizedCluster,
    pub skipped_unused: Vec<String>,
    pub skipped_offline: Vec<(String, String)>,
    pub version_warnings: Vec<String>,
}

impl IslandFilterOutcome {
    /// Returns `true` when all remote islands were excluded and only `host_island` remains.
    #[cfg(test)]
    pub fn is_local_only_fallback(&self) -> bool {
        self.filtered_cluster.islands.len() == 1
            && self.filtered_cluster.islands.contains_key(&self.filtered_cluster.host_island)
            && !self.skipped_offline.is_empty()
    }

    /// Returns the list of offline island IDs that were soft-skipped.
    #[cfg(test)]
    pub fn skipped_offline_ids(&self) -> Vec<&str> {
        self.skipped_offline.iter().map(|(id, _)| id.as_str()).collect()
    }
}

/// Pre-connect plan describing which remote islands `accord up` should dial and which are unused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteProbePlan {
    /// Sorted remote island IDs that must be dialed and probed.
    pub required_remotes: Vec<String>,
    /// Sorted enabled remote compute island IDs skipped because manual pins do not reference them.
    pub skipped_unused: Vec<String>,
    /// Remote island IDs whose failure must fail closed even without `--strict`
    /// (explicitly pinned islands and any remote leader island).
    pub pinned_remotes: BTreeSet<String>,
}

impl RemoteProbePlan {
    /// Returns `true` if `island_id` is pinned by manual layer ranges or required as cluster leader.
    pub fn is_pinned_remote(&self, island_id: &str) -> bool {
        self.pinned_remotes.contains(island_id)
    }
}

/// Returns `true` when `isl` is enabled and declares at least one active compute unit
/// (discrete VRAM or UMA/CPU compute `sys_ram`).
pub fn island_has_compute(isl: &NormalizedIsland) -> bool {
    isl.enabled
        && isl.units.values().any(|u| {
            u.use_unit
                && (matches!(u.kind, UnitKind::Vram { .. })
                    || (u.kind == UnitKind::SysRam && u.by.is_uma_compute()))
        })
}

/// Returns `true` when `isl` is enabled and should be probed as a remote stage or expert island.
pub fn island_is_probe_target(isl: &NormalizedIsland) -> bool {
    isl.enabled && (isl.role == IslandRole::Expert || island_has_compute(isl))
}

/// Resolve explicit manual layer pins with CLI `--stage-layers` taking precedence over
/// config `layers = "start..end"` entries.
pub fn resolve_manual_pins(
    norm: &NormalizedCluster,
    cli_stage_layers: &[String],
) -> Result<Vec<ManualLayerPin>> {
    let cli_pins = parse_cli_stage_layers(cli_stage_layers)?;
    if !cli_pins.is_empty() {
        return Ok(cli_pins);
    }
    extract_config_layer_pins(norm)
}

/// Return the exact set of island IDs needed for `accord up`.
///
/// - When `manual_pins` is non-empty (`--stage-layers` or config `layers = "..."`), only
///   `norm.host_island` (if present) and the islands explicitly referenced by `manual_pins`
///   are included so unused remote islands are never dialed.
/// - When `manual_pins` is empty (auto-split mode), all enabled compute islands in `norm`
///   plus `norm.host_island` are included.
pub fn filter_islands_for_manual_pins(
    norm: &NormalizedCluster,
    manual_pins: &[ManualLayerPin],
) -> BTreeSet<String> {
    let mut needed = BTreeSet::new();
    if norm.islands.contains_key(&norm.host_island) {
        needed.insert(norm.host_island.clone());
    }

    if manual_pins.is_empty() {
        for (island_id, isl) in &norm.islands {
            if island_is_probe_target(isl) {
                needed.insert(island_id.clone());
            }
        }
        return needed;
    }

    for pin in manual_pins {
        if norm.islands.contains_key(&pin.island_id) {
            needed.insert(pin.island_id.clone());
        }
    }
    // Always keep enabled remote `role = "expert"` islands in the probe set even when
    // pipeline stages are pinned manually (e.g. Host-only stage pin + remote EP worker).
    for (island_id, isl) in &norm.islands {
        if isl.enabled && isl.role == IslandRole::Expert {
            needed.insert(island_id.clone());
        }
    }
    needed
}

/// Compute which remote compute islands to dial before opening any TCP sockets.
///
/// Separates remote compute islands into `required_remotes` and `skipped_unused`, and marks
/// explicitly pinned remotes (plus any remote cluster leader) in `pinned_remotes`.
pub fn plan_remote_probes(
    norm: &NormalizedCluster,
    manual_pins: &[ManualLayerPin],
) -> RemoteProbePlan {
    let has_manual_pins = !manual_pins.is_empty();
    let needed = filter_islands_for_manual_pins(norm, manual_pins);

    let mut required_remotes = Vec::new();
    let mut skipped_unused = Vec::new();
    let mut pinned_remotes = BTreeSet::new();

    for (island_id, isl) in &norm.islands {
        if island_id == &norm.host_island || !island_is_probe_target(isl) {
            continue;
        }
        if needed.contains(island_id) {
            required_remotes.push(island_id.clone());
            if (has_manual_pins && isl.role != IslandRole::Expert)
                || island_id == &norm.leader_island
            {
                pinned_remotes.insert(island_id.clone());
            }
        } else {
            skipped_unused.push(island_id.clone());
        }
    }

    RemoteProbePlan {
        required_remotes,
        skipped_unused,
        pinned_remotes,
    }
}

/// Decide whether an unreachable remote island should fail startup or be soft-skipped.
///
/// - If `strict || is_pinned`: returns `Err` with the underlying cause and an actionable `Hint:`.
/// - Otherwise: returns `Ok(OfflineDecision::SkipWithWarning(msg))` so bare `accord up`
///   continues planning across the remaining online machines (including local Host-only fallback).
pub fn handle_offline_remote_island(
    island_id: &str,
    peer_addr: &str,
    err_msg: &str,
    is_pinned: bool,
    strict: bool,
) -> Result<OfflineDecision> {
    let cause = err_msg.trim();
    let cause_text = if cause.is_empty() {
        "connection failed"
    } else {
        cause
    };

    if strict && is_pinned {
        bail!(
            "remote island '{island_id}' ({peer_addr}) is offline or unreachable \
             (required by layer pin and --strict): {cause_text}\n\
             Hint: start 'accord link' on {island_id}, remove its pin, or drop --strict."
        );
    }
    if is_pinned {
        bail!(
            "remote island '{island_id}' ({peer_addr}) is offline or unreachable \
             (required by explicit layer pin): {cause_text}\n\
             Hint: start 'accord link' on {island_id}, remove its pin, or drop --strict."
        );
    }
    if strict {
        bail!(
            "remote island '{island_id}' ({peer_addr}) is offline or unreachable \
             (--strict requires every cluster island online): {cause_text}\n\
             Hint: start 'accord link' on {island_id}, remove its pin, or drop --strict."
        );
    }

    Ok(OfflineDecision::SkipWithWarning(format!(
        "warning: remote island '{island_id}' ({peer_addr}) is offline ({cause_text}); \
         skipping and continuing on remaining online machines (pass --strict to fail instead)."
    )))
}

/// Clone `norm` while removing every island ID in `excluded_islands`.
///
/// Invariant: `norm.host_island` is never removed, even if `excluded_islands` names it.
/// Group island membership lists are also pruned so no stale island IDs remain.
pub fn build_filtered_cluster_excluding(
    norm: &NormalizedCluster,
    excluded_islands: &BTreeSet<String>,
) -> NormalizedCluster {
    let mut filtered = norm.clone();
    if excluded_islands.is_empty() {
        return filtered;
    }

    filtered
        .islands
        .retain(|id, _| id == &norm.host_island || !excluded_islands.contains(id));

    for group in filtered.groups.values_mut() {
        group
            .islands
            .retain(|id| id == &norm.host_island || !excluded_islands.contains(id));
    }

    filtered
}

/// Assemble an [`IslandFilterOutcome`] from unused and offline remote islands.
pub fn finalize_island_filter_outcome(
    norm: &NormalizedCluster,
    skipped_unused: Vec<String>,
    skipped_offline: Vec<(String, String)>,
    version_warnings: Vec<String>,
) -> IslandFilterOutcome {
    let mut excluded = BTreeSet::new();
    for id in &skipped_unused {
        excluded.insert(id.clone());
    }
    for (id, _) in &skipped_offline {
        excluded.insert(id.clone());
    }
    let filtered_cluster = build_filtered_cluster_excluding(norm, &excluded);
    IslandFilterOutcome {
        filtered_cluster,
        skipped_unused,
        skipped_offline,
        version_warnings,
    }
}

/// Decide whether `accord up` should run the safe default auto-splitter.
///
/// Explicit manual layer pins (`--stage-layers` or config `layers = "..."`) always take
/// precedence. When no manual pins are present, safe auto-splitting is enabled by default
/// regardless of whether the legacy `--auto-plan` flag was passed.
pub fn should_use_safe_auto_split(has_manual_pins: bool, _auto_plan_flag: bool) -> bool {
    !has_manual_pins
}

/// Format a calm, single-line summary for safe default `accord up` auto-splitting.
///
/// Returns `None` when no split occurred and no remote island was skipped (e.g. a normal
/// single-stage local run). Returns a concise 1-line summary when layers are split across
/// multiple stages or when offline remote islands were soft-skipped.
pub fn format_safe_auto_split_notice(
    plan_stages_len: usize,
    skipped_offline: &[(String, String)],
) -> Option<String> {
    if plan_stages_len == 0 || (plan_stages_len == 1 && skipped_offline.is_empty()) {
        return None;
    }
    if skipped_offline.is_empty() {
        return Some(format!(
            "Auto-split (safe initial fallback): planned {plan_stages_len} stages across online machines \
             (use --stage-layers to pin layers manually)."
        ));
    }

    let skipped_names: Vec<&str> = skipped_offline.iter().map(|(id, _)| id.as_str()).collect();
    let peer_word = if skipped_names.len() == 1 { "peer" } else { "peers" };
    let skipped_list = skipped_names.join(", ");

    if plan_stages_len == 1 {
        Some(format!(
            "Auto-split (safe initial fallback): running locally on 1 stage after skipping {} offline {peer_word} \
             ({skipped_list}; use --stage-layers to pin layers manually).",
            skipped_names.len()
        ))
    } else {
        Some(format!(
            "Auto-split (safe initial fallback): planned {plan_stages_len} stages across remaining online machines \
             (skipped {} offline {peer_word}: {skipped_list}; use --stage-layers to pin manually).",
            skipped_names.len()
        ))
    }
}

/// Format a concise stderr notice when manual layer pins skip unused remote islands.
pub fn format_skipped_unused_notice(skipped_unused: &[String]) -> Option<String> {
    if skipped_unused.is_empty() {
        return None;
    }
    Some(format!(
        "accord: skipping {} unused remote island(s) not referenced by layer pins: {}",
        skipped_unused.len(),
        skipped_unused.join(", ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keystore::HostKeystore;
    use accord_config::ClusterConfig;
    use accord_gguf::{LayerFootprint, ModelSummary};
    use accord_planner::{
        ComputeBacking, DetailedPlanOptions, IslandHardwareReport, UnitHardwareReport,
        plan_cluster_stages_detailed,
    };
    use std::collections::BTreeMap;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn sample_three_island_cluster() -> NormalizedCluster {
        let toml = r#"
        [cluster]
        host = "host_pc"
        leader = "host_pc.gpu1"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        sys_ram   = { use = true, budget = "24GiB", by = "gpu1" }

        [islands.worker_a]
        address = "192.0.2.11:30550"
        tier = 2
        [islands.worker_a.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }

        [islands.worker_b]
        address = "192.0.2.12:30550"
        tier = 2
        [islands.worker_b.units]
        sys_ram = { use = true, budget = "16GiB", by = "igpu" }

        [groups.home]
        islands = ["host_pc", "worker_a", "worker_b"]
        "#;
        ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap()
    }

    fn make_pin(island: &str, compute: &str, start: usize, end: usize) -> ManualLayerPin {
        ManualLayerPin {
            island_id: island.to_string(),
            compute_id: compute.to_string(),
            first_layer: start,
            end_layer: end,
        }
    }

    #[test]
    fn manual_pins_skip_unused_remote_islands_completely() {
        let norm = sample_three_island_cluster();

        // 1. Host-only pin skips BOTH worker_a and worker_b (zero remote connections).
        let host_only_pins = vec![make_pin("host_pc", "gpu1", 0, 32)];
        let needed_host_only = filter_islands_for_manual_pins(&norm, &host_only_pins);
        assert_eq!(needed_host_only, BTreeSet::from(["host_pc".to_string()]));

        let plan_host_only = plan_remote_probes(&norm, &host_only_pins);
        assert!(plan_host_only.required_remotes.is_empty());
        assert_eq!(
            plan_host_only.skipped_unused,
            vec!["worker_a".to_string(), "worker_b".to_string()]
        );
        assert!(plan_host_only.pinned_remotes.is_empty());

        // 2. Host + worker_a pins dial ONLY worker_a and skip worker_b.
        let subset_pins = vec![
            make_pin("host_pc", "gpu1", 0, 24),
            make_pin("worker_a", "cpu", 24, 32),
        ];
        let needed_subset = filter_islands_for_manual_pins(&norm, &subset_pins);
        assert_eq!(
            needed_subset,
            BTreeSet::from(["host_pc".to_string(), "worker_a".to_string()])
        );

        let plan_subset = plan_remote_probes(&norm, &subset_pins);
        assert_eq!(plan_subset.required_remotes, vec!["worker_a".to_string()]);
        assert_eq!(plan_subset.skipped_unused, vec!["worker_b".to_string()]);
        assert!(plan_subset.is_pinned_remote("worker_a"));
        assert!(!plan_subset.is_pinned_remote("worker_b"));

        let unused_msg = format_skipped_unused_notice(&plan_subset.skipped_unused).unwrap();
        assert!(unused_msg.contains("worker_b"));
        assert!(!unused_msg.contains("worker_a"));

        // 3. Empty manual pins (auto-split) include all enabled compute islands.
        let needed_auto = filter_islands_for_manual_pins(&norm, &[]);
        assert_eq!(
            needed_auto,
            BTreeSet::from([
                "host_pc".to_string(),
                "worker_a".to_string(),
                "worker_b".to_string(),
            ])
        );
        let plan_auto = plan_remote_probes(&norm, &[]);
        assert_eq!(
            plan_auto.required_remotes,
            vec!["worker_a".to_string(), "worker_b".to_string()]
        );
        assert!(plan_auto.skipped_unused.is_empty());
        assert!(plan_auto.pinned_remotes.is_empty());
    }

    #[test]
    fn auto_probe_ignores_disabled_and_cache_only_remote_islands() {
        let toml = r#"
        [cluster]
        host = "host_pc"
        leader = "host_pc.gpu1"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.cache_only]
        address = "192.0.2.11:30550"
        [islands.cache_only.units]
        nvme_cache = { use = true, cache_dir = "/var/cache/accord", max = "50GiB", by = "none" }

        [islands.disabled_box]
        address = "192.0.2.12:30550"
        [islands.disabled_box.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }

        [groups.off]
        islands = ["disabled_box"]
        use = false
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let needed = filter_islands_for_manual_pins(&norm, &[]);
        assert_eq!(needed, BTreeSet::from(["host_pc".to_string()]));
        let plan = plan_remote_probes(&norm, &[]);
        assert!(plan.required_remotes.is_empty());
        assert!(plan.skipped_unused.is_empty());
    }

    #[test]
    fn offline_remote_island_soft_skips_by_default_and_fails_on_strict_or_pinned() {
        // 1. Default non-strict unpinned remote -> soft-skip with clear warning.
        let decision = handle_offline_remote_island(
            "worker_a",
            "192.0.2.11:30550",
            "connection refused",
            false,
            false,
        )
        .expect("unpinned offline remote should soft-skip when strict=false");
        let OfflineDecision::SkipWithWarning(warn) = decision;
        assert!(warn.contains("worker_a"), "warn={warn}");
        assert!(warn.contains("192.0.2.11:30550"), "warn={warn}");
        assert!(warn.contains("connection refused"), "warn={warn}");
        assert!(warn.contains("--strict"), "warn={warn}");

        // 2. --strict with unpinned remote -> fail-closed with actionable Hint.
        let err_strict = handle_offline_remote_island(
            "worker_a",
            "192.0.2.11:30550",
            "timed out",
            false,
            true,
        )
        .unwrap_err()
        .to_string();
        assert!(err_strict.contains("worker_a"), "err={err_strict}");
        assert!(err_strict.contains("192.0.2.11:30550"), "err={err_strict}");
        assert!(err_strict.contains("timed out"), "err={err_strict}");
        assert!(err_strict.contains("Hint:"), "err={err_strict}");
        assert!(
            err_strict.contains("start 'accord link' on worker_a"),
            "err={err_strict}"
        );
        assert!(err_strict.contains("--strict"), "err={err_strict}");

        // 3. Pinned remote with strict=false -> fail-closed with actionable Hint.
        let err_pinned = handle_offline_remote_island(
            "worker_b",
            "192.0.2.12:30550",
            "host unreachable",
            true,
            false,
        )
        .unwrap_err()
        .to_string();
        assert!(err_pinned.contains("worker_b"), "err={err_pinned}");
        assert!(err_pinned.contains("192.0.2.12:30550"), "err={err_pinned}");
        assert!(err_pinned.contains("Hint:"), "err={err_pinned}");
        assert!(
            err_pinned.contains("start 'accord link' on worker_b"),
            "err={err_pinned}"
        );
        assert!(err_pinned.contains("remove its pin"), "err={err_pinned}");

        // 4. Pinned remote with strict=true -> fail-closed mentioning both pin and --strict.
        let err_both = handle_offline_remote_island(
            "worker_b",
            "192.0.2.12:30550",
            "connection refused",
            true,
            true,
        )
        .unwrap_err()
        .to_string();
        assert!(err_both.contains("layer pin") && err_both.contains("--strict"));
        assert!(err_both.contains("Hint:"));
    }

    #[test]
    fn filtered_cluster_never_excludes_host_and_supports_local_only_fallback() {
        let norm = sample_three_island_cluster();

        // Attempting to exclude host_pc + all remotes must keep host_pc intact.
        let exclude_all = BTreeSet::from([
            "host_pc".to_string(),
            "worker_a".to_string(),
            "worker_b".to_string(),
        ]);
        let local_only = build_filtered_cluster_excluding(&norm, &exclude_all);
        assert_eq!(local_only.islands.len(), 1);
        assert!(local_only.islands.contains_key("host_pc"));
        assert!(!local_only.islands.contains_key("worker_a"));
        assert!(!local_only.islands.contains_key("worker_b"));
        assert_eq!(
            local_only.groups["home"].islands,
            vec!["host_pc".to_string()]
        );

        // End-to-end DP planner verification: local-only fallback plans cleanly on host_pc.
        let model = ModelSummary {
            arch: "qwen3moe".to_string(),
            n_layers: 4,
            head_and_embed_bytes: GIB,
            embed_bytes: 0,
            output_head_bytes: 0,
            tied_word_embeddings: false,
            dictionary_table_bytes: 0,
            layers: (0..4)
                .map(|i| LayerFootprint {
                    layer: i,
                    dense_bytes: GIB,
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
        let hw_map = BTreeMap::from([(
            "host_pc".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([
                    (
                        "gpu1_vram".to_string(),
                        UnitHardwareReport::new(16 * GIB, 14 * GIB)
                            .with_device("0000:01:00.0", 500.0)
                            .with_adapter("cuda:0", "cuda", 0)
                            .with_backing(ComputeBacking::DiscreteVram),
                    ),
                    (
                        "sys_ram".to_string(),
                        UnitHardwareReport::new(64 * GIB, 48 * GIB),
                    ),
                ]),
                compute_devices: BTreeMap::new(),
                is_uma: false,
                os: None,
                shared_ram_total_bytes: Some(64 * GIB),
                shared_ram_free_bytes: Some(48 * GIB),
                max_active_stages: None,
                ..Default::default()
            },
        )]);
        let plan = plan_cluster_stages_detailed(
            &model,
            None,
            &local_only,
            &hw_map,
            &DetailedPlanOptions::default(),
        )
        .expect("local Host-only fallback must plan cleanly when all remotes are offline");
        assert_eq!(plan.stages.len(), 1);
        assert_eq!(plan.stages[0].island_id, "host_pc");
        assert_eq!((plan.stages[0].first_layer, plan.stages[0].end_layer), (0, 4));

        // Outcome helper reports local-only fallback cleanly.
        let outcome = finalize_island_filter_outcome(
            &norm,
            Vec::new(),
            vec![
                ("worker_a".to_string(), "connection refused".to_string()),
                ("worker_b".to_string(), "timed out".to_string()),
            ],
            Vec::new(),
        );
        assert!(outcome.is_local_only_fallback());
        assert_eq!(outcome.skipped_offline_ids(), vec!["worker_a", "worker_b"]);
    }

    #[test]
    fn protocol_compat_fails_closed_on_major_minor_mismatch_and_warns_on_cli_diff() {
        // 1. Exact match -> Ok(None).
        assert_eq!(
            check_remote_protocol_compat_with_cli(
                "worker_a",
                "0.6.0",
                "0.6.0",
                Some("0.6.0"),
                Some("0.6.0"),
            )
            .unwrap(),
            None
        );

        // 2. Same major.minor (patch differs, or `acrd-`/`acrd_`/`v` prefix), same CLI -> Ok(None).
        for compat_proto in ["v0.6.2", "acrd-0.6", "acrd-0.6.0", "ACRD_0.6.1", "acrd-v0.6.0"] {
            assert_eq!(
                check_remote_protocol_compat_with_cli(
                    "worker_a",
                    "0.6.0",
                    "0.6.0",
                    Some(compat_proto),
                    Some("0.6.0"),
                )
                .unwrap(),
                None,
                "expected {compat_proto:?} to be compatible with 0.6.0"
            );
        }
        assert!(
            check_remote_protocol_compat_with_cli(
                "worker_a",
                "0.6.0",
                "0.6.0",
                Some("acrd-0.5.0"),
                Some("0.5.0"),
            )
            .is_err(),
            "incompatible prefixed protocol acrd-0.5.0 must fail closed"
        );

        // 3. Older peer omits both optional fields -> Ok(None) (backward compatible).
        assert_eq!(
            check_remote_protocol_compat("worker_a", "0.6.0", None, None).unwrap(),
            None
        );

        // 4. Same ACRD major.minor, different remote CLI version -> Ok(Some(warning)).
        let warn = check_remote_protocol_compat_with_cli(
            "worker_a",
            "0.6.0",
            "0.6.0",
            Some("0.6.0"),
            Some("0.6.3"),
        )
        .unwrap()
        .expect("differing CLI version should produce a non-fatal warning");
        assert!(warn.contains("worker_a"), "warn={warn}");
        assert!(warn.contains("0.6.3"), "warn={warn}");
        assert!(warn.contains("0.6.0"), "warn={warn}");

        // 5. Incompatible ACRD major.minor (0.5.0 vs 0.6.0) -> fail-closed Err with Hint.
        let err_old = check_remote_protocol_compat_with_cli(
            "worker_a",
            "0.6.0",
            "0.6.0",
            Some("0.5.0"),
            Some("0.5.0"),
        )
        .unwrap_err()
        .to_string();
        assert!(err_old.contains("worker_a"), "err={err_old}");
        assert!(err_old.contains("0.5.0"), "err={err_old}");
        assert!(err_old.contains("0.6.0"), "err={err_old}");
        assert!(err_old.contains("Hint:"), "err={err_old}");

        // 6. Incompatible ACRD major (1.0.0 vs 0.6.0) -> fail-closed Err.
        assert!(
            check_remote_protocol_compat_with_cli(
                "worker_a",
                "0.6.0",
                "0.6.0",
                Some("1.0.0"),
                Some("1.0.0"),
            )
            .is_err()
        );

        // 7. Malformed remote protocol version -> fail-closed Err.
        assert!(
            check_remote_protocol_compat("worker_a", "0.6.0", Some("not-a-version"), None).is_err()
        );
        assert!(check_remote_protocol_compat("worker_a", "0.6.0", Some("0"), None).is_err());
    }

    #[test]
    fn safe_auto_split_and_non_scary_notices_cover_all_cases() {
        // Default bare `accord up` safely auto-splits without requiring `--auto-plan`.
        assert!(should_use_safe_auto_split(false, false));
        assert!(should_use_safe_auto_split(false, true));
        // Explicit manual pins always override auto-split.
        assert!(!should_use_safe_auto_split(true, false));
        assert!(!should_use_safe_auto_split(true, true));

        // 0 stages or single local stage with no offline skips -> no extra notice.
        assert_eq!(format_safe_auto_split_notice(0, &[]), None);
        assert_eq!(format_safe_auto_split_notice(1, &[]), None);

        // Multi-stage online split -> calm 1-line summary without scare wording.
        let multi = format_safe_auto_split_notice(2, &[]).unwrap();
        assert!(!multi.contains('\n'));
        assert!(!multi.to_ascii_lowercase().contains("experimental"));
        assert!(!multi.to_ascii_lowercase().contains("deprecated"));
        assert!(multi.contains("2 stages"), "msg={multi}");
        assert!(multi.contains("--stage-layers"), "msg={multi}");

        // Single local fallback after skipping 1 offline peer.
        let fallback = format_safe_auto_split_notice(
            1,
            &[("worker_a".to_string(), "connection refused".to_string())],
        )
        .unwrap();
        assert!(!fallback.contains('\n'));
        assert!(!fallback.to_ascii_lowercase().contains("experimental"));
        assert!(!fallback.to_ascii_lowercase().contains("deprecated"));
        assert!(fallback.contains("1 stage"), "msg={fallback}");
        assert!(fallback.contains("worker_a"), "msg={fallback}");
        assert!(fallback.contains("1 offline peer"), "msg={fallback}");

        // Multi-stage split after skipping 2 offline peers.
        let partial = format_safe_auto_split_notice(
            2,
            &[
                ("worker_b".to_string(), "timed out".to_string()),
                ("worker_c".to_string(), "connection refused".to_string()),
            ],
        )
        .unwrap();
        assert!(!partial.contains('\n'));
        assert!(partial.contains("2 stages"), "msg={partial}");
        assert!(partial.contains("2 offline peers"), "msg={partial}");
        assert!(partial.contains("worker_b, worker_c"), "msg={partial}");
    }

    #[test]
    fn resolve_manual_pins_prefers_cli_over_config_and_prunes_unused_remotes() {
        let toml = r#"
        [cluster]
        host = "host_pc"
        leader = "host_pc.gpu1"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        gpu1_vram = { use = true, budget = "12GiB", layers = "0..24" }

        [islands.worker_a]
        address = "192.0.2.11:30550"
        [islands.worker_a.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu", layers = "24..32" }

        [islands.worker_b]
        address = "192.0.2.12:30550"
        [islands.worker_b.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();

        // Without CLI override, config `layers = "..."` pins host_pc + worker_a and skips worker_b.
        let cfg_pins = resolve_manual_pins(&norm, &[]).unwrap();
        let cfg_plan = plan_remote_probes(&norm, &cfg_pins);
        assert_eq!(cfg_plan.required_remotes, vec!["worker_a".to_string()]);
        assert_eq!(cfg_plan.skipped_unused, vec!["worker_b".to_string()]);

        // With CLI `--stage-layers host_pc.gpu1=0..32`, CLI overrides config and skips BOTH remotes.
        let cli_pins = resolve_manual_pins(&norm, &["host_pc.gpu1=0..32".to_string()]).unwrap();
        let cli_plan = plan_remote_probes(&norm, &cli_pins);
        assert!(cli_plan.required_remotes.is_empty());
        assert_eq!(
            cli_plan.skipped_unused,
            vec!["worker_a".to_string(), "worker_b".to_string()]
        );
    }

    #[test]
    fn remote_leader_island_is_always_marked_pinned_and_compat_handles_prerelease_tags() {
        let toml = r#"
        [cluster]
        host = "host_pc"
        leader = "remote_gpu.gpu1"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }

        [islands.remote_gpu]
        address = "192.0.2.11:30550"
        [islands.remote_gpu.units]
        gpu1_vram = { use = true, budget = "16GiB" }

        [islands.helper_cpu]
        address = "192.0.2.12:30550"
        [islands.helper_cpu.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let plan = plan_remote_probes(&norm, &[]);
        assert!(plan.is_pinned_remote("remote_gpu"));
        assert!(!plan.is_pinned_remote("helper_cpu"));

        // Older peer omitting protocol_version but reporting a different CLI emits a warning.
        let warn = check_remote_protocol_compat_with_cli(
            "helper_cpu",
            "0.6.0",
            "0.6.0",
            None,
            Some("0.6.1"),
        )
        .unwrap()
        .expect("CLI difference without protocol_version should still warn");
        assert!(warn.contains("0.6.1"));

        // Semver pre-release/build metadata on matching major.minor parses cleanly.
        assert_eq!(
            check_remote_protocol_compat_with_cli(
                "helper_cpu",
                "0.6.0",
                "0.6.0",
                Some("0.6.0-rc1+build42"),
                Some("0.6.0"),
            )
            .unwrap(),
            None
        );

        // Empty offline error string falls back to a readable cause.
        let OfflineDecision::SkipWithWarning(msg) =
            handle_offline_remote_island("helper_cpu", "192.0.2.12:30550", "   ", false, false)
                .unwrap();
        assert!(msg.contains("connection failed"), "msg={msg}");
    }

    #[test]
    fn island_selection_filter_precedence_slots_groups_and_guardrails() {
        let toml = r#"
        [cluster]
        host = "host_pc"
        leader = "host_pc.gpu1"
        active_group = "duo"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.worker_a]
        address = "192.0.2.11:30550"
        [islands.worker_a.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }

        [islands.worker_b]
        address = "192.0.2.12:30550"
        [islands.worker_b.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }

        [groups.duo]
        islands = ["worker_a"]

        [groups.solo]
        islands = []

        [groups.full]
        islands = ["worker_a", "worker_b"]
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let mut ks = HostKeystore::new("host_pc");
        ks.upsert_island(crate::keystore::PairedIslandEntry {
            island_id: "worker_a".into(),
            address: "192.0.2.11:30550".parse().unwrap(),
            secret_hex: "11".repeat(32),
            cache_dir: "/tmp/a".into(),
            slot_num: Some(1),
            hostname: Some("mini-a".into()),
        });
        ks.upsert_island(crate::keystore::PairedIslandEntry {
            island_id: "worker_b".into(),
            address: "192.0.2.12:30550".parse().unwrap(),
            secret_hex: "22".repeat(32),
            cache_dir: "/tmp/b".into(),
            slot_num: Some(2),
            hostname: Some("mini-b".into()),
        });

        // 1. Default filter honors cluster.active_group ("duo").
        let (f_def, out_def) = apply_island_selection_filter(
            &norm,
            Some(&ks),
            &IslandSelectionFilter::default(),
        )
        .unwrap();
        assert_eq!(out_def.label, "duo");
        assert_eq!(out_def.excluded_islands, vec!["worker_b"]);
        assert!(f_def.islands.contains_key("host_pc"));
        assert!(f_def.islands.contains_key("worker_a"));
        assert!(!f_def.islands.contains_key("worker_b"));

        // 2. Explicit `-g all` overrides cluster.active_group and includes all enabled islands.
        let (f_all, out_all) = apply_island_selection_filter(
            &norm,
            Some(&ks),
            &IslandSelectionFilter {
                group: Some("all".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(out_all.label, "all");
        assert!(out_all.excluded_islands.is_empty());
        assert_eq!(f_all.islands.len(), 3);

        // 3. `--local` overrides active_group (even with `-g all` allowed) -> Host-only.
        let (f_loc, out_loc) = apply_island_selection_filter(
            &norm,
            Some(&ks),
            &IslandSelectionFilter {
                local_only: true,
                group: Some("all".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(out_loc.label, "local");
        assert_eq!(out_loc.excluded_islands, vec!["worker_a", "worker_b"]);
        assert_eq!(f_loc.islands.len(), 1);
        assert!(plan_remote_probes(&f_loc, &[]).required_remotes.is_empty());

        // 4. Host-only named group (`solo`, `islands = []`) -> only host_pc.
        let (f_solo, out_solo) = apply_island_selection_filter(
            &norm,
            Some(&ks),
            &IslandSelectionFilter {
                group: Some("solo".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(out_solo.label, "solo");
        assert_eq!(f_solo.islands.len(), 1);
        assert!(f_solo.islands.contains_key("host_pc"));

        // 5. `--only #2` resolves via HostKeystore and always keeps host_pc.
        let (f_only, out_only) = apply_island_selection_filter(
            &norm,
            Some(&ks),
            &IslandSelectionFilter {
                only: vec!["#2".into()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(out_only.label, "only:#2");
        assert_eq!(out_only.excluded_islands, vec!["worker_a"]);
        assert!(f_only.islands.contains_key("host_pc"));
        assert!(f_only.islands.contains_key("worker_b"));

        // 6. Comma-separated `--only` + `--exclude` subtracts excluded island cleanly.
        let (f_sub, out_sub) = apply_island_selection_filter(
            &norm,
            Some(&ks),
            &IslandSelectionFilter {
                only: vec!["#1, worker_b".into()],
                exclude: vec!["#1".into()],
                ..Default::default()
            },
        )
        .unwrap();
        assert!(out_sub.label.starts_with("only:#1,worker_b"));
        assert_eq!(out_sub.excluded_islands, vec!["worker_a"]);
        assert!(!f_sub.islands.contains_key("worker_a"));
        assert!(f_sub.islands.contains_key("worker_b"));

        // 7. Conflicting options fail closed.
        assert!(
            apply_island_selection_filter(
                &norm,
                Some(&ks),
                &IslandSelectionFilter {
                    local_only: true,
                    only: vec!["worker_a".into()],
                    ..Default::default()
                },
            )
            .is_err()
        );
        assert!(
            apply_island_selection_filter(
                &norm,
                Some(&ks),
                &IslandSelectionFilter {
                    local_only: true,
                    group: Some("duo".into()),
                    ..Default::default()
                },
            )
            .is_err()
        );
        assert!(
            apply_island_selection_filter(
                &norm,
                Some(&ks),
                &IslandSelectionFilter {
                    only: vec!["worker_a".into()],
                    group: Some("duo".into()),
                    ..Default::default()
                },
            )
            .is_err()
        );

        // 8. Unknown island / unknown #slot / excluding host_island fail closed.
        assert!(
            apply_island_selection_filter(
                &norm,
                Some(&ks),
                &IslandSelectionFilter {
                    only: vec!["ghost".into()],
                    ..Default::default()
                },
            )
            .is_err()
        );
        assert!(
            apply_island_selection_filter(
                &norm,
                Some(&ks),
                &IslandSelectionFilter {
                    only: vec!["#99".into()],
                    ..Default::default()
                },
            )
            .is_err()
        );
        let err_host = apply_island_selection_filter(
            &norm,
            Some(&ks),
            &IslandSelectionFilter {
                exclude: vec!["host_pc".into()],
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err_host.contains("host_pc"), "err={err_host}");

        // 9. Excluding a remote cluster leader island fails closed.
        let remote_leader_toml = r#"
        [cluster]
        host = "host_pc"
        leader = "remote_gpu.gpu1"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }

        [islands.remote_gpu]
        address = "192.0.2.11:30550"
        [islands.remote_gpu.units]
        gpu1_vram = { use = true, budget = "16GiB" }
        "#;
        let rl_norm = ClusterConfig::parse_accord_toml(remote_leader_toml)
            .unwrap()
            .validate()
            .unwrap();
        let err_leader = apply_island_selection_filter(
            &rl_norm,
            None,
            &IslandSelectionFilter {
                exclude: vec!["remote_gpu".into()],
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err_leader.contains("leader") && err_leader.contains("remote_gpu"), "err={err_leader}");
    }

    #[test]
    fn plan_remote_probes_keeps_enabled_expert_islands_even_with_host_only_manual_pins() {
        let toml = r#"
        [cluster]
        host = "host_pc"
        leader = "host_pc.gpu1"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.stage_peer]
        address = "192.0.2.11:30550"
        [islands.stage_peer.units]
        sys_ram = { use = true, by = "cpu", budget = "16GiB" }

        [islands.ep_peer]
        address = "192.0.2.12:30550"
        role = "expert"
        [islands.ep_peer.units]
        sys_ram = { use = true, by = "cpu", budget = "20GiB" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();

        // Host-only manual pin skips unused stage_peer but STILL probes enabled ep_peer!
        let host_pin = vec![make_pin("host_pc", "gpu1", 0, 48)];
        let plan = plan_remote_probes(&norm, &host_pin);
        assert_eq!(plan.required_remotes, vec!["ep_peer".to_string()]);
        assert_eq!(plan.skipped_unused, vec!["stage_peer".to_string()]);
        assert!(
            !plan.is_pinned_remote("ep_peer"),
            "expert island is not layer-pinned and may soft-skip if offline without --strict"
        );
    }
}
