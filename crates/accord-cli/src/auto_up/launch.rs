//! Slice/manifest preparation, initial fleet launch under [`SwappablePauseRuntime`], and
//! Gateway/LocalControlServer serving for `accord up`.
//!
//! - **Inputs**: planned and coalesced stages, source model shards, authenticated remote agent
//!   sessions, and validated [`GatewayConfig`].
//! - **Outputs**: canonical [`ClusterManifest`] + prepared slices ([`PreparedArtifacts`]) and
//!   live gateway serving lifecycle.
//! - **Invariants**:
//!   - Source-file cache-directory protection runs before any slicing or cache writes.
//!   - Control-channel heartbeat starts BEFORE multi-GiB local slicing and remote uploads.
//!   - Teardown drops local control and gateway before calling `runtime.shutdown()`.

use super::output_owner::{stage_slice_role_for_topology, stage_wire_role_for_topology};
use super::AutoUpArgs;
use crate::auto_up_prep::{
    ensure_remote_slice_cached_with_pacing, host_slice_stem, prepare_local_stage_slice_with_keep,
    resolve_shard_digests_cached, select_slice_upload_pacing,
};
use crate::auto_up_spawn::{
    IslandSpawnOverrides, LiveWorkerFleet, RemoteAgentSession, run_grouped_island_tasks,
};
use crate::draft_plan::{resolve_draft_owner_stage_idx, stage_owned_tap_layers_for_owner};
use crate::gateway::{GatewayConfig, GatewayServer};
use crate::keystore::accord_default_cache_dir;
use crate::pause_fleet::{
    LiveClusterReconnector, RemoteSliceSpec, SwappablePauseRuntime, build_cluster_respawn_fn,
    compute_session_ram_budgets,
};
use crate::secrets::SecretString;
use crate::stage_coalesce::CoalescedStageLaunch;
use crate::term_style::Style;
use accord_config::{NormalizedCluster, NormalizedIsland, UnitKind};
use accord_engine::{ClusterManifest, ManifestBody, ManifestStageSpec};
use accord_gguf::{DraftModelSummary, ModelSummary, ParsedShard};
use accord_planner::{StageAssignment, StagePlan};
use accord_wire::{ACRD_VERSION, ActivationQuant, ResourceBox, hex_encode_32};
use anyhow::{Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) struct PrepareSlicesInput<'a> {
    pub(super) norm: &'a NormalizedCluster,
    pub(super) model_path: &'a Path,
    pub(super) model_id: &'a str,
    pub(super) sum: &'a ModelSummary,
    pub(super) shards: &'a [ParsedShard],
    pub(super) wire_quant: ActivationQuant,
    pub(super) head_output: bool,
    pub(super) draft_info: Option<&'a (PathBuf, DraftModelSummary)>,
    pub(super) draft_sha_hex: Option<&'a str>,
    pub(super) coalesced_stages: &'a [CoalescedStageLaunch],
    pub(super) effective_stages: &'a [StageAssignment],
    pub(super) island_overrides: BTreeMap<String, IslandSpawnOverrides>,
    pub(super) remote_agents: BTreeMap<String, RemoteAgentSession>,
}

pub(super) struct PreparedArtifacts {
    pub(super) manifest: ClusterManifest,
    pub(super) manifest_id_hex: String,
    pub(super) local_slice_paths: BTreeMap<u16, PathBuf>,
    pub(super) remote_slices: Vec<RemoteSliceSpec>,
    pub(super) fleet: LiveWorkerFleet,
    pub(super) island_overrides: BTreeMap<String, IslandSpawnOverrides>,
}

/// Return true when a planned/coalesced stage relies on a disk/NVMe cold spill tier (either via
/// explicit non-zero `spill_budget_bytes`, planner-assigned disk spill, or estimated weight
/// footprint exceeding effective VRAM + RAM caps).
pub(crate) fn stage_uses_disk_spill(
    cs: &CoalescedStageLaunch,
    island: Option<&NormalizedIsland>,
    overrides: &ResourceBox,
) -> bool {
    let rb = crate::worker_launch::derive_coalesced_stage_resource_box(
        island,
        &cs.constituent_stages,
        overrides,
    );
    if rb.spill_budget_bytes.is_some_and(|b| b > 0) {
        return true;
    }
    let st = &cs.stage;
    // Prefer explicit overrides over `st.{vram,ram}_cap_bytes` (already deduplicated per SysRam
    // unit when coalesced) instead of `rb.{vram,ram}_budget_bytes`.
    let effective_vram_cap = overrides.vram_budget_bytes.unwrap_or(st.vram_cap_bytes);
    let effective_ram_cap = overrides.ram_budget_bytes.unwrap_or(st.ram_cap_bytes);
    let effective_weight_ram = st.ram_used_bytes.saturating_sub(st.pools.host_staging_bytes);
    let total_weight_bytes = st.vram_used_bytes.saturating_add(effective_weight_ram);
    let total_mem_cap_bytes = effective_vram_cap.saturating_add(effective_ram_cap);
    if total_weight_bytes > total_mem_cap_bytes {
        return true;
    }
    let has_mem_override =
        overrides.vram_budget_bytes.is_some() || overrides.ram_budget_bytes.is_some();
    if !has_mem_override {
        return st.pools.disk_spill_bytes > 0
            || cs.constituent_stages.iter().any(|part| part.disk_spill_bytes() > 0);
    }
    let orig_total_cap = st.vram_cap_bytes.saturating_add(st.ram_cap_bytes);
    st.pools.disk_spill_bytes > 0
        && total_mem_cap_bytes < orig_total_cap.saturating_add(st.pools.disk_spill_bytes)
}

pub(super) struct LaunchGatewayInput {
    pub(super) args: AutoUpArgs,
    pub(super) gw_cfg: GatewayConfig,
    pub(super) norm: NormalizedCluster,
    pub(super) selection_label: String,
    pub(super) keystore_group: String,
    pub(super) cluster_secret: Option<SecretString>,
    pub(super) model_id: String,
    pub(super) island_engines: BTreeMap<String, String>,
    pub(super) resolved_local_engine: Option<PathBuf>,
    pub(super) resolved_auto_local_engine: Option<PathBuf>,
    pub(super) wire_quant: ActivationQuant,
    pub(super) head_output: bool,
    pub(super) effective_max_chunk: u32,
    pub(super) max_window: u32,
    pub(super) require_stage_max_window: bool,
    pub(super) owner_drafter_arg: Option<String>,
    pub(super) other_stage_drafter_arg: Option<String>,
    pub(super) draft_info: Option<(PathBuf, DraftModelSummary)>,
    pub(super) draft_sha_hex: Option<String>,
    pub(super) plan: StagePlan,
    pub(super) coalesced_stages: Vec<CoalescedStageLaunch>,
    pub(super) effective_stages: Vec<StageAssignment>,
    pub(super) prepared: PreparedArtifacts,
}

pub(super) fn prepare_slices_and_manifest(
    input: PrepareSlicesInput<'_>,
) -> Result<PreparedArtifacts> {
    let single_host_fast_path = input.effective_stages.len() == 1
        && input.effective_stages[0].island_id == input.norm.host_island
        && input.effective_stages[0].first_layer == 0
        && input.effective_stages[0].end_layer == input.sum.n_layers
        && input.sum.shard_paths.len() == 1;

    let host_cache_dir = input
        .norm
        .islands
        .get(&input.norm.host_island)
        .and_then(|i| {
            i.units
                .values()
                .find(|u| u.use_unit && u.kind == UnitKind::CacheStorage)
                .and_then(|u| u.cache_dir.clone())
        })
        .map(Ok)
        .unwrap_or_else(accord_default_cache_dir)?;

    // Enforce source-file protection against BOTH local.toml + cluster [models.*] and active model/draft paths.
    let local_cfg_for_guard = crate::local_cfg::load_local_config().unwrap_or_default();
    let island_overrides = input.island_overrides;
    let default_rb = ResourceBox::default();
    let active_sel = crate::model_resolve::ResolvedModelSelection {
        path: input.model_path.to_path_buf(),
        draft: input.draft_info.map(|(p, _)| p.clone()),
        mmproj: None,
        alias: None,
    };
    let protected_dirs = crate::model_resolve::collect_protected_model_dirs(
        Some(&active_sel),
        &local_cfg_for_guard,
        Some(input.norm),
    );
    accord_config::check_cache_dir_against_protected(
        &input.norm.host_island,
        &host_cache_dir,
        &protected_dirs,
    )?;

    // Start control-channel Ping heartbeat BEFORE multi-GiB local slicing & streaming uploads
    // so idle remote Island Agents never hit their 45s read timeout while another stage slices/uploads.
    let mut fleet = LiveWorkerFleet::new(input.remote_agents);
    fleet.start_heartbeat();

    let source_shard_digests =
        resolve_shard_digests_cached(&input.sum.shard_paths, &host_cache_dir)?;
    let total_stages = input.coalesced_stages.len();
    let draft_owner_idx = resolve_draft_owner_stage_idx(
        input.effective_stages,
        &input.norm.host_island,
        input.head_output,
    );

    // Precompute all slice stems needed for this launch so concurrent host cache reclamation
    // never evicts a sibling stage's slice.
    let mut keep_slice_stems: BTreeSet<String> = BTreeSet::new();
    for (idx, cs) in input.coalesced_stages.iter().enumerate() {
        let slice_role = stage_slice_role_for_topology(idx, total_stages, input.head_output);
        keep_slice_stems.insert(
            host_slice_stem(
                &source_shard_digests,
                slice_role,
                cs.stage.first_layer,
                cs.stage.end_layer,
            )
            .to_ascii_lowercase(),
        );
    }

    struct PreparedStageOutcome {
        stage_id: u16,
        local_path: Option<PathBuf>,
        remote_specs: Vec<RemoteSliceSpec>,
        manifest_spec: ManifestStageSpec,
    }

    let stage_islands: Vec<(&str, bool)> = input
        .coalesced_stages
        .iter()
        .map(|cs| {
            (
                cs.stage.island_id.as_str(),
                cs.stage.island_id == input.norm.host_island,
            )
        })
        .collect();

    // Prepare slices & stream to distinct remote islands in parallel (preserving per-island
    // sequential RPC order and deterministic 0..total_stages manifest ordering).
    let outcomes = run_grouped_island_tasks(&stage_islands, |idx| -> Result<PreparedStageOutcome> {
        let cs = &input.coalesced_stages[idx];
        let st = &cs.stage;
        let stage_id = u16::try_from(idx).context("stage index overflow")?;
        let wire_role = stage_wire_role_for_topology(idx, total_stages, input.head_output);
        let stage_virtual_slice = cs
            .engine
            .capabilities
            .as_ref()
            .is_some_and(|c| c.virtual_slice);
        let use_virtual_slice = st.island_id == input.norm.host_island
            && (single_host_fast_path || stage_virtual_slice);
        let slice_role = stage_slice_role_for_topology(idx, total_stages, input.head_output);
        let (slice_path, slice_hex, slice_bytes) = if use_virtual_slice {
            let sz = std::fs::metadata(input.model_path)?.len();
            (input.model_path.to_path_buf(), source_shard_digests[0].clone(), sz)
        } else {
            prepare_local_stage_slice_with_keep(
                input.shards,
                &source_shard_digests,
                st.first_layer,
                st.end_layer,
                slice_role,
                &host_cache_dir,
                &keep_slice_stems,
            )?
        };

        let mut local_path = None;
        let mut remote_specs = Vec::new();
        if st.island_id == input.norm.host_island {
            local_path = Some(slice_path);
        } else {
            let rem_mtx = fleet
                .remote_agents
                .get(&st.island_id)
                .context("missing authenticated remote agent channel")?;
            let mut rem = rem_mtx.lock().unwrap_or_else(|e| e.into_inner());
            rem.ensure_healthy()?;
            let pacing = select_slice_upload_pacing(Some(&rem.probe.os), Some(rem.peer_addr.ip()));
            if let Err(err) = ensure_remote_slice_cached_with_pacing(
                &mut rem.channel,
                &st.island_id,
                &slice_path,
                &slice_hex,
                slice_bytes,
                pacing,
            ) {
                if rem.channel.is_poisoned() {
                    rem.mark_broken(&st.island_id, format!("slice upload failed: {err:#}"));
                }
                return Err(err);
            }
            remote_specs.push(RemoteSliceSpec {
                island_id: st.island_id.clone(),
                slice_path,
                slice_sha256: slice_hex.clone(),
                slice_bytes,
            });
            // Auto-transfer companion draft model GGUF when the remote Tail stage owns drafting.
            if idx == draft_owner_idx
                && let Some((draft_path, draft_sum)) = input.draft_info
                && let Some(draft_sha) = input.draft_sha_hex
            {
                if let Err(err) = ensure_remote_slice_cached_with_pacing(
                    &mut rem.channel,
                    &st.island_id,
                    draft_path,
                    draft_sha,
                    draft_sum.byte_size,
                    pacing,
                ) {
                    if rem.channel.is_poisoned() {
                        rem.mark_broken(
                            &st.island_id,
                            format!("draft model upload failed: {err:#}"),
                        );
                    }
                    return Err(err);
                }
                remote_specs.push(RemoteSliceSpec {
                    island_id: st.island_id.clone(),
                    slice_path: draft_path.clone(),
                    slice_sha256: draft_sha.to_string(),
                    slice_bytes: draft_sum.byte_size,
                });
            }
        }

        let owned_tap_layers = stage_owned_tap_layers_for_owner(
            idx,
            draft_owner_idx,
            st.first_layer,
            st.end_layer,
            input.draft_info.map(|(_, d)| d),
        );
        let stage_island = input.norm.islands.get(&st.island_id);
        let stage_overrides = island_overrides
            .get(&st.island_id)
            .map(|o| &o.resource_box)
            .unwrap_or(&default_rb);
        let disk_spill = stage_uses_disk_spill(cs, stage_island, stage_overrides);
        Ok(PreparedStageOutcome {
            stage_id,
            local_path,
            remote_specs,
            manifest_spec: ManifestStageSpec {
                stage_id,
                island_id: st.island_id.clone(),
                unit_id: st.compute_id.clone(),
                role: wire_role,
                first_layer: st.first_layer as u32,
                end_layer: st.end_layer as u32,
                slice_sha256: slice_hex,
                owned_tap_layers,
                disk_spill,
            },
        })
    })?;

    let mut local_slice_paths: BTreeMap<u16, PathBuf> = BTreeMap::new();
    let mut remote_slices: Vec<RemoteSliceSpec> = Vec::new();
    let mut manifest_stages = Vec::with_capacity(total_stages);
    for outcome in outcomes {
        if let Some(p) = outcome.local_path {
            local_slice_paths.insert(outcome.stage_id, p);
        }
        remote_slices.extend(outcome.remote_specs);
        manifest_stages.push(outcome.manifest_spec);
    }

    let mut auxiliary_digests = BTreeMap::new();
    if let Some(hex) = input.draft_sha_hex {
        auxiliary_digests.insert("draft_model".to_string(), hex.to_string());
    }
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: input.model_id.to_string(),
        arch: input.sum.arch.clone(),
        source_shard_digests,
        auxiliary_digests,
        hidden_dim: input.sum.hidden_dim,
        hc_n: input.sum.hc_n.max(1),
        wire_quant: input.wire_quant,
        stages: manifest_stages,
    })?;
    let manifest_id_hex = hex_encode_32(&manifest.manifest_id);

    Ok(PreparedArtifacts {
        manifest,
        manifest_id_hex,
        local_slice_paths,
        remote_slices,
        fleet,
        island_overrides,
    })
}

pub(super) fn launch_fleet_and_serve_gateway(mut input: LaunchGatewayInput) -> Result<()> {
    let island_overrides = input.prepared.island_overrides;
    let (island_ram_budgets, session_ram) = compute_session_ram_budgets(&input.plan, &input.norm);
    let reconnector = Arc::new(LiveClusterReconnector {
        host_island: input.norm.host_island.clone(),
        active_group: input.keystore_group,
        islands: input.norm.islands.clone(),
        cluster_secret: input.cluster_secret,
        manifest: input.prepared.manifest,
        manifest_id_hex: input.prepared.manifest_id_hex,
        planned_stages: input.effective_stages.clone(),
        coalesced_stages: input.coalesced_stages,
        local_slice_paths: input.prepared.local_slice_paths,
        remote_slices: input.prepared.remote_slices,
        island_engines: input.island_engines,
        engine_bin_override: if input.args.engine_bin.is_some() {
            input.resolved_local_engine.or(input.args.engine_bin)
        } else {
            None
        },
        local_engine_default: input
            .resolved_auto_local_engine
            .and_then(|p| p.to_str().map(str::to_string))
            .or(input.args.local_engine),
        backend_override: input.args.backend,
        secret_env: input.args.secret_env,
        wire_quant: input.wire_quant,
        wire_quant_str: input.norm.wire_quant.to_string(),
        head_output: input.head_output,
        ctx_len: input.args.ctx,
        effective_max_chunk: input.effective_max_chunk,
        max_window: input.max_window,
        required_max_window: input.require_stage_max_window.then_some(input.max_window),
        owner_drafter_str: input.owner_drafter_arg,
        other_drafter_str: input.other_stage_drafter_arg,
        draft_info: input
            .draft_info
            .zip(input.draft_sha_hex)
            .map(|((path, _), hex)| (path, hex)),
        kv_cache: input
            .args
            .kv
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string),
        trace_window: input.args.trace,
        trace_stage_log: input.args.trace_stage_log,
        island_overrides,
        island_ram_budgets,
        session_ram,
    });
    let initial_bundle = reconnector.launch_with_fleet(input.prepared.fleet)?;
    let runtime = Arc::new(SwappablePauseRuntime::new(
        initial_bundle,
        build_cluster_respawn_fn(Arc::clone(&reconnector)),
    ));

    // Bind HTTP/SSE Gateway + Browser Chat UI with live pause/resume controller.
    input.gw_cfg.default_model = input.model_id.clone();
    let server = GatewayServer::bind_with_pause_controller(
        input.gw_cfg,
        runtime.clone(),
        Some(runtime.clone()),
    )?;
    let stage_views: Vec<crate::run_state::StagePlacementView> = input
        .effective_stages
        .iter()
        .enumerate()
        .map(|(idx, st)| crate::run_state::StagePlacementView {
            stage_id: u16::try_from(idx).unwrap_or(u16::MAX),
            island_id: st.island_id.clone(),
            compute_id: st.compute_id.clone(),
            first_layer: st.first_layer,
            end_layer: st.end_layer,
            vram_used_bytes: st.vram_used_bytes,
            ram_used_bytes: st.ram_used_bytes,
        })
        .collect();
    let _local_ctl = crate::run_state::LocalControlServer::start_for_up(
        crate::run_state::UpControlMeta {
            group: input.selection_label,
            gateway_bind: server.local_addr().to_string(),
            model: input.model_id,
            idle_unload_secs: input.args.idle_unload.map(|d| d.as_secs()),
            stages: stage_views,
        },
        server.shutdown_flag(),
        Some(server.control_hooks()),
    )?;
    let style = Style::for_stdout(false);
    println!(
        "{} at http://{} (Chat UI & /v1/chat/completions)",
        style.green("Accord Gateway ready"),
        server.local_addr()
    );
    let res = server.serve_until_shutdown();
    drop(_local_ctl);
    drop(server);
    runtime.shutdown();
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage_coalesce::ResolvedStageEngine;
    use accord_config::ClusterConfig;
    use accord_planner::{ComputeBacking, FourPoolUsage, StageRole as PlannerStageRole};

    const GIB: u64 = 1024 * 1024 * 1024;

    fn mk_launch(
        vram_used: u64,
        vram_cap: u64,
        ram_used: u64,
        ram_cap: u64,
        host_staging: u64,
        disk_spill_bytes: u64,
    ) -> CoalescedStageLaunch {
        let stage = StageAssignment {
            stage_id: "host.gpu1".into(),
            island_id: "host".into(),
            compute_id: "gpu1".into(),
            address: "192.0.2.10:30550".into(),
            role: PlannerStageRole::Leader,
            backing: ComputeBacking::DiscreteVram,
            tier: 1,
            is_uma: false,
            device_id: None,
            adapter_id: None,
            backend: Some("cuda".into()),
            device_index: 0,
            est_bw_bps: 500_000_000_000,
            first_layer: 0,
            end_layer: 24,
            pools: FourPoolUsage {
                host_staging_bytes: host_staging,
                disk_spill_bytes,
                ..FourPoolUsage::default()
            },
            vram_used_bytes: vram_used,
            ram_used_bytes: ram_used,
            vram_cap_bytes: vram_cap,
            ram_cap_bytes: ram_cap,
            cache_cap_bytes: None,
            compute_work: 1,
        };
        CoalescedStageLaunch {
            constituent_stages: vec![stage.clone()],
            stage,
            resolved_backend: "cuda".into(),
            devices: Vec::new(),
            device_vram_budgets: Vec::new(),
            device_splits: Vec::new(),
            manual_device_ranges: Vec::new(),
            engine: ResolvedStageEngine {
                engine_identity: "host:test".into(),
                engine_label: "test".into(),
                local_bin: None,
                capabilities: None,
            },
        }
    }

    #[test]
    fn stage_uses_disk_spill_tracks_planner_caps_staging_and_overrides() {
        let norm = ClusterConfig::parse_accord_toml(
            r#"
            [cluster]
            host = "host"
            leader = "host.gpu1"

            [islands.host]
            address = "192.0.2.10:30550"
            [islands.host.units]
            gpu1_vram = { use = true, budget = "14GiB" }
            sys_ram = { use = true, budget = "8GiB", spill = "0", by = "gpu1" }
            "#,
        )
        .unwrap()
        .validate()
        .unwrap();
        let isl = norm.islands.get("host");
        let empty = ResourceBox::default();

        // 1. Fully RAM/VRAM-resident stage (even with wire host_staging overhead) -> false.
        let resident = mk_launch(14 * GIB, 14 * GIB, 8 * GIB + 256 * 1024 * 1024, 8 * GIB, 256 * 1024 * 1024, 0);
        assert!(!stage_uses_disk_spill(&resident, isl, &empty));

        // 2. Manual stage exceeding VRAM + RAM budget (e.g. 45 GiB on 14+8 GiB) -> true.
        let manual_spill = mk_launch(14 * GIB, 14 * GIB, 31 * GIB, 8 * GIB, 0, 23 * GIB);
        assert!(stage_uses_disk_spill(&manual_spill, isl, &empty));
        assert_eq!(manual_spill.stage.disk_spill_bytes(), 23 * GIB);

        // 3. Explicit --tune ram_budget raising RAM cap above weight footprint clears spill -> false.
        let raised_ram = ResourceBox {
            ram_budget_bytes: Some(32 * GIB),
            ..ResourceBox::default()
        };
        assert!(!stage_uses_disk_spill(&manual_spill, isl, &raised_ram));

        // 4. Explicit --tune ram_budget lowering RAM cap below weight footprint triggers spill -> true.
        let lowered_ram = ResourceBox {
            ram_budget_bytes: Some(4 * GIB),
            ..ResourceBox::default()
        };
        assert!(stage_uses_disk_spill(&resident, isl, &lowered_ram));

        // 5. Explicit --tune spill_budget > 0 triggers disk spill -> true.
        let explicit_spill = ResourceBox {
            spill_budget_bytes: Some(40 * GIB),
            ..ResourceBox::default()
        };
        assert!(stage_uses_disk_spill(&resident, isl, &explicit_spill));

        // 6. Planner-recorded cache/dictionary disk spill -> true (and an unrelated no-op VRAM
        //    override that does not increase total capacity must NOT hide it).
        let dict_spill = mk_launch(12 * GIB, 14 * GIB, 4 * GIB, 8 * GIB, 0, 2 * GIB);
        assert!(stage_uses_disk_spill(&dict_spill, isl, &empty));
        assert_eq!(dict_spill.stage.disk_spill_bytes(), 2 * GIB);
        let noop_vram = ResourceBox {
            vram_budget_bytes: Some(14 * GIB),
            ..ResourceBox::default()
        };
        assert!(stage_uses_disk_spill(&dict_spill, isl, &noop_vram));

        // 7. Coalesced imbalanced GPUs: gpu1 has 4 GiB spare VRAM while gpu2 spills 2 GiB.
        //    Summed (14 <= 16) would mask it; per-constituent check MUST return true.
        let g1 = mk_launch(4 * GIB, 8 * GIB, 0, 0, 0, 0).stage;
        let mut g2 = mk_launch(8 * GIB, 8 * GIB, 2 * GIB, 0, 0, 0).stage;
        g2.compute_id = "gpu2".into();
        g2.stage_id = "host.gpu2".into();
        let mut imbalanced = mk_launch(12 * GIB, 16 * GIB, 2 * GIB, 0, 0, 0);
        imbalanced.constituent_stages = vec![g1, g2];
        assert!(stage_uses_disk_spill(&imbalanced, None, &empty));
    }
}
