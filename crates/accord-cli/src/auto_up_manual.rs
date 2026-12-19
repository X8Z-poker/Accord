//! Manual `--manifest <PATH>` startup path for `accord up`.

use crate::agent_cmd::{map_wire_quant, parse_stage_secret_files, parse_stage_targets};
use crate::auto_up::{AutoUpArgs, DEFAULT_DRAFT_MAX_WINDOW, DEFAULT_MAX_WINDOW};
use crate::auto_up_prep::{resolve_or_synthesize_cluster, resolve_shard_digests_cached};
use crate::gateway::{GatewayConfig, GatewayServer};
use crate::keystore::accord_default_cache_dir;
use crate::live_chat::LiveClusterBackend;
use crate::secrets::SecretString;
use accord_config::{UnitKind, validate_cluster_readiness};
use accord_engine::{ClusterCoordinator, ClusterManifest, PipelineRoutingMode};
use accord_gguf::inspect_model;
use accord_wire::StageRole;
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

pub(crate) fn run_manual_manifest_up(
    args: &AutoUpArgs,
    mut gw_cfg: GatewayConfig,
    cluster_secret: Option<&SecretString>,
) -> Result<()> {
    let (norm, _) = resolve_or_synthesize_cluster(args.config.as_deref())?;
    let manifest_path = args.manifest.as_ref().unwrap();
    let per_stage_secrets = parse_stage_secret_files(&args.stage_secret_files)?;
    if cluster_secret.is_none() && per_stage_secrets.is_empty() {
        bail!(
            "manual `--manifest` mode requires `--stage-secret-file` or `--secret-file` / `--secret-env` / `--secret-stdin`"
        );
    }

    let raw = std::fs::read_to_string(manifest_path)
        .with_context(|| format!("failed to read {}", manifest_path.display()))?;
    let manifest: ClusterManifest = serde_json::from_str(&raw)?;
    manifest.verify_id()?;
    manifest.body.validate()?;

    let expected_quant = map_wire_quant(norm.wire_quant);
    ensure!(
        manifest.body.wire_quant == expected_quant,
        "manifest wire_quant {:?} != config {:?}",
        manifest.body.wire_quant,
        expected_quant
    );
    let head = manifest
        .body
        .stages
        .iter()
        .find(|s| s.role == StageRole::Head)
        .context("manifest missing Head stage")?;
    ensure!(
        head.island_id == norm.leader_island && head.unit_id == norm.leader_compute_id,
        "manifest Head ({}.{}) != configured leader ({}.{})",
        head.island_id,
        head.unit_id,
        norm.leader_island,
        norm.leader_compute_id
    );
    if let Some(ref model_path) = args.model {
        let (sum, _) = inspect_model(model_path)?;
        let host_cache_dir = norm
            .islands
            .get(&norm.host_island)
            .and_then(|i| {
                i.units
                    .values()
                    .find(|u| u.use_unit && u.kind == UnitKind::CacheStorage)
                    .and_then(|u| u.cache_dir.clone())
            })
            .map(Ok)
            .unwrap_or_else(accord_default_cache_dir)?;
        let local_digests = resolve_shard_digests_cached(&sum.shard_paths, &host_cache_dir)?;
        ensure!(
            local_digests == manifest.body.source_shard_digests,
            "local --model digests do not match manifest source_shard_digests"
        );
    }

    let targets = parse_stage_targets(
        &manifest,
        &args.stages,
        cluster_secret.map(SecretString::as_bytes),
        &per_stage_secrets,
    )?;
    let connected_islands: BTreeSet<String> = std::iter::once(norm.host_island.clone())
        .chain(manifest.body.stages.iter().map(|s| s.island_id.clone()))
        .collect();
    validate_cluster_readiness(&norm, &connected_islands, &norm.protected_model_dirs())?;

    gw_cfg.default_model = manifest.body.model_id.clone();
    let manual_max_window = std::env::var("ACCORD_MAX_WINDOW")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&w| w >= 1)
        .unwrap_or_else(|| {
            if manifest.body.auxiliary_digests.contains_key("draft_model")
                || manifest.body.stages.iter().any(|s| !s.owned_tap_layers.is_empty())
            {
                DEFAULT_DRAFT_MAX_WINDOW
            } else {
                DEFAULT_MAX_WINDOW
            }
        });
    let manual_max_chunk = args.resource_box.max_chunk.unwrap_or(8192).max(16);
    let coord = ClusterCoordinator::connect(
        norm.host_island.clone(),
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        manual_max_chunk,
        manual_max_window,
        Duration::from_secs(600),
    )?;
    let max_ctx_cap = gw_cfg.max_context_tokens;
    let backend = Arc::new(
        LiveClusterBackend::new(coord, expected_quant, 0, 0)?
            .with_trace_window(args.trace)
            .with_max_context_tokens(max_ctx_cap),
    );
    let server = GatewayServer::bind(gw_cfg, backend)?;
    println!(
        "Accord Gateway ready at http://{} (Chat UI & /v1/chat/completions)",
        server.local_addr()
    );
    server.serve_until_shutdown()
}
