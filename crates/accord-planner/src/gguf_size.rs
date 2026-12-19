//! Exact GGUF v3 stage-slice output file size estimation delegating directly to `accord-gguf`'s
//! single authoritative geometry, MTP classifier, and slicer layout functions.

use accord_gguf::{
    DEFAULT_ALIGNMENT, MetadataValue, ModelSummary, ParsedShard, SliceRole, align_up,
    estimate_exact_slice_gguf_bytes, estimate_stage_gguf_overhead_bytes, resolve_shard_n_layers,
};
use anyhow::{Context, ensure};

/// Verify that `shards` correspond to `model` (same architecture, shard count when populated,
/// and matching resolved trunk layer count) so memory costs from one model cannot be mixed
/// with disk costs from another.
pub fn validate_summary_matches_shards(
    model: &ModelSummary,
    shards: &[ParsedShard],
) -> anyhow::Result<()> {
    ensure!(!shards.is_empty(), "empty shard list passed to detailed planner");
    let shard_arch = shards[0]
        .kv
        .get("general.architecture")
        .and_then(MetadataValue::as_str)
        .context("primary GGUF shard missing general.architecture")?;
    ensure!(
        shard_arch == model.arch,
        "ModelSummary arch ({:?}) does not match ParsedShard arch ({shard_arch:?})",
        model.arch
    );
    if !model.shard_paths.is_empty() {
        ensure!(
            model.shard_paths.len() == shards.len(),
            "ModelSummary shard count ({}) does not match supplied shards ({})",
            model.shard_paths.len(),
            shards.len()
        );
    }
    let trunk_layers = resolve_shard_n_layers(shards)?;
    ensure!(
        trunk_layers == model.n_layers,
        "ModelSummary n_layers ({}) does not match ParsedShard trunk layer count ({trunk_layers})",
        model.n_layers
    );
    Ok(())
}

/// Exact byte-for-byte file size produced by `accord_gguf::slice_stage_gguf` for
/// `[first_layer..end_layer)` and `role` over `shards`, delegating directly to `accord-gguf`.
pub fn estimate_slice_gguf_bytes(
    shards: &[ParsedShard],
    first_layer: usize,
    end_layer: usize,
    role: SliceRole,
    n_layers: usize,
) -> anyhow::Result<u64> {
    estimate_exact_slice_gguf_bytes(shards, first_layer, end_layer, role, n_layers)
}

/// Conservative summary-only GGUF slice size estimate when full `ParsedShard` headers
/// are not supplied (delegates framing overhead calculation to `accord-gguf`).
pub fn estimate_slice_bytes_from_summary(
    model: &ModelSummary,
    first_layer: usize,
    end_layer: usize,
    role: SliceRole,
    payload_bytes: u64,
) -> anyhow::Result<u64> {
    let n_slice_layers = end_layer.saturating_sub(first_layer);
    let est_tensors_per_layer: usize = if model.has_qsa_indexer { 24 } else { 18 };
    let est_role_tensors: usize = match role {
        SliceRole::Head | SliceRole::Tail => 16,
        SliceRole::HeadEmbed => 8,
        SliceRole::Stage => 0,
    };
    let est_tensors = n_slice_layers
        .checked_mul(est_tensors_per_layer)
        .and_then(|v| v.checked_add(est_role_tensors))
        .context("estimated tensor count overflow")?;
    let overhead = estimate_stage_gguf_overhead_bytes(est_tensors, DEFAULT_ALIGNMENT)?;
    let aligned_payload = align_up(payload_bytes, DEFAULT_ALIGNMENT)?;
    overhead
        .checked_add(aligned_payload)
        .context("estimated GGUF slice size overflow")
}
