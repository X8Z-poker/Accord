//! Companion draft GGUF discovery, SHA-256 verification, trunk layer-bound checks,
//! and per-stage `max_verify_rows` window clamping for [`super`].
//!
//! Inputs: trunk model path, optional explicit draft GGUF path, trunk layer count, and
//! optional [`PluginCapabilities`].
//! Outputs: verified `(PathBuf, DraftModelSummary)` pairs and clamped `max_window` values.

use super::args::discover_single_companion_by_keyword;
use crate::plugin_caps::PluginCapabilities;
use accord_gguf::{DraftModelSummary, inspect_draft_gguf_header, inspect_draft_gguf_verified};
use anyhow::{Result, ensure};
use std::path::{Path, PathBuf};

pub(super) fn inspect_draft_gguf_cached(
    path: &Path,
    cache_dir: Option<&Path>,
) -> Result<DraftModelSummary> {
    if let Some(dir) = cache_dir
        && let Ok(digests) =
            crate::auto_up_prep::resolve_shard_digests_cached(&[path.to_path_buf()], dir)
        && let Some(hex) = digests.first()
        && let Ok(sha256) = accord_engine::parse_hex_sha256(hex)
        && let Ok(mut sum) = inspect_draft_gguf_header(path)
    {
        sum.sha256 = sha256;
        return Ok(sum);
    }
    inspect_draft_gguf_verified(path)
}

pub(super) fn clamp_verify_window_for_caps(
    mut win: u32,
    caps: Option<&PluginCapabilities>,
    stage_label: Option<&str>,
) -> u32 {
    if let Some(c) = caps
        && let Some(cap) = c.max_verify_rows
        && cap > 0
        && win > cap
    {
        if let Some(lbl) = stage_label {
            eprintln!(
                "accord: clamping max_window {win} -> {cap} for {} on stage '{lbl}' (backend verify ceiling)",
                c.plugin
            );
        } else {
            eprintln!(
                "accord: clamping max_window {win} -> {cap} for {} (backend verify ceiling)",
                c.plugin
            );
        }
        win = cap;
    }
    win
}

pub(super) fn validate_companion_against_trunk(
    draft_path: &Path,
    summary: &DraftModelSummary,
    model_n_layers: usize,
) -> Result<()> {
    for &layer in &summary.target_layers {
        ensure!(
            (layer as usize) < model_n_layers,
            "draft model {} target layer {layer} out of bounds for {model_n_layers}-layer trunk model",
            draft_path.display()
        );
    }
    if let Some(mtp_l) = summary.mtp_trunk_layers {
        ensure!(
            mtp_l as usize == model_n_layers,
            "companion MTP model {} expects a {mtp_l}-layer trunk (`blk.{mtp_l}.nextn.*`), but target model has {model_n_layers} layers",
            draft_path.display()
        );
    }
    Ok(())
}

/// Resolve an explicit `--draft-model` or auto-discover a single companion `*dflash*.gguf` in
/// `model_path.parent()` (unless `no_draft` is set), verify its GGUF header & SHA-256 (caching
/// SHA-256 in `host_cache_dir` when supplied), and enforce trunk layer bounds.
pub(super) fn resolve_companion_draft_model_cached(
    model_path: &Path,
    explicit_draft: Option<&Path>,
    no_draft: bool,
    model_n_layers: usize,
    host_cache_dir: Option<&Path>,
) -> Result<Option<(PathBuf, DraftModelSummary)>> {
    if no_draft {
        ensure!(
            explicit_draft.is_none(),
            "cannot specify both --draft-model and --no-draft"
        );
        return Ok(None);
    }
    let draft_path = match explicit_draft {
        Some(exp) => exp.to_path_buf(),
        None => match discover_single_companion_by_keyword(model_path, "dflash", "--no-draft")? {
            Some(p) => p,
            None => return Ok(None),
        },
    };
    let summary = inspect_draft_gguf_cached(&draft_path, host_cache_dir)?;
    validate_companion_against_trunk(&draft_path, &summary, model_n_layers)?;
    Ok(Some((draft_path, summary)))
}

#[cfg(test)]
pub(crate) fn resolve_companion_draft_model(
    model_path: &Path,
    explicit_draft: Option<&Path>,
    no_draft: bool,
    model_n_layers: usize,
) -> Result<Option<(PathBuf, DraftModelSummary)>> {
    resolve_companion_draft_model_cached(model_path, explicit_draft, no_draft, model_n_layers, None)
}
