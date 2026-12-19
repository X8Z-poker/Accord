//! Split GGUF shard filename parsing (`<prefix>-<idx>-of-<total>.gguf`).
//!
//! - **Inputs**: filename strings or paths for single or split GGUF shards.
//! - **Outputs**: validated [`SplitFilename`] descriptors and multi-shard detection.
//! - **Invariants**: shard indices are 1-based, digit widths match, and total is in `1..=MAX_SHARDS`.

use crate::geometry::MAX_SHARDS;
use anyhow::{Context, Result, ensure};
use std::path::Path;

pub(crate) struct SplitFilename<'a> {
    pub prefix: &'a str,
    pub idx: usize,
    pub total: usize,
    pub idx_width: usize,
    pub cnt_str: &'a str,
}

pub(crate) fn is_multi_shard_filename(path: &Path) -> Result<bool> {
    let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
        return Ok(false);
    };
    Ok(parse_split_filename(fname)?.is_some_and(|s| s.total > 1))
}

pub(crate) fn parse_split_filename(fname: &str) -> Result<Option<SplitFilename<'_>>> {
    let Some(stem_idx) = fname.rfind("-of-") else {
        return Ok(None);
    };
    let before = &fname[..stem_idx];
    let after = &fname[stem_idx + 4..];
    let Some(cnt_str) = after.strip_suffix(".gguf") else {
        return Ok(None);
    };
    let Some(dash) = before.rfind('-') else {
        return Ok(None);
    };
    let idx_str = &before[dash + 1..];
    if idx_str.is_empty()
        || cnt_str.is_empty()
        || !idx_str.bytes().all(|b| b.is_ascii_digit())
        || !cnt_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Ok(None);
    }

    ensure!(
        idx_str.len() == cnt_str.len(),
        "inconsistent GGUF split shard digit width in {fname:?}: index {idx_str:?} vs total {cnt_str:?}"
    );
    let idx = idx_str
        .parse::<usize>()
        .with_context(|| format!("GGUF split shard index overflow in {fname:?}"))?;
    let total = cnt_str
        .parse::<usize>()
        .with_context(|| format!("GGUF split shard total overflow in {fname:?}"))?;
    ensure!(
        total >= 1 && total <= MAX_SHARDS,
        "GGUF split shard total {total} outside 1..={MAX_SHARDS} in {fname:?}"
    );
    ensure!(
        idx >= 1 && idx <= total,
        "GGUF split shard index {idx} outside 1..={total} in {fname:?}"
    );

    Ok(Some(SplitFilename {
        prefix: &before[..dash],
        idx,
        total,
        idx_width: idx_str.len(),
        cnt_str,
    }))
}
