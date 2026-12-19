//! Shared GGUF model geometry resolution and public tensor placement helpers.
//!
//! - **Inputs**: Parsed GGUF shard headers (`&[ParsedShard]`) and model KV metadata maps.
//! - **Outputs**: Resolved [`ModelGeometry`] (trunk layer count, MTP range, loop geometry,
//!   stage window, QSA metadata) and public [`TensorPlacement`] queries.
//! - **Invariants**: Identical geometry and MTP conventions are enforced across inspection,
//!   slicing, and planning; split metadata and role completeness checks live in `validate`.

mod validate;

pub use validate::{is_routed_expert_tensor, parse_block_index, parse_block_index_checked};
pub(crate) use validate::{
    shards_tail_needs_embed, tensor_indicates_qsa, tensor_name_has_mtp_marker,
    validate_role_completeness, validate_split_metadata,
};

use crate::header::{MetadataValue, ParsedShard};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::ops::Bound;

pub const MAX_SHARDS: usize = 4096;
pub const MAX_PHYSICAL_LAYERS: usize = 16_384;

/// Public stage-placement classification for any GGUF tensor relative to resolved model geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorPlacement {
    /// Belongs to physical trunk transformer/SSM layer `0..physical_layers`.
    TrunkLayer(usize),
    /// Non-trunk global/boundary tensor (`token_embd`, `output*`, dictionaries, MTP blocks).
    HeadOwned,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TensorRoleClass {
    TrunkLayer(usize),
    MtpBlock(usize),
    MtpGlobal,
    Dictionary,
    HeadEmbed,
    OutputHead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ValidationScope {
    FullModel,
    HeadSlice { end_layer: usize, include_output: bool },
    StageSlice { first_layer: usize, end_layer: usize },
    TailSlice { first_layer: usize, end_layer: usize, require_embed: bool },
}

#[derive(Clone, Debug)]
pub(crate) struct ModelGeometry<'a> {
    pub arch: &'a str,
    pub physical_layers: usize,
    pub nextn_predict_layers: usize,
    pub hidden_dim: u32,
    pub hc_n: u32,
    pub n_kv_heads: u32,
    pub head_dim_k: u32,
    pub head_dim_v: u32,
    pub loop_range: Option<(usize, usize)>,
    pub loop_visits: u32,
    pub stage_window: Option<(usize, usize)>,
    pub full_attention_interval: Option<usize>,
    pub recurrent_layer_count: usize,
    pub qsa_meta: bool,
}

/// Returns `true` for upstream exporters where `{arch}.block_count` includes the
/// `nextn_predict_layers` MTP blocks at `[block_count - nextn_predict_layers .. block_count)`
/// (Qwen3-Next / Qwen3.5 / Qwen3.6 / Qwen3.8, GLM-5-Next, and DeepSeek-V4).
pub(crate) fn arch_includes_mtp_in_block_count(arch: &str) -> bool {
    matches!(
        arch,
        "qwen3next"
            | "qwen35"
            | "qwen35moe"
            | "qwen36"
            | "qwen36moe"
            | "qwen4exp"
            | "qwen38"
            | "qwen38moe"
            | "glm5-next"
            | "glm5next"
            | "deepseek4"
    )
}

impl<'a> ModelGeometry<'a> {
    pub fn mtp_block_range(&self) -> Option<(usize, usize)> {
        if self.nextn_predict_layers == 0 {
            return None;
        }
        let end = self.physical_layers.checked_add(self.nextn_predict_layers)?;
        Some((self.physical_layers, end))
    }

    pub fn classify_tensor(&self, name: &str) -> Result<TensorRoleClass> {
        if let Some(il) = parse_block_index_checked(name)? {
            if let Some((mtp_start, mtp_end)) = self.mtp_block_range() {
                if (mtp_start..mtp_end).contains(&il) {
                    return Ok(TensorRoleClass::MtpBlock(il));
                }
            }
            ensure!(
                il < self.physical_layers,
                "tensor {:?} block index {il} is out of range (trunk 0..{}, mtp {:?})",
                name,
                self.physical_layers,
                self.mtp_block_range()
            );
            return Ok(TensorRoleClass::TrunkLayer(il));
        }
        if tensor_name_has_mtp_marker(name) {
            return Ok(TensorRoleClass::MtpGlobal);
        }
        if name.contains("per_layer_token_embd") || name.contains("engram") {
            return Ok(TensorRoleClass::Dictionary);
        }
        if name.starts_with("output") || name.contains("lm_head") {
            return Ok(TensorRoleClass::OutputHead);
        }
        Ok(TensorRoleClass::HeadEmbed)
    }
}

/// Public helper resolving authoritative physical trunk layer count for `shards`.
pub fn resolve_shard_n_layers(shards: &[ParsedShard]) -> Result<usize> {
    let geom = resolve_model_geometry(shards)?;
    Ok(geom.physical_layers)
}

/// Public helper classifying a tensor into `TrunkLayer(il)` or `HeadOwned` using the exact same
/// geometry and MTP convention as inspection and slicing.
pub fn classify_shard_tensor(shards: &[ParsedShard], tensor_name: &str) -> Result<TensorPlacement> {
    let geom = resolve_model_geometry(shards)?;
    match geom.classify_tensor(tensor_name)? {
        TensorRoleClass::TrunkLayer(il) => Ok(TensorPlacement::TrunkLayer(il)),
        TensorRoleClass::MtpBlock(_)
        | TensorRoleClass::MtpGlobal
        | TensorRoleClass::Dictionary
        | TensorRoleClass::HeadEmbed
        | TensorRoleClass::OutputHead => Ok(TensorPlacement::HeadOwned),
    }
}

/// Zero-allocation `{arch}.{suffix}` lookup on a sorted KV map (avoids cloning/formatting
/// unbounded `general.architecture` strings!).
fn kv_get_arch<'a>(
    kv: &'a BTreeMap<String, MetadataValue>,
    arch: &str,
    suffix: &str,
) -> Option<&'a MetadataValue> {
    for (k, v) in kv.range::<str, _>((Bound::Included(arch), Bound::Unbounded)) {
        if !k.starts_with(arch) {
            break;
        }
        if let Some(rest) = k[arch.len()..].strip_prefix('.') {
            if rest == suffix {
                return Some(v);
            }
        }
    }
    None
}

fn kv_has_arch_prefix(kv: &BTreeMap<String, MetadataValue>, arch: &str, prefix: &str) -> bool {
    for (k, _) in kv.range::<str, _>((Bound::Included(arch), Bound::Unbounded)) {
        if !k.starts_with(arch) {
            break;
        }
        if let Some(rest) = k[arch.len()..].strip_prefix('.') {
            if rest.starts_with(prefix) {
                return true;
            }
        }
    }
    false
}

pub(crate) fn resolve_model_geometry<'a>(shards: &'a [ParsedShard]) -> Result<ModelGeometry<'a>> {
    ensure!(!shards.is_empty(), "no GGUF shards provided");
    let kv0 = &shards[0].kv;
    let arch = kv0
        .get("general.architecture")
        .and_then(MetadataValue::as_str)
        .unwrap_or("unknown");

    let n_layers_meta = match kv_get_arch(kv0, arch, "block_count") {
        Some(v) => {
            let raw = v
                .as_u64()
                .with_context(|| format!("{arch}.block_count must be a non-negative integer"))?;
            Some(usize::try_from(raw).context("block_count exceeds usize")?)
        }
        None => None,
    };

    let nextn_predict_layers = match kv_get_arch(kv0, arch, "nextn_predict_layers") {
        Some(v) => {
            let raw = v
                .as_u64()
                .with_context(|| format!("{arch}.nextn_predict_layers must be non-negative"))?;
            usize::try_from(raw).context("nextn_predict_layers exceeds usize")?
        }
        None => 0,
    };

    let (loop_range, loop_visits) = extract_loop_info_raw(kv0, arch)?;
    if loop_range.is_none() {
        ensure!(
            loop_visits == 1,
            "invalid loop metadata: loop_visits={loop_visits} > 1 without an explicit loop range"
        );
    }

    let physical_layers = if arch == "inkling2" {
        let logical = n_layers_meta.context("inkling2 requires inkling2.block_count metadata")?;
        match loop_range {
            Some((ls, le)) => {
                let core_len = le
                    .checked_sub(ls)
                    .context("inkling2 loop_end < loop_start")?;
                let extra_visits = usize::try_from(
                    loop_visits
                        .checked_sub(1)
                        .context("loop_visits must be >= 1")?,
                )
                .context("loop_visits exceeds usize")?;
                let extra = extra_visits
                    .checked_mul(core_len)
                    .context("inkling2 loop layer expansion overflow")?;
                logical.checked_sub(extra).with_context(|| {
                    format!(
                        "inkling2 logical block_count ({logical}) is smaller than loop expansion ({extra})"
                    )
                })?
            }
            None => logical,
        }
    } else if let Some(meta_count) = n_layers_meta {
        if arch_includes_mtp_in_block_count(arch) && nextn_predict_layers > 0 {
            let trunk = meta_count.checked_sub(nextn_predict_layers).with_context(|| {
                format!(
                    "{arch}.block_count ({meta_count}) is smaller than nextn_predict_layers ({nextn_predict_layers})"
                )
            })?;
            ensure!(
                trunk > 0,
                "{arch}.block_count ({meta_count}) must exceed nextn_predict_layers ({nextn_predict_layers})"
            );
            trunk
        } else {
            meta_count
        }
    } else if let Some(v) = kv0.get("accord.stage.total_layers") {
        let raw = v
            .as_u64()
            .context("accord.stage.total_layers must be a non-negative integer")?;
        usize::try_from(raw).context("accord.stage.total_layers exceeds usize")?
    } else {
        let mut max_layer: Option<usize> = None;
        for sh in shards {
            for t in &sh.tensors {
                if let Some(il) = parse_block_index_checked(&t.name)? {
                    max_layer = Some(max_layer.map_or(il, |m| m.max(il)));
                }
            }
        }
        match max_layer {
            Some(m) => m.checked_add(1).context("inferred layer count overflow")?,
            None => 0,
        }
    };

    ensure!(
        physical_layers <= MAX_PHYSICAL_LAYERS,
        "physical layer count {physical_layers} exceeds limit {MAX_PHYSICAL_LAYERS}"
    );
    if nextn_predict_layers > 0 {
        physical_layers
            .checked_add(nextn_predict_layers)
            .context("physical_layers + nextn_predict_layers overflow")?;
    }
    if let Some((ls, le)) = loop_range {
        ensure!(
            ls < le && le <= physical_layers,
            "invalid loop_range {ls}..{le} for physical_layers={physical_layers}"
        );
    }

    let stage_window = parse_stage_window(kv0, physical_layers)?;
    let full_attention_interval = match kv_get_arch(kv0, arch, "full_attention_interval") {
        Some(v) => {
            let raw = v
                .as_u64()
                .with_context(|| format!("{arch}.full_attention_interval must be non-negative"))?;
            let iv = usize::try_from(raw).context("full_attention_interval exceeds usize")?;
            ensure!(iv >= 1, "{arch}.full_attention_interval must be >= 1");
            Some(iv)
        }
        None => None,
    };

    let hidden_dim = extract_hidden_dim(kv0, arch)?;
    let hc_n = extract_hc_n(kv0, arch)?;
    let (n_kv_heads, head_dim_k, head_dim_v, zero_kv_layers) =
        extract_kv_geometry(kv0, arch, hidden_dim, physical_layers);
    let recurrent_layer_count = if zero_kv_layers > 0 {
        zero_kv_layers
    } else if let Some(iv) = full_attention_interval
        && iv > 1
        && physical_layers > 0
    {
        physical_layers.saturating_sub((physical_layers / iv).max(1))
    } else {
        0
    };
    let qsa_meta = has_qsa_metadata(kv0, arch);

    Ok(ModelGeometry {
        arch,
        physical_layers,
        nextn_predict_layers,
        hidden_dim,
        hc_n,
        n_kv_heads,
        head_dim_k,
        head_dim_v,
        loop_range,
        loop_visits,
        stage_window,
        full_attention_interval,
        recurrent_layer_count,
        qsa_meta,
    })
}

fn decode_kv_head_array(val: &MetadataValue, max_layers: usize) -> Option<(u32, usize)> {
    let MetadataValue::Array { elem_type, raw_bytes, len } = val else { return None };
    let count = usize::try_from(*len).ok()?;
    let take = if max_layers > 0 { count.min(max_layers) } else { count };
    let (mut max_h, mut zeros) = (0u32, 0usize);
    let read_i = |i: usize| -> Option<u64> {
        match elem_type {
            0 => raw_bytes.get(i).map(|&b| b as u64),
            2 => raw_bytes.get(i * 2..i * 2 + 2).map(|c| u16::from_le_bytes([c[0], c[1]]) as u64),
            4 => raw_bytes.get(i * 4..i * 4 + 4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u64),
            5 => raw_bytes.get(i * 4..i * 4 + 4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]).max(0) as u64),
            10 => raw_bytes.get(i * 8..i * 8 + 8).map(|c| u64::from_le_bytes(c.try_into().unwrap())),
            _ => None,
        }
    };
    for i in 0..take {
        let v = read_i(i)?;
        if v == 0 { zeros += 1; } else { max_h = max_h.max(u32::try_from(v).unwrap_or(u32::MAX)); }
    }
    Some((max_h, zeros))
}

fn extract_kv_geometry(
    kv: &BTreeMap<String, MetadataValue>,
    arch: &str,
    hidden_dim: u32,
    physical_layers: usize,
) -> (u32, u32, u32, usize) {
    let head_count = kv_get_arch(kv, arch, "attention.head_count")
        .and_then(MetadataValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0);
    let (n_kv_heads, zero_kv_layers) = match kv_get_arch(kv, arch, "attention.head_count_kv") {
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .map(|n| (n, 0))
            .or_else(|| decode_kv_head_array(v, physical_layers))
            .unwrap_or((head_count, 0)),
        None => (head_count, 0),
    };
    let default_head_dim = if head_count > 0 && hidden_dim > 0 { hidden_dim / head_count } else { 0 };
    let head_dim_k = kv_get_arch(kv, arch, "attention.key_length")
        .and_then(MetadataValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(default_head_dim);
    let head_dim_v = kv_get_arch(kv, arch, "attention.value_length")
        .and_then(MetadataValue::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
        .unwrap_or(head_dim_k);
    (n_kv_heads, head_dim_k, head_dim_v, zero_kv_layers)
}

fn extract_hidden_dim(kv: &BTreeMap<String, MetadataValue>, arch: &str) -> Result<u32> {
    let Some(v) = kv_get_arch(kv, arch, "embedding_length") else {
        return Ok(0);
    };
    let raw = v
        .as_u64()
        .context("embedding_length must be a non-negative integer")?;
    u32::try_from(raw).context("embedding_length exceeds u32")
}

fn extract_hc_n(kv: &BTreeMap<String, MetadataValue>, arch: &str) -> Result<u32> {
    for suffix in ["hyper_connection.count", "hc_n", "hyper_connection_n", "mhc_n"] {
        if let Some(v) = kv_get_arch(kv, arch, suffix) {
            let raw = v
                .as_u64()
                .with_context(|| format!("{arch}.{suffix} must be a non-negative integer"))?;
            let val = u32::try_from(raw).context("hc_n exceeds u32")?;
            ensure!(val >= 1, "{arch}.{suffix} must be >= 1 (got 0)");
            return Ok(val);
        }
    }
    Ok(1)
}

fn has_qsa_metadata(kv: &BTreeMap<String, MetadataValue>, arch: &str) -> bool {
    if kv_get_arch(kv, arch, "attention.indexer.top_k")
        .and_then(MetadataValue::as_u64)
        .unwrap_or(0)
        > 0
    {
        return true;
    }
    kv_has_arch_prefix(kv, arch, "qsa.") || kv_has_arch_prefix(kv, arch, "sparse_attention")
}

fn parse_stage_window(
    kv: &BTreeMap<String, MetadataValue>,
    n_layers: usize,
) -> Result<Option<(usize, usize)>> {
    match (
        kv.get("accord.stage.first_layer"),
        kv.get("accord.stage.end_layer"),
    ) {
        (None, None) => Ok(None),
        (Some(f), Some(e)) => {
            let f_u64 = f
                .as_u64()
                .context("accord.stage.first_layer must be non-negative integer")?;
            let e_u64 = e
                .as_u64()
                .context("accord.stage.end_layer must be non-negative integer")?;
            let first_layer = usize::try_from(f_u64).context("first_layer exceeds usize")?;
            let end_layer = usize::try_from(e_u64).context("end_layer exceeds usize")?;
            ensure!(
                first_layer < end_layer && end_layer <= n_layers,
                "invalid accord.stage window {first_layer}..{end_layer} for n_layers={n_layers}"
            );
            Ok(Some((first_layer, end_layer)))
        }
        _ => bail!("incomplete accord.stage metadata: only one of first_layer/end_layer is present"),
    }
}

fn extract_loop_info_raw(
    kv: &BTreeMap<String, MetadataValue>,
    arch: &str,
) -> Result<(Option<(usize, usize)>, u32)> {
    const PAIRS: [(&str, &str); 5] = [
        ("loop.start", "loop.end"),
        ("loop.core_start", "loop.core_end"),
        ("loop_start", "loop_end"),
        ("loop.start_layer", "loop.end_layer"),
        ("recurrent_start", "recurrent_end"),
    ];
    let mut range: Option<(usize, usize)> = None;
    for (sk, ek) in PAIRS {
        match (kv_get_arch(kv, arch, sk), kv_get_arch(kv, arch, ek)) {
            (Some(sv), Some(ev)) => {
                let s = usize::try_from(sv.as_u64().with_context(|| format!("{arch}.{sk} must be non-negative"))?)
                    .context("loop_start exceeds usize")?;
                let e = usize::try_from(ev.as_u64().with_context(|| format!("{arch}.{ek} must be non-negative"))?)
                    .context("loop_end exceeds usize")?;
                ensure!(s < e, "invalid loop_range {s}..{e}");
                range = Some((s, e));
                break;
            }
            (Some(_), None) | (None, Some(_)) => {
                bail!("incomplete loop range metadata: both {arch}.{sk} and {arch}.{ek} are required");
            }
            (None, None) => {}
        }
    }
    let mut visits = 1u32;
    for vk in ["loop.count", "num_loops", "loop_visits", "loop_count"] {
        if let Some(v) = kv_get_arch(kv, arch, vk) {
            let raw = v.as_u64().with_context(|| format!("{arch}.{vk} must be non-negative"))?;
            let val = u32::try_from(raw).context("loop_visits exceeds u32")?;
            ensure!(val >= 1, "{arch}.{vk} must be >= 1");
            visits = val;
            break;
        }
    }
    Ok((range, visits))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn mock_shard(arch: &str, block_count: u32, nextn_predict_layers: Option<u32>) -> ParsedShard {
        let mut kv = BTreeMap::new();
        kv.insert(
            "general.architecture".to_string(),
            MetadataValue::Str(arch.to_string()),
        );
        kv.insert(format!("{arch}.block_count"), MetadataValue::U32(block_count));
        kv.insert(format!("{arch}.embedding_length"), MetadataValue::U32(4096));
        if let Some(nextn) = nextn_predict_layers {
            kv.insert(
                format!("{arch}.nextn_predict_layers"),
                MetadataValue::U32(nextn),
            );
        }
        ParsedShard {
            path: PathBuf::from("mock.gguf"),
            version: 3,
            alignment: 32,
            data_base: 0,
            file_len: 0,
            kv,
            tensors: Vec::new(),
        }
    }

    #[test]
    fn glm5_next_and_deepseek4_subtract_nextn_predict_layers_from_block_count() {
        for arch in ["glm5-next", "glm5next", "deepseek4"] {
            assert!(arch_includes_mtp_in_block_count(arch));

            for nextn in [1u32, 2u32] {
                let total_blocks = 40u32;
                let expected_trunk = (total_blocks - nextn) as usize;
                let shards = [mock_shard(arch, total_blocks, Some(nextn))];
                let geom = resolve_model_geometry(&shards).unwrap();
                assert_eq!(geom.physical_layers, expected_trunk, "arch={arch}, nextn={nextn}");
                assert_eq!(geom.nextn_predict_layers, nextn as usize);
                assert_eq!(
                    geom.mtp_block_range(),
                    Some((expected_trunk, total_blocks as usize))
                );
                assert_eq!(resolve_shard_n_layers(&shards).unwrap(), expected_trunk);
                assert_eq!(
                    classify_shard_tensor(&shards, &format!("blk.{}.attn_q.weight", expected_trunk - 1))
                        .unwrap(),
                    TensorPlacement::TrunkLayer(expected_trunk - 1)
                );
                assert_eq!(
                    classify_shard_tensor(&shards, &format!("blk.{expected_trunk}.attn_q.weight"))
                        .unwrap(),
                    TensorPlacement::HeadOwned
                );
            }

            // nextn_predict_layers = 0 leaves block_count untouched.
            let no_mtp = [mock_shard(arch, 40, Some(0))];
            let geom0 = resolve_model_geometry(&no_mtp).unwrap();
            assert_eq!(geom0.physical_layers, 40);
            assert_eq!(geom0.mtp_block_range(), None);

            // block_count <= nextn_predict_layers must fail cleanly.
            let invalid = [mock_shard(arch, 2, Some(2))];
            assert!(resolve_model_geometry(&invalid).is_err());
        }

        // Architectures outside the MTP-inclusive set keep block_count unchanged.
        assert!(!arch_includes_mtp_in_block_count("llama"));
        let other = [mock_shard("llama", 40, Some(1))];
        let geom_other = resolve_model_geometry(&other).unwrap();
        assert_eq!(geom_other.physical_layers, 40);
        assert_eq!(geom_other.mtp_block_range(), Some((40, 41)));
    }

    #[test]
    fn extracts_kv_head_dims_and_hybrid_recurrent_layer_counts() {
        // Hybrid model with full_attention_interval=4, n_kv_heads=2, key/value dim=256.
        let mut sh = mock_shard("qwen35moe", 40, None);
        sh.kv.insert("qwen35moe.attention.head_count".into(), MetadataValue::U32(16));
        sh.kv.insert("qwen35moe.attention.head_count_kv".into(), MetadataValue::U32(2));
        sh.kv.insert("qwen35moe.attention.key_length".into(), MetadataValue::U32(256));
        sh.kv.insert("qwen35moe.attention.value_length".into(), MetadataValue::U32(256));
        sh.kv.insert("qwen35moe.full_attention_interval".into(), MetadataValue::U32(4));
        let sh_arr_1 = [sh];
        let g = resolve_model_geometry(&sh_arr_1).unwrap();
        assert_eq!(g.n_kv_heads, 2);
        assert_eq!(g.head_dim_k, 256);
        assert_eq!(g.head_dim_v, 256);
        assert_eq!(g.full_attention_interval, Some(4));
        assert_eq!(g.recurrent_layer_count, 30);

        // Per-layer array head_count_kv with 0 for recurrent layers and 4 for attention layers.
        let mut sh_arr = mock_shard("hybrid", 4, None);
        let mut arr_bytes = Vec::new();
        for v in [0u32, 0, 0, 4] {
            arr_bytes.extend_from_slice(&v.to_le_bytes());
        }
        sh_arr.kv.insert("hybrid.attention.head_count".into(), MetadataValue::U32(32));
        sh_arr.kv.insert(
            "hybrid.attention.head_count_kv".into(),
            MetadataValue::Array {
                elem_type: 4,
                raw_bytes: arr_bytes,
                len: 4,
            },
        );
        let sh_arr_2 = [sh_arr];
        let g_arr = resolve_model_geometry(&sh_arr_2).unwrap();
        assert_eq!(g_arr.n_kv_heads, 4);
        assert_eq!(g_arr.head_dim_k, 128); // 4096 / 32 fallback
        assert_eq!(g_arr.head_dim_v, 128);
        assert_eq!(g_arr.recurrent_layer_count, 3);
    }
}
