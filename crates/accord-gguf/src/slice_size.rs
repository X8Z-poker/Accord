//! Precomputed $O(1)$ exact GGUF v3 stage-slice output size index for DP planners.
//!
//! - **Inputs**: Validated source [`ParsedShard`] slice and expected physical trunk layer count.
//! - **Outputs**: [`SliceSizeIndex`] whose [`SliceSizeIndex::estimate`] returns the exact
//!   byte-for-byte file size produced by [`crate::slice_stage_gguf`] in $O(1)$ per query.
//! - **Invariants**: Shares `accord-gguf`'s single authoritative split-metadata validator,
//!   geometry resolver, MTP/dictionary classifier, and alignment padding rules.

use crate::geometry::{
    TensorRoleClass, resolve_model_geometry, shards_tail_needs_embed, validate_split_metadata,
};
use crate::header::{MetadataValue, ParsedShard, align_up, validate_alignment};
use crate::slicer::SliceRole;
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;

/// Precomputed per-role header/global totals and per-layer prefix sums for $O(1)$ exact GGUF v3
/// stage-slice size queries across all `(first_layer, end_layer, role)` combinations.
#[derive(Clone, Debug)]
pub struct SliceSizeIndex {
    n_layers: usize,
    alignment: u64,
    head_base_hdr: u64,
    head_base_data: u64,
    head_embed_base_hdr: u64,
    head_embed_base_data: u64,
    stage_base_hdr: u64,
    stage_base_data: u64,
    tail_base_hdr: u64,
    tail_base_data: u64,
    layer_desc_prefix: Vec<u64>,
    layer_data_prefix: Vec<u64>,
}

impl SliceSizeIndex {
    /// Validate `shards` and precompute all role KV/global totals and per-layer prefix sums once.
    pub fn build(shards: &[ParsedShard], expected_n_layers: usize) -> Result<Self> {
        validate_split_metadata(shards)?;
        let geom = resolve_model_geometry(shards)?;
        ensure!(
            expected_n_layers == geom.physical_layers,
            "caller n_layers ({expected_n_layers}) disagrees with resolved physical_layers ({})",
            geom.physical_layers
        );

        let alignment = validate_alignment(shards[0].alignment)?;
        let n_layers = geom.physical_layers;
        let align_val =
            MetadataValue::U32(u32::try_from(alignment).context("alignment exceeds u32")?);
        let zero_u32 = MetadataValue::U32(0);
        let total_val =
            MetadataValue::U32(u32::try_from(n_layers).context("physical_layers exceeds u32")?);
        let no_vocab_val = MetadataValue::Str("no_vocab".to_string());

        let compute_kv_hdr = |strip_tokenizer: bool| -> Result<u64> {
            let mut kv_refs: BTreeMap<&str, &MetadataValue> = BTreeMap::new();
            for (k, v) in &shards[0].kv {
                if k.starts_with("split.") || (strip_tokenizer && k.starts_with("tokenizer.")) {
                    continue;
                }
                kv_refs.insert(k.as_str(), v);
            }
            if strip_tokenizer {
                kv_refs.insert("tokenizer.ggml.model", &no_vocab_val);
            }
            kv_refs.insert("general.alignment", &align_val);
            kv_refs.insert("accord.stage.first_layer", &zero_u32);
            kv_refs.insert("accord.stage.end_layer", &zero_u32);
            kv_refs.insert("accord.stage.total_layers", &total_val);

            let mut hdr = 24u64;
            for (&k, &v) in &kv_refs {
                let klen = u64::try_from(k.len()).context("kv key len exceeds u64")?;
                let vlen = v.serialized_byte_len()?;
                hdr = hdr
                    .checked_add(8)
                    .and_then(|b| b.checked_add(klen))
                    .and_then(|b| b.checked_add(vlen))
                    .context("output header size overflow")?;
            }
            Ok(hdr)
        };

        let tail_needs_embed = shards_tail_needs_embed(&geom, shards)?;
        let head_tail_kv = compute_kv_hdr(false)?;
        let stage_kv = compute_kv_hdr(true)?;

        let mut head_base_hdr = head_tail_kv;
        let mut head_base_data = 0u64;
        let mut head_embed_base_hdr = head_tail_kv;
        let mut head_embed_base_data = 0u64;
        let stage_base_hdr = stage_kv;
        let stage_base_data = 0u64;
        let mut tail_base_hdr = head_tail_kv;
        let mut tail_base_data = 0u64;

        let mut layer_desc = vec![0u64; n_layers];
        let mut layer_data = vec![0u64; n_layers];

        for sh in shards {
            for t in &sh.tensors {
                let nlen = u64::try_from(t.name.len()).context("tensor name len exceeds u64")?;
                let dlen = u64::try_from(t.dims.len())?
                    .checked_mul(8)
                    .context("dims len overflow")?;
                let desc = 8u64
                    .checked_add(nlen)
                    .and_then(|b| b.checked_add(4))
                    .and_then(|b| b.checked_add(dlen))
                    .and_then(|b| b.checked_add(12))
                    .context("output header descriptor size overflow")?;
                let aligned_data = align_up(t.byte_len, alignment)?;

                match geom.classify_tensor(&t.name)? {
                    TensorRoleClass::TrunkLayer(il) => {
                        layer_desc[il] = layer_desc[il]
                            .checked_add(desc)
                            .context("layer descriptor size overflow")?;
                        layer_data[il] = layer_data[il]
                            .checked_add(aligned_data)
                            .context("layer data bytes overflow")?;
                    }
                    TensorRoleClass::Dictionary => {
                        head_base_hdr = head_base_hdr
                            .checked_add(desc)
                            .context("head dictionary descriptor size overflow")?;
                        head_base_data = head_base_data
                            .checked_add(aligned_data)
                            .context("head dictionary data bytes overflow")?;
                        head_embed_base_hdr = head_embed_base_hdr
                            .checked_add(desc)
                            .context("head embed dictionary descriptor size overflow")?;
                        head_embed_base_data = head_embed_base_data
                            .checked_add(aligned_data)
                            .context("head embed dictionary data bytes overflow")?;
                    }
                    TensorRoleClass::HeadEmbed => {
                        head_base_hdr = head_base_hdr
                            .checked_add(desc)
                            .context("head embed descriptor size overflow")?;
                        head_base_data = head_base_data
                            .checked_add(aligned_data)
                            .context("head embed data bytes overflow")?;
                        head_embed_base_hdr = head_embed_base_hdr
                            .checked_add(desc)
                            .context("head embed-only descriptor size overflow")?;
                        head_embed_base_data = head_embed_base_data
                            .checked_add(aligned_data)
                            .context("head embed-only data bytes overflow")?;
                        if tail_needs_embed {
                            tail_base_hdr = tail_base_hdr
                                .checked_add(desc)
                                .context("tail embed descriptor size overflow")?;
                            tail_base_data = tail_base_data
                                .checked_add(aligned_data)
                                .context("tail embed data bytes overflow")?;
                        }
                    }
                    TensorRoleClass::MtpBlock(_)
                    | TensorRoleClass::MtpGlobal
                    | TensorRoleClass::OutputHead => {
                        head_base_hdr = head_base_hdr
                            .checked_add(desc)
                            .context("head global descriptor size overflow")?;
                        head_base_data = head_base_data
                            .checked_add(aligned_data)
                            .context("head global data bytes overflow")?;
                        tail_base_hdr = tail_base_hdr
                            .checked_add(desc)
                            .context("tail global descriptor size overflow")?;
                        tail_base_data = tail_base_data
                            .checked_add(aligned_data)
                            .context("tail global data bytes overflow")?;
                    }
                }
            }
        }

        let mut layer_desc_prefix = vec![0u64; n_layers + 1];
        let mut layer_data_prefix = vec![0u64; n_layers + 1];
        for i in 0..n_layers {
            layer_desc_prefix[i + 1] = layer_desc_prefix[i]
                .checked_add(layer_desc[i])
                .context("layer descriptor prefix sum overflow")?;
            layer_data_prefix[i + 1] = layer_data_prefix[i]
                .checked_add(layer_data[i])
                .context("layer data prefix sum overflow")?;
        }

        Ok(Self {
            n_layers,
            alignment,
            head_base_hdr,
            head_base_data,
            head_embed_base_hdr,
            head_embed_base_data,
            stage_base_hdr,
            stage_base_data,
            tail_base_hdr,
            tail_base_data,
            layer_desc_prefix,
            layer_data_prefix,
        })
    }

    /// Return the exact byte-for-byte GGUF v3 slice size for `[first_layer..end_layer)` and `role`
    /// in $O(1)$ time.
    pub fn estimate(&self, first_layer: usize, end_layer: usize, role: SliceRole) -> Result<u64> {
        ensure!(
            first_layer < end_layer && end_layer <= self.n_layers,
            "invalid layer range {first_layer}..{end_layer} for physical_layers={}",
            self.n_layers
        );
        match role {
            SliceRole::Head => {
                ensure!(first_layer == 0, "SliceRole::Head requires first_layer == 0")
            }
            SliceRole::HeadEmbed => ensure!(
                first_layer == 0 && end_layer < self.n_layers,
                "SliceRole::HeadEmbed requires first_layer == 0 and end_layer < physical_layers ({})",
                self.n_layers
            ),
            SliceRole::Stage => {
                ensure!(first_layer > 0, "SliceRole::Stage requires first_layer > 0")
            }
            SliceRole::Tail => ensure!(
                first_layer > 0 && end_layer == self.n_layers,
                "SliceRole::Tail requires first_layer > 0 and end_layer == physical_layers ({})",
                self.n_layers
            ),
        }

        let (base_hdr, base_data) = match role {
            SliceRole::Head => (self.head_base_hdr, self.head_base_data),
            SliceRole::HeadEmbed => (self.head_embed_base_hdr, self.head_embed_base_data),
            SliceRole::Stage => (self.stage_base_hdr, self.stage_base_data),
            SliceRole::Tail => (self.tail_base_hdr, self.tail_base_data),
        };
        let trunk_desc = self.layer_desc_prefix[end_layer] - self.layer_desc_prefix[first_layer];
        let trunk_data = self.layer_data_prefix[end_layer] - self.layer_data_prefix[first_layer];
        let hdr = base_hdr
            .checked_add(trunk_desc)
            .context("output header descriptor size overflow")?;
        let data = base_data
            .checked_add(trunk_data)
            .context("output data bytes overflow")?;
        align_up(hdr, self.alignment)?
            .checked_add(data)
            .context("output total bytes overflow")
    }
}
