//! Multi-shard GGUF discovery, inspection-wide budgeted parsing, and single-handle
//! verified [`ModelSummary`] extraction.

use crate::fs_safety::{check_regular_file, file_identity, file_identity_handle};
use crate::geometry::{
    TensorRoleClass, ValidationScope, resolve_model_geometry, tensor_indicates_qsa,
    validate_role_completeness, validate_split_metadata,
};
use crate::header::{
    MAX_HEADER_BYTES, ParsedShard, parse_shard_header_from_file_with_budget,
};
use crate::reader::HeaderBudget;
use crate::sha256::compute_reader_size_and_sha256;
pub(crate) use crate::split_name::{is_multi_shard_filename, parse_split_filename};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub use crate::geometry::{
    MAX_PHYSICAL_LAYERS, MAX_SHARDS, TensorPlacement, classify_shard_tensor,
    is_routed_expert_tensor, parse_block_index, parse_block_index_checked, resolve_shard_n_layers,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerFootprint {
    pub layer: usize,
    pub dense_bytes: u64,
    pub routed_expert_bytes: u64,
}

impl LayerFootprint {
    pub fn total_bytes(self) -> u64 {
        self.dense_bytes.saturating_add(self.routed_expert_bytes)
    }
}

fn default_one_u32() -> u32 { 1 }

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelSummary {
    pub arch: String,
    pub n_layers: usize,
    pub head_and_embed_bytes: u64,
    #[serde(default)]
    pub embed_bytes: u64,
    #[serde(default)]
    pub output_head_bytes: u64,
    #[serde(default)]
    pub tied_word_embeddings: bool,
    pub dictionary_table_bytes: u64,
    pub layers: Vec<LayerFootprint>,
    pub shard_paths: Vec<PathBuf>,
    #[serde(default)]
    pub hidden_dim: u32,
    #[serde(default = "default_one_u32")]
    pub hc_n: u32,
    #[serde(default)]
    pub n_kv_heads: u32,
    #[serde(default)]
    pub head_dim_k: u32,
    #[serde(default)]
    pub head_dim_v: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub full_attention_interval: Option<usize>,
    #[serde(default)]
    pub recurrent_layer_count: usize,
    #[serde(default)]
    pub loop_range: Option<(usize, usize)>,
    #[serde(default = "default_one_u32")]
    pub loop_visits: u32,
    #[serde(default)]
    pub has_qsa_indexer: bool,
    #[serde(default)]
    pub has_mtp_nextn: bool,
    #[serde(default)]
    pub max_ple_layer: Option<usize>,
    #[serde(default)]
    pub shard_digests: Vec<[u8; 32]>,
}

impl Default for ModelSummary {
    fn default() -> Self {
        Self {
            arch: String::new(),
            n_layers: 0,
            head_and_embed_bytes: 0,
            embed_bytes: 0,
            output_head_bytes: 0,
            tied_word_embeddings: false,
            dictionary_table_bytes: 0,
            layers: Vec::new(),
            shard_paths: Vec::new(),
            hidden_dim: 0,
            hc_n: 1,
            n_kv_heads: 0,
            head_dim_k: 0,
            head_dim_v: 0,
            full_attention_interval: None,
            recurrent_layer_count: 0,
            loop_range: None,
            loop_visits: 1,
            has_qsa_indexer: false,
            has_mtp_nextn: false,
            max_ple_layer: None,
            shard_digests: Vec::new(),
        }
    }
}

impl ModelSummary {
    pub fn total_layer_bytes(&self) -> u64 {
        self.layers.iter().fold(0u64, |acc, l| acc.saturating_add(l.total_bytes()))
    }

    /// Bytes charged to the Head stage (`a == 0`) for token embedding tensors.
    /// Falls back to `head_and_embed_bytes` when a synthetic or legacy summary omits split fields.
    pub fn effective_embed_bytes(&self) -> u64 {
        if self.embed_bytes == 0 && self.output_head_bytes == 0 {
            self.head_and_embed_bytes
        } else {
            self.embed_bytes
        }
    }

    /// Bytes for output norm, explicit LM head, and built-in MTP tensors.
    pub fn effective_output_head_bytes(&self) -> u64 {
        self.output_head_bytes
    }

    /// Bytes charged to the Tail stage (`b == n_layers`) for output norm, LM head, built-in MTP,
    /// plus `token_embd` when embeddings are tied or embedded MTP is present and Tail is distinct
    /// from Head (`!is_head`).
    pub fn effective_tail_output_bytes(&self, is_head: bool) -> u64 {
        let base = self.effective_output_head_bytes();
        if !is_head && (self.tied_word_embeddings || self.has_mtp_nextn) {
            base.saturating_add(self.effective_embed_bytes())
        } else {
            base
        }
    }

    /// Returns `true` only when this summary reflects a complete model: validated global Head
    /// embeddings/norm (`head_and_embed_bytes > 0`), valid geometry (`hc_n >= 1`, valid
    /// `loop_range`/`loop_visits`), and contiguous indexed coverage of every layer `0..n_layers`.
    pub fn is_complete_model(&self) -> bool {
        if self.n_layers == 0 || self.head_and_embed_bytes == 0 || self.hc_n == 0 || self.loop_visits == 0 {
            return false;
        }
        match self.loop_range {
            Some((s, e)) if !(s < e && e <= self.n_layers) => return false,
            None if self.loop_visits != 1 => return false,
            _ => {}
        }
        if self.max_ple_layer.is_some_and(|ple_l| ple_l >= self.n_layers) {
            return false;
        }
        self.layers.len() == self.n_layers
            && self
                .layers
                .iter()
                .enumerate()
                .all(|(idx, l)| l.layer == idx && l.dense_bytes > 0)
    }
}

/// Discovers all shards belonging to `primary` and strictly verifies numbering consistency,
/// shard count bounds, presence of shard `1..=total`, OS access errors, and primary identity.
pub fn discover_shards(primary: &Path) -> Result<Vec<PathBuf>> {
    ensure!(check_regular_file(primary)?, "GGUF shard does not exist: {}", primary.display());
    let Some(fname) = primary.file_name().and_then(|s| s.to_str()) else {
        return Ok(vec![primary.to_path_buf()]);
    };

    if let Some(split) = parse_split_filename(fname)? {
        let parent = primary.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
        let width = split.idx_width;
        let first_shard = parent.join(format!("{}-{:0width$}-of-{}.gguf", split.prefix, 1, split.cnt_str));
        ensure!(
            check_regular_file(&first_shard)?,
            "missing first GGUF shard 1/{}: {}", split.total, first_shard.display()
        );

        let mut out = Vec::new();
        out.try_reserve_exact(split.total).context("failed to reserve discovered shard list")?;
        for i in 1..=split.total {
            let cand = parent.join(format!("{}-{i:0width$}-of-{}.gguf", split.prefix, split.cnt_str));
            ensure!(check_regular_file(&cand)?, "missing GGUF shard {i}/{}: {}", split.total, cand.display());
            out.push(cand);
        }

        ensure!(
            file_identity(&out[split.idx - 1])? == file_identity(primary)?,
            "discovered shard {} does not match supplied primary file {}",
            out[split.idx - 1].display(),
            primary.display()
        );
        return Ok(out);
    }

    Ok(vec![primary.to_path_buf()])
}

/// Inspects a single-file or split GGUF model (header-only, constant RAM) without hashing
/// multi-GB shard payloads (`shard_digests` is left empty).
pub fn inspect_model(primary_gguf: &Path) -> Result<(ModelSummary, Vec<ParsedShard>)> {
    inspect_model_inner(primary_gguf, false, MAX_HEADER_BYTES, None)
}

/// Inspects a GGUF model and computes streaming SHA-256 digests from the exact same open file
/// handle used to parse each shard header.
pub fn inspect_model_verified(primary_gguf: &Path) -> Result<(ModelSummary, Vec<ParsedShard>)> {
    inspect_model_inner(primary_gguf, true, MAX_HEADER_BYTES, None)
}

#[cfg(test)]
pub(crate) fn inspect_model_verified_with_hook(
    primary_gguf: &Path,
    after_parse_before_hash: &dyn Fn(&Path),
) -> Result<(ModelSummary, Vec<ParsedShard>)> {
    inspect_model_inner(primary_gguf, true, MAX_HEADER_BYTES, Some(after_parse_before_hash))
}

#[cfg(test)]
pub(crate) fn inspect_model_with_budget(
    primary_gguf: &Path,
    max_total_header_bytes: u64,
) -> Result<(ModelSummary, Vec<ParsedShard>)> {
    inspect_model_inner(primary_gguf, false, max_total_header_bytes, None)
}

fn inspect_model_inner(
    primary_gguf: &Path,
    compute_digests: bool,
    max_total_header_bytes: u64,
    after_parse_before_hash: Option<&dyn Fn(&Path)>,
) -> Result<(ModelSummary, Vec<ParsedShard>)> {
    let shard_paths = discover_shards(primary_gguf)?;
    let mut budget = HeaderBudget::new(max_total_header_bytes);

    let shard_vec_bytes = u64::try_from(shard_paths.len())?
        .checked_mul(u64::try_from(std::mem::size_of::<ParsedShard>())?)
        .context("shard table budget overflow")?;
    budget.charge_retained(shard_vec_bytes)?;
    let mut shards = Vec::new();
    shards
        .try_reserve_exact(shard_paths.len())
        .context("failed to reserve shard header table")?;

    let mut shard_digests = Vec::new();
    if compute_digests {
        budget.charge_retained(u64::try_from(shard_paths.len())?.checked_mul(32).context("ovf")?)?;
        shard_digests
            .try_reserve_exact(shard_paths.len())
            .context("failed to reserve shard digest table")?;
    }

    for sp in &shard_paths {
        let mut file = File::open(sp)
            .with_context(|| format!("failed to open shard {}", sp.display()))?;
        let handle_id = file_identity_handle(&file)?;
        let shard = parse_shard_header_from_file_with_budget(&mut file, sp, &mut budget)?;

        if compute_digests {
            if let Some(cb) = after_parse_before_hash {
                cb(sp);
            }
            file.seek(SeekFrom::Start(0))
                .with_context(|| format!("failed seeking shard {} for SHA-256", sp.display()))?;
            let (read_len, digest) = compute_reader_size_and_sha256(&mut file)
                .with_context(|| format!("failed hashing shard {}", sp.display()))?;
            let post_len = file
                .metadata()
                .with_context(|| format!("failed stating shard {} after hash", sp.display()))?
                .len();
            let post_id = file_identity_handle(&file)?;
            ensure!(
                post_id == handle_id && read_len == shard.file_len && post_len == shard.file_len,
                "shard {} changed during verified inspection (expected {} B, read {} B, stat {} B)",
                sp.display(),
                shard.file_len,
                read_len,
                post_len
            );
            shard_digests.push(digest);
        }
        shards.push(shard);
    }

    let summary = summarize_and_validate_shards(&shards, shard_paths, shard_digests, &mut budget)?;
    Ok((summary, shards))
}

fn summarize_and_validate_shards(
    shards: &[ParsedShard],
    shard_paths: Vec<PathBuf>,
    shard_digests: Vec<[u8; 32]>,
    budget: &mut HeaderBudget,
) -> Result<ModelSummary> {
    validate_split_metadata(shards)?;
    let geom = resolve_model_geometry(shards)?;
    let kv0 = &shards[0].kv;

    let mut seen_tensors: BTreeSet<&str> = BTreeSet::new();
    let mut layer_map: BTreeMap<usize, LayerFootprint> = BTreeMap::new();
    let mut embed_bytes = 0u64;
    let mut output_head_bytes = 0u64;
    let mut has_explicit_lm_head = false;
    let mut dictionary_table_bytes = 0u64;
    let mut has_qsa_tensor = false;
    let mut has_mtp_tensor = false;
    let mut max_ple_layer: Option<usize> = None;
    let mut ssm_layers: BTreeSet<usize> = BTreeSet::new();

    for sh in shards {
        for t in &sh.tensors {
            budget.charge_transient(48)?;
            ensure!(
                seen_tensors.insert(t.name.as_str()),
                "duplicate tensor name {:?} across GGUF shards",
                t.name
            );
            if tensor_indicates_qsa(&t.name) {
                has_qsa_tensor = true;
            }
            let class = geom.classify_tensor(&t.name)?;
            match class {
                TensorRoleClass::TrunkLayer(il) => {
                    if let Some((_, suffix)) = t.name.strip_prefix("blk.").and_then(|r| r.split_once('.')) {
                        if suffix == "ple_key.weight" {
                            max_ple_layer = Some(max_ple_layer.map_or(il, |m| m.max(il)));
                        }
                        if suffix.starts_with("ssm_") {
                            ssm_layers.insert(il);
                        }
                    }
                    let entry = layer_map.entry(il).or_insert(LayerFootprint {
                        layer: il,
                        dense_bytes: 0,
                        routed_expert_bytes: 0,
                    });
                    if is_routed_expert_tensor(&t.name) {
                        entry.routed_expert_bytes = entry
                            .routed_expert_bytes
                            .checked_add(t.byte_len)
                            .context("layer routed_expert_bytes overflow")?;
                    } else {
                        entry.dense_bytes = entry
                            .dense_bytes
                            .checked_add(t.byte_len)
                            .context("layer dense_bytes overflow")?;
                    }
                }
                TensorRoleClass::MtpBlock(_)
                | TensorRoleClass::MtpGlobal
                | TensorRoleClass::OutputHead => {
                    if !matches!(class, TensorRoleClass::OutputHead) {
                        has_mtp_tensor = true;
                    } else if t.name == "output.weight" || t.name.contains("lm_head") {
                        has_explicit_lm_head = true;
                    }
                    output_head_bytes = output_head_bytes
                        .checked_add(t.byte_len)
                        .context("output_head_bytes overflow")?;
                }
                TensorRoleClass::Dictionary => {
                    dictionary_table_bytes = dictionary_table_bytes
                        .checked_add(t.byte_len)
                        .context("dictionary_table_bytes overflow")?;
                }
                TensorRoleClass::HeadEmbed => {
                    embed_bytes = embed_bytes
                        .checked_add(t.byte_len)
                        .context("embed_bytes overflow")?;
                }
            }
        }
    }
    let tied_word_embeddings = embed_bytes > 0 && !has_explicit_lm_head;
    let head_and_embed_bytes = embed_bytes
        .checked_add(output_head_bytes)
        .context("head_and_embed_bytes overflow")?;

    let scope = match geom.stage_window {
        None => ValidationScope::FullModel,
        Some((0, end_layer)) => ValidationScope::HeadSlice {
            end_layer,
            include_output: output_head_bytes > 0 || end_layer == geom.physical_layers,
        },
        Some((first_layer, end_layer)) if head_and_embed_bytes > 0 => ValidationScope::TailSlice {
            first_layer,
            end_layer,
            require_embed: !has_explicit_lm_head || geom.nextn_predict_layers > 0 || has_mtp_tensor,
        },
        Some((first_layer, end_layer)) => ValidationScope::StageSlice {
            first_layer,
            end_layer,
        },
    };
    validate_role_completeness(
        &geom,
        kv0,
        shards.iter().flat_map(|s| s.tensors.iter()),
        scope,
        budget,
    )?;

    let n_layers = geom.physical_layers;
    let layer_vec_bytes = u64::try_from(n_layers)?
        .checked_mul(u64::try_from(std::mem::size_of::<LayerFootprint>())?)
        .context("layer table budget overflow")?;
    budget.charge_retained(layer_vec_bytes)?;
    let mut layers = Vec::new();
    layers
        .try_reserve_exact(n_layers)
        .context("failed to reserve ModelSummary layer table")?;
    for l in 0..n_layers {
        layers.push(layer_map.remove(&l).unwrap_or(LayerFootprint {
            layer: l,
            dense_bytes: 0,
            routed_expert_bytes: 0,
        }));
    }

    let arch_len = u64::try_from(geom.arch.len()).context("arch len exceeds u64")?;
    budget.charge_retained(arch_len)?;
    let arch = geom.arch.to_string();

    let recurrent_layer_count = if geom.recurrent_layer_count > 0 {
        geom.recurrent_layer_count
    } else {
        ssm_layers.len()
    };

    Ok(ModelSummary {
        arch,
        n_layers,
        head_and_embed_bytes,
        embed_bytes,
        output_head_bytes,
        tied_word_embeddings,
        dictionary_table_bytes,
        layers,
        shard_paths,
        hidden_dim: geom.hidden_dim,
        hc_n: geom.hc_n,
        n_kv_heads: geom.n_kv_heads,
        head_dim_k: geom.head_dim_k,
        head_dim_v: geom.head_dim_v,
        full_attention_interval: geom.full_attention_interval,
        recurrent_layer_count,
        loop_range: geom.loop_range,
        loop_visits: geom.loop_visits,
        has_qsa_indexer: geom.qsa_meta || has_qsa_tensor,
        has_mtp_nextn: geom.nextn_predict_layers > 0 || has_mtp_tensor,
        max_ple_layer,
        shard_digests,
    })
}
