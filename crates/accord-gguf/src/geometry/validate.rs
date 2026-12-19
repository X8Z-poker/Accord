//! Split-shard metadata validation, role-aware completeness checks, and tensor name classifiers.
//!
//! - **Inputs**: Parsed shard arrays, resolved [`ModelGeometry`], tensor iterators, and a shared
//!   [`HeaderBudget`] for transient validation accounting.
//! - **Outputs**: Validation `Result<()>` plus deterministic tensor-name predicates and block
//!   index parsers.
//! - **Invariants**: All transient validation structures charge [`HeaderBudget`], and tensor
//!   completeness rules stay identical between model inspection and stage slicing.

use super::{MAX_SHARDS, ModelGeometry, TensorRoleClass, ValidationScope};
use crate::header::{MetadataValue, ParsedShard, TensorEntry};
use crate::reader::HeaderBudget;
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn validate_split_metadata(shards: &[ParsedShard]) -> Result<()> {
    ensure!(!shards.is_empty(), "no GGUF shards provided");
    ensure!(
        shards.len() <= MAX_SHARDS,
        "GGUF shard count {} exceeds limit {MAX_SHARDS}",
        shards.len()
    );
    let any_split_meta = shards.iter().any(|s| {
        s.kv.contains_key("split.count")
            || s.kv.contains_key("split.no")
            || s.kv.contains_key("split.tensors.count")
    });
    if shards.len() == 1 && !any_split_meta {
        return Ok(());
    }

    let expected_count = shards[0]
        .kv
        .get("split.count")
        .and_then(MetadataValue::as_u64)
        .with_context(|| {
            format!(
                "split GGUF shard {} is missing valid non-negative split.count",
                shards[0].path.display()
            )
        })?;
    let expected_count_usize =
        usize::try_from(expected_count).context("split.count exceeds usize")?;
    ensure!(
        expected_count_usize >= 1 && expected_count_usize == shards.len(),
        "incomplete GGUF split: split.count={expected_count_usize} but discovered {} shard(s)",
        shards.len()
    );

    let expected_tensors = shards[0]
        .kv
        .get("split.tensors.count")
        .and_then(MetadataValue::as_u64)
        .with_context(|| {
            format!(
                "split GGUF shard {} is missing valid non-negative split.tensors.count",
                shards[0].path.display()
            )
        })?;

    let mut total_tensors: u64 = 0;
    for (idx, sh) in shards.iter().enumerate() {
        let sc = sh
            .kv
            .get("split.count")
            .and_then(MetadataValue::as_u64)
            .with_context(|| {
                format!("shard {} missing non-negative split.count", sh.path.display())
            })?;
        ensure!(
            sc == expected_count,
            "shard {} split.count={sc} does not match expected {expected_count}",
            sh.path.display()
        );
        let sno = sh
            .kv
            .get("split.no")
            .and_then(MetadataValue::as_u64)
            .with_context(|| {
                format!("shard {} missing non-negative split.no", sh.path.display())
            })?;
        ensure!(
            sno == idx as u64,
            "shard {} has split.no={sno}, expected {idx}",
            sh.path.display()
        );
        let stc = sh
            .kv
            .get("split.tensors.count")
            .and_then(MetadataValue::as_u64)
            .with_context(|| {
                format!(
                    "shard {} missing valid non-negative split.tensors.count",
                    sh.path.display()
                )
            })?;
        ensure!(
            stc == expected_tensors,
            "shard {} split.tensors.count={stc} disagrees with shard 0 ({expected_tensors})",
            sh.path.display()
        );
        let count_u64 = u64::try_from(sh.tensors.len()).context("tensor count exceeds u64")?;
        total_tensors = total_tensors
            .checked_add(count_u64)
            .context("total split tensor count overflow")?;
    }

    ensure!(
        total_tensors == expected_tensors,
        "split.tensors.count mismatch: metadata declares {expected_tensors}, found {total_tensors}"
    );
    Ok(())
}

/// Returns `true` when a `Tail` slice must retain `HeadEmbed` (`token_embd.weight`), namely when
/// embeddings are tied (no explicit LM head) or embedded MTP tensors are present.
pub(crate) fn shards_tail_needs_embed(
    geom: &ModelGeometry<'_>,
    shards: &[ParsedShard],
) -> Result<bool> {
    if geom.nextn_predict_layers > 0 {
        return Ok(true);
    }
    let mut has_explicit_lm_head = false;
    let mut has_mtp = false;
    for sh in shards {
        for t in &sh.tensors {
            match geom.classify_tensor(&t.name)? {
                TensorRoleClass::OutputHead
                    if t.name == "output.weight" || t.name.contains("lm_head") =>
                {
                    has_explicit_lm_head = true;
                }
                TensorRoleClass::MtpBlock(_) | TensorRoleClass::MtpGlobal => {
                    has_mtp = true;
                }
                _ => {}
            }
        }
    }
    Ok(!has_explicit_lm_head || has_mtp)
}

/// Validates role-aware tensor group completeness under the shared [`HeaderBudget`]
/// (used identically by `inspect_model` AND `slice_stage_gguf_with_opts`).
pub(crate) fn validate_role_completeness<'a>(
    geom: &ModelGeometry<'_>,
    kv0: &BTreeMap<String, MetadataValue>,
    tensors: impl Iterator<Item = &'a TensorEntry>,
    scope: ValidationScope,
    budget: &mut HeaderBudget,
) -> Result<()> {
    let mut trunk_layers_seen: BTreeSet<usize> = BTreeSet::new();
    let mut layer_dense: BTreeMap<usize, u64> = BTreeMap::new();
    let mut layer_has_mixer: BTreeSet<usize> = BTreeSet::new();
    let mut layer_has_ffn: BTreeSet<usize> = BTreeSet::new();
    let mut layer_has_qsa: BTreeSet<usize> = BTreeSet::new();
    let mut mtp_blocks_seen: BTreeSet<usize> = BTreeSet::new();
    let mut mtp_blocks_with_marker: BTreeSet<usize> = BTreeSet::new();
    let mut has_token_embd = false;
    let mut has_final_norm = false;
    let mut has_output_weight = false;
    let mut has_qsa_tensor = false;

    for t in tensors {
        if t.name == "token_embd.weight" {
            has_token_embd = true;
        }
        if t.name == "output_norm.weight"
            || t.name == "output_norm_query.weight"
            || t.name == "output_hc_norm.weight"
        {
            has_final_norm = true;
        }
        if t.name == "output.weight" {
            has_output_weight = true;
        }
        if tensor_indicates_qsa(&t.name) {
            has_qsa_tensor = true;
        }

        match geom.classify_tensor(&t.name)? {
            TensorRoleClass::TrunkLayer(il) => {
                if trunk_layers_seen.insert(il) {
                    // Conservative transient charge for per-layer validation sets/map entries.
                    budget.charge_transient(160)?;
                }
                if !is_routed_expert_tensor(&t.name) {
                    let entry = layer_dense.entry(il).or_insert(0);
                    *entry = entry
                        .checked_add(t.byte_len)
                        .context("layer dense_bytes overflow")?;
                }
                if tensor_is_seq_mixer_proj(&t.name) {
                    layer_has_mixer.insert(il);
                }
                if tensor_is_ffn_proj(&t.name) {
                    layer_has_ffn.insert(il);
                }
                if tensor_indicates_qsa(&t.name) {
                    layer_has_qsa.insert(il);
                }
            }
            TensorRoleClass::MtpBlock(il) => {
                if mtp_blocks_seen.insert(il) {
                    budget.charge_transient(64)?;
                }
                if tensor_name_has_mtp_marker(&t.name) {
                    mtp_blocks_with_marker.insert(il);
                }
            }
            TensorRoleClass::Dictionary => {
                if matches!(
                    scope,
                    ValidationScope::StageSlice { .. } | ValidationScope::TailSlice { .. }
                ) {
                    bail!(
                        "non-Head slice contains unexpected Head-only Dictionary tensor {:?}",
                        t.name
                    );
                }
            }
            TensorRoleClass::MtpGlobal | TensorRoleClass::OutputHead => {
                if matches!(
                    scope,
                    ValidationScope::StageSlice { .. }
                        | ValidationScope::HeadSlice {
                            include_output: false,
                            ..
                        }
                ) {
                    bail!(
                        "slice without output head contains unexpected output/MTP tensor {:?}",
                        t.name
                    );
                }
            }
            TensorRoleClass::HeadEmbed => {
                if matches!(scope, ValidationScope::StageSlice { .. }) {
                    bail!(
                        "Stage slice contains unexpected Head/Tail global tensor {:?}",
                        t.name
                    );
                }
            }
        }
    }

    let (req_start, req_end, check_embed, check_output, covers_full_trunk) = match scope {
        ValidationScope::FullModel => {
            ensure!(
                geom.physical_layers > 0,
                "incomplete full model: physical layer count is 0"
            );
            (0, geom.physical_layers, true, true, true)
        }
        ValidationScope::HeadSlice {
            end_layer,
            include_output,
        } => {
            if !include_output {
                ensure!(
                    end_layer < geom.physical_layers,
                    "embed-only Head slice requires end_layer < {} (got {end_layer})",
                    geom.physical_layers
                );
            }
            (0, end_layer, true, include_output, end_layer == geom.physical_layers)
        }
        ValidationScope::StageSlice {
            first_layer,
            end_layer,
        } => {
            ensure!(
                first_layer > 0,
                "Stage slice requires first_layer > 0 (layer 0 belongs to Head)"
            );
            (first_layer, end_layer, false, false, false)
        }
        ValidationScope::TailSlice {
            first_layer,
            end_layer,
            require_embed,
        } => {
            ensure!(
                first_layer > 0 && end_layer == geom.physical_layers,
                "Tail slice requires first_layer > 0 and end_layer == {} (got {first_layer}..{end_layer})",
                geom.physical_layers
            );
            (first_layer, end_layer, require_embed, true, false)
        }
    };

    // Check EVERY observed trunk layer (including routed-expert-only layers!) against required window.
    for &il in &trunk_layers_seen {
        ensure!(
            (req_start..req_end).contains(&il),
            "unexpected trunk layer {il} outside required range {req_start}..{req_end}"
        );
    }

    if check_embed {
        ensure!(
            has_token_embd,
            "incomplete Head/model: missing required token_embd.weight"
        );
    }
    if check_output {
        ensure!(
            has_final_norm,
            "incomplete Head/model: missing required final norm (output_norm.weight or output_norm_query.weight)"
        );
        if kv0
            .get("general.tie_word_embeddings")
            .and_then(MetadataValue::as_bool)
            == Some(false)
        {
            ensure!(
                has_output_weight,
                "incomplete Head/model: general.tie_word_embeddings=false requires output.weight"
            );
        }
        if geom.nextn_predict_layers > 0 {
            let (mtp_start, mtp_end) = geom
                .mtp_block_range()
                .context("MTP block range overflow")?;
            for m in mtp_start..mtp_end {
                ensure!(
                    mtp_blocks_seen.contains(&m) && mtp_blocks_with_marker.contains(&m),
                    "model advertises nextn_predict_layers={} but MTP block {m} is missing or incomplete",
                    geom.nextn_predict_layers
                );
            }
        }
    } else {
        ensure!(
            mtp_blocks_seen.is_empty(),
            "slice without output head must not contain MTP blocks ({mtp_blocks_seen:?})"
        );
    }

    for l in req_start..req_end {
        let dense = layer_dense.get(&l).copied().unwrap_or(0);
        ensure!(
            dense > 0,
            "incomplete layer {l}/{}: missing dense layer weights",
            geom.physical_layers
        );
        ensure!(
            layer_has_mixer.contains(&l),
            "incomplete layer {l}/{}: missing required attention/SSM projection tensor",
            geom.physical_layers
        );
        ensure!(
            layer_has_ffn.contains(&l),
            "incomplete layer {l}/{}: missing required FFN/MLP projection tensor",
            geom.physical_layers
        );
    }

    if geom.qsa_meta {
        if let Some(interval) = geom.full_attention_interval {
            for l in req_start..req_end {
                if (l + 1) % interval == 0 {
                    ensure!(
                        layer_has_qsa.contains(&l),
                        "model advertises QSA indexer (full_attention_interval={interval}) but layer {l} has no indexer tensors"
                    );
                }
            }
        } else if covers_full_trunk {
            ensure!(
                has_qsa_tensor,
                "model metadata advertises QSA indexer but no QSA/indexer tensors were found"
            );
        }
    }

    Ok(())
}

pub(crate) fn tensor_indicates_qsa(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains(".indexer.") || lower.contains("qsa")
}

pub(crate) fn tensor_name_has_mtp_marker(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains(".nextn.")
        || lower.contains(".mtp.")
        || lower.starts_with("mtp.")
        || lower.starts_with("nextn.")
}

pub(crate) fn tensor_is_seq_mixer_proj(name: &str) -> bool {
    let Some(suffix) = name.strip_prefix("blk.").and_then(|r| r.split_once('.')).map(|(_, s)| s) else {
        return false;
    };
    matches!(
        suffix,
        "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_qkv.weight"
            | "attn_kv.weight" | "attn_kv_a_mqa.weight" | "attn_kv_b.weight"
            | "attn_q_a.weight" | "attn_q_b.weight" | "attn_output.weight"
            | "attn_gate.weight" | "ssm_in.weight" | "ssm_out.weight" | "ssm_a"
            | "ssm_dt.weight" | "ssm_conv1d.weight" | "ssm_ba.weight"
            | "ssm_alpha.weight" | "ssm_beta.weight"
            | "shortconv_in.weight" | "shortconv_out.weight"
            | "shortconv.in_proj.weight" | "shortconv.out_proj.weight"
    )
}

pub(crate) fn tensor_is_ffn_proj(name: &str) -> bool {
    let Some(suffix) = name.strip_prefix("blk.").and_then(|r| r.split_once('.')).map(|(_, s)| s) else {
        return false;
    };
    matches!(
        suffix,
        "ffn_gate.weight" | "ffn_up.weight" | "ffn_down.weight" | "ffn_gate_up.weight"
            | "ffn_gate_inp.weight" | "ffn_gate_shexp.weight" | "ffn_up_shexp.weight"
            | "ffn_down_shexp.weight" | "ffn_gate_exps.weight" | "ffn_up_exps.weight"
            | "ffn_down_exps.weight" | "ffn_gate_up_exps.weight"
            | "mlp_gate.weight" | "mlp_up.weight" | "mlp_down.weight"
            | "mlp.gate_proj.weight" | "mlp.up_proj.weight" | "mlp.down_proj.weight"
    )
}

/// Fallible block-index parser distinguishing global tensors (`Ok(None)`) from malformed or
/// overflowing `blk.<idx>.*` names (`Err(...)`).
pub fn parse_block_index_checked(tensor_name: &str) -> Result<Option<usize>> {
    let Some(rest) = tensor_name.strip_prefix("blk.") else {
        return Ok(None);
    };
    let Some((idx_s, suffix)) = rest.split_once('.') else {
        bail!("malformed block tensor name {tensor_name:?}: missing suffix after layer index");
    };
    ensure!(
        !suffix.is_empty(),
        "malformed block tensor name {tensor_name:?}: empty layer tensor suffix"
    );
    ensure!(
        !idx_s.is_empty() && idx_s.bytes().all(|b| b.is_ascii_digit()),
        "malformed block index {idx_s:?} in tensor {tensor_name:?}"
    );
    let idx = idx_s
        .parse::<usize>()
        .with_context(|| format!("block index overflow in tensor {tensor_name:?}"))?;
    Ok(Some(idx))
}

pub fn parse_block_index(tensor_name: &str) -> Option<usize> {
    parse_block_index_checked(tensor_name).ok().flatten()
}

pub fn is_routed_expert_tensor(tensor_name: &str) -> bool {
    tensor_name.contains("_exps.")
}
