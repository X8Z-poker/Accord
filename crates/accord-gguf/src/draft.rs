//! Verified single-handle GGUF inspector for companion speculative draft models
//! (`dflash` / `dflash2` block-diffusion drafters and external `mtp` draft heads).
//!
//! Responsibilities:
//! - Open a companion `.gguf` once, verify its file identity before and after hashing,
//!   and stream its exact SHA-256 digest.
//! - Classify whether the artifact is `dflash2`, `dflash`, or `mtp` (`blk.<L>.nextn.*`
//!   or upstream `mtp.*` layout), extracting verify block size, tap layers, and optional
//!   trunk layer count (`mtp_trunk_layers`) for fail-closed model pairing.

use crate::fs_safety::{check_regular_file, file_identity_handle};
use crate::header::{
    MAX_HEADER_BYTES, MetadataValue, TensorEntry, parse_shard_header_from_file_with_budget,
};
use crate::reader::HeaderBudget;
use crate::sha256::compute_reader_size_and_sha256;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Seek, SeekFrom};
use std::path::Path;

pub const DEFAULT_MTP_VERIFY_WINDOW: u32 = 5;

/// Verified metadata and SHA-256 summary for a companion speculative draft GGUF artifact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DraftModelSummary {
    /// `"dflash2"`, `"dflash"`, or `"mtp"`.
    pub drafter_kind: String,
    pub block_size: u32,
    pub target_layers: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtp_trunk_layers: Option<u32>,
    pub byte_size: u64,
    pub sha256: [u8; 32],
}

/// Parse a companion draft GGUF header without hashing the file payload (`sha256` is zeroed).
/// Callers may pair this with a `(len, mtime_ns)`-cached SHA-256 digest to avoid re-hashing
/// unchanged multi-hundred-MiB draft models on warm startup.
pub fn inspect_draft_gguf_header(path: &Path) -> Result<DraftModelSummary> {
    ensure!(
        check_regular_file(path)?,
        "draft GGUF file does not exist: {}",
        path.display()
    );
    let mut file =
        File::open(path).with_context(|| format!("failed to open draft GGUF {}", path.display()))?;
    let mut budget = HeaderBudget::new(MAX_HEADER_BYTES);
    let shard = parse_shard_header_from_file_with_budget(&mut file, path, &mut budget)?;
    let (drafter_kind, block_size, target_layers, mtp_trunk_layers) =
        classify_companion_draft_gguf(path, &shard.kv, &shard.tensors)?;
    Ok(DraftModelSummary {
        drafter_kind,
        block_size,
        target_layers,
        mtp_trunk_layers,
        byte_size: shard.file_len,
        sha256: [0u8; 32],
    })
}

/// Parse a companion draft GGUF header and stream its SHA-256 digest from the same open file handle.
pub fn inspect_draft_gguf_verified(path: &Path) -> Result<DraftModelSummary> {
    ensure!(
        check_regular_file(path)?,
        "draft GGUF file does not exist: {}",
        path.display()
    );
    let mut file =
        File::open(path).with_context(|| format!("failed to open draft GGUF {}", path.display()))?;
    let handle_id = file_identity_handle(&file)?;
    let mut budget = HeaderBudget::new(MAX_HEADER_BYTES);
    let shard = parse_shard_header_from_file_with_budget(&mut file, path, &mut budget)?;

    let (drafter_kind, block_size, target_layers, mtp_trunk_layers) =
        classify_companion_draft_gguf(path, &shard.kv, &shard.tensors)?;

    file.seek(SeekFrom::Start(0))
        .with_context(|| format!("failed seeking draft GGUF {} for SHA-256", path.display()))?;
    let (read_len, sha256) = compute_reader_size_and_sha256(&mut file)
        .with_context(|| format!("failed hashing draft GGUF {}", path.display()))?;
    let post_len = file
        .metadata()
        .with_context(|| format!("failed stating draft GGUF {} after hash", path.display()))?
        .len();
    let post_id = file_identity_handle(&file)?;
    ensure!(
        post_id == handle_id && read_len == shard.file_len && post_len == shard.file_len,
        "draft GGUF {} changed during verified inspection",
        path.display()
    );

    Ok(DraftModelSummary {
        drafter_kind,
        block_size,
        target_layers,
        mtp_trunk_layers,
        byte_size: shard.file_len,
        sha256,
    })
}

fn classify_companion_draft_gguf(
    path: &Path,
    kv: &BTreeMap<String, MetadataValue>,
    tensors: &[TensorEntry],
) -> Result<(String, u32, Vec<u32>, Option<u32>)> {
    let has_dflash_fc = tensors.iter().any(|t| t.name == "dflash.fc.weight")
        || (tensors.iter().any(|t| t.name == "fc.weight")
            && (kv.contains_key("dflash.target_layers")
                || kv.contains_key("dflash.target_layer_ids")
                || kv.contains_key("dflash2.target_layers")
                || kv.contains_key("dflash2.target_layer_ids")
                || kv.contains_key("dflash.block_count")));
    if has_dflash_fc {
        let selector_rank = extract_selector_rank(kv);
        let has_selector_tensor = tensors.iter().any(|t| {
            (t.name.starts_with("dflash.") && t.name.contains("selector"))
                || t.name.starts_with("selector.")
                || t.name.starts_with("markov.")
        });
        let drafter_kind = if selector_rank > 0 || has_selector_tensor {
            "dflash2".to_string()
        } else {
            "dflash".to_string()
        };
        let block_size_u64 = kv
            .get("dflash.block_size")
            .or_else(|| kv.get("dflash2.block_size"))
            .and_then(MetadataValue::as_u64)
            .unwrap_or(8);
        let block_size = u32::try_from(block_size_u64).context("dflash.block_size overflow")?;
        ensure!(
            block_size >= 2,
            "{}: dflash.block_size must be >= 2, got {block_size}",
            path.display()
        );
        let target_layers = extract_target_layers(path, kv)?;
        return Ok((drafter_kind, block_size, target_layers, None));
    }

    if let Some(mtp_layer) = detect_nextn_mtp_companion(path, tensors)? {
        let block_size = extract_mtp_block_size(path, kv)?;
        return Ok(("mtp".to_string(), block_size, Vec::new(), Some(mtp_layer)));
    }

    let is_external_mtp = tensors
        .iter()
        .any(|t| t.name == "mtp.fc_hidden.weight" || t.name == "mtp.fc_embedding.weight")
        || kv
            .get("general.architecture")
            .and_then(MetadataValue::as_str)
            .is_some_and(|a| a.to_ascii_lowercase().ends_with("-mtp"));
    if is_external_mtp {
        let block_size = extract_mtp_block_size(path, kv)?;
        return Ok(("mtp".to_string(), block_size, Vec::new(), None));
    }

    bail!(
        "{}: unrecognized companion draft GGUF (expected DFlash/DFlash2 'dflash.fc.weight' or MTP 'blk.<N>.nextn.*' / 'mtp.*' tensors)",
        path.display()
    )
}

fn detect_nextn_mtp_companion(path: &Path, tensors: &[TensorEntry]) -> Result<Option<u32>> {
    let mut saw_nextn_marker = false;
    let mut block_indices: Vec<u32> = Vec::new();
    for t in tensors {
        if let Some(rest) = t.name.strip_prefix("blk.") {
            let Some((idx_str, suffix)) = rest.split_once('.') else {
                continue;
            };
            let Ok(idx) = idx_str.parse::<u32>() else {
                continue;
            };
            block_indices.push(idx);
            if suffix.starts_with("nextn.") || suffix.starts_with("mtp.") {
                saw_nextn_marker = true;
            }
        }
    }
    if !saw_nextn_marker {
        return Ok(None);
    }
    block_indices.sort_unstable();
    block_indices.dedup();
    ensure!(
        block_indices.len() == 1 && !tensors.iter().any(|t| t.name == "token_embd.weight"),
        "{}: companion MTP GGUF must contain a single trailing 'blk.<N>.*' MTP block without full trunk tensors (found blocks {:?})",
        path.display(),
        block_indices
    );
    Ok(Some(block_indices[0]))
}

fn extract_mtp_block_size(path: &Path, kv: &BTreeMap<String, MetadataValue>) -> Result<u32> {
    let raw = kv
        .get("mtp.block_size")
        .or_else(|| kv.get("strata.mtp.block_size"))
        .and_then(MetadataValue::as_u64)
        .unwrap_or(u64::from(DEFAULT_MTP_VERIFY_WINDOW));
    let bs = u32::try_from(raw).context("mtp.block_size overflow")?;
    ensure!(
        bs >= 2,
        "{}: mtp.block_size must be >= 2, got {bs}",
        path.display()
    );
    Ok(bs)
}

fn extract_selector_rank(kv: &BTreeMap<String, MetadataValue>) -> u64 {
    if let Some(v) = kv
        .get("dflash.selector_rank")
        .or_else(|| kv.get("dflash2.selector_rank"))
        .and_then(MetadataValue::as_u64)
    {
        return v;
    }
    kv.iter()
        .find_map(|(k, v)| k.ends_with(".selector_rank").then(|| v.as_u64()).flatten())
        .unwrap_or(0)
}

fn extract_target_layers(
    path: &Path,
    kv: &BTreeMap<String, MetadataValue>,
) -> Result<Vec<u32>> {
    let val = kv
        .get("dflash.target_layers")
        .or_else(|| kv.get("dflash.target_layer_ids"))
        .or_else(|| kv.get("dflash2.target_layers"))
        .or_else(|| kv.get("dflash2.target_layer_ids"))
        .with_context(|| {
            format!(
                "{}: missing required GGUF metadata 'dflash.target_layers' (or 'dflash.target_layer_ids')",
                path.display()
            )
        })?;

    let layers = decode_u32_array(val)
        .with_context(|| format!("{}: invalid dflash.target_layers array", path.display()))?;
    ensure!(
        !layers.is_empty(),
        "{}: dflash.target_layers must not be empty",
        path.display()
    );
    Ok(layers)
}

fn decode_u32_array(val: &MetadataValue) -> Result<Vec<u32>> {
    let MetadataValue::Array {
        elem_type,
        raw_bytes,
        len,
    } = val
    else {
        bail!("expected GGUF integer array metadata value");
    };
    let count = usize::try_from(*len).context("array len overflow")?;
    let mut out = Vec::with_capacity(count);
    match elem_type {
        0 => {
            ensure!(raw_bytes.len() == count, "U8 array byte len mismatch");
            for &b in raw_bytes {
                out.push(b as u32);
            }
        }
        1 => {
            ensure!(raw_bytes.len() == count, "I8 array byte len mismatch");
            for &b in raw_bytes {
                let v = b as i8;
                ensure!(v >= 0, "negative layer id {v}");
                out.push(v as u32);
            }
        }
        2 => {
            ensure!(raw_bytes.len() == count * 2, "U16 array byte len mismatch");
            for c in raw_bytes.chunks_exact(2) {
                out.push(u16::from_le_bytes([c[0], c[1]]) as u32);
            }
        }
        3 => {
            ensure!(raw_bytes.len() == count * 2, "I16 array byte len mismatch");
            for c in raw_bytes.chunks_exact(2) {
                let v = i16::from_le_bytes([c[0], c[1]]);
                ensure!(v >= 0, "negative layer id {v}");
                out.push(v as u32);
            }
        }
        4 => {
            ensure!(raw_bytes.len() == count * 4, "U32 array byte len mismatch");
            for c in raw_bytes.chunks_exact(4) {
                out.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        5 => {
            ensure!(raw_bytes.len() == count * 4, "I32 array byte len mismatch");
            for c in raw_bytes.chunks_exact(4) {
                let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                ensure!(v >= 0, "negative layer id {v}");
                out.push(v as u32);
            }
        }
        10 => {
            ensure!(raw_bytes.len() == count * 8, "U64 array byte len mismatch");
            for c in raw_bytes.chunks_exact(8) {
                let v = u64::from_le_bytes(c.try_into().unwrap());
                out.push(u32::try_from(v).context("layer id exceeds u32")?);
            }
        }
        11 => {
            ensure!(raw_bytes.len() == count * 8, "I64 array byte len mismatch");
            for c in raw_bytes.chunks_exact(8) {
                let v = i64::from_le_bytes(c.try_into().unwrap());
                ensure!(v >= 0, "negative layer id {v}");
                out.push(u32::try_from(v).context("layer id exceeds u32")?);
            }
        }
        other => bail!("unsupported GGUF array elem_type {other} for target_layers"),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::align_up;
    use crate::sha256::compute_file_sha256;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static DRAFT_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn encode_gguf_str(s: &str) -> Vec<u8> {
        let mut v = Vec::with_capacity(8 + s.len());
        v.extend_from_slice(&(s.len() as u64).to_le_bytes());
        v.extend_from_slice(s.as_bytes());
        v
    }

    fn make_gguf_with_tensors(kvs: &[(&str, u32, Vec<u8>)], tensor_names: &[&str]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensor_names.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, vt, pay) in kvs {
            out.extend_from_slice(&(k.len() as u64).to_le_bytes());
            out.extend_from_slice(k.as_bytes());
            out.extend_from_slice(&vt.to_le_bytes());
            out.extend_from_slice(pay);
        }
        for (idx, tname) in tensor_names.iter().enumerate() {
            out.extend_from_slice(&(tname.len() as u64).to_le_bytes());
            out.extend_from_slice(tname.as_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&32u64.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&((idx as u64) * 128).to_le_bytes());
        }
        let data_base = align_up(out.len() as u64, 32).unwrap() as usize;
        out.resize(data_base + tensor_names.len().max(1) * 128, 0x3C);
        out
    }

    fn make_draft_gguf(
        selector_rank: Option<u32>,
        block_size: Option<u32>,
        target_key: &str,
        target_layers: &[i32],
        with_fc_weight: bool,
    ) -> Vec<u8> {
        let mut kvs: Vec<(&str, u32, Vec<u8>)> =
            vec![("general.architecture", 8, encode_gguf_str("dflash"))];
        if let Some(sr) = selector_rank {
            kvs.push(("dflash.selector_rank", 4, sr.to_le_bytes().to_vec()));
        }
        if let Some(bs) = block_size {
            kvs.push(("dflash.block_size", 4, bs.to_le_bytes().to_vec()));
        }
        {
            let mut arr = Vec::new();
            arr.extend_from_slice(&5u32.to_le_bytes()); // I32
            arr.extend_from_slice(&(target_layers.len() as u64).to_le_bytes());
            for &l in target_layers {
                arr.extend_from_slice(&l.to_le_bytes());
            }
            kvs.push((target_key, 9, arr));
        }

        let tensor_name = if with_fc_weight {
            "dflash.fc.weight"
        } else {
            "blk.0.attn_q.weight"
        };
        make_gguf_with_tensors(&kvs, &[tensor_name])
    }

    fn temp_path(label: &str) -> PathBuf {
        let seq = DRAFT_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "accord_draft_gguf_{label}_{}_{seq}.gguf",
            std::process::id()
        ))
    }

    #[test]
    fn inspects_dflash2_and_dflash_and_rejects_non_draft() {
        let p2 = temp_path("dflash2");
        fs::write(
            &p2,
            make_draft_gguf(Some(64), Some(8), "dflash.target_layers", &[5, 15, 35, 45], true),
        )
        .unwrap();
        let s2 = inspect_draft_gguf_verified(&p2).unwrap();
        assert_eq!(s2.drafter_kind, "dflash2");
        assert_eq!(s2.block_size, 8);
        assert_eq!(s2.target_layers, vec![5, 15, 35, 45]);
        assert_eq!(s2.mtp_trunk_layers, None);
        assert_eq!(s2.sha256, compute_file_sha256(&p2).unwrap());
        let _ = fs::remove_file(&p2);

        let p1 = temp_path("dflash1_fallback");
        fs::write(
            &p1,
            make_draft_gguf(None, None, "dflash.target_layer_ids", &[2, 6], true),
        )
        .unwrap();
        let s1 = inspect_draft_gguf_verified(&p1).unwrap();
        assert_eq!(s1.drafter_kind, "dflash");
        assert_eq!(s1.block_size, 8);
        assert_eq!(s1.target_layers, vec![2, 6]);
        let _ = fs::remove_file(&p1);

        let bad = temp_path("non_draft");
        fs::write(
            &bad,
            make_draft_gguf(Some(64), Some(8), "dflash.target_layers", &[5], false),
        )
        .unwrap();
        assert!(inspect_draft_gguf_verified(&bad).is_err());
        let _ = fs::remove_file(&bad);
    }

    #[test]
    fn inspects_companion_nextn_and_strata_mtp_gguf_artifacts() {
        // 1. Standard `blk.48.nextn.*` companion MTP GGUF (e.g. Qwen3.8-Flash-Next-MTP-Q4_0.gguf)
        let p_nextn = temp_path("mtp_nextn");
        let kvs_nextn = vec![
            ("general.architecture", 8, encode_gguf_str("qwen4exp")),
            ("qwen4exp.nextn_predict_layers", 4, 1u32.to_le_bytes().to_vec()),
        ];
        fs::write(
            &p_nextn,
            make_gguf_with_tensors(
                &kvs_nextn,
                &[
                    "blk.48.nextn.eh_proj.weight",
                    "blk.48.attn_q.weight",
                    "blk.48.ffn_gate_exps.weight",
                ],
            ),
        )
        .unwrap();
        let s_nextn = inspect_draft_gguf_verified(&p_nextn).unwrap();
        assert_eq!(s_nextn.drafter_kind, "mtp");
        assert_eq!(s_nextn.block_size, DEFAULT_MTP_VERIFY_WINDOW);
        assert!(s_nextn.target_layers.is_empty());
        assert_eq!(s_nextn.mtp_trunk_layers, Some(48));
        let _ = fs::remove_file(&p_nextn);

        // 2. Upstream Strata `mtp.*` companion MTP GGUF (e.g. mtp-q2_0.gguf)
        let p_strata = temp_path("mtp_strata");
        let kvs_strata = vec![("general.architecture", 8, encode_gguf_str("qwen4exp-mtp"))];
        fs::write(
            &p_strata,
            make_gguf_with_tensors(
                &kvs_strata,
                &["mtp.fc_embedding.weight", "mtp.fc_hidden.weight"],
            ),
        )
        .unwrap();
        let s_strata = inspect_draft_gguf_verified(&p_strata).unwrap();
        assert_eq!(s_strata.drafter_kind, "mtp");
        assert_eq!(s_strata.block_size, DEFAULT_MTP_VERIFY_WINDOW);
        assert!(s_strata.target_layers.is_empty());
        assert_eq!(s_strata.mtp_trunk_layers, None);
        let _ = fs::remove_file(&p_strata);

        // 3. Reject full trunk model accidentally passed as companion MTP GGUF
        let p_full = temp_path("mtp_full_trunk");
        fs::write(
            &p_full,
            make_gguf_with_tensors(
                &kvs_nextn,
                &["token_embd.weight", "blk.0.attn_q.weight", "blk.48.nextn.eh_proj.weight"],
            ),
        )
        .unwrap();
        assert!(inspect_draft_gguf_verified(&p_full).is_err());
        let _ = fs::remove_file(&p_full);
    }
}
