//! Canonical `manifest_id` construction, streaming SHA-256 verification, and pin-protected LRU
//! slice cache strictly isolated from the Vault `model_dir`.
//!
//! Inputs: manifest JSON/structs, shard file paths, and incoming slice byte streams.
//! Outputs: verified `ClusterManifest` digests, streaming file hashes, and RAII `CachePinGuard`s.
//! Invariants: `cache_dir` never overlaps `vault_model_dir`, and all public exports stay flat
//! under `accord_engine::vault_cache::*`.

mod manifest;
mod slice_cache;

pub use manifest::{ClusterManifest, ManifestBody, ManifestStageSpec, parse_hex_sha256};
pub use slice_cache::{CachePinGuard, SliceCache};

use accord_wire::{SHA256_BYTES, Sha256, ct_eq_32, hex_encode_32};
use anyhow::{Context, bail, ensure};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::AtomicU64;

const STREAM_BUF_BYTES: usize = 64 * 1024;
static PART_NONCE: AtomicU64 = AtomicU64::new(1);

/// Stream a file through SHA-256 in fixed 64 KiB chunks without loading the file into RAM.
pub fn compute_file_sha256_streaming(path: &Path) -> anyhow::Result<([u8; SHA256_BYTES], u64)> {
    let mut file = File::open(path)
        .with_context(|| format!("failed to open {} for streaming digest", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_BUF_BYTES];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total = total.checked_add(n as u64).context("file size overflow")?;
    }
    Ok((hasher.finalize(), total))
}

/// Verify a file's streaming SHA-256 digest in constant time.
pub fn verify_file_digest_streaming(
    path: &Path,
    expected_sha256: &[u8; SHA256_BYTES],
) -> anyhow::Result<u64> {
    let (actual, bytes) = compute_file_sha256_streaming(path)?;
    ensure!(
        ct_eq_32(&actual, expected_sha256),
        "digest mismatch for {}: got {}, expected {}",
        path.display(),
        hex_encode_32(&actual),
        hex_encode_32(expected_sha256)
    );
    Ok(bytes)
}

/// Resolve `p` strictly in filesystem order without lexically collapsing `..` across symlinks:
/// reject `..` traversal components, propagate non-`NotFound` canonicalization errors, and return
/// `(nearest_existing_canonical_ancestor, missing_relative_tail, normalized_full_path)`.
fn resolve_with_nearest_ancestor(
    p: &Path,
) -> anyhow::Result<(PathBuf, Vec<std::ffi::OsString>, PathBuf)> {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir()
            .context("failed to read current working directory")?
            .join(p)
    };
    for comp in abs.components() {
        ensure!(
            !matches!(comp, Component::ParentDir),
            "cache/vault path {} must not contain ambiguous '..' traversal",
            p.display()
        );
    }

    let mut tail = Vec::new();
    let mut cur = abs.as_path();
    let base = loop {
        match fs::canonicalize(cur) {
            Ok(canon) => break canon,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                match (cur.file_name(), cur.parent()) {
                    (Some(name), Some(parent)) => {
                        tail.push(name.to_os_string());
                        cur = parent;
                    }
                    _ => bail!("no existing ancestor found for path {}", p.display()),
                }
            }
            Err(e) => {
                return Err(e).with_context(|| format!("failed to canonicalize {}", cur.display()));
            }
        }
    };
    tail.reverse();
    let mut combined = base.clone();
    for seg in &tail {
        combined.push(seg);
    }
    Ok((base, tail, normalize_case_and_prefix(&combined)))
}

fn normalize_case_and_prefix(p: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        let s = p.to_string_lossy();
        let stripped = s.strip_prefix(r"\\?\").unwrap_or(&s);
        PathBuf::from(stripped.to_ascii_lowercase())
    }
    #[cfg(not(windows))]
    {
        p.to_path_buf()
    }
}

fn paths_overlap(a: &Path, b: &Path) -> anyhow::Result<bool> {
    let (_, _, na) = resolve_with_nearest_ancestor(a)?;
    let (_, _, nb) = resolve_with_nearest_ancestor(b)?;
    Ok(na == nb || na.starts_with(&nb) || nb.starts_with(&na))
}

fn canonicalize_cache_key(key: &str) -> anyhow::Result<(String, String)> {
    ensure!(!key.is_empty() && key.len() <= 128, "invalid cache key length");
    ensure!(
        key.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')),
        "cache key contains unsafe path characters: {key:?}"
    );
    ensure!(!key.contains(".."), "cache key must not contain '..'");
    let canon = key.to_ascii_lowercase();
    Ok((canon.clone(), format!("{canon}.gguf")))
}

/// OS-appropriate key for `unmanaged_files`: case-folded on Windows, exact on case-sensitive Unix.
fn unmanaged_filename_key(name: &str) -> String {
    #[cfg(windows)]
    {
        name.to_ascii_lowercase()
    }
    #[cfg(not(windows))]
    {
        name.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_wire::{ActivationQuant, StageRole, sha256};
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use std::sync::atomic::Ordering;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "accord_vault_cache_test_{}_{}_{}",
            tag,
            std::process::id(),
            PART_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn canonical_manifest_validates_semantics_and_excludes_itself() {
        let valid = ManifestBody {
            protocol_version: 1,
            model_id: "qwen3-next-test".into(),
            arch: "qwen3next".into(),
            source_shard_digests: vec!["aa".repeat(32)],
            auxiliary_digests: BTreeMap::from([("tokenizer".into(), "bb".repeat(32))]),
            hidden_dim: 4096,
            hc_n: 1,
            wire_quant: ActivationQuant::Q8_0,
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "island_a".into(),
                    unit_id: "gpu1".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 16,
                    slice_sha256: "cc".repeat(32),
                    owned_tap_layers: vec![4, 12],
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "island_b".into(),
                    unit_id: "gpu1".into(),
                    role: StageRole::Tail,
                    first_layer: 16,
                    end_layer: 32,
                    slice_sha256: "dd".repeat(32),
                    owned_tap_layers: vec![24],
                    disk_spill: false,
                },
            ],
        };
        let mut m = ClusterManifest::from_body(valid.clone()).unwrap();
        m.verify_id().unwrap();
        m.manifest_id[0] ^= 0xFF;
        assert!(m.verify_id().is_err());

        // Gap in layer range rejected.
        let mut gap = valid.clone();
        gap.stages[1].first_layer = 17;
        assert!(ClusterManifest::from_body(gap).is_err());

        // Tap outside owned range rejected.
        let mut bad_tap = valid.clone();
        bad_tap.stages[0].owned_tap_layers.push(20);
        assert!(ClusterManifest::from_body(bad_tap).is_err());

        // Unaligned Q8_0 hidden_dim rejected.
        let mut bad_q8 = valid;
        bad_q8.hidden_dim = 40;
        assert!(ClusterManifest::from_body(bad_q8).is_err());
    }

    #[test]
    fn manifest_stage_spec_disk_spill_serde_is_backward_compatible() {
        let legacy_json = format!(
            r#"{{"stage_id":0,"island_id":"host","unit_id":"gpu1","role":"Head","first_layer":0,"end_layer":24,"slice_sha256":"{}","owned_tap_layers":[]}}"#,
            "aa".repeat(32)
        );
        let parsed: ManifestStageSpec = serde_json::from_str(&legacy_json).unwrap();
        assert!(!parsed.disk_spill, "omitted disk_spill must default to false");
        let reserialized = serde_json::to_string(&parsed).unwrap();
        assert!(
            !reserialized.contains("disk_spill"),
            "disk_spill=false must be omitted for canonical manifest_id compatibility: {reserialized}"
        );

        let mut spilled = parsed;
        spilled.disk_spill = true;
        let spilled_json = serde_json::to_string(&spilled).unwrap();
        assert!(spilled_json.contains("\"disk_spill\":true"));
        let roundtrip: ManifestStageSpec = serde_json::from_str(&spilled_json).unwrap();
        assert!(roundtrip.disk_spill);
        assert_eq!(roundtrip, spilled);
    }

    #[test]
    fn slice_cache_protects_vault_case_insensitive_pins_and_peak_quota() {
        let vault_dir = temp_dir("vault");
        let cache_dir = temp_dir("cache");
        let vault_file = vault_dir.join("original.gguf");
        fs::write(&vault_file, b"untouched-vault-model").unwrap();

        // Missing leaf inside vault_dir rejected BEFORE creating any directory inside Vault!
        let bad_leaf = vault_dir.join("nested").join("cache");
        assert!(SliceCache::new(bad_leaf.clone(), Some(vault_dir.clone()), 1024).is_err());
        assert!(!vault_dir.join("nested").exists(), "Vault directory tree was modified on rejection!");

        // Pre-existing unmanaged file is accounted in quota at startup.
        fs::write(cache_dir.join("existing.bin"), vec![0u8; 10]).unwrap();
        let cache = SliceCache::new(cache_dir.clone(), Some(vault_dir.clone()), 100).unwrap();
        assert_eq!(cache.used_bytes(), 10);

        let d1 = vec![0x11u8; 60];
        let h1 = sha256(&d1);
        let pin1 = cache
            .store_and_pin("Stage_A", d1.len() as u64, Some(&h1), Cursor::new(&d1))
            .unwrap();
        assert_eq!(cache.used_bytes(), 70);

        // Case-variant key ("stage_a") hits the exact same pinned entry and cannot replace it!
        assert!(cache
            .store_and_pin("stage_a", 20, None, Cursor::new(vec![0u8; 20]))
            .is_err());

        // Replacing "stage_a" after unpin still enforces peak quota (10 + 60 + 40 = 110 > 100 -> rejected)!
        drop(pin1);
        assert!(cache
            .store_and_pin("stage_a", 40, None, Cursor::new(vec![0u8; 40]))
            .is_err());

        // Storing a different key ("stage_b", 60 B) evicts unpinned "stage_a" cleanly (10 + 60 = 70 <= 100)!
        let d2 = vec![0x22u8; 60];
        let h2 = sha256(&d2);
        let pin2 = cache
            .store_and_pin("stage_b", d2.len() as u64, Some(&h2), Cursor::new(&d2))
            .unwrap();
        assert_eq!(cache.used_bytes(), 70);
        assert_eq!(fs::read(&vault_file).unwrap(), b"untouched-vault-model");

        // Second SliceCache on the same canonical directory MUST fail while first cache OR any
        // CachePinGuard from it is still alive!
        assert!(SliceCache::new(cache_dir.clone(), Some(vault_dir.clone()), 100).is_err());
        drop(cache);
        assert!(
            SliceCache::new(cache_dir.clone(), Some(vault_dir.clone()), 100).is_err(),
            "exclusive ownership must hold while CachePinGuard is still alive"
        );
        assert_eq!(fs::read(pin2.path()).unwrap(), d2);
        drop(pin2);
        // Reopening a nearly-full cache adopts the verified existing canonical slice (`stage_b`, 60 B
        // inside a 100 B cache alongside 10 B existing.bin = 70 B!) with ZERO 2x peak quota spike!
        let reopened = SliceCache::new(cache_dir.clone(), Some(vault_dir.clone()), 100).unwrap();
        assert_eq!(reopened.used_bytes(), 70);
        assert_eq!(reopened.entry_count(), 0);
        let adopted = reopened
            .store_and_pin("stage_b", d2.len() as u64, Some(&h2), Cursor::new(&d2))
            .unwrap();
        assert_eq!(reopened.entry_count(), 1);
        assert_eq!(reopened.used_bytes(), 70);
        assert_eq!(fs::read(adopted.path()).unwrap(), d2);
        drop(adopted);
        drop(reopened);
        let _ = fs::remove_dir_all(&vault_dir);
        let _ = fs::remove_dir_all(&cache_dir);
    }
}
