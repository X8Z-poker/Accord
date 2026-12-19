//! Disk slice reclamation, parallel shard SHA-256 digest caching, and local GGUF stage slicing
//! for `accord up`.
//!
//! - **Inputs**: source GGUF shard paths, parsed shards, and host/worker cache directories.
//! - **Outputs**: verified local slice paths/digests and reclaimed disk headroom.
//! - **Invariants**: never follow symlinks or reclaim user source models; cache keys hash all
//!   ordered source shard digests, role, layer range, and slicer format version.

use accord_engine::verify_file_digest_streaming;
use accord_gguf::{ParsedShard, SliceOptions, SliceRole, slice_stage_gguf_with_opts};
use accord_wire::hex_encode_32;
use anyhow::{Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Inspect a worker slice file matching Accord's `<64-hex-sha256>.gguf` naming and regular-file
/// type (`symlink_metadata`, never following symlinks or matching arbitrary user models).
fn inspect_reclaimable_worker_slice(path: &Path) -> Option<(String, u64, u128)> {
    if !path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return None;
    }
    let stem = path.file_stem()?.to_str()?.to_ascii_lowercase();
    if stem.len() != 64 || !stem.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Some((stem, meta.len(), mtime))
}

/// Inspect a Host-managed cached slice (`slice_*.gguf` or `<64-hex-sha256>.gguf` regular file
/// only; excludes arbitrary user source GGUFs, directories, and symlinks).
fn inspect_reclaimable_host_slice(path: &Path) -> Option<(String, u64, u128)> {
    if let Some(hit) = inspect_reclaimable_worker_slice(path) {
        return Some(hit);
    }
    if !path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
    {
        return None;
    }
    let stem = path.file_stem()?.to_str()?.to_ascii_lowercase();
    if !stem.starts_with("slice_") {
        return None;
    }
    let meta = fs::symlink_metadata(path).ok()?;
    if !meta.file_type().is_file() {
        return None;
    }
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Some((stem, meta.len(), mtime))
}

/// Total reclaimable `<64-hex-sha256>.gguf` regular-file bytes in a worker `cache_dir`
/// (exact 1:1 predicate match with `reclaim_stale_slices_until_fit`).
pub(crate) fn dir_existing_gguf_bytes(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    rd.flatten()
        .filter_map(|e| inspect_reclaimable_worker_slice(&e.path()).map(|(_, len, _)| len))
        .fold(0u64, |acc, b| acc.saturating_add(b))
}

/// Total existing Accord-managed cached slice bytes on Host (`slice_*.gguf` or `<64-hex>.gguf`
/// regular files only; exact 1:1 predicate match with `reclaim_stale_host_slices_until_fit`).
pub(crate) fn dir_existing_host_slice_bytes(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    rd.flatten()
        .filter_map(|e| inspect_reclaimable_host_slice(&e.path()).map(|(_, len, _)| len))
        .fold(0u64, |acc, b| acc.saturating_add(b))
}

fn remove_slice_and_sidecar(cache_dir: &Path, path: &Path, stem_lower: &str) -> bool {
    if fs::remove_file(path).is_err() {
        return false;
    }
    let sidecar_exact = path.with_extension("sha256");
    let _ = fs::remove_file(&sidecar_exact);
    let sidecar_lower = cache_dir.join(format!("{stem_lower}.sha256"));
    if sidecar_lower != sidecar_exact {
        let _ = fs::remove_file(sidecar_lower);
    }
    true
}

/// Reclaim oldest stale `<64-hex-sha256>.gguf` worker slices (and their `.sha256` sidecars) in
/// `cache_dir` until `needed_bytes <= current_free` or no reclaimable slices remain. Never deletes
/// `keep_sha_lower`, non-slice `*.gguf` source models, directories, or symlinks.
pub(crate) fn reclaim_stale_slices_until_fit(
    cache_dir: &Path,
    needed_bytes: u64,
    mut current_free: u64,
    keep_sha_lower: &str,
) -> u64 {
    if needed_bytes <= current_free {
        return current_free;
    }
    let Ok(rd) = fs::read_dir(cache_dir) else {
        return current_free;
    };
    let mut victims: Vec<(u128, u64, PathBuf, String)> = rd
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            let (stem, len, mtime) = inspect_reclaimable_worker_slice(&p)?;
            if stem == keep_sha_lower {
                return None;
            }
            Some((mtime, len, p, stem))
        })
        .collect();
    victims.sort_by_key(|(mtime, _, _, _)| *mtime);
    for (_, len, path, stem) in victims {
        if remove_slice_and_sidecar(cache_dir, &path, &stem) {
            current_free = current_free.saturating_add(len);
            if current_free >= needed_bytes {
                break;
            }
        }
    }
    current_free
}

/// Reclaim oldest stale Host-managed `slice_*.gguf` / `<64-hex>.gguf` files (and `.sha256`
/// sidecars) in `cache_dir` until `needed_bytes <= current_free` or no reclaimable slices remain.
/// Never deletes stems in `keep_stems_lower`, non-slice `*.gguf` source models, directories, or
/// symlinks.
pub(crate) fn reclaim_stale_host_slices_until_fit(
    cache_dir: &Path,
    needed_bytes: u64,
    mut current_free: u64,
    keep_stems_lower: &BTreeSet<String>,
) -> u64 {
    if needed_bytes <= current_free {
        return current_free;
    }
    let Ok(rd) = fs::read_dir(cache_dir) else {
        return current_free;
    };
    let mut victims: Vec<(u128, u64, PathBuf, String)> = rd
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            let (stem, len, mtime) = inspect_reclaimable_host_slice(&p)?;
            if keep_stems_lower.contains(&stem) {
                return None;
            }
            Some((mtime, len, p, stem))
        })
        .collect();
    victims.sort_by_key(|(mtime, _, _, _)| *mtime);
    for (_, len, path, stem) in victims {
        if remove_slice_and_sidecar(cache_dir, &path, &stem) {
            current_free = current_free.saturating_add(len);
            if current_free >= needed_bytes {
                break;
            }
        }
    }
    current_free
}

fn file_stamp_key(path: &Path) -> Result<(u64, u128)> {
    let md = fs::metadata(path)
        .with_context(|| format!("failed to stat {}", path.display()))?;
    let mtime_ns = md
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Ok((md.len(), mtime_ns))
}

fn hash_file_sha256_streaming(path: &Path, display_path: &Path, len: u64) -> Result<String> {
    println!(
        "Hashing shard {} ({}) ...",
        display_path.display(),
        accord_config::format_bytes_human(len)
    );
    let mut f = File::open(path)?;
    let mut h = accord_wire::Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex_encode_32(&h.finalize()))
}

/// Compute or reuse `(len, mtime_ns)`-stamped SHA-256 digests for `shard_paths` so 70+ GiB
/// multi-shard models and companion draft models do not re-hash unchanged files before planning.
/// Uncached multi-shard hashing runs across 2–4 bounded worker threads while preserving order.
pub(crate) fn resolve_shard_digests_cached(
    shard_paths: &[PathBuf],
    host_cache_dir: &Path,
) -> Result<Vec<String>> {
    fs::create_dir_all(host_cache_dir)?;
    let index_path = host_cache_dir.join("source_shard_digests.json");
    let mut cache_map: BTreeMap<String, String> = fs::read_to_string(&index_path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();

    let mut out: Vec<Option<String>> = vec![None; shard_paths.len()];
    let mut uncached: Vec<(usize, PathBuf, PathBuf, String, u64)> = Vec::new();
    for (idx, sp) in shard_paths.iter().enumerate() {
        let canon = sp.canonicalize().unwrap_or_else(|_| sp.clone());
        let (len, mtime_ns) = file_stamp_key(&canon)?;
        let key = format!("{}|{}|{}", canon.display(), len, mtime_ns);
        if let Some(hex) = cache_map.get(&key)
            && accord_engine::parse_hex_sha256(hex).is_ok()
        {
            out[idx] = Some(hex.clone());
            continue;
        }
        uncached.push((idx, sp.clone(), canon, key, len));
    }

    if !uncached.is_empty() {
        let mut computed: Vec<(usize, String, String)> = Vec::with_capacity(uncached.len());
        if uncached.len() == 1 {
            let (idx, ref sp, ref canon, ref key, len) = uncached[0];
            let hex = hash_file_sha256_streaming(canon, sp, len)?;
            computed.push((idx, key.clone(), hex));
        } else {
            let n_workers = uncached
                .len()
                .min(
                    std::thread::available_parallelism()
                        .map_or(2, |n| n.get())
                        .clamp(2, 4),
                );
            let next_job = AtomicUsize::new(0);
            let results: Vec<Mutex<Option<Result<String>>>> =
                (0..uncached.len()).map(|_| Mutex::new(None)).collect();
            std::thread::scope(|scope| {
                let jobs_ref = &uncached;
                let next_ref = &next_job;
                let results_ref = &results;
                for _ in 0..n_workers {
                    scope.spawn(move || loop {
                        let job_idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if job_idx >= jobs_ref.len() {
                            break;
                        }
                        let (_, ref sp, ref canon, _, len) = jobs_ref[job_idx];
                        let res = hash_file_sha256_streaming(canon, sp, len);
                        *results_ref[job_idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    });
                }
            });
            for (job_idx, slot) in results.into_iter().enumerate() {
                let hex = slot
                    .into_inner()
                    .unwrap_or_else(|e| e.into_inner())
                    .context("missing parallel shard hash result")??;
                let (idx, _, _, ref key, _) = uncached[job_idx];
                computed.push((idx, key.clone(), hex));
            }
        }
        for (idx, key, hex) in computed {
            cache_map.insert(key, hex.clone());
            out[idx] = Some(hex);
        }
        if let Ok(json) = serde_json::to_string_pretty(&cache_map) {
            let _ = crate::fs_atomic::write_text_atomic(&index_path, &json);
        }
    }

    out.into_iter()
        .map(|o| o.context("missing resolved shard digest"))
        .collect()
}

pub(crate) const SLICE_CACHE_FORMAT_VERSION: &str = "accord-slice-v3";

/// Compute a collision-resistant slice cache key hashing ALL ordered source shard digests,
/// stage role, layer range, and slicer format version (fixing single-shard prefix collisions).
pub(crate) fn compute_slice_cache_key(
    ordered_source_shard_digests: &[String],
    role_tag: &str,
    first_layer: usize,
    end_layer: usize,
) -> String {
    let mut h = accord_wire::Sha256::new();
    h.update(SLICE_CACHE_FORMAT_VERSION.as_bytes());
    h.update(&[0u8]);
    h.update(role_tag.as_bytes());
    h.update(&[0u8]);
    h.update(&(first_layer as u64).to_le_bytes());
    h.update(&(end_layer as u64).to_le_bytes());
    h.update(&(ordered_source_shard_digests.len() as u64).to_le_bytes());
    for digest in ordered_source_shard_digests {
        let norm = digest.trim().to_ascii_lowercase();
        h.update(&(norm.len() as u64).to_le_bytes());
        h.update(norm.as_bytes());
        h.update(&[0u8]);
    }
    let full_hex = hex_encode_32(&h.finalize());
    full_hex[..32].to_string()
}

pub(crate) fn slice_role_tag(slice_role: SliceRole) -> &'static str {
    match slice_role {
        SliceRole::Head => "head",
        SliceRole::HeadEmbed => "head-embed",
        SliceRole::Stage => "stage",
        SliceRole::Tail => "tail",
    }
}

pub(crate) fn host_slice_stem(
    ordered_source_shard_digests: &[String],
    slice_role: SliceRole,
    first_layer: usize,
    end_layer: usize,
) -> String {
    let role_tag = slice_role_tag(slice_role);
    let cache_key = compute_slice_cache_key(
        ordered_source_shard_digests,
        role_tag,
        first_layer,
        end_layer,
    );
    format!("slice_{cache_key}_{role_tag}_L{first_layer}_{end_layer}")
}

/// Slice `[first_layer..end_layer)` into Host `cache_dir`, reclaiming stale Host slices (outside
/// `keep_stems_lower`) if needed before writing. Uses `verify_output_sha256: false` because the
/// write stream hashes every written byte directly and remote agents verify on `CommitSliceUpload`.
pub(crate) fn prepare_local_stage_slice_with_keep(
    shards: &[ParsedShard],
    ordered_source_shard_digests: &[String],
    first_layer: usize,
    end_layer: usize,
    slice_role: SliceRole,
    host_cache_dir: &Path,
    keep_stems_lower: &BTreeSet<String>,
) -> Result<(PathBuf, String, u64)> {
    fs::create_dir_all(host_cache_dir)?;
    let role_tag = slice_role_tag(slice_role);
    let stem = host_slice_stem(ordered_source_shard_digests, slice_role, first_layer, end_layer);
    let slice_path = host_cache_dir.join(format!("{stem}.gguf"));
    let sidecar = host_cache_dir.join(format!("{stem}.sha256"));

    if slice_path.is_file()
        && let Ok((cur_len, cur_mtime)) = file_stamp_key(&slice_path)
        && let Ok(saved_raw) = fs::read_to_string(&sidecar)
    {
        let mut parts = saved_raw.split_whitespace();
        if let Some(hex_tok) = parts.next()
            && let Ok(exp_sha) = accord_engine::parse_hex_sha256(hex_tok)
        {
            if let (Some(len_s), Some(mt_s)) = (parts.next(), parts.next())
                && len_s.parse::<u64>().ok() == Some(cur_len)
                && mt_s.parse::<u128>().ok() == Some(cur_mtime)
            {
                return Ok((slice_path, hex_encode_32(&exp_sha), cur_len));
            }
            if let Ok(bytes) = verify_file_digest_streaming(&slice_path, &exp_sha) {
                let _ = fs::write(
                    &sidecar,
                    format!("{} {bytes} {cur_mtime}\n", hex_encode_32(&exp_sha)),
                );
                return Ok((slice_path, hex_encode_32(&exp_sha), bytes));
            }
        }
    }

    if let Ok(n_layers) = accord_gguf::resolve_shard_n_layers(shards)
        && let Ok(est_bytes) =
            accord_planner::estimate_slice_gguf_bytes(shards, first_layer, end_layer, slice_role, n_layers)
        && let Ok((_, free_disk)) = crate::probe::probe_disk_space(host_cache_dir)
        && est_bytes > free_disk
    {
        let mut keep = keep_stems_lower.clone();
        keep.insert(stem.to_ascii_lowercase());
        let _ = reclaim_stale_host_slices_until_fit(host_cache_dir, est_bytes, free_disk, &keep);
    }

    println!(
        "Slicing layers {first_layer}..{end_layer} ({role_tag}) -> {} ...",
        slice_path.display()
    );
    let stats = slice_stage_gguf_with_opts(
        shards,
        first_layer,
        end_layer,
        slice_role,
        &slice_path,
        SliceOptions {
            overwrite: true,
            verify_output_sha256: false,
        },
    )?;
    let sha_hex = hex_encode_32(&stats.output_sha256);
    if let Ok((cur_len, cur_mtime)) = file_stamp_key(&slice_path) {
        let _ = fs::write(&sidecar, format!("{sha_hex} {cur_len} {cur_mtime}\n"));
    } else {
        let _ = fs::write(&sidecar, format!("{sha_hex}\n"));
    }
    Ok((slice_path, sha_hex, stats.total_bytes_written))
}
