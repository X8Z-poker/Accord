//! Pin-protected LRU slice cache for worker `cache_dir` with exclusive directory locking,
//! peak-quota reservation, atomic `.part` publish, and restart slice adoption.
//!
//! Inputs: `cache_dir`, optional `vault_model_dir`, byte budget, slice keys, and byte streams.
//! Outputs: verified `CachePinGuard` handles protecting cached files from eviction while live.
//! Invariants: exclusive directory lock holds across `SliceCache` and every live `CachePinGuard`,
//! peak disk usage never exceeds `max_bytes`, and unmanaged files are accounted safely.

use super::{
    PART_NONCE, STREAM_BUF_BYTES, canonicalize_cache_key, normalize_case_and_prefix, paths_overlap,
    resolve_with_nearest_ancestor, unmanaged_filename_key, verify_file_digest_streaming,
};
use crate::cache_lock::{CACHE_LOCK_FILENAME, CacheDirLock};
use accord_wire::{SHA256_BYTES, Sha256, ct_eq_32};
use anyhow::{Context, bail, ensure};
use std::collections::{BTreeMap, HashSet};
#[cfg(unix)]
use std::fs::File;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
struct CacheEntry {
    file_name: String,
    size_bytes: u64,
    sha256: [u8; SHA256_BYTES],
    pin_count: usize,
    last_used_seq: u64,
}

struct CacheInner {
    cache_dir: PathBuf,
    vault_model_dir: Option<PathBuf>,
    max_bytes: u64,
    used_bytes: u64,
    unmanaged_files: BTreeMap<String, u64>,
    unmanaged_bytes: u64,
    reserved_bytes: u64,
    clock: u64,
    entries: BTreeMap<String, CacheEntry>,
    in_flight_keys: HashSet<String>,
    /// Held inside `Arc<Mutex<CacheInner>>` so exclusive directory ownership lasts for the entire
    /// lifetime of `SliceCache` AND every outstanding `CachePinGuard`!
    _dir_lock: CacheDirLock,
}

/// Pin-protected LRU slice cache for worker `cache_dir`.
#[derive(Clone)]
pub struct SliceCache {
    inner: Arc<Mutex<CacheInner>>,
}

/// RAII pin guard keeping a cached slice protected from LRU eviction until dropped.
pub struct CachePinGuard {
    inner: Arc<Mutex<CacheInner>>,
    canon_key: String,
    path: PathBuf,
    sha256: [u8; SHA256_BYTES],
}

impl CachePinGuard {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn sha256(&self) -> &[u8; SHA256_BYTES] {
        &self.sha256
    }

    pub fn key(&self) -> &str {
        &self.canon_key
    }
}

impl Drop for CachePinGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.lock() {
            if let Some(entry) = guard.entries.get_mut(&self.canon_key) {
                entry.pin_count = entry.pin_count.saturating_sub(1);
            }
        }
    }
}

impl SliceCache {
    pub fn new(
        cache_dir: PathBuf,
        vault_model_dir: Option<PathBuf>,
        max_bytes: u64,
    ) -> anyhow::Result<Self> {
        let (ancestor, tail, _) = resolve_with_nearest_ancestor(&cache_dir)?;
        if let Some(ref vault_dir) = vault_model_dir {
            ensure!(
                !paths_overlap(&cache_dir, vault_dir)?,
                "cache_dir {} overlaps Vault model_dir {}",
                cache_dir.display(),
                vault_dir.display()
            );
        }
        // Create missing leaf directories ONLY beneath the verified canonical ancestor!
        let mut target_dir = ancestor;
        for seg in tail {
            target_dir.push(seg);
        }
        fs::create_dir_all(&target_dir)
            .with_context(|| format!("failed to create cache_dir {}", target_dir.display()))?;
        let canon_cache_dir = fs::canonicalize(&target_dir)
            .with_context(|| format!("failed to canonicalize created cache_dir {}", target_dir.display()))?;
        if let Some(ref vault_dir) = vault_model_dir {
            ensure!(
                !paths_overlap(&canon_cache_dir, vault_dir)?,
                "canonical cache_dir {} overlaps Vault model_dir {}",
                canon_cache_dir.display(),
                vault_dir.display()
            );
        }

        let dir_lock = CacheDirLock::acquire(
            &canon_cache_dir,
            normalize_case_and_prefix(&canon_cache_dir),
        )?;

        // Reconcile pre-existing files by filename -> size WITHOUT deleting unknown `.part.*`
        // files that may belong to another writer (skipping our exclusive lockfile).
        let mut unmanaged_files = BTreeMap::new();
        let mut unmanaged_bytes = 0u64;
        for entry in fs::read_dir(&canon_cache_dir)? {
            let entry = entry?;
            let meta = entry.metadata()?;
            if meta.is_file() {
                let raw_name = entry.file_name().to_string_lossy().into_owned();
                if unmanaged_filename_key(&raw_name) == CACHE_LOCK_FILENAME {
                    continue;
                }
                let name = unmanaged_filename_key(&raw_name);
                let sz = meta.len();
                unmanaged_files.insert(name, sz);
                unmanaged_bytes = unmanaged_bytes.saturating_add(sz);
            }
        }

        Ok(Self {
            inner: Arc::new(Mutex::new(CacheInner {
                cache_dir: canon_cache_dir,
                vault_model_dir,
                max_bytes,
                used_bytes: 0,
                unmanaged_files,
                unmanaged_bytes,
                reserved_bytes: 0,
                clock: 0,
                entries: BTreeMap::new(),
                in_flight_keys: HashSet::new(),
                _dir_lock: dir_lock,
            })),
        })
    }

    pub fn used_bytes(&self) -> u64 {
        self.inner
            .lock()
            .map(|g| g.used_bytes.saturating_add(g.unmanaged_bytes))
            .unwrap_or(0)
    }

    pub fn entry_count(&self) -> usize {
        self.inner.lock().map(|g| g.entries.len()).unwrap_or(0)
    }

    /// Pin an existing cached slice and verify its digest on disk before returning.
    pub fn pin(&self, key: &str) -> anyhow::Result<Option<CachePinGuard>> {
        let (canon_key, _) = canonicalize_cache_key(key)?;
        let (path, sha) = {
            let mut g = self.inner.lock().map_err(|_| anyhow::anyhow!("cache lock poisoned"))?;
            ensure!(
                !g.in_flight_keys.contains(&canon_key),
                "cache slice {canon_key:?} is currently being written"
            );
            let next_clock = g.clock.wrapping_add(1);
            let cache_dir = g.cache_dir.clone();
            let Some(entry) = g.entries.get_mut(&canon_key) else {
                return Ok(None);
            };
            entry.last_used_seq = next_clock;
            entry.pin_count += 1;
            let out = (cache_dir.join(&entry.file_name), entry.sha256);
            g.clock = next_clock;
            out
        };

        if let Err(err) = verify_file_digest_streaming(&path, &sha) {
            if let Ok(mut g) = self.inner.lock() {
                if let Some(entry) = g.entries.get_mut(&canon_key) {
                    entry.pin_count = entry.pin_count.saturating_sub(1);
                }
            }
            return Err(err);
        }

        Ok(Some(CachePinGuard {
            inner: Arc::clone(&self.inner),
            canon_key,
            path,
            sha256: sha,
        }))
    }

    /// Stream `reader` into an exclusive `.part` file inside `cache_dir`, accounting for peak
    /// space (`existing + new .part`), evicting unpinned managed LRU entries as needed, verifying
    /// `expected_sha256`, atomically publishing, and returning a live `CachePinGuard`.
    ///
    /// If `expected_sha256` is supplied and a canonical file of `expected_size` already exists on
    /// disk from before a restart, verifies its streaming SHA-256 under the exclusive directory
    /// lock and adopts it into the managed index with zero extra disk write or 2x peak quota spike.
    pub fn store_and_pin<R: Read>(
        &self,
        key: &str,
        expected_size: u64,
        expected_sha256: Option<&[u8; SHA256_BYTES]>,
        mut reader: R,
    ) -> anyhow::Result<CachePinGuard> {
        let (canon_key, file_name) = canonicalize_cache_key(key)?;
        if let Some(exp_sha) = expected_sha256 {
            let adopt_candidate = {
                let mut g = self.inner.lock().map_err(|_| anyhow::anyhow!("cache lock poisoned"))?;
                ensure!(
                    !g.in_flight_keys.contains(&canon_key),
                    "concurrent store already in progress for slice {canon_key:?}"
                );
                if !g.entries.contains_key(&canon_key)
                    && g.unmanaged_files.get(&unmanaged_filename_key(&file_name)).copied()
                        == Some(expected_size)
                {
                    g.in_flight_keys.insert(canon_key.clone());
                    Some(g.cache_dir.join(&file_name))
                } else {
                    None
                }
            };
            if let Some(existing_path) = adopt_candidate {
                let verified = fs::metadata(&existing_path)
                    .map(|m| m.is_file() && m.len() == expected_size)
                    .unwrap_or(false)
                    && verify_file_digest_streaming(&existing_path, exp_sha).is_ok();
                let mut g = self.inner.lock().map_err(|_| anyhow::anyhow!("cache lock poisoned"))?;
                g.in_flight_keys.remove(&canon_key);
                if verified {
                    let ukey = unmanaged_filename_key(&file_name);
                    if let Some(old_unmanaged) = g.unmanaged_files.remove(&ukey) {
                        g.unmanaged_bytes = g.unmanaged_bytes.saturating_sub(old_unmanaged);
                    }
                    let clock_now = g.clock.wrapping_add(1);
                    g.clock = clock_now;
                    g.used_bytes = g.used_bytes.saturating_add(expected_size);
                    g.entries.insert(
                        canon_key.clone(),
                        CacheEntry {
                            file_name,
                            size_bytes: expected_size,
                            sha256: *exp_sha,
                            pin_count: 1,
                            last_used_seq: clock_now,
                        },
                    );
                    return Ok(CachePinGuard {
                        inner: Arc::clone(&self.inner),
                        canon_key,
                        path: existing_path,
                        sha256: *exp_sha,
                    });
                }
            }
        }
        let (cache_dir, part_path, final_path) = {
            let mut g = self.inner.lock().map_err(|_| anyhow::anyhow!("cache lock poisoned"))?;
            ensure!(
                !g.in_flight_keys.contains(&canon_key),
                "concurrent store already in progress for slice {canon_key:?}"
            );
            if let Some(existing) = g.entries.get(&canon_key) {
                ensure!(
                    existing.pin_count == 0,
                    "cannot replace currently pinned cache slice {canon_key:?}"
                );
            }
            ensure!(
                expected_size <= g.max_bytes,
                "slice {canon_key:?} ({expected_size} B) exceeds cache_dir max_bytes ({} B)",
                g.max_bytes
            );
            // Reserve PEAK disk usage (both old file and new .part exist simultaneously before rename!).
            evict_lru_for_space(&mut g, expected_size, Some(&canon_key))?;
            g.reserved_bytes = g
                .reserved_bytes
                .checked_add(expected_size)
                .context("cache reservation overflow")?;
            g.in_flight_keys.insert(canon_key.clone());
            let nonce = PART_NONCE.fetch_add(1, Ordering::Relaxed);
            let part = g
                .cache_dir
                .join(format!(".part.{}.{}.{nonce}", std::process::id(), file_name));
            let final_p = g.cache_dir.join(&file_name);
            (g.cache_dir.clone(), part, final_p)
        };

        let mut created_part = false;
        let write_result = (|| -> anyhow::Result<([u8; SHA256_BYTES], u64)> {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&part_path)
                .with_context(|| format!("failed to create exclusive part {}", part_path.display()))?;
            created_part = true;
            let mut hasher = Sha256::new();
            let mut buf = vec![0u8; STREAM_BUF_BYTES];
            let mut written = 0u64;
            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                written = written.checked_add(n as u64).context("slice write size overflow")?;
                ensure!(written <= expected_size, "incoming slice exceeded declared size");
                hasher.update(&buf[..n]);
                f.write_all(&buf[..n])?;
            }
            ensure!(written == expected_size, "incoming slice truncated");
            let digest = hasher.finalize();
            if let Some(exp) = expected_sha256 {
                ensure!(ct_eq_32(&digest, exp), "slice SHA-256 mismatch");
            }
            f.sync_all()?;
            drop(f);
            fs::rename(&part_path, &final_path)?;
            created_part = false;
            #[cfg(unix)]
            if let Ok(dir) = File::open(&cache_dir) {
                let _ = dir.sync_all();
            }
            let _ = &cache_dir;
            Ok((digest, written))
        })();

        let mut g = self.inner.lock().map_err(|_| anyhow::anyhow!("cache lock poisoned"))?;
        g.in_flight_keys.remove(&canon_key);
        g.reserved_bytes = g.reserved_bytes.saturating_sub(expected_size);
        match write_result {
            Ok((digest, written)) => {
                if let Some(old) = g.entries.remove(&canon_key) {
                    g.used_bytes = g.used_bytes.saturating_sub(old.size_bytes);
                }
                // If rename replaced a pre-existing unmanaged file on disk, reconcile its quota cleanly!
                let ukey = unmanaged_filename_key(&file_name);
                if let Some(old_unmanaged) = g.unmanaged_files.remove(&ukey) {
                    g.unmanaged_bytes = g.unmanaged_bytes.saturating_sub(old_unmanaged);
                }
                let clock_now = g.clock.wrapping_add(1);
                g.clock = clock_now;
                g.used_bytes = g.used_bytes.saturating_add(written);
                g.entries.insert(
                    canon_key.clone(),
                    CacheEntry {
                        file_name,
                        size_bytes: written,
                        sha256: digest,
                        pin_count: 1,
                        last_used_seq: clock_now,
                    },
                );
                Ok(CachePinGuard {
                    inner: Arc::clone(&self.inner),
                    canon_key,
                    path: final_path,
                    sha256: digest,
                })
            }
            Err(err) => {
                if created_part {
                    if let Err(rm_err) = fs::remove_file(&part_path) {
                        if rm_err.kind() != std::io::ErrorKind::NotFound {
                            // Keep unlinked bytes charged as unmanaged if deletion failed!
                            if let Ok(meta) = fs::metadata(&part_path) {
                                let name = part_path
                                    .file_name()
                                    .map(|n| unmanaged_filename_key(&n.to_string_lossy()))
                                    .unwrap_or_default();
                                if !name.is_empty() {
                                    let prev = g.unmanaged_files.insert(name, meta.len()).unwrap_or(0);
                                    g.unmanaged_bytes =
                                        g.unmanaged_bytes.saturating_sub(prev).saturating_add(meta.len());
                                }
                            }
                        }
                    }
                }
                Err(err)
            }
        }
    }

    pub fn vault_model_dir(&self) -> Option<PathBuf> {
        self.inner.lock().ok().and_then(|g| g.vault_model_dir.clone())
    }
}

fn evict_lru_for_space(
    g: &mut CacheInner,
    needed_bytes: u64,
    replacing_key: Option<&str>,
) -> anyhow::Result<()> {
    loop {
        let projected = g
            .used_bytes
            .saturating_add(g.unmanaged_bytes)
            .saturating_add(g.reserved_bytes)
            .saturating_add(needed_bytes);
        if projected <= g.max_bytes {
            return Ok(());
        }
        // Exclude pinned keys, the key being replaced (still on disk until rename), and all in-flight keys.
        let victim = g
            .entries
            .iter()
            .filter(|(k, e)| {
                e.pin_count == 0
                    && replacing_key != Some(k.as_str())
                    && !g.in_flight_keys.contains(k.as_str())
            })
            .min_by_key(|(_, e)| e.last_used_seq)
            .map(|(k, _)| k.clone());

        let Some(victim_key) = victim else {
            bail!(
                "cache_dir budget exhausted (used={} + unmanaged={} + reserved={} + needed={} > max={})",
                g.used_bytes,
                g.unmanaged_bytes,
                g.reserved_bytes,
                needed_bytes,
                g.max_bytes
            );
        };
        let entry = g.entries.get(&victim_key).unwrap();
        let p = g.cache_dir.join(&entry.file_name);
        // Credit freed bytes ONLY after removal actually succeeds!
        match fs::remove_file(&p) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("failed to evict cache file {}", p.display())
                });
            }
        }
        if let Some(removed) = g.entries.remove(&victim_key) {
            g.used_bytes = g.used_bytes.saturating_sub(removed.size_bytes);
        }
    }
}
