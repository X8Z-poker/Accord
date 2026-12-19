//! `accord cache <ls|prune>` — safe inspection and age-based pruning of Accord-managed
//! stage slices and temporary upload artifacts inside `<ACCORD_HOME>/cache/`.
//!
//! Inputs: CLI flags (`json`, `CachePruneArgs { older_than, all, dry_run, json }`) and
//! `<ACCORD_HOME>/local.toml` `[models.*]` paths for protected-directory verification.
//! Outputs: Human-readable table/summary or clean JSON (`CacheListReport` / `CachePruneReport`).
//! Invariants: Strictly targets direct regular files inside `<ACCORD_HOME>/cache/` using
//! `fs::symlink_metadata` (never follows symlinks, never recurses into subdirectories, never
//! deletes non-cache files), and checks `check_cache_dir_against_protected` before removing
//! any `.gguf` slice.

use crate::keystore::accord_data_dir;
use crate::local_cfg::load_local_config;
use accord_config::{
    LocalConfig, check_cache_dir_against_protected, effective_parent_dir, format_bytes_human,
};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Default retention threshold when neither `--all` nor `--older-than` is supplied (`7d`).
pub const DEFAULT_CACHE_PRUNE_AGE: Duration = Duration::from_secs(7 * 86_400);

/// Arguments for `accord cache prune`.
#[allow(dead_code)]
#[derive(Clone, Debug, Default)]
pub struct CachePruneArgs {
    pub older_than: Option<String>,
    pub all: bool,
    pub dry_run: bool,
    pub json: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheEntryKind { Slice, Temp, Other }

impl CacheEntryKind {
    fn label(self) -> &'static str {
        match self { Self::Slice => "slice", Self::Temp => "temp", Self::Other => "other" }
    }
}

fn is_zero_u64(v: &u64) -> bool { *v == 0 }

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CacheEntryView {
    pub kind: CacheEntryKind,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub size_bytes: u64,
    #[serde(default, skip_serializing_if = "is_zero_u64")]
    pub sidecar_bytes: u64,
    pub age_secs: u64,
    pub reclaimable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CacheListReport {
    pub cache_dir: String,
    pub total_bytes: u64,
    pub reclaimable_bytes: u64,
    pub slice_count: usize,
    pub temp_count: usize,
    pub other_count: usize,
    pub entries: Vec<CacheEntryView>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CachePruneItem {
    pub kind: CacheEntryKind,
    pub name: String,
    pub size_bytes: u64,
    pub age_secs: u64,
    pub reason: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CachePruneReport {
    pub cache_dir: String,
    pub dry_run: bool,
    pub all: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub older_than_secs: Option<u64>,
    pub files_removed: usize,
    pub bytes_freed: u64,
    pub slices_removed: usize,
    pub temps_removed: usize,
    pub entries: Vec<CachePruneItem>,
}

struct ScannedFile { path: PathBuf, name: String, size_bytes: u64, age_secs: u64 }
struct ScannedSlice { gguf: ScannedFile, sha256: String, sidecars: Vec<ScannedFile> }

#[derive(Default)]
struct CacheDirScan { slices: Vec<ScannedSlice>, temps: Vec<ScannedFile>, others: Vec<ScannedFile> }

/// Parse an age duration for `accord cache prune --older-than` supporting `d`, `h`, `m`, `s`
/// (e.g. `"7d"`, `"24h"`, `"30m"`, `"0s"`, or compound `"1d12h"`).
#[allow(dead_code)]
pub fn parse_cache_age_duration(raw: &str) -> Result<Duration> {
    let trimmed = raw.trim();
    ensure!(!trimmed.is_empty(), "empty --older-than duration (examples: '7d', '24h', '30m', '0s')");
    let lower = trimmed.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let (mut idx, mut total_secs) = (0usize, 0u64);

    while idx < bytes.len() {
        let num_start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        ensure!(idx > num_start, "invalid --older-than duration {raw:?} (expected e.g. '7d', '24h', '30m', '0s')");
        let value: u64 = lower[num_start..idx]
            .parse()
            .with_context(|| format!("numeric overflow in --older-than {raw:?}"))?;
        let unit_start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_alphabetic() {
            idx += 1;
        }
        let mult: u64 = match &lower[unit_start..idx] {
            "s" | "sec" | "secs" => 1,
            "m" | "min" | "mins" => 60,
            "h" | "hr" | "hrs" => 3_600,
            "d" | "day" | "days" => 86_400,
            "" => bail!("missing unit in --older-than {raw:?} (supported: d, h, m, s)"),
            u => bail!("unsupported unit {u:?} in --older-than {raw:?} (supported: d, h, m, s)"),
        };
        let part = value.checked_mul(mult).with_context(|| format!("duration overflow in --older-than {raw:?}"))?;
        total_secs = total_secs.checked_add(part).with_context(|| format!("duration overflow in --older-than {raw:?}"))?;
    }
    Ok(Duration::from_secs(total_secs))
}

/// Format an age in seconds compactly (`45s`, `12m 5s`, `3h 20m`, `7d 2h`).
pub(crate) fn format_age_compact(secs: u64) -> String {
    if secs < 60 { return format!("{secs}s"); }
    let (mins, rem_s) = (secs / 60, secs % 60);
    if mins < 60 { return if rem_s == 0 { format!("{mins}m") } else { format!("{mins}m {rem_s}s") }; }
    let (hours, rem_m) = (mins / 60, mins % 60);
    if hours < 24 { return if rem_m == 0 { format!("{hours}h") } else { format!("{hours}h {rem_m}m") }; }
    let (days, rem_h) = (hours / 24, hours % 24);
    if rem_h == 0 { format!("{days}d") } else { format!("{days}d {rem_h}h") }
}

fn is_hex_64(s: &str) -> bool { s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()) }
fn is_temp_prefix_filename(lower: &str) -> bool {
    lower.starts_with(".part.") || lower.starts_with(".tmp") || lower.starts_with(".sidecar.")
}
fn age_secs_from_meta(meta: &fs::Metadata, now: SystemTime) -> u64 {
    meta.modified().ok().and_then(|m| now.duration_since(m).ok()).map(|d| d.as_secs()).unwrap_or(0)
}

/// Verify `cache_dir` is either absent (`Ok(false)`) or a real non-symlink directory (`Ok(true)`).
fn ensure_safe_cache_root(cache_dir: &Path) -> Result<bool> {
    match fs::symlink_metadata(cache_dir) {
        Ok(meta) => {
            ensure!(!meta.file_type().is_symlink(), "refusing to access symlinked cache directory {}", cache_dir.display());
            ensure!(meta.file_type().is_dir(), "cache path {} is not a directory", cache_dir.display());
            Ok(true)
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("failed to inspect {}", cache_dir.display())),
    }
}

/// Scan direct children of `cache_dir` via `fs::symlink_metadata` without recursing or following symlinks.
fn scan_cache_dir(cache_dir: &Path, now: SystemTime) -> Result<CacheDirScan> {
    let mut scan = CacheDirScan::default();
    if !ensure_safe_cache_root(cache_dir)? {
        return Ok(scan);
    }
    let rd = fs::read_dir(cache_dir)
        .with_context(|| format!("failed to read cache directory {}", cache_dir.display()))?;
    let mut raw_slices: Vec<(String, ScannedFile)> = Vec::new();
    let mut raw_sha_files: Vec<(String, ScannedFile)> = Vec::new();
    let mut existing_gguf_stems: BTreeSet<String> = BTreeSet::new();

    for entry in rd.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let Ok(meta) = fs::symlink_metadata(&path) else { continue };
        let age_secs = age_secs_from_meta(&meta, now);

        if !meta.file_type().is_file() {
            // Symlinks, subdirectories, and special entries are strictly read-only (`other`).
            let size_bytes = if meta.file_type().is_dir() { 0 } else { meta.len() };
            scan.others.push(ScannedFile { path, name, size_bytes, age_secs });
            continue;
        }
        let lower = name.to_ascii_lowercase();
        let sf = ScannedFile { path, name, size_bytes: meta.len(), age_secs };
        if let Some(stem) = lower.strip_suffix(".gguf") {
            existing_gguf_stems.insert(stem.to_string());
            if is_hex_64(stem) { raw_slices.push((stem.to_string(), sf)); } else { scan.others.push(sf); }
        } else if is_temp_prefix_filename(&lower) {
            scan.temps.push(sf);
        } else if let Some(stem) = lower.strip_suffix(".sha256") {
            raw_sha_files.push((stem.to_string(), sf));
        } else {
            scan.others.push(sf);
        }
    }

    let slice_shas: BTreeSet<String> = raw_slices.iter().map(|(sha, _)| sha.clone()).collect();
    let mut sidecars_by_sha: BTreeMap<String, Vec<ScannedFile>> = BTreeMap::new();
    for (stem, sf) in raw_sha_files {
        if slice_shas.contains(&stem) {
            sidecars_by_sha.entry(stem).or_default().push(sf);
        } else if is_hex_64(&stem) || !existing_gguf_stems.contains(&stem) {
            scan.temps.push(sf);
        } else {
            scan.others.push(sf);
        }
    }
    for (sha, gguf) in raw_slices {
        let sidecars = sidecars_by_sha.remove(&sha).unwrap_or_default();
        scan.slices.push(ScannedSlice { gguf, sha256: sha, sidecars });
    }
    scan.slices.sort_by(|a, b| a.gguf.name.cmp(&b.gguf.name));
    scan.temps.sort_by(|a, b| a.name.cmp(&b.name));
    scan.others.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(scan)
}

/// Inspect `<ACCORD_HOME>/cache/` without modifying files.
pub fn inspect_cache_dir(cache_dir: &Path, now: SystemTime) -> Result<CacheListReport> {
    let scan = scan_cache_dir(cache_dir, now)?;
    let mut entries = Vec::with_capacity(scan.slices.len() + scan.temps.len() + scan.others.len());
    let (mut total_bytes, mut reclaimable_bytes) = (0u64, 0u64);

    for sl in &scan.slices {
        let sidecar_bytes = sl.sidecars.iter().fold(0u64, |acc, s| acc.saturating_add(s.size_bytes));
        let size_bytes = sl.gguf.size_bytes.saturating_add(sidecar_bytes);
        total_bytes = total_bytes.saturating_add(size_bytes);
        reclaimable_bytes = reclaimable_bytes.saturating_add(size_bytes);
        entries.push(CacheEntryView {
            kind: CacheEntryKind::Slice, name: sl.gguf.name.clone(), sha256: Some(sl.sha256.clone()),
            size_bytes, sidecar_bytes, age_secs: sl.gguf.age_secs, reclaimable: true,
        });
    }
    for (kind, files, reclaimable) in [
        (CacheEntryKind::Temp, &scan.temps, true),
        (CacheEntryKind::Other, &scan.others, false),
    ] {
        for f in files {
            total_bytes = total_bytes.saturating_add(f.size_bytes);
            if reclaimable { reclaimable_bytes = reclaimable_bytes.saturating_add(f.size_bytes); }
            entries.push(CacheEntryView {
                kind, name: f.name.clone(), sha256: None, size_bytes: f.size_bytes,
                sidecar_bytes: 0, age_secs: f.age_secs, reclaimable,
            });
        }
    }
    Ok(CacheListReport {
        cache_dir: cache_dir.display().to_string(), total_bytes, reclaimable_bytes,
        slice_count: scan.slices.len(), temp_count: scan.temps.len(), other_count: scan.others.len(), entries,
    })
}

/// Format a human-readable `accord cache ls` table.
pub(crate) fn format_cache_ls_human(report: &CacheListReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Accord Cache ({})", report.cache_dir);
    if report.entries.is_empty() {
        out.push_str("  (empty — 0 slices, 0 temp files, 0 B reclaimable)\n");
        return out;
    }
    let _ = writeln!(out, "  {:<6} {:<24} {:>12} {:>10}", "KIND", "NAME/SHA", "SIZE", "AGE");
    for e in &report.entries {
        let display_name = match &e.sha256 {
            Some(sha) if e.sidecar_bytes > 0 => format!("{} (+sha256)", &sha[..12.min(sha.len())]),
            Some(sha) => sha[..12.min(sha.len())].to_string(),
            None => e.name.clone(),
        };
        let note = if e.reclaimable { "" } else { "  [read-only]" };
        let _ = writeln!(
            out, "  {:<6} {:<24} {:>12} {:>10}{note}",
            e.kind.label(), display_name, format_bytes_human(e.size_bytes), format_age_compact(e.age_secs)
        );
    }
    let _ = writeln!(
        out, "Total: {} ({} slice(s), {} temp, {} other; reclaimable: {})",
        format_bytes_human(report.total_bytes), report.slice_count, report.temp_count,
        report.other_count, format_bytes_human(report.reclaimable_bytes)
    );
    out
}

/// Execute `accord cache ls [--json]`.
#[allow(dead_code)]
pub fn run_cache_ls(json: bool) -> Result<()> {
    let cache_dir = accord_data_dir()?.join("cache");
    let report = inspect_cache_dir(&cache_dir, SystemTime::now())?;
    if json { println!("{}", serde_json::to_string_pretty(&report)?); } else { print!("{}", format_cache_ls_human(&report)); }
    Ok(())
}

fn collect_local_protected_model_dirs(local: &LocalConfig) -> Vec<PathBuf> {
    local.models.values().flat_map(|e| [Some(&e.path), e.draft.as_ref(), e.mmproj.as_ref()].into_iter().flatten())
        .map(|p| effective_parent_dir(p))
        .collect()
}

fn remove_regular_file_checked(path: &Path) -> Result<Option<u64>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("failed to stat {}", path.display())),
    };
    if !meta.file_type().is_file() {
        return Ok(None);
    }
    let len = meta.len();
    fs::remove_file(path).with_context(|| format!("failed to remove {}", path.display()))?;
    Ok(Some(len))
}

/// Prune Accord-managed temp leftovers and eligible `<64-hex>.gguf` slices in `cache_dir`.
pub fn prune_cache_dir(
    cache_dir: &Path,
    args: &CachePruneArgs,
    protected_dirs: &[PathBuf],
    now: SystemTime,
) -> Result<CachePruneReport> {
    let parsed_age = args.older_than.as_deref().map(parse_cache_age_duration).transpose()?;
    let threshold = if args.all { None } else { Some(parsed_age.unwrap_or(DEFAULT_CACHE_PRUNE_AGE)) };
    let scan = scan_cache_dir(cache_dir, now)?;

    let mut candidate_slices: Vec<(&ScannedSlice, String)> = Vec::new();
    for sl in &scan.slices {
        if args.all {
            candidate_slices.push((sl, "all".to_string()));
        } else if let Some(limit) = threshold && sl.gguf.age_secs >= limit.as_secs() {
            candidate_slices.push((sl, format!("older_than({})", format_age_compact(limit.as_secs()))));
        }
    }

    if !candidate_slices.is_empty() && !protected_dirs.is_empty() {
        check_cache_dir_against_protected("local", cache_dir, protected_dirs).context(
            "refusing to prune .gguf files: cache directory overlaps a protected model directory in local.toml",
        )?;
    }

    let mut report = CachePruneReport {
        cache_dir: cache_dir.display().to_string(), dry_run: args.dry_run, all: args.all,
        older_than_secs: threshold.map(|d| d.as_secs()),
        files_removed: 0, bytes_freed: 0, slices_removed: 0, temps_removed: 0, entries: Vec::new(),
    };

    for tmp in &scan.temps {
        let removed = if args.dry_run { Some(tmp.size_bytes) } else { remove_regular_file_checked(&tmp.path)? };
        if let Some(bytes) = removed {
            report.files_removed += 1;
            report.temps_removed += 1;
            report.bytes_freed = report.bytes_freed.saturating_add(bytes);
            report.entries.push(CachePruneItem {
                kind: CacheEntryKind::Temp, name: tmp.name.clone(), size_bytes: bytes,
                age_secs: tmp.age_secs, reason: "temp_leftover".to_string(),
            });
        }
    }

    for (sl, reason) in candidate_slices {
        let mut item_bytes = 0u64;
        let removed_gguf = if args.dry_run {
            report.files_removed += 1 + sl.sidecars.len();
            item_bytes = sl.gguf.size_bytes.saturating_add(
                sl.sidecars.iter().fold(0u64, |acc, s| acc.saturating_add(s.size_bytes)),
            );
            true
        } else if let Some(gguf_bytes) = remove_regular_file_checked(&sl.gguf.path)? {
            report.files_removed += 1;
            item_bytes = item_bytes.saturating_add(gguf_bytes);
            for sc in &sl.sidecars {
                if let Some(sc_bytes) = remove_regular_file_checked(&sc.path)? {
                    report.files_removed += 1;
                    item_bytes = item_bytes.saturating_add(sc_bytes);
                }
            }
            true
        } else {
            false
        };
        if removed_gguf {
            report.slices_removed += 1;
            report.bytes_freed = report.bytes_freed.saturating_add(item_bytes);
            report.entries.push(CachePruneItem {
                kind: CacheEntryKind::Slice, name: sl.gguf.name.clone(), size_bytes: item_bytes,
                age_secs: sl.gguf.age_secs, reason,
            });
        }
    }
    Ok(report)
}

/// Format a human-readable `accord cache prune` summary.
pub(crate) fn format_cache_prune_human(report: &CachePruneReport) -> String {
    let mut out = String::new();
    let (prefix, verb, freed) = if report.dry_run {
        ("[DRY RUN] ", "Would remove", "would free")
    } else {
        ("", "Removed", "freed")
    };
    let _ = writeln!(out, "{prefix}Accord Cache Prune ({})", report.cache_dir);
    if report.entries.is_empty() {
        let _ = writeln!(out, "{prefix}Nothing to prune (0 B freed).");
        return out;
    }
    for item in &report.entries {
        let _ = writeln!(
            out, "  - [{}] {} ({}, age={}, reason={})",
            item.kind.label(), item.name, format_bytes_human(item.size_bytes),
            format_age_compact(item.age_secs), item.reason
        );
    }
    let _ = writeln!(
        out, "{prefix}{verb} {} file(s) ({} slice(s), {} temp), {freed} {}.",
        report.files_removed, report.slices_removed, report.temps_removed,
        format_bytes_human(report.bytes_freed)
    );
    out
}

/// Execute `accord cache prune [--older-than <DUR>] [--all] [--dry-run] [--json]`.
#[allow(dead_code)]
pub fn run_cache_prune(args: CachePruneArgs) -> Result<()> {
    let cache_dir = accord_data_dir()?.join("cache");
    let local_cfg = load_local_config()?;
    let protected_dirs = collect_local_protected_model_dirs(&local_cfg);
    let report = prune_cache_dir(&cache_dir, &args, &protected_dirs, SystemTime::now())?;
    if args.json { println!("{}", serde_json::to_string_pretty(&report)?); } else { print!("{}", format_cache_prune_human(&report)); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local_cfg::save_local_config;
    use crate::ux_e2e_tests::ACCORD_HOME_LOCK;
    use accord_config::ModelEntry;
    use std::ffi::OsString;
    use std::sync::MutexGuard;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::UNIX_EPOCH;

    static CACHE_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    struct CacheHomeGuard {
        _lock: MutexGuard<'static, ()>,
        prev_home: Option<OsString>,
        root: PathBuf,
        cache_dir: PathBuf,
    }

    impl CacheHomeGuard {
        fn new(tag: &str) -> Self {
            let lock = ACCORD_HOME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let seq = CACHE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let root = std::env::temp_dir().join(format!(
                "accord_cache_cmd_{tag}_{}_{seq}_{nanos}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            let home = root.join("home");
            let cache_dir = home.join("cache");
            fs::create_dir_all(&cache_dir).unwrap();
            let prev_home = std::env::var_os("ACCORD_HOME");
            // SAFETY: serialized by ACCORD_HOME_LOCK for the lifetime of this guard.
            unsafe {
                std::env::set_var("ACCORD_HOME", &home);
            }
            Self {
                _lock: lock,
                prev_home,
                root,
                cache_dir,
            }
        }
    }

    impl Drop for CacheHomeGuard {
        fn drop(&mut self) {
            // SAFETY: serialized by ACCORD_HOME_LOCK.
            unsafe {
                match &self.prev_home {
                    Some(v) => std::env::set_var("ACCORD_HOME", v),
                    None => std::env::remove_var("ACCORD_HOME"),
                }
            }
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn parse_cache_age_duration_supports_d_h_m_s_and_rejects_invalid() {
        assert_eq!(parse_cache_age_duration("0s").unwrap(), Duration::ZERO);
        assert_eq!(parse_cache_age_duration("30m").unwrap(), Duration::from_secs(1_800));
        assert_eq!(parse_cache_age_duration("24h").unwrap(), Duration::from_secs(86_400));
        assert_eq!(parse_cache_age_duration("7d").unwrap(), Duration::from_secs(7 * 86_400));
        assert_eq!(
            parse_cache_age_duration(" 1D12H30M15S ").unwrap(),
            Duration::from_secs(86_400 + 43_200 + 1_800 + 15)
        );

        for bad in ["", "   ", "7", "-7d", "10w", "d7", "7d-1h", "abc", "99999999999999999999d"] {
            assert!(
                parse_cache_age_duration(bad).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    #[test]
    fn cache_ls_categorizes_slices_temps_and_readonly_others() {
        let g = CacheHomeGuard::new("ls");
        let sha_ok = "a".repeat(64);
        let sha_orphan = "b".repeat(64);

        fs::write(g.cache_dir.join(format!("{sha_ok}.gguf")), vec![1u8; 400]).unwrap();
        fs::write(g.cache_dir.join(format!("{sha_ok}.sha256")), vec![2u8; 64]).unwrap();
        fs::write(g.cache_dir.join(".part.100.1"), vec![3u8; 50]).unwrap();
        fs::write(g.cache_dir.join(".tmp_upload"), vec![4u8; 25]).unwrap();
        fs::write(g.cache_dir.join(".sidecar.100.2"), vec![5u8; 20]).unwrap();
        fs::write(g.cache_dir.join(format!("{sha_orphan}.sha256")), vec![6u8; 32]).unwrap();
        fs::write(g.cache_dir.join("notes.txt"), vec![7u8; 16]).unwrap();
        fs::write(g.cache_dir.join("user_model.gguf"), vec![8u8; 128]).unwrap();
        fs::create_dir_all(g.cache_dir.join("nested")).unwrap();
        fs::write(g.cache_dir.join("nested").join("keep.gguf"), vec![9u8; 999]).unwrap();

        let report = inspect_cache_dir(&g.cache_dir, SystemTime::now()).unwrap();
        assert_eq!(report.slice_count, 1);
        assert_eq!(report.temp_count, 4);
        assert_eq!(report.other_count, 3);
        assert_eq!(report.reclaimable_bytes, 464 + 50 + 25 + 20 + 32);
        assert_eq!(report.total_bytes, report.reclaimable_bytes + 16 + 128);

        let slice_row = report
            .entries
            .iter()
            .find(|e| e.kind == CacheEntryKind::Slice)
            .unwrap();
        assert_eq!(slice_row.size_bytes, 464);
        assert_eq!(slice_row.sidecar_bytes, 64);
        assert_eq!(slice_row.sha256.as_deref(), Some(sha_ok.as_str()));

        let json_val: serde_json::Value =
            serde_json::from_str(&serde_json::to_string_pretty(&report).unwrap()).unwrap();
        assert_eq!(json_val["slice_count"], 1);
        assert_eq!(json_val["temp_count"], 4);
        assert!(json_val["entries"].is_array());

        let human = format_cache_ls_human(&report);
        assert!(human.contains(&sha_ok[..12]));
        assert!(human.contains("notes.txt"));
        assert!(human.contains("[read-only]"));

        run_cache_ls(true).unwrap();
        run_cache_ls(false).unwrap();
    }

    #[test]
    fn cache_prune_temp_only_older_than_dry_run_all_and_preserves_non_cache_files() {
        let g = CacheHomeGuard::new("prune");
        let sha_slice = "c".repeat(64);
        let sha_orphan = "d".repeat(64);

        let slice_gguf = g.cache_dir.join(format!("{sha_slice}.gguf"));
        let slice_sha = g.cache_dir.join(format!("{sha_slice}.sha256"));
        let part_file = g.cache_dir.join(".part.42.1");
        let tmp_file = g.cache_dir.join(".tmp_slice");
        let sidecar_tmp = g.cache_dir.join(".sidecar.42.1");
        let orphan_sha = g.cache_dir.join(format!("{sha_orphan}.sha256"));
        let user_note = g.cache_dir.join("notes.txt");
        let user_gguf = g.cache_dir.join("custom_model.gguf");
        let nested_dir = g.cache_dir.join("nested");
        let nested_gguf = nested_dir.join(format!("{}.gguf", "e".repeat(64)));

        fs::create_dir_all(&nested_dir).unwrap();
        fs::write(&slice_gguf, vec![1u8; 500]).unwrap();
        fs::write(&slice_sha, vec![2u8; 64]).unwrap();
        fs::write(&part_file, vec![3u8; 40]).unwrap();
        fs::write(&tmp_file, vec![4u8; 30]).unwrap();
        fs::write(&sidecar_tmp, vec![5u8; 20]).unwrap();
        fs::write(&orphan_sha, vec![6u8; 10]).unwrap();
        fs::write(&user_note, b"keep-me").unwrap();
        fs::write(&user_gguf, b"keep-user-gguf").unwrap();
        fs::write(&nested_gguf, b"keep-nested").unwrap();

        let now = SystemTime::now();

        // 1. Default prune (7d) on fresh files removes ONLY temp leftovers, keeping fresh slice.
        let rep_temps = prune_cache_dir(&g.cache_dir, &CachePruneArgs::default(), &[], now).unwrap();
        assert_eq!(rep_temps.temps_removed, 4);
        assert_eq!(rep_temps.slices_removed, 0);
        assert_eq!(rep_temps.files_removed, 4);
        assert_eq!(rep_temps.bytes_freed, 100);
        assert!(!part_file.exists());
        assert!(!tmp_file.exists());
        assert!(!sidecar_tmp.exists());
        assert!(!orphan_sha.exists());
        assert!(slice_gguf.exists(), "fresh slice must remain under default 7d");
        assert!(slice_sha.exists(), "paired sidecar must remain with fresh slice");

        // 2. `--dry-run` with `--older-than 24h` simulated 48h in future reports without deleting.
        let future_48h = now + Duration::from_secs(48 * 3_600);
        let dry_rep = prune_cache_dir(
            &g.cache_dir,
            &CachePruneArgs {
                older_than: Some("24h".into()),
                all: false,
                dry_run: true,
                json: false,
            },
            &[],
            future_48h,
        )
        .unwrap();
        assert!(dry_rep.dry_run);
        assert_eq!(dry_rep.slices_removed, 1);
        assert_eq!(dry_rep.files_removed, 2);
        assert_eq!(dry_rep.bytes_freed, 564);
        assert!(slice_gguf.exists(), "dry-run must NOT delete files");
        assert!(slice_sha.exists(), "dry-run must NOT delete sidecars");
        assert!(format_cache_prune_human(&dry_rep).contains("[DRY RUN]"));

        // 3. Real prune with `--older-than 24h`: 12h keeps slice, 48h removes slice + sidecar.
        let future_12h = now + Duration::from_secs(12 * 3_600);
        let rep_12h = prune_cache_dir(
            &g.cache_dir,
            &CachePruneArgs {
                older_than: Some("24h".into()),
                all: false,
                dry_run: false,
                json: false,
            },
            &[],
            future_12h,
        )
        .unwrap();
        assert_eq!(rep_12h.slices_removed, 0);
        assert!(slice_gguf.exists());

        let rep_48h = prune_cache_dir(
            &g.cache_dir,
            &CachePruneArgs {
                older_than: Some("24h".into()),
                all: false,
                dry_run: false,
                json: false,
            },
            &[],
            future_48h,
        )
        .unwrap();
        assert_eq!(rep_48h.slices_removed, 1);
        assert_eq!(rep_48h.files_removed, 2);
        assert_eq!(rep_48h.bytes_freed, 564);
        assert!(!slice_gguf.exists());
        assert!(!slice_sha.exists());

        // 4. Recreate a fresh slice and prune with `--all` via public `run_cache_prune`.
        fs::write(&slice_gguf, vec![9u8; 200]).unwrap();
        fs::write(&slice_sha, vec![8u8; 64]).unwrap();
        run_cache_prune(CachePruneArgs {
            older_than: None,
            all: true,
            dry_run: false,
            json: true,
        })
        .unwrap();
        assert!(!slice_gguf.exists());
        assert!(!slice_sha.exists());

        // 5. Non-cache files and nested subdirectories remain completely untouched.
        assert!(user_note.is_file(), "notes.txt must never be pruned");
        assert!(user_gguf.is_file(), "non-64-hex user .gguf must never be pruned");
        assert!(nested_gguf.is_file(), "subdirectories must never be recursed");
    }

    #[test]
    fn cache_prune_blocks_deletion_when_cache_overlaps_protected_model_dir() {
        let g = CacheHomeGuard::new("protected");
        let sha_slice = "f".repeat(64);
        let slice_gguf = g.cache_dir.join(format!("{sha_slice}.gguf"));
        fs::write(&slice_gguf, vec![1u8; 256]).unwrap();

        let mut local = LocalConfig::default();
        local.models.insert(
            "unsafe_model".into(),
            ModelEntry {
                path: g.cache_dir.join("real_weights.gguf"),
                draft: None,
                mmproj: None,
            },
        );
        save_local_config(&local).unwrap();

        let err = run_cache_prune(CachePruneArgs {
            older_than: None,
            all: true,
            dry_run: false,
            json: false,
        })
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("overlaps") || err.contains("protected model directory"),
            "expected protected-dir overlap error, got: {err}"
        );
        assert!(slice_gguf.is_file(), "protected-dir guard must refuse deleting any .gguf");
    }

    #[test]
    fn cache_ls_and_prune_handle_missing_cache_dir_and_symlinks_safely() {
        let g = CacheHomeGuard::new("missing_and_symlink");

        // Best-effort symlink check (succeeds on Unix and Windows with Developer Mode / SeCreateSymbolicLinkPrivilege).
        let outside = g.root.join("outside_secret.gguf");
        fs::write(&outside, b"must-never-be-deleted").unwrap();
        let link_path = g.cache_dir.join(format!("{}.gguf", "1".repeat(64)));
        #[cfg(unix)]
        let linked = std::os::unix::fs::symlink(&outside, &link_path).is_ok();
        #[cfg(windows)]
        let linked = std::os::windows::fs::symlink_file(&outside, &link_path).is_ok();
        if linked {
            let ls = inspect_cache_dir(&g.cache_dir, SystemTime::now()).unwrap();
            assert_eq!(ls.slice_count, 0, "symlink must NOT be classified as a reclaimable slice");
            assert_eq!(ls.other_count, 1);
            let pr = prune_cache_dir(
                &g.cache_dir,
                &CachePruneArgs { older_than: None, all: true, dry_run: false, json: false },
                &[],
                SystemTime::now(),
            )
            .unwrap();
            assert_eq!(pr.files_removed, 0, "symlink must NEVER be pruned");
            assert!(outside.is_file(), "symlink target outside cache must remain untouched");
        }

        fs::remove_dir_all(&g.cache_dir).unwrap();
        assert!(!g.cache_dir.exists());
        let ls = inspect_cache_dir(&g.cache_dir, SystemTime::now()).unwrap();
        assert_eq!(ls.total_bytes, 0);
        assert!(ls.entries.is_empty());
        let pr = prune_cache_dir(
            &g.cache_dir,
            &CachePruneArgs { older_than: None, all: true, dry_run: false, json: false },
            &[],
            SystemTime::now(),
        )
        .unwrap();
        assert_eq!(pr.files_removed, 0);
        assert_eq!(pr.bytes_freed, 0);
    }
}
