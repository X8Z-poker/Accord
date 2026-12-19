//! Maintenance helpers and active-agent lifetime guard for `accord-ios-agent`.
//!
//! Role: enforces idle-agent guards for `accord_ios_clear_cache` and `accord_ios_unlink_all`,
//! prunes stage slice caches via `accord-cli::cache_cmd`, removes `agent_state.json`, and cleans
//! orphaned `.part.*` temporary upload files without following symlinks.
//! Inputs: active `AccordIosAgentHandle` lifecycle guards and `<ACCORD_HOME>` paths.
//! Outputs: freed cache byte counts and `Result<()>` error messages when busy or I/O fails.
//! Invariants: destructive maintenance never runs while an agent handle is active and never
//! deletes `.gguf` slices during unlink or follows symlinks when cleaning `.part.*` files.

use accord_cli::cache_cmd::{CachePruneArgs, prune_cache_dir};
use accord_cli::keystore::{AgentState, accord_data_dir};
use anyhow::{Context, Result, ensure};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

static ACTIVE_AGENT_COUNT: AtomicUsize = AtomicUsize::new(0);

/// RAII guard tracking live `AccordIosAgentHandle` instances.
pub(crate) struct ActiveAgentGuard;

impl ActiveAgentGuard {
    pub(crate) fn enter() -> Self {
        ACTIVE_AGENT_COUNT.fetch_add(1, Ordering::AcqRel);
        Self
    }
}

impl Drop for ActiveAgentGuard {
    fn drop(&mut self) {
        ACTIVE_AGENT_COUNT.fetch_sub(1, Ordering::AcqRel);
    }
}

fn ensure_agent_idle(action: &str) -> Result<()> {
    ensure!(
        ACTIVE_AGENT_COUNT.load(Ordering::Acquire) == 0,
        "cannot {action} while Accord agent is running; stop the agent first"
    );
    Ok(())
}

/// Remove regular `.part.*` temporary upload files inside `cache_dir` only.
/// Never follows symlinks and never touches `.gguf` slices or directories.
pub(crate) fn clean_part_temp_files(cache_dir: &Path) -> usize {
    let Ok(rd) = fs::read_dir(cache_dir) else {
        return 0;
    };
    let mut removed = 0usize;
    for entry in rd.flatten() {
        let path = entry.path();
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !fname.starts_with(".part.") {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if !meta.file_type().is_file() {
            continue;
        }
        if fs::remove_file(&path).is_ok() {
            removed += 1;
        }
    }
    removed
}

pub(crate) fn clear_stage_cache_dir() -> Result<u64> {
    ensure_agent_idle("clear stage slice cache")?;
    let cache_dir = accord_data_dir()?.join("cache");
    let report = prune_cache_dir(
        &cache_dir,
        &CachePruneArgs {
            older_than: None,
            all: true,
            dry_run: false,
            json: false,
        },
        &[],
        SystemTime::now(),
    )?;
    Ok(report.bytes_freed)
}

pub(crate) fn unlink_all_hosts_and_clean_temps() -> Result<()> {
    ensure_agent_idle("unlink paired hosts")?;
    let mut cache_dirs = BTreeSet::<PathBuf>::new();
    if let Ok(Some(state)) = AgentState::load() {
        for entry in state.hosts.values() {
            if !entry.cache_dir.trim().is_empty() {
                cache_dirs.insert(PathBuf::from(&entry.cache_dir));
            }
        }
    }
    if let Ok(data_dir) = accord_data_dir() {
        cache_dirs.insert(data_dir.join("cache"));
    }
    for dir in cache_dirs {
        let _ = clean_part_temp_files(&dir);
    }
    let path = AgentState::file_path()?;
    if path.exists() {
        fs::remove_file(&path)
            .with_context(|| format!("failed to remove {}", path.display()))?;
    }
    Ok(())
}
