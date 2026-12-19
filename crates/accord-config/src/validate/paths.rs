//! Path normalization and cache-directory vs protected-model-directory overlap checks.
//!
//! Inputs: filesystem [`Path`] values for model sources and slice cache directories.
//! Outputs: lexically and canonically normalized path keys plus overlap validation errors.
//! Invariants: supports POSIX, Windows drive, and Windows UNC roots, resolves uncreated
//! descendants beneath existing symlinks/aliases, and rejects any cache overlap with model dirs.

use anyhow::{bail, ensure};
use std::path::{Path, PathBuf};

/// Resolve the parent directory of a model file path, mapping a bare filename (`"model.gguf"`)
/// or current-directory relative path (`"./model.gguf"`) to the current working directory
/// (`env::current_dir()`, falling back to `"."`).
pub fn effective_parent_dir(path: &Path) -> PathBuf {
    match path.parent() {
        Some(p)
            if !p.as_os_str().is_empty()
                && !p
                    .components()
                    .all(|c| matches!(c, std::path::Component::CurDir)) =>
        {
            p.to_path_buf()
        }
        _ => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    }
}

/// Verify that a single effective `cache_dir` (including fallback `<ACCORD_HOME>/cache`) does not
/// overlap any protected original model directory.
pub fn check_cache_dir_against_protected(
    island_id: &str,
    cache_dir: &Path,
    protected_model_dirs: &[PathBuf],
) -> anyhow::Result<()> {
    if protected_model_dirs.is_empty() {
        return Ok(());
    }
    let mut protected_norm: Vec<(&str, PathBuf, String)> = Vec::new();
    for dir in protected_model_dirs {
        let norm = normalize_path_key(dir)?;
        protected_norm.push(("model_source", dir.clone(), norm));
    }
    let c_norm = normalize_path_key(cache_dir)?;
    let caches = [("effective_cache", cache_dir.to_path_buf(), c_norm)];
    check_dir_overlaps(island_id, &protected_norm, &caches)
}

pub(super) fn check_dir_overlaps(
    island_id: &str,
    model_dirs: &[(&str, PathBuf, String)],
    cache_dirs: &[(&str, PathBuf, String)],
) -> anyhow::Result<()> {
    for (m_unit, m_raw, m_norm) in model_dirs {
        let m_canon = canonical_norm_key(m_raw);
        for (c_unit, c_raw, c_norm) in cache_dirs {
            if paths_overlap(m_norm, c_norm) {
                bail!(
                    "island {island_id:?}: cache_dir on unit {c_unit:?} overlaps model_dir on unit {m_unit:?} ({c_norm:?} vs {m_norm:?})"
                );
            }
            if let (Some(mc), Some(cc)) = (&m_canon, &canonical_norm_key(c_raw)) {
                if paths_overlap(mc, cc) {
                    bail!(
                        "island {island_id:?}: canonical cache_dir on unit {c_unit:?} aliases model_dir on unit {m_unit:?} ({cc:?} vs {mc:?})"
                    );
                }
            }
        }
    }
    Ok(())
}

fn canonical_norm_key(path: &Path) -> Option<String> {
    // Walk up to the longest existing ancestor on the filesystem so an uncreated child
    // beneath an existing symlink/alias (e.g. `alias/new-cache`) or relative path (e.g. `cache`)
    // still resolves to its true canonical parent.
    let owned: PathBuf;
    let mut cur = if path.is_relative() {
        owned = std::env::current_dir().ok()?.join(path);
        owned.as_path()
    } else {
        path
    };
    let mut suffix: Vec<std::ffi::OsString> = Vec::new();
    let canon_base = loop {
        if let Ok(c) = std::fs::canonicalize(cur) {
            break c;
        }
        let name = cur.file_name()?;
        suffix.push(name.to_os_string());
        cur = cur.parent()?;
        if cur.as_os_str().is_empty() {
            return None;
        }
    };
    let mut resolved = canon_base;
    for part in suffix.into_iter().rev() {
        resolved.push(part);
    }
    let raw = resolved.to_str()?;
    let stripped = raw
        .strip_prefix(r"\\?\UNC\")
        .map(|rest| format!(r"\\{rest}"))
        .or_else(|| raw.strip_prefix(r"\\?\").map(str::to_string))
        .unwrap_or_else(|| raw.to_string());
    normalize_path_key(Path::new(&stripped)).ok()
}

/// Normalize a path string lexically against its POSIX, Windows drive, or Windows UNC root.
///
/// Exported for reuse by `accord-planner` when deduplicating backing `cache_dir` directories.
pub fn normalize_path_key(path: &Path) -> anyhow::Result<String> {
    let raw = path
        .to_str()
        .ok_or_else(|| anyhow::anyhow!("non-UTF-8 path {}", path.display()))?
        .trim();
    ensure!(!raw.is_empty(), "empty directory path is not allowed");

    let unified = raw.replace('\\', "/");

    enum RootKind {
        Unc(String),
        Drive(String),
        Posix,
        Relative,
    }

    let (root, rest) = if let Some(after_unc) = unified.strip_prefix("//") {
        let mut iter = after_unc.splitn(3, '/');
        let host = iter.next().unwrap_or("");
        let share = iter.next().unwrap_or("");
        ensure!(
            !host.is_empty() && !share.is_empty(),
            "incomplete UNC path {raw:?}"
        );
        let tail = iter.next().unwrap_or("");
        (
            RootKind::Unc(format!(
                "//{}/{}",
                host.to_ascii_lowercase(),
                share.to_ascii_lowercase()
            )),
            tail,
        )
    } else if unified.len() >= 2
        && unified.as_bytes()[0].is_ascii_alphabetic()
        && unified.as_bytes()[1] == b':'
    {
        ensure!(
            unified.as_bytes().get(2) == Some(&b'/'),
            "drive-relative Windows path {raw:?} is not allowed; use an absolute path like C:/..."
        );
        let drive = unified[..2].to_ascii_lowercase();
        let tail = unified[2..].trim_start_matches('/');
        (RootKind::Drive(drive), tail)
    } else if let Some(tail) = unified.strip_prefix('/') {
        (RootKind::Posix, tail)
    } else {
        (RootKind::Relative, unified.as_str())
    };

    let mut parts: Vec<String> = Vec::new();
    let is_rooted = !matches!(root, RootKind::Relative);
    let fold_case = matches!(root, RootKind::Unc(_) | RootKind::Drive(_));

    for seg in rest.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            if let Some(last) = parts.last() {
                if last != ".." {
                    parts.pop();
                    continue;
                }
            }
            if is_rooted {
                // On POSIX, drive, and UNC roots, `..` at root stays at root (`/..` == `/`).
                continue;
            }
            parts.push("..".to_string());
        } else if fold_case {
            parts.push(seg.to_ascii_lowercase());
        } else {
            parts.push(seg.to_string());
        }
    }

    let joined = parts.join("/");
    let out = match root {
        RootKind::Unc(prefix) if parts.is_empty() => prefix,
        RootKind::Unc(prefix) => format!("{prefix}/{joined}"),
        RootKind::Drive(drive) if parts.is_empty() => format!("{drive}/"),
        RootKind::Drive(drive) => format!("{drive}/{joined}"),
        RootKind::Posix => format!("/{joined}"),
        RootKind::Relative if parts.is_empty() => ".".to_string(),
        RootKind::Relative => joined,
    };
    ensure!(!out.is_empty(), "path {raw:?} normalized to empty");
    Ok(out)
}

fn paths_overlap(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let a_prefix = if a.ends_with('/') { a.to_string() } else { format!("{a}/") };
    let b_prefix = if b.ends_with('/') { b.to_string() } else { format!("{b}/") };
    b.starts_with(&a_prefix) || a.starts_with(&b_prefix)
}

#[cfg(test)]
mod overlap_tests {
    use super::*;

    #[test]
    fn uncreated_relative_cache_inside_bare_model_cwd_is_rejected() {
        let model_parent = effective_parent_dir(Path::new("model.gguf"));
        let err = check_cache_dir_against_protected(
            "host",
            Path::new("nonexistent_accord_cache_dir_test"),
            &[model_parent],
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("cache_dir"), "unexpected error: {msg}");
    }

    #[test]
    fn dot_relative_model_and_cache_paths_normalize_and_protect_cwd() {
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(effective_parent_dir(Path::new("./model.gguf")), cwd);
        assert_eq!(effective_parent_dir(Path::new("././model.gguf")), cwd);
        assert_eq!(effective_parent_dir(Path::new("model.gguf")), cwd);
        assert_eq!(
            effective_parent_dir(Path::new("models/model.gguf")),
            PathBuf::from("models")
        );

        assert_eq!(normalize_path_key(Path::new(".")).unwrap(), ".");
        assert_eq!(normalize_path_key(Path::new("./.")).unwrap(), ".");
        assert_eq!(normalize_path_key(Path::new("a/..")).unwrap(), ".");
        assert!(normalize_path_key(Path::new("")).is_err());

        // `./model.gguf` parent + cache_dir = `.` must reject as overlap, never crash with empty norm!
        let parent = effective_parent_dir(Path::new("./model.gguf"));
        let err = check_cache_dir_against_protected("host", Path::new("."), &[parent])
            .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("cache_dir"),
            "expected source-protection overlap error, got: {msg}"
        );

        // `NormalizedCluster::protected_model_dirs` must retain bare filenames & `./model.gguf`!
        let cfg_toml = r#"
[cluster]
host = "host"
leader = "host.gpu0"

[models.m0]
path = "model.gguf"

[models.m1]
path = "./other.gguf"

[islands.host]
address = "192.0.2.10:30550"
[islands.host.units]
gpu0_vram = { use = true, budget = "16GiB" }
nvme_cache = { use = true, cache_dir = "/tmp/accord_safe_cache_isolated_test" }
"#;
        let cfg = crate::ClusterConfig::parse_accord_toml(cfg_toml).unwrap();
        let norm = cfg.validate().unwrap();
        let protected = norm.protected_model_dirs();
        assert_eq!(protected.len(), 2);
        assert!(protected.iter().all(|p| p == &cwd));
    }
}
