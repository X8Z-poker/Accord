//! Zero-scan explicit model resolution (`[models.<name>]` + `[cluster].default_model` + direct path)
//! and protected original-model directory collection for source-file protection.

use accord_config::{LocalConfig, ModelEntry, NormalizedCluster};
use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Resolved explicit model file paths for `accord up`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedModelSelection {
    pub path: PathBuf,
    pub draft: Option<PathBuf>,
    pub mmproj: Option<PathBuf>,
    pub alias: Option<String>,
}

/// Merge `[models.*]` catalogs (`local.toml` base, cluster `.toml` entries override).
pub fn merged_model_catalog(
    local_cfg: &LocalConfig,
    cluster_cfg: Option<&NormalizedCluster>,
) -> BTreeMap<String, ModelEntry> {
    let mut out = local_cfg.models.clone();
    if let Some(c) = cluster_cfg {
        for (k, v) in &c.models {
            out.insert(k.clone(), v.clone());
        }
    }
    out
}

/// Resolve the target model from CLI positional/flag argument, `[models.<name>]`, or `default_model`.
pub fn resolve_model_selection(
    model_arg: Option<&str>,
    explicit_draft: Option<&Path>,
    no_draft: bool,
    local_cfg: &LocalConfig,
    cluster_cfg: Option<&NormalizedCluster>,
) -> Result<ResolvedModelSelection> {
    let catalog = merged_model_catalog(local_cfg, cluster_cfg);

    if let Some(raw) = model_arg.map(str::trim).filter(|s| !s.is_empty()) {
        // 1. Direct alias match in `[models.<name>]` takes precedence when exact, unless it is an existing file path.
        let as_path = Path::new(raw);
        if as_path.is_file() {
            return Ok(ResolvedModelSelection {
                path: as_path.to_path_buf(),
                draft: if no_draft {
                    None
                } else {
                    explicit_draft.map(Path::to_path_buf)
                },
                mmproj: None,
                alias: None,
            });
        }
        if let Some(entry) = catalog.get(raw) {
            return Ok(ResolvedModelSelection {
                path: entry.path.clone(),
                draft: if no_draft {
                    None
                } else {
                    explicit_draft
                        .map(Path::to_path_buf)
                        .or_else(|| entry.draft.clone())
                },
                mmproj: entry.mmproj.clone(),
                alias: Some(raw.to_string()),
            });
        }
        let known: Vec<&str> = catalog.keys().map(String::as_str).collect();
        if known.is_empty() {
            bail!(
                "model {raw:?} not found on disk and no [models.<name>] aliases are configured \
                 (pass a valid .gguf path or run `accord setup`)"
            );
        }
        bail!(
            "model {raw:?} not found on disk or in [models] (registered aliases: {})",
            known.join(", ")
        );
    }

    // 2. Omitted model arg -> resolve `default_model` from cluster config or local.toml.
    let default_alias = cluster_cfg
        .and_then(|c| c.default_model.as_deref())
        .or(local_cfg.default_model.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let Some(alias) = default_alias else {
        bail!(
            "no model specified and no `default_model` configured; \
             pass `accord up <model>` or register one with `accord setup`"
        );
    };

    let Some(entry) = catalog.get(alias) else {
        bail!(
            "default_model {alias:?} is not defined under [models.{alias}] \
             (add it to local.toml or your cluster config)"
        );
    };

    Ok(ResolvedModelSelection {
        path: entry.path.clone(),
        draft: if no_draft {
            None
        } else {
            explicit_draft
                .map(Path::to_path_buf)
                .or_else(|| entry.draft.clone())
        },
        mmproj: entry.mmproj.clone(),
        alias: Some(alias.to_string()),
    })
}

/// Collect parent directories of all active/registered original model files so `cache_dir`
/// overlap checks prevent the slicer from ever overwriting source weights.
pub fn collect_protected_model_dirs(
    selection: Option<&ResolvedModelSelection>,
    local_cfg: &LocalConfig,
    cluster_cfg: Option<&NormalizedCluster>,
) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut push_parent = |p: &Path| {
        out.push(accord_config::effective_parent_dir(p));
    };
    if let Some(sel) = selection {
        push_parent(&sel.path);
        if let Some(ref d) = sel.draft {
            push_parent(d);
        }
        if let Some(ref m) = sel.mmproj {
            push_parent(m);
        }
    }
    for m in local_cfg.models.values() {
        push_parent(&m.path);
        if let Some(ref d) = m.draft {
            push_parent(d);
        }
        if let Some(ref mm) = m.mmproj {
            push_parent(mm);
        }
    }
    if let Some(c) = cluster_cfg {
        for m in c.models.values() {
            push_parent(&m.path);
            if let Some(ref d) = m.draft {
                push_parent(d);
            }
            if let Some(ref mm) = m.mmproj {
                push_parent(mm);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_default_model_alias_and_explicit_draft_override() {
        let mut local = LocalConfig::default();
        local.default_model = Some("qwen38".into());
        local.models.insert(
            "qwen38".into(),
            ModelEntry {
                path: PathBuf::from("/models/qwen38.gguf"),
                draft: Some(PathBuf::from("/models/dflash2.gguf")),
                mmproj: None,
            },
        );
        let sel = resolve_model_selection(None, None, false, &local, None).unwrap();
        assert_eq!(sel.alias.as_deref(), Some("qwen38"));
        assert_eq!(sel.path, PathBuf::from("/models/qwen38.gguf"));
        assert_eq!(sel.draft, Some(PathBuf::from("/models/dflash2.gguf")));

        let no_d = resolve_model_selection(Some("qwen38"), None, true, &local, None).unwrap();
        assert_eq!(no_d.draft, None);

        assert!(resolve_model_selection(Some("missing"), None, false, &local, None).is_err());
    }
}
