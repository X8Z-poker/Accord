//! `accord model <ls|add|rm|default|inspect|plan|slice>` — local model catalog CRUD
//! (`<ACCORD_HOME>/local.toml`), plugin capability badges, GGUF inspect, offline plan
//! estimate, and contiguous layer slicing.
//!
//! Inputs: CLI model subcommand arguments (`ModelAddArgs`, model aliases, GGUF paths, and
//! optional cluster config/group overrides).
//! Outputs: Human-readable tables/summaries or clean JSON stdout, plus atomic validated
//! updates to `<ACCORD_HOME>/local.toml`.
//! Invariants: `add` enforces safe ASCII aliases (`is_safe_ident`), validates complete GGUF
//! models (`sum.is_complete_model()`), refuses silent overwrites without `--force`, and `rm`
//! never deletes model weight files on disk.

mod ops;

pub use ops::{run_model_inspect, run_model_ls, run_model_plan, run_model_slice};
pub(crate) use ops::{execute_slice_command, verify_expected_digests};

use crate::keystore::is_safe_ident;
use crate::local_cfg::{
    load_local_config, local_config_path, render_local_toml, resolve_cluster_config_path,
};
use accord_config::{ClusterConfig, LocalConfig, ModelEntry, NormalizedCluster};
use accord_gguf::inspect_model;
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};

/// Arguments for `accord model add <alias> <path>`.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct ModelAddArgs {
    pub alias: String,
    pub path: PathBuf,
    pub draft: Option<PathBuf>,
    pub mmproj: Option<PathBuf>,
    pub set_default: bool,
    pub force: bool,
    pub json: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ModelAddReport {
    pub action: String,
    pub alias: String,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<String>,
    pub architecture: String,
    pub layers: usize,
    pub shards: usize,
    pub is_default: bool,
    pub overwritten: bool,
    pub config_path: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ModelRmReport {
    pub action: String,
    pub alias: String,
    pub path: String,
    pub cleared_default: bool,
    pub config_path: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ModelDefaultReport {
    pub action: String,
    pub alias: String,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_default: Option<String>,
    pub config_path: String,
}

fn validate_model_alias(alias: &str) -> Result<()> {
    ensure!(
        is_safe_ident(alias),
        "invalid model alias {alias:?} (allowed: 1..=64 ASCII letters, digits, '_', '-')"
    );
    Ok(())
}

/// Strip Windows extended-length verbatim path prefixes (`\\?\` / `\\?\UNC\`) after
/// `fs::canonicalize` so saved paths remain clean and compatible with `normalize_path_key`.
fn clean_canonical_path(path: &Path) -> PathBuf {
    let Ok(canon) = fs::canonicalize(path) else {
        return path.to_path_buf();
    };
    let Some(raw) = canon.to_str() else {
        return canon;
    };
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        canon
    }
}

fn display_slash_path(path: &Path) -> String {
    path.to_string_lossy().replace('\\', "/")
}

/// Validate, round-trip verify, and atomically write `<ACCORD_HOME>/local.toml` via exclusive
/// temp file + `sync_all()` + `fs::rename()`.
fn save_local_config_atomic(cfg: &LocalConfig) -> Result<PathBuf> {
    cfg.validate()?;
    let content = render_local_toml(cfg);
    LocalConfig::parse_toml(&content)
        .context("internal error: rendered local.toml failed round-trip parse")?
        .validate()
        .context("internal error: rendered local.toml failed round-trip validation")?;

    let dest = local_config_path()?;
    crate::fs_atomic::write_text_atomic(&dest, &content)?;
    Ok(dest)
}

fn validate_optional_aux_file(label: &str, opt: Option<&Path>) -> Result<Option<PathBuf>> {
    match opt {
        Some(p) => {
            ensure!(p.is_file(), "{label} file not found or not a regular file: {}", p.display());
            Ok(Some(clean_canonical_path(p)))
        }
        None => Ok(None),
    }
}

/// Register or update a validated complete GGUF model alias in `<ACCORD_HOME>/local.toml`.
pub(crate) fn add_model_entry(args: &ModelAddArgs) -> Result<ModelAddReport> {
    validate_model_alias(&args.alias)?;

    let mut local = load_local_config()?;
    let overwritten = local.models.contains_key(&args.alias);
    if overwritten && !args.force {
        bail!(
            "model alias {:?} is already registered in local.toml. Hint: pass --force to overwrite",
            args.alias
        );
    }

    ensure!(
        args.path.is_file(),
        "model file not found or not a regular file: {}",
        args.path.display()
    );
    let (sum, shards) = inspect_model(&args.path)
        .with_context(|| format!("failed to inspect GGUF model {}", args.path.display()))?;
    ensure!(
        sum.is_complete_model(),
        "input {} is a partial stage slice rather than a complete model; pass the full model or first shard",
        args.path.display()
    );

    let draft_clean = validate_optional_aux_file("draft model", args.draft.as_deref())?;
    let mmproj_clean = validate_optional_aux_file("mmproj", args.mmproj.as_deref())?;
    let model_clean = clean_canonical_path(&args.path);

    local.models.insert(
        args.alias.clone(),
        ModelEntry {
            path: model_clean.clone(),
            draft: draft_clean.clone(),
            mmproj: mmproj_clean.clone(),
        },
    );
    if args.set_default || local.default_model.is_none() {
        local.default_model = Some(args.alias.clone());
    }
    let is_default = local.default_model.as_deref() == Some(args.alias.as_str());
    let saved_path = save_local_config_atomic(&local)?;

    Ok(ModelAddReport {
        action: "add".to_string(),
        alias: args.alias.clone(),
        path: display_slash_path(&model_clean),
        draft: draft_clean.as_deref().map(display_slash_path),
        mmproj: mmproj_clean.as_deref().map(display_slash_path),
        architecture: sum.arch,
        layers: sum.n_layers,
        shards: shards.len(),
        is_default,
        overwritten,
        config_path: display_slash_path(&saved_path),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClusterPrecedenceCheck<'a> {
    Alias(&'a str),
    DefaultModel,
}

fn format_cluster_precedence_warning(
    cluster_path: &Path,
    cluster_cfg: &NormalizedCluster,
    check: ClusterPrecedenceCheck<'_>,
) -> Option<String> {
    let path_str = display_slash_path(cluster_path);
    match check {
        ClusterPrecedenceCheck::Alias(alias) if cluster_cfg.models.contains_key(alias) => Some(
            format!(
                "warning: [models.{alias}] is also defined in {path_str}; cluster.toml takes precedence over local.toml"
            ),
        ),
        ClusterPrecedenceCheck::DefaultModel
            if cluster_cfg
                .default_model
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty()) =>
        {
            Some(format!(
                "warning: default_model is also set in {path_str}; cluster.toml takes precedence over local.toml"
            ))
        }
        _ => None,
    }
}

fn cluster_precedence_warning_for_path(
    cfg_path: &Path,
    check: ClusterPrecedenceCheck<'_>,
) -> Option<String> {
    if !cfg_path.is_file() {
        return None;
    }
    let cluster_cfg = ClusterConfig::load_path(cfg_path)
        .ok()
        .and_then(|c| c.validate().ok())?;
    format_cluster_precedence_warning(cfg_path, &cluster_cfg, check)
}

fn warn_if_shadowed_by_cluster_config(check: ClusterPrecedenceCheck<'_>) {
    let Ok(Some(cfg_path)) = resolve_cluster_config_path(None, None) else {
        return;
    };
    if let Some(msg) = cluster_precedence_warning_for_path(&cfg_path, check) {
        eprintln!("{msg}");
    }
}

/// Execute `accord model add <alias> <path> [--draft ...] [--mmproj ...] [--default] [--force] [--json]`.
#[allow(dead_code)]
pub fn run_model_add(args: ModelAddArgs) -> Result<()> {
    let report = add_model_entry(&args)?;
    warn_if_shadowed_by_cluster_config(ClusterPrecedenceCheck::Alias(&report.alias));
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    let verb = if report.overwritten { "Updated" } else { "Registered" };
    let default_tag = if report.is_default { " [default]" } else { "" };
    println!(
        "{verb} model `{}` -> {} (arch={}, layers={}, shards={}){default_tag}",
        report.alias, report.path, report.architecture, report.layers, report.shards
    );
    if let Some(ref d) = report.draft {
        println!("  draft  : {d}");
    }
    if let Some(ref m) = report.mmproj {
        println!("  mmproj : {m}");
    }
    println!("  config : {}", report.config_path);
    Ok(())
}

/// Remove a model alias from `<ACCORD_HOME>/local.toml` without touching weight files on disk.
pub(crate) fn remove_model_entry(alias: &str) -> Result<ModelRmReport> {
    validate_model_alias(alias)?;
    let mut local = load_local_config()?;
    let Some(removed) = local.models.remove(alias) else {
        bail!(
            "model alias {alias:?} is not registered in local.toml. Hint: run `accord model ls` to list registered models."
        );
    };
    let cleared_default = if local.default_model.as_deref() == Some(alias) {
        local.default_model = None;
        true
    } else {
        false
    };
    let saved_path = save_local_config_atomic(&local)?;
    Ok(ModelRmReport {
        action: "rm".to_string(),
        alias: alias.to_string(),
        path: display_slash_path(&removed.path),
        cleared_default,
        config_path: display_slash_path(&saved_path),
    })
}

/// Execute `accord model rm <alias> [--json]`.
#[allow(dead_code)]
pub fn run_model_rm(alias: &str, json: bool) -> Result<()> {
    let report = remove_model_entry(alias)?;
    warn_if_shadowed_by_cluster_config(ClusterPrecedenceCheck::Alias(&report.alias));
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!(
        "Removed model alias `{}` ({}) from {} (model file on disk was not deleted).",
        report.alias, report.path, report.config_path
    );
    if report.cleared_default {
        println!(
            "  Notice: `{}` was default_model; default_model is now unset. Run `accord model default <alias>` to choose another.",
            report.alias
        );
    }
    Ok(())
}

/// Set `default_model` in `<ACCORD_HOME>/local.toml` to an existing registered alias.
pub(crate) fn set_default_model_entry(alias: &str) -> Result<ModelDefaultReport> {
    validate_model_alias(alias)?;
    let mut local = load_local_config()?;
    let Some(entry) = local.models.get(alias) else {
        bail!(
            "model alias {alias:?} is not registered in local.toml. Hint: register it first with `accord model add {alias} <path.gguf>`."
        );
    };
    let path = display_slash_path(&entry.path);
    let previous_default = local.default_model.clone();
    local.default_model = Some(alias.to_string());
    let saved_path = save_local_config_atomic(&local)?;
    Ok(ModelDefaultReport {
        action: "default".to_string(),
        alias: alias.to_string(),
        path,
        previous_default,
        config_path: display_slash_path(&saved_path),
    })
}

/// Execute `accord model default <alias> [--json]`.
#[allow(dead_code)]
pub fn run_model_default(alias: &str, json: bool) -> Result<()> {
    let report = set_default_model_entry(alias)?;
    warn_if_shadowed_by_cluster_config(ClusterPrecedenceCheck::DefaultModel);
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!(
        "Default model set to `{}` ({}) in {}.",
        report.alias, report.path, report.config_path
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ux_e2e_tests::ACCORD_HOME_LOCK;
    use accord_gguf::{SliceOptions, SliceRole, align_up, slice_stage_gguf_with_opts};
    use std::ffi::OsString;
    use std::sync::MutexGuard;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static MODEL_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    struct ModelHomeGuard {
        _lock: MutexGuard<'static, ()>,
        prev_home: Option<OsString>,
        root: PathBuf,
        home: PathBuf,
        models_dir: PathBuf,
    }

    impl ModelHomeGuard {
        fn new(tag: &str) -> Self {
            let lock = ACCORD_HOME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let seq = MODEL_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let root = std::env::temp_dir().join(format!(
                "accord_model_cmd_{tag}_{}_{seq}_{nanos}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            let home = root.join("home");
            let models_dir = root.join("models");
            fs::create_dir_all(&home).unwrap();
            fs::create_dir_all(&models_dir).unwrap();
            let prev_home = std::env::var_os("ACCORD_HOME");
            // SAFETY: serialized by ACCORD_HOME_LOCK for the lifetime of this guard.
            unsafe {
                std::env::set_var("ACCORD_HOME", &home);
            }
            Self {
                _lock: lock,
                prev_home,
                root,
                home,
                models_dir,
            }
        }
    }

    impl Drop for ModelHomeGuard {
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

    fn write_gguf_str(out: &mut Vec<u8>, bytes: &[u8]) {
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
    }

    fn write_tiny_complete_gguf(path: &Path, arch: &str, n_layers: usize) {
        let mut tensors: Vec<(String, Vec<u8>)> = vec![
            ("token_embd.weight".into(), vec![1u8; 128]),
            ("output_norm.weight".into(), vec![2u8; 128]),
        ];
        for l in 0..n_layers {
            tensors.push((format!("blk.{l}.attn_q.weight"), vec![(l + 3) as u8; 128]));
            tensors.push((format!("blk.{l}.ffn_gate_exps.weight"), vec![(l + 33) as u8; 128]));
        }

        let block_key = format!("{arch}.block_count");
        let emb_key = format!("{arch}.embedding_length");
        let kvs: Vec<(&str, Option<&str>, Option<u32>)> = vec![
            ("general.architecture", Some(arch), None),
            (&block_key, None, Some(n_layers as u32)),
            (&emb_key, None, Some(64)),
        ];

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());

        for (k, s_val, u_val) in &kvs {
            write_gguf_str(&mut out, k.as_bytes());
            if let Some(s) = s_val {
                out.extend_from_slice(&8u32.to_le_bytes());
                write_gguf_str(&mut out, s.as_bytes());
            } else if let Some(u) = u_val {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&u.to_le_bytes());
            }
        }

        let alignment = 32u64;
        let mut cur = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (_, payload) in &tensors {
            offsets.push(cur);
            cur += align_up(payload.len() as u64, alignment).unwrap();
        }

        for ((name, _), &off) in tensors.iter().zip(&offsets) {
            write_gguf_str(&mut out, name.as_bytes());
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&32u64.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&off.to_le_bytes());
        }

        let data_base = align_up(out.len() as u64, alignment).unwrap() as usize;
        out.resize(data_base, 0);
        for ((_, payload), &off) in tensors.iter().zip(&offsets) {
            let start = data_base + off as usize;
            let end = start + payload.len();
            if out.len() < end {
                out.resize(end, 0);
            }
            out[start..end].copy_from_slice(payload);
            let padded =
                data_base + (off + align_up(payload.len() as u64, alignment).unwrap()) as usize;
            if out.len() < padded {
                out.resize(padded, 0);
            }
        }
        fs::write(path, out).unwrap();
    }

    #[test]
    fn model_add_rejects_invalid_alias_non_gguf_missing_aux_and_partial_slice() {
        let g = ModelHomeGuard::new("reject");
        let valid_model = g.models_dir.join("complete.gguf");
        write_tiny_complete_gguf(&valid_model, "qwen3moe", 2);

        for bad in ["", " ", "bad alias", "../evil", "a/b", "bad:id", &"x".repeat(65)] {
            assert!(
                add_model_entry(&ModelAddArgs {
                    alias: bad.into(),
                    path: valid_model.clone(),
                    draft: None,
                    mmproj: None,
                    set_default: false,
                    force: false,
                    json: false,
                })
                .is_err(),
                "alias {bad:?} must be rejected"
            );
            assert!(remove_model_entry(bad).is_err());
            assert!(set_default_model_entry(bad).is_err());
        }

        assert!(
            add_model_entry(&ModelAddArgs {
                alias: "missing".into(),
                path: g.models_dir.join("missing.gguf"),
                draft: None,
                mmproj: None,
                set_default: false,
                force: false,
                json: false,
            })
            .is_err()
        );
        assert!(
            add_model_entry(&ModelAddArgs {
                alias: "isdir".into(),
                path: g.models_dir.clone(),
                draft: None,
                mmproj: None,
                set_default: false,
                force: false,
                json: false,
            })
            .is_err()
        );

        let corrupt = g.models_dir.join("not_a_model.gguf");
        fs::write(&corrupt, b"plain text pretending to be gguf").unwrap();
        assert!(
            add_model_entry(&ModelAddArgs {
                alias: "corrupt".into(),
                path: corrupt,
                draft: None,
                mmproj: None,
                set_default: false,
                force: false,
                json: false,
            })
            .is_err()
        );

        let (_, shards) = inspect_model(&valid_model).unwrap();
        let partial = g.models_dir.join("stage_slice.gguf");
        slice_stage_gguf_with_opts(
            &shards,
            1,
            2,
            SliceRole::Stage,
            &partial,
            SliceOptions {
                overwrite: true,
                verify_output_sha256: false,
            },
        )
        .unwrap();
        let err_partial = add_model_entry(&ModelAddArgs {
            alias: "partial".into(),
            path: partial,
            draft: None,
            mmproj: None,
            set_default: false,
            force: false,
            json: false,
        })
        .unwrap_err()
        .to_string();
        assert!(err_partial.contains("partial stage slice"), "got: {err_partial}");

        assert!(
            add_model_entry(&ModelAddArgs {
                alias: "bad_draft".into(),
                path: valid_model.clone(),
                draft: Some(g.models_dir.join("missing_draft.gguf")),
                mmproj: None,
                set_default: false,
                force: false,
                json: false,
            })
            .is_err()
        );
        assert!(
            add_model_entry(&ModelAddArgs {
                alias: "bad_mmproj".into(),
                path: valid_model,
                draft: None,
                mmproj: Some(g.models_dir.join("missing_mmproj.gguf")),
                set_default: false,
                force: false,
                json: false,
            })
            .is_err()
        );

        assert!(!g.home.join("local.toml").exists());
    }

    #[test]
    fn model_add_duplicate_force_default_rm_and_json_roundtrip() {
        let g = ModelHomeGuard::new("crud");
        let m1 = g.models_dir.join("qwen_main.gguf");
        let m2 = g.models_dir.join("glm_alt.gguf");
        let draft = g.models_dir.join("draft.gguf");
        let mmproj = g.models_dir.join("mmproj.gguf");
        write_tiny_complete_gguf(&m1, "qwen3moe", 4);
        write_tiny_complete_gguf(&m2, "glm4moe", 6);
        fs::write(&draft, b"draft-placeholder").unwrap();
        fs::write(&mmproj, b"mmproj-placeholder").unwrap();

        let r1 = add_model_entry(&ModelAddArgs {
            alias: "qwen".into(),
            path: m1.clone(),
            draft: Some(draft.clone()),
            mmproj: Some(mmproj.clone()),
            set_default: false,
            force: false,
            json: true,
        })
        .unwrap();
        assert_eq!(r1.action, "add");
        assert_eq!(r1.alias, "qwen");
        assert_eq!(r1.architecture, "qwen3moe");
        assert_eq!(r1.layers, 4);
        assert_eq!(r1.shards, 1);
        assert!(r1.is_default);
        assert!(!r1.overwritten);
        assert!(r1.draft.is_some());
        assert!(r1.mmproj.is_some());
        assert!(!r1.path.starts_with(r"\\?\"));

        let r1_json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string_pretty(&r1).unwrap()).unwrap();
        assert_eq!(r1_json["alias"], "qwen");
        assert_eq!(r1_json["is_default"], true);
        assert_eq!(r1_json["layers"], 4);

        let dup_err = add_model_entry(&ModelAddArgs {
            alias: "qwen".into(),
            path: m2.clone(),
            draft: None,
            mmproj: None,
            set_default: false,
            force: false,
            json: false,
        })
        .unwrap_err()
        .to_string();
        assert!(dup_err.contains("--force"), "got: {dup_err}");

        let r2 = add_model_entry(&ModelAddArgs {
            alias: "glm".into(),
            path: m2.clone(),
            draft: None,
            mmproj: None,
            set_default: false,
            force: false,
            json: false,
        })
        .unwrap();
        assert!(!r2.is_default);
        assert_eq!(r2.architecture, "glm4moe");
        assert_eq!(r2.layers, 6);
        let cfg_after_2 = load_local_config().unwrap();
        assert_eq!(cfg_after_2.default_model.as_deref(), Some("qwen"));
        assert_eq!(cfg_after_2.models.len(), 2);

        let r_ov = add_model_entry(&ModelAddArgs {
            alias: "qwen".into(),
            path: m2.clone(),
            draft: None,
            mmproj: None,
            set_default: false,
            force: true,
            json: false,
        })
        .unwrap();
        assert!(r_ov.overwritten);
        assert!(r_ov.is_default);
        assert!(r_ov.draft.is_none());
        assert_eq!(r_ov.architecture, "glm4moe");

        assert!(set_default_model_entry("nonexistent").is_err());
        let def_rep = set_default_model_entry("glm").unwrap();
        assert_eq!(def_rep.alias, "glm");
        assert_eq!(def_rep.previous_default.as_deref(), Some("qwen"));
        let def_json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string_pretty(&def_rep).unwrap()).unwrap();
        assert_eq!(def_json["action"], "default");
        assert_eq!(def_json["alias"], "glm");
        assert_eq!(load_local_config().unwrap().default_model.as_deref(), Some("glm"));

        let rm_non_def = remove_model_entry("qwen").unwrap();
        assert!(!rm_non_def.cleared_default);
        assert_eq!(load_local_config().unwrap().default_model.as_deref(), Some("glm"));
        assert!(m1.is_file(), "model rm must never delete weight files on disk");
        assert!(m2.is_file(), "model rm must never delete weight files on disk");

        let rm_def = remove_model_entry("glm").unwrap();
        assert!(rm_def.cleared_default);
        let rm_json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string_pretty(&rm_def).unwrap()).unwrap();
        assert_eq!(rm_json["action"], "rm");
        assert_eq!(rm_json["cleared_default"], true);
        let cfg_empty = load_local_config().unwrap();
        assert!(cfg_empty.default_model.is_none());
        assert!(cfg_empty.models.is_empty());

        assert!(remove_model_entry("glm").is_err());

        run_model_add(ModelAddArgs {
            alias: "fresh".into(),
            path: m1.clone(),
            draft: None,
            mmproj: None,
            set_default: true,
            force: false,
            json: true,
        })
        .unwrap();
        run_model_default("fresh", true).unwrap();
        run_model_rm("fresh", true).unwrap();
        assert!(load_local_config().unwrap().models.is_empty());
        // Verify no leftover atomic temp files remain in ACCORD_HOME.
        let leftover_tmps: Vec<_> = fs::read_dir(&g.home)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".local.toml.tmp."))
            .collect();
        assert!(leftover_tmps.is_empty(), "leftover tmp files: {leftover_tmps:?}");
    }

    #[test]
    fn cluster_precedence_warning_detects_shadowed_alias_and_default_model() {
        let with_models = ClusterConfig::parse_accord_toml(
            r#"
            [cluster]
            host = "host_pc"
            leader = "host_pc.gpu1"
            default_model = "qwen"

            [models.qwen]
            path = "/models/qwen.gguf"

            [islands.host_pc]
            address = "192.0.2.10:30550"
            [islands.host_pc.units]
            gpu1_vram = { use = true, budget = "14GiB" }
            "#,
        )
        .unwrap()
        .validate()
        .unwrap();
        let cfg_path = Path::new("/tmp/accord/cluster.toml");

        let alias_warn = format_cluster_precedence_warning(
            cfg_path,
            &with_models,
            ClusterPrecedenceCheck::Alias("qwen"),
        )
        .expect("expected warning for shadowed alias");
        assert_eq!(
            alias_warn,
            "warning: [models.qwen] is also defined in /tmp/accord/cluster.toml; cluster.toml takes precedence over local.toml"
        );
        assert!(
            format_cluster_precedence_warning(
                cfg_path,
                &with_models,
                ClusterPrecedenceCheck::Alias("other"),
            )
            .is_none()
        );

        let default_warn = format_cluster_precedence_warning(
            cfg_path,
            &with_models,
            ClusterPrecedenceCheck::DefaultModel,
        )
        .expect("expected warning for shadowed default_model");
        assert_eq!(
            default_warn,
            "warning: default_model is also set in /tmp/accord/cluster.toml; cluster.toml takes precedence over local.toml"
        );

        let without_models = ClusterConfig::parse_accord_toml(
            r#"
            [cluster]
            host = "host_pc"
            leader = "host_pc.gpu1"

            [islands.host_pc]
            address = "192.0.2.10:30550"
            [islands.host_pc.units]
            gpu1_vram = { use = true, budget = "14GiB" }
            "#,
        )
        .unwrap()
        .validate()
        .unwrap();
        assert!(
            format_cluster_precedence_warning(
                cfg_path,
                &without_models,
                ClusterPrecedenceCheck::Alias("qwen"),
            )
            .is_none()
        );
        assert!(
            format_cluster_precedence_warning(
                cfg_path,
                &without_models,
                ClusterPrecedenceCheck::DefaultModel,
            )
            .is_none()
        );

        let seq = MODEL_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "accord_model_precedence_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let missing = dir.join("missing.toml");
        assert!(
            cluster_precedence_warning_for_path(&missing, ClusterPrecedenceCheck::Alias("qwen"))
                .is_none()
        );
        let invalid = dir.join("invalid.toml");
        fs::write(&invalid, "this is not valid toml [[[").unwrap();
        assert!(
            cluster_precedence_warning_for_path(&invalid, ClusterPrecedenceCheck::DefaultModel)
                .is_none()
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
