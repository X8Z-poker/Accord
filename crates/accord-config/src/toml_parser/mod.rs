//! Strict zero-dependency TOML subset parser for Accord v0.1 `.accord` / `.toml` files.
//!
//! Inputs: UTF-8 TOML-subset document strings for cluster configs and `local.toml`.
//! Outputs: raw unvalidated [`ClusterConfig`] or [`LocalConfig`] structs.
//! Invariants: rejects duplicate sections, duplicate keys, unknown sections, array-of-tables
//! `[[...]]`, and legacy `[nodes]` sections with a migration error; preserves exact line
//! numbers in error context across multiline arrays and inline tables.

mod decode;
mod lexer;

use crate::schema::{ClusterConfig, LocalConfig, is_valid_ident};
use anyhow::{Context, bail, ensure};
use decode::apply_section_kv;
use lexer::{has_unclosed_delimiters, parse_key, parse_value, split_key_value, strip_comment};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Section {
    Root,
    Cluster,
    Local,
    LocalTune,
    Gateway,
    Model(String),
    Island(String),
    IslandUnits(String),
    IslandTune(String),
    Group(String),
}

pub fn parse_accord_toml(src: &str) -> anyhow::Result<ClusterConfig> {
    parse_accord_toml_inner(src)
}

/// Parse `<ACCORD_HOME>/local.toml` (`[local]`, `[local.tune]`, `[models.<name>]`, optional `[cluster]`).
pub fn parse_local_toml(src: &str) -> anyhow::Result<LocalConfig> {
    let parsed = parse_accord_toml_inner(src)?;
    ensure!(
        parsed.islands.is_empty() && parsed.groups.is_empty(),
        "local.toml must only contain [local], [local.tune], [models.<name>], and optional default_model"
    );
    Ok(LocalConfig {
        local: parsed.local,
        default_model: parsed.cluster.default_model,
        models: parsed.models,
    })
}

fn parse_accord_toml_inner(src: &str) -> anyhow::Result<ClusterConfig> {
    let src = src.strip_prefix('\u{feff}').unwrap_or(src);
    let mut cfg = ClusterConfig::default();
    let mut section = Section::Root;
    let mut seen_sections: BTreeSet<String> = BTreeSet::new();
    let mut seen_keys: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    let lines: Vec<&str> = src.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let line_no = i + 1;
        let stripped = strip_comment(lines[i])?.trim();
        if stripped.is_empty() {
            i += 1;
            continue;
        }

        // Accumulate multiline arrays `[ ... ]` or inline tables `{ ... }` if unclosed on one line.
        let mut stmt = stripped.to_string();
        while has_unclosed_delimiters(&stmt)? {
            i += 1;
            ensure!(
                i < lines.len(),
                "line {line_no}: unterminated array or inline table"
            );
            let cont = strip_comment(lines[i])?.trim();
            if !cont.is_empty() {
                stmt.push(' ');
                stmt.push_str(cont);
            }
        }

        if stmt.starts_with('[') {
            ensure!(
                !stmt.starts_with("[["),
                "line {line_no}: array-of-tables syntax `[[...]]` is not supported"
            );
            let sec_raw = stmt
                .strip_prefix('[')
                .and_then(|s| s.strip_suffix(']'))
                .with_context(|| format!("line {line_no}: malformed section header {stmt:?}"))?
                .trim();
            let (new_sec, canonical) = parse_section_header(sec_raw, line_no)?;
            ensure!(
                seen_sections.insert(canonical.clone()),
                "line {line_no}: duplicate section [{canonical}]"
            );
            match &new_sec {
                Section::Island(id) | Section::IslandUnits(id) | Section::IslandTune(id) => {
                    cfg.islands.entry(id.clone()).or_default();
                }
                Section::Group(id) => {
                    cfg.groups.entry(id.clone()).or_default();
                }
                Section::Model(id) => {
                    cfg.models.entry(id.clone()).or_default();
                }
                Section::Cluster
                | Section::Local
                | Section::LocalTune
                | Section::Gateway
                | Section::Root => {}
            }
            section = new_sec;
            i += 1;
            continue;
        }

        let (key_raw, val_raw) = split_key_value(&stmt)
            .with_context(|| format!("line {line_no}: expected `key = value`"))?;
        let key = parse_key(key_raw.trim(), line_no)?;
        let sec_label = section_label(&section);
        ensure!(
            section != Section::Root,
            "line {line_no}: key {key:?} must appear inside a section such as [cluster]"
        );
        ensure!(
            seen_keys
                .entry(sec_label.clone())
                .or_default()
                .insert(key.clone()),
            "line {line_no}: duplicate key {key:?} in [{sec_label}]"
        );

        let val = parse_value(val_raw.trim(), line_no)
            .with_context(|| format!("line {line_no} ([{sec_label}]): invalid value for {key:?}"))?;

        apply_section_kv(&mut cfg, &section, &key, val)
            .with_context(|| format!("line {line_no} ([{sec_label}]): key {key:?}"))?;
        i += 1;
    }

    let has_cluster_dm = seen_keys
        .get("cluster")
        .is_some_and(|ks| ks.contains("default_model"));
    let has_local_dm = seen_keys
        .get("local")
        .is_some_and(|ks| ks.contains("default_model"));
    ensure!(
        !(has_cluster_dm && has_local_dm),
        "duplicate default_model: specified in both [cluster] and [local]; define it in only one section"
    );

    Ok(cfg)
}

fn section_label(sec: &Section) -> String {
    match sec {
        Section::Root => String::new(),
        Section::Cluster => "cluster".to_string(),
        Section::Local => "local".to_string(),
        Section::LocalTune => "local.tune".to_string(),
        Section::Gateway => "gateway".to_string(),
        Section::Model(id) => format!("models.{id}"),
        Section::Island(id) => format!("islands.{id}"),
        Section::IslandUnits(id) => format!("islands.{id}.units"),
        Section::IslandTune(id) => format!("islands.{id}.tune"),
        Section::Group(id) => format!("groups.{id}"),
    }
}

fn parse_section_header(raw: &str, line_no: usize) -> anyhow::Result<(Section, String)> {
    let parts: Vec<&str> = raw.split('.').map(str::trim).collect();
    ensure!(
        !parts.is_empty() && parts.iter().all(|p| !p.is_empty()),
        "line {line_no}: empty section header segment in [{raw}]"
    );
    if parts[0] == "nodes" {
        bail!(
            "line {line_no}: legacy [nodes] schema is removed; \
             migrate to [cluster], [islands.<id>], and [islands.<id>.units]"
        );
    }
    match parts.as_slice() {
        ["cluster"] => Ok((Section::Cluster, "cluster".to_string())),
        ["local"] => Ok((Section::Local, "local".to_string())),
        ["local", "tune"] => Ok((Section::LocalTune, "local.tune".to_string())),
        ["gateway"] => Ok((Section::Gateway, "gateway".to_string())),
        ["models", id] => {
            ensure!(is_valid_ident(id), "line {line_no}: invalid model alias {id:?}");
            Ok((Section::Model((*id).to_string()), format!("models.{id}")))
        }
        ["islands", id] => {
            ensure!(is_valid_ident(id), "line {line_no}: invalid island id {id:?}");
            Ok((Section::Island((*id).to_string()), format!("islands.{id}")))
        }
        ["islands", id, "units"] => {
            ensure!(is_valid_ident(id), "line {line_no}: invalid island id {id:?}");
            Ok((
                Section::IslandUnits((*id).to_string()),
                format!("islands.{id}.units"),
            ))
        }
        ["islands", id, "tune"] => {
            ensure!(is_valid_ident(id), "line {line_no}: invalid island id {id:?}");
            Ok((
                Section::IslandTune((*id).to_string()),
                format!("islands.{id}.tune"),
            ))
        }
        ["groups", id] => {
            ensure!(is_valid_ident(id), "line {line_no}: invalid group id {id:?}");
            Ok((Section::Group((*id).to_string()), format!("groups.{id}")))
        }
        _ => bail!("line {line_no}: unknown section [{raw}]"),
    }
}
