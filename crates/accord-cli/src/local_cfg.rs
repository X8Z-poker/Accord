//! Per-machine `<ACCORD_HOME>/local.toml`, `<ACCORD_HOME>/cluster.toml` (and legacy
//! `<ACCORD_HOME>/groups/<group>.toml`) path helpers, and engine-neutral `[local.tune]` /
//! `--tune k=v` -> [`accord_wire::ResourceBox`] mapping.

use crate::keystore::{accord_data_dir, is_safe_ident};
use accord_config::{BudgetSpec, LocalConfig, parse_byte_quantity};
use accord_wire::ResourceBox;
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// `<ACCORD_HOME>/local.toml` — per-machine hardware tuning & model catalog.
pub fn local_config_path() -> Result<PathBuf> {
    Ok(accord_data_dir()?.join("local.toml"))
}

/// `<ACCORD_HOME>/cluster.toml` — primary Host cluster configuration path.
pub fn default_cluster_config_path() -> Result<PathBuf> {
    Ok(accord_data_dir()?.join("cluster.toml"))
}

/// `<ACCORD_HOME>/groups` — legacy directory storing named cluster group configs (`<group>.toml`).
pub fn groups_dir() -> Result<PathBuf> {
    let dir = accord_data_dir()?.join("groups");
    fs::create_dir_all(&dir)
        .with_context(|| format!("failed to create groups directory {}", dir.display()))?;
    Ok(dir)
}

/// `<ACCORD_HOME>/groups/<group>.toml` (legacy per-group config path).
pub fn group_config_path(group: &str) -> Result<PathBuf> {
    let g = group.trim();
    ensure!(
        is_safe_ident(g),
        "invalid group name {group:?} (allowed: ASCII letters, digits, '_', '-')"
    );
    Ok(groups_dir()?.join(format!("{g}.toml")))
}

fn legacy_group_config_path_no_mkdir(group: &str) -> Result<PathBuf> {
    let g = group.trim();
    ensure!(
        is_safe_ident(g),
        "invalid group name {group:?} (allowed: ASCII letters, digits, '_', '-')"
    );
    Ok(accord_data_dir()?.join("groups").join(format!("{g}.toml")))
}

/// Resolve the active cluster config path for `accord up` / `accord doctor` / `accord status`.
///
/// Resolution order:
/// 1. explicit `-c <path>`
/// 2. `<ACCORD_HOME>/cluster.toml` (if it exists)
/// 3. legacy `<ACCORD_HOME>/groups/<group>.toml` (if `group` is `Some(g)` and file exists)
/// 4. legacy `<ACCORD_HOME>/groups/default.toml` (if it exists)
/// 5. `./cluster.toml` (if it exists)
pub fn resolve_cluster_config_path(
    explicit: Option<&Path>,
    group: Option<&str>,
) -> Result<Option<PathBuf>> {
    if let Some(g) = group {
        let trimmed = g.trim();
        ensure!(
            is_safe_ident(trimmed),
            "invalid group name {g:?} (allowed: ASCII letters, digits, '_', '-')"
        );
    }
    if let Some(p) = explicit {
        return Ok(Some(p.to_path_buf()));
    }
    let primary = default_cluster_config_path()?;
    if primary.is_file() {
        return Ok(Some(primary));
    }
    if let Some(g) = group {
        let legacy_grp = legacy_group_config_path_no_mkdir(g)?;
        if legacy_grp.is_file() {
            return Ok(Some(legacy_grp));
        }
    }
    let legacy_def = legacy_group_config_path_no_mkdir("default")?;
    if legacy_def.is_file() {
        return Ok(Some(legacy_def));
    }
    let cwd_toml = PathBuf::from("cluster.toml");
    if cwd_toml.is_file() {
        return Ok(Some(cwd_toml));
    }
    Ok(None)
}

/// Resolve the writable Host cluster config path (`accord link open`, `accord link rm`, `accord group`).
///
/// Resolution order:
/// 1. explicit `-c <path>`
/// 2. `<ACCORD_HOME>/cluster.toml` if it exists
/// 3. legacy `<ACCORD_HOME>/groups/default.toml` if it exists
/// 4. `<ACCORD_HOME>/cluster.toml` (default for new setups).
pub fn resolve_writable_cluster_config_path(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    let primary = default_cluster_config_path()?;
    if primary.is_file() {
        return Ok(primary);
    }
    let legacy_def = legacy_group_config_path_no_mkdir("default")?;
    if legacy_def.is_file() {
        return Ok(legacy_def);
    }
    Ok(primary)
}

/// Load `<ACCORD_HOME>/local.toml` if it exists, otherwise return default (`auto` everywhere).
pub fn load_local_config() -> Result<LocalConfig> {
    let path = local_config_path()?;
    LocalConfig::load_or_default(&path)
}

/// Merge per-machine `<ACCORD_HOME>/local.toml` `[local]` settings over optional
/// `cluster.toml [local]` defaults (`local.toml` non-`auto` values & tune keys win).
pub fn merge_local_sections(
    machine_local: &accord_config::LocalSection,
    cluster_local: Option<&accord_config::LocalSection>,
) -> accord_config::LocalSection {
    let Some(cl) = cluster_local else {
        return machine_local.clone();
    };
    let pick = |m: &str, c: &str| {
        let mt = m.trim();
        if !mt.is_empty() && !mt.eq_ignore_ascii_case("auto") {
            mt.to_string()
        } else {
            let ct = c.trim();
            if !ct.is_empty() {
                ct.to_string()
            } else {
                "auto".to_string()
            }
        }
    };
    let mut tune = cl.tune.clone();
    for (k, v) in &machine_local.tune {
        tune.insert(k.clone(), v.clone());
    }
    let mut engine_args = cl.engine_args.clone();
    engine_args.extend(machine_local.engine_args.iter().cloned());
    let allowed_model_dirs = if !machine_local.allowed_model_dirs.is_empty() {
        machine_local.allowed_model_dirs.clone()
    } else {
        cl.allowed_model_dirs.clone()
    };
    accord_config::LocalSection {
        engine: pick(&machine_local.engine, &cl.engine),
        backend: pick(&machine_local.backend, &cl.backend),
        tune,
        engine_args,
        accept_remote_engine_args: machine_local.accept_remote_engine_args
            && cl.accept_remote_engine_args,
        allowed_model_dirs,
        stage_port: machine_local.stage_port.or(cl.stage_port),
        expert_port: machine_local.expert_port.or(cl.expert_port),
        expert_threads: machine_local.expert_threads.or(cl.expert_threads),
        expert_cache_dir: machine_local
            .expert_cache_dir
            .clone()
            .or_else(|| cl.expert_cache_dir.clone()),
        expert_cache_max_gib: machine_local
            .expert_cache_max_gib
            .or(cl.expert_cache_max_gib),
    }
}

/// Load and validate the resolved cluster config.
/// When `explicit` (`-c <path>`) is provided, missing files or parse/validation errors fail closed.
/// When omitted, returns `Ok(None)` if no default config exists or if fallback loading fails.
pub fn load_optional_cluster_config(
    explicit: Option<&Path>,
    group: Option<&str>,
) -> Result<Option<accord_config::NormalizedCluster>> {
    let Some(path) = resolve_cluster_config_path(explicit, group)? else {
        return Ok(None);
    };
    if explicit.is_some() {
        ensure!(path.is_file(), "cluster config not found: {}", path.display());
        let raw = accord_config::ClusterConfig::load_path(&path)
            .with_context(|| format!("failed to load cluster config {}", path.display()))?;
        return Ok(Some(raw.validate().with_context(|| {
            format!("invalid cluster config {}", path.display())
        })?));
    }
    if !path.is_file() {
        return Ok(None);
    }
    Ok(accord_config::ClusterConfig::load_path(&path)
        .ok()
        .and_then(|c| c.validate().ok()))
}

/// Normalize legacy tune key aliases before map insertion so higher-precedence layers
/// (such as CLI `--tune`) always overwrite lower-precedence aliases regardless of key order.
fn canonical_tune_key(k: &str) -> &str {
    match k {
        "vram_margin_mb" => "vram_reserve_mib",
        "memory_cap" => "ram_budget",
        other => other,
    }
}

/// Parse thread count from a `cpu_cores` spec (`"8"`, `"0-7"`, or `"0,2,4,6"`).
pub(crate) fn parse_threads_from_cpu_cores(spec: &str) -> Option<usize> {
    let s = spec.trim();
    if s.is_empty() {
        return None;
    }
    if let Ok(n) = s.parse::<usize>() {
        return (n > 0).then_some(n);
    }
    let mut count = 0usize;
    for part in s.split(',') {
        let tok = part.trim();
        if tok.is_empty() {
            return None;
        }
        if let Some((a, b)) = tok.split_once('-') {
            let (start, end) = (a.trim().parse::<usize>().ok()?, b.trim().parse::<usize>().ok()?);
            if end < start {
                return None;
            }
            count = count.saturating_add(end - start + 1);
        } else {
            tok.parse::<usize>().ok()?;
            count = count.saturating_add(1);
        }
    }
    (count > 0).then_some(count)
}

/// Merge tune key/value maps for a specific island with strict precedence:
/// `CLI --tune > [islands.<id>.tune] > worker local.toml [local.tune] > cluster [local.tune]`.
pub fn merge_island_tune_overrides(
    cluster_local_tune: &BTreeMap<String, String>,
    worker_local_tune: &BTreeMap<String, String>,
    island_tune: &BTreeMap<String, String>,
    cli_pairs: &[String],
) -> Result<KnownTuneOverrides> {
    let mut merged = BTreeMap::new();
    for layer in [cluster_local_tune, worker_local_tune, island_tune] {
        for (k, v) in layer {
            merged.insert(canonical_tune_key(k.trim()).to_string(), v.clone());
        }
    }
    KnownTuneOverrides::from_map_and_cli(&merged, cli_pairs)
}

/// Render a `LocalConfig` into clean human-editable TOML.
pub fn render_local_toml(cfg: &LocalConfig) -> String {
    let mut out = String::new();
    out.push_str("# Accord per-machine local configuration (<ACCORD_HOME>/local.toml)\n");
    out.push_str("# Omitted fields default to \"auto\".\n\n");
    out.push_str("[local]\n");
    out.push_str(&format!("engine  = {:?}\n", cfg.local.engine));
    out.push_str(&format!("backend = {:?}\n", cfg.local.backend));
    if !cfg.local.accept_remote_engine_args {
        out.push_str("accept_remote_engine_args = false\n");
    }
    if !cfg.local.allowed_model_dirs.is_empty() {
        let dirs: Vec<String> = cfg
            .local
            .allowed_model_dirs
            .iter()
            .map(|d| format!("{d:?}"))
            .collect();
        out.push_str(&format!("allowed_model_dirs = [{}]\n", dirs.join(", ")));
    }
    if let Some(sp) = cfg.local.stage_port {
        out.push_str(&format!("stage_port = {sp}\n"));
    }
    if let Some(ep) = cfg.local.expert_port {
        out.push_str(&format!("expert_port = {ep}\n"));
    }
    if let Some(et) = cfg.local.expert_threads {
        out.push_str(&format!("expert_threads = {et}\n"));
    }
    if let Some(ref dir) = cfg.local.expert_cache_dir {
        out.push_str(&format!("expert_cache_dir = {dir:?}\n"));
    }
    if let Some(max_gib) = cfg.local.expert_cache_max_gib {
        out.push_str(&format!("expert_cache_max_gib = {max_gib}\n"));
    }
    if !cfg.local.engine_args.is_empty() {
        let items: Vec<String> = cfg
            .local
            .engine_args
            .iter()
            .map(|a| format!("{a:?}"))
            .collect();
        out.push_str(&format!("engine_args = [{}]\n", items.join(", ")));
    }
    if let Some(ref dm) = cfg.default_model {
        out.push_str(&format!("default_model = {:?}\n", dm));
    }
    if !cfg.local.tune.is_empty() {
        out.push_str("\n[local.tune]\n");
        for (k, v) in &cfg.local.tune {
            out.push_str(&format!("{k} = {:?}\n", v));
        }
    }
    for (alias, entry) in &cfg.models {
        out.push_str(&format!("\n[models.{alias}]\n"));
        out.push_str(&format!(
            "path = {:?}\n",
            entry.path.to_string_lossy().replace('\\', "/")
        ));
        if let Some(ref d) = entry.draft {
            out.push_str(&format!(
                "draft = {:?}\n",
                d.to_string_lossy().replace('\\', "/")
            ));
        }
        if let Some(ref m) = entry.mmproj {
            out.push_str(&format!(
                "mmproj = {:?}\n",
                m.to_string_lossy().replace('\\', "/")
            ));
        }
    }
    out
}

/// Persist `LocalConfig` atomically to `<ACCORD_HOME>/local.toml`.
pub fn save_local_config(cfg: &LocalConfig) -> Result<PathBuf> {
    cfg.validate()?;
    let path = local_config_path()?;
    let content = render_local_toml(cfg);
    crate::fs_atomic::write_text_atomic(&path, &content)
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(path)
}

/// Validated engine-neutral outer-box overrides mapped from `[local.tune]` and `--tune key=value`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KnownTuneOverrides {
    pub vram_budget_bytes: Option<u64>,
    pub vram_reserve_mib: Option<u64>,
    pub ram_budget_bytes: Option<u64>,
    pub ram_keep_mib: Option<u64>,
    pub spill_budget_bytes: Option<u64>,
    pub cpu_cores: Option<String>,
    pub max_chunk: Option<u32>,
    pub max_window: Option<u32>,
    pub threads: Option<usize>,
    pub io_timeout_secs: Option<u32>,
    pub output_owner: Option<crate::cli_args::OutputOwnerMode>,
}

const KNOWN_TUNE_KEYS: &str =
    "max_chunk, max_window, vram_reserve_mib (or vram_margin_mb), vram_budget, ram_budget (or memory_cap), ram_keep_mib, spill_budget, cpu_cores, threads, io_timeout_secs, output_owner";

fn parse_bytes_value(key: &str, v: &str) -> Result<u64> {
    let bytes = if let Ok(b) = v.parse::<u64>() {
        b
    } else {
        parse_byte_quantity(v).with_context(|| {
            format!("invalid tune `{key}={v}` (expected byte size like \"12GiB\" or \"0\")")
        })?
    };
    let _ = BudgetSpec::Bytes(bytes);
    Ok(bytes)
}

impl KnownTuneOverrides {
    /// Convert these overrides into an engine-neutral [`ResourceBox`].
    pub fn to_resource_box(&self) -> ResourceBox {
        ResourceBox {
            vram_budget_bytes: self.vram_budget_bytes,
            vram_reserve_mib: self.vram_reserve_mib,
            ram_budget_bytes: self.ram_budget_bytes,
            ram_keep_mib: self.ram_keep_mib,
            spill_budget_bytes: self.spill_budget_bytes,
            cpu_cores: self.cpu_cores.clone().or_else(|| self.threads.map(|t| t.to_string())),
            max_chunk: self.max_chunk,
            max_window: self.max_window,
        }
    }

    /// Parse a map of `key -> string value` (from `[local.tune]`) and merge CLI `--tune k=v` pairs.
    pub fn from_map_and_cli(
        base: &BTreeMap<String, String>,
        cli_pairs: &[String],
    ) -> Result<Self> {
        let mut merged = BTreeMap::new();
        for (k, v) in base {
            merged.insert(canonical_tune_key(k.trim()).to_string(), v.clone());
        }
        for raw in cli_pairs {
            let Some((k, v)) = raw.split_once('=') else {
                bail!("invalid --tune {raw:?}; expected `key=value` (supported keys: {KNOWN_TUNE_KEYS})");
            };
            let k = k.trim();
            let v = v.trim();
            ensure!(!k.is_empty() && !v.is_empty(), "empty key or value in --tune {raw:?}");
            merged.insert(canonical_tune_key(k).to_string(), v.to_string());
        }
        Self::from_map(&merged)
    }

    pub fn from_map(map: &BTreeMap<String, String>) -> Result<Self> {
        let mut out = Self::default();
        for (k, v) in map {
            match k.as_str() {
                "max_chunk" => {
                    let n: u32 = v
                        .parse()
                        .with_context(|| format!("invalid tune `max_chunk={v}` (expected u32 > 0)"))?;
                    ensure!(n > 0, "tune `max_chunk` must be > 0");
                    out.max_chunk = Some(n);
                }
                "max_window" => {
                    let n: u32 = v
                        .parse()
                        .with_context(|| format!("invalid tune `max_window={v}` (expected u32 > 0)"))?;
                    ensure!(n > 0, "tune `max_window` must be > 0");
                    out.max_window = Some(n);
                }
                "vram_reserve_mib" | "vram_margin_mb" => {
                    let n: u64 = v
                        .parse()
                        .with_context(|| format!("invalid tune `{k}={v}` (expected u64 MiB)"))?;
                    out.vram_reserve_mib = Some(n);
                }
                "vram_budget" => {
                    out.vram_budget_bytes = Some(parse_bytes_value(k, v)?);
                }
                "ram_budget" | "memory_cap" => {
                    out.ram_budget_bytes = Some(parse_bytes_value(k, v)?);
                }
                "ram_keep_mib" => {
                    let n: u64 = v
                        .parse()
                        .with_context(|| format!("invalid tune `ram_keep_mib={v}` (expected u64 MiB)"))?;
                    out.ram_keep_mib = Some(n);
                }
                "spill_budget" => {
                    out.spill_budget_bytes = Some(parse_bytes_value(k, v)?);
                }
                "cpu_cores" => {
                    let trimmed = v.trim();
                    ensure!(!trimmed.is_empty(), "tune `cpu_cores` must not be empty");
                    ensure!(
                        !trimmed.chars().any(char::is_control),
                        "tune `cpu_cores` must not contain control characters"
                    );
                    out.cpu_cores = Some(trimmed.to_string());
                }
                "threads" => {
                    let n: usize = v
                        .parse()
                        .with_context(|| format!("invalid tune `threads={v}` (expected usize > 0)"))?;
                    ensure!(n > 0, "tune `threads` must be > 0");
                    out.threads = Some(n);
                }
                "io_timeout_secs" => {
                    let n: u32 = v.parse().with_context(|| {
                        format!("invalid tune `io_timeout_secs={v}` (expected u32 > 0)")
                    })?;
                    ensure!(n > 0, "tune `io_timeout_secs` must be > 0");
                    out.io_timeout_secs = Some(n);
                }
                "output_owner" => {
                    out.output_owner = Some(crate::cli_args::parse_output_owner_mode(v)?);
                }
                legacy @ ("adapt_every"
                | "adapt_swaps"
                | "dflash_block"
                | "dflash_min_block"
                | "tuning_profile") => {
                    let flag = format!("--{}", legacy.replace('_', "-"));
                    bail!(
                        "engine-specific tune key {legacy:?} is no longer managed by Accord core; \
                         pass it directly via `-- {flag} {v}` or `engine_args = [{flag:?}, {v:?}]`"
                    );
                }
                other => bail!(
                    "unknown tune key {other:?} (supported keys: {KNOWN_TUNE_KEYS}; \
                     for engine-specific flags use `-- <args...>` or `engine_args = [...]`)"
                ),
            }
        }
        Ok(out)
    }

    /// Worker-local hardware-dependent keys override Host-provided fallback values.
    #[cfg(test)]
    pub fn apply_worker_local_over_host(worker_local: &Self, host_fallback: &Self) -> Self {
        Self {
            vram_budget_bytes: worker_local.vram_budget_bytes.or(host_fallback.vram_budget_bytes),
            vram_reserve_mib: worker_local.vram_reserve_mib.or(host_fallback.vram_reserve_mib),
            ram_budget_bytes: worker_local.ram_budget_bytes.or(host_fallback.ram_budget_bytes),
            ram_keep_mib: worker_local.ram_keep_mib.or(host_fallback.ram_keep_mib),
            spill_budget_bytes: worker_local.spill_budget_bytes.or(host_fallback.spill_budget_bytes),
            cpu_cores: worker_local
                .cpu_cores
                .clone()
                .or_else(|| host_fallback.cpu_cores.clone()),
            max_chunk: worker_local.max_chunk.or(host_fallback.max_chunk),
            max_window: host_fallback.max_window.or(worker_local.max_window),
            threads: worker_local.threads.or(host_fallback.threads),
            io_timeout_secs: worker_local.io_timeout_secs.or(host_fallback.io_timeout_secs),
            output_owner: host_fallback.output_owner.or(worker_local.output_owner),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_tune_overrides_parses_valid_keys_and_rejects_unknown() {
        let mut base = BTreeMap::new();
        base.insert("max_chunk".into(), "256".into());
        base.insert("vram_margin_mb".into(), "1536".into());
        base.insert("cpu_cores".into(), "0-7".into());
        let parsed = KnownTuneOverrides::from_map_and_cli(
            &base,
            &[
                "max_chunk=512".into(),
                "memory_cap=10GiB".into(),
                "output_owner=head".into(),
            ],
        )
        .unwrap();
        assert_eq!(parsed.max_chunk, Some(512));
        assert_eq!(parsed.vram_reserve_mib, Some(1536));
        assert_eq!(parsed.ram_budget_bytes, Some(10 * 1024 * 1024 * 1024));
        assert_eq!(parsed.cpu_cores.as_deref(), Some("0-7"));
        assert_eq!(parsed.output_owner, Some(crate::cli_args::OutputOwnerMode::Head));

        let legacy_err = KnownTuneOverrides::from_map_and_cli(&base, &["adapt_every=64".into()])
            .unwrap_err()
            .to_string();
        assert!(legacy_err.contains("--adapt-every"), "got: {legacy_err}");
        assert!(legacy_err.contains("engine_args"), "got: {legacy_err}");

        let err = KnownTuneOverrides::from_map_and_cli(&base, &["bogus=1".into()])
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown tune key"), "got: {err}");
    }

    #[test]
    fn worker_local_hardware_keys_override_host_fallback() {
        let host = KnownTuneOverrides {
            max_chunk: Some(1024),
            vram_reserve_mib: Some(1536),
            max_window: Some(8),
            ..Default::default()
        };
        let worker = KnownTuneOverrides {
            max_chunk: Some(256),
            vram_reserve_mib: Some(512),
            cpu_cores: Some("8".into()),
            ..Default::default()
        };
        let eff = KnownTuneOverrides::apply_worker_local_over_host(&worker, &host);
        assert_eq!(eff.max_chunk, Some(256));
        assert_eq!(eff.vram_reserve_mib, Some(512));
        assert_eq!(eff.max_window, Some(8));
        assert_eq!(eff.cpu_cores.as_deref(), Some("8"));
    }

    #[test]
    fn merge_local_sections_applies_cluster_fallback_and_lets_local_toml_win() {
        let cluster_local = accord_config::LocalSection {
            engine: "accord-engine-strata".into(),
            backend: "vulkan".into(),
            tune: BTreeMap::from([
                ("max_chunk".into(), "256".into()),
                ("memory_cap".into(), "12GiB".into()),
            ]),
            engine_args: vec!["--cluster-flag".into()],
            stage_port: Some(30561),
            expert_threads: Some(4),
            expert_cache_dir: Some("/cluster/cache".into()),
            expert_cache_max_gib: Some(8.0),
            ..Default::default()
        };
        let machine_default = accord_config::LocalSection::default();
        let merged_default = merge_local_sections(&machine_default, Some(&cluster_local));
        assert_eq!(merged_default.engine, "accord-engine-strata");
        assert_eq!(merged_default.backend, "vulkan");
        assert_eq!(merged_default.stage_port, Some(30561));
        assert_eq!(merged_default.expert_threads, Some(4));
        assert_eq!(
            merged_default.expert_cache_dir.as_deref(),
            Some("/cluster/cache")
        );
        assert_eq!(merged_default.expert_cache_max_gib, Some(8.0));
        assert_eq!(merged_default.tune.get("memory_cap").map(String::as_str), Some("12GiB"));
        assert_eq!(merged_default.engine_args, vec!["--cluster-flag"]);

        let machine_custom = accord_config::LocalSection {
            engine: "auto".into(),
            backend: "cuda".into(),
            tune: BTreeMap::from([("memory_cap".into(), "10GiB".into())]),
            engine_args: vec!["--local-flag".into()],
            stage_port: Some(30571),
            expert_threads: Some(8),
            expert_cache_dir: Some("/local/cache".into()),
            expert_cache_max_gib: Some(16.5),
            ..Default::default()
        };
        let merged = merge_local_sections(&machine_custom, Some(&cluster_local));
        assert_eq!(merged.engine, "accord-engine-strata");
        assert_eq!(merged.backend, "cuda");
        assert_eq!(merged.stage_port, Some(30571));
        assert_eq!(merged.expert_threads, Some(8));
        assert_eq!(merged.expert_cache_dir.as_deref(), Some("/local/cache"));
        assert_eq!(merged.expert_cache_max_gib, Some(16.5));
        assert_eq!(merged.tune.get("max_chunk").map(String::as_str), Some("256"));
        assert_eq!(merged.tune.get("memory_cap").map(String::as_str), Some("10GiB"));
        assert_eq!(merged.engine_args, vec!["--cluster-flag", "--local-flag"]);
    }

    #[test]
    fn island_tune_merge_precedence() {
        let cluster_tune = BTreeMap::from([
            ("max_chunk".into(), "128".into()),
            ("vram_margin_mb".into(), "512".into()),
            ("ram_keep_mib".into(), "4096".into()),
        ]);
        let worker_tune = BTreeMap::from([
            ("max_chunk".into(), "256".into()),
            ("vram_margin_mb".into(), "1024".into()),
        ]);
        let island_tune = BTreeMap::from([("max_chunk".into(), "512".into())]);
        let cli_pairs = vec!["vram_margin_mb=2048".to_string()];

        let eff = merge_island_tune_overrides(&cluster_tune, &worker_tune, &island_tune, &cli_pairs)
            .unwrap();
        assert_eq!(eff.max_chunk, Some(512));
        assert_eq!(eff.vram_reserve_mib, Some(2048));
        assert_eq!(eff.ram_keep_mib, Some(4096));

        let eff_cli = merge_island_tune_overrides(
            &cluster_tune,
            &worker_tune,
            &island_tune,
            &["max_chunk=1024".into()],
        )
        .unwrap();
        assert_eq!(eff_cli.max_chunk, Some(1024));
    }

    #[test]
    fn alias_tune_keys_normalize_before_merge_so_cli_and_higher_layers_win() {
        // Lexicographically `"vram_margin_mb" < "vram_reserve_mib"` and `"memory_cap" < "ram_budget"`.
        // CLI alias must override base canonical key, and CLI canonical key must override base alias.
        let base_canon = BTreeMap::from([
            ("vram_reserve_mib".into(), "2048".into()),
            ("ram_budget".into(), "16GiB".into()),
        ]);
        let cli_alias = KnownTuneOverrides::from_map_and_cli(
            &base_canon,
            &["vram_margin_mb=512".into(), "memory_cap=8GiB".into()],
        )
        .unwrap();
        assert_eq!(cli_alias.vram_reserve_mib, Some(512));
        assert_eq!(cli_alias.ram_budget_bytes, Some(8 * 1024 * 1024 * 1024));

        let base_alias = BTreeMap::from([
            ("vram_margin_mb".into(), "2048".into()),
            ("memory_cap".into(), "16GiB".into()),
        ]);
        let cli_canon = KnownTuneOverrides::from_map_and_cli(
            &base_alias,
            &["vram_reserve_mib=768".into(), "ram_budget=12GiB".into()],
        )
        .unwrap();
        assert_eq!(cli_canon.vram_reserve_mib, Some(768));
        assert_eq!(cli_canon.ram_budget_bytes, Some(12 * 1024 * 1024 * 1024));

        // Island-layer alias must also overwrite lower-layer canonical keys.
        let eff = merge_island_tune_overrides(
            &base_canon,
            &BTreeMap::new(),
            &BTreeMap::from([
                ("vram_margin_mb".into(), "1024".into()),
                ("memory_cap".into(), "10GiB".into()),
            ]),
            &[],
        )
        .unwrap();
        assert_eq!(eff.vram_reserve_mib, Some(1024));
        assert_eq!(eff.ram_budget_bytes, Some(10 * 1024 * 1024 * 1024));
    }

    #[test]
    fn parse_threads_from_cpu_cores_handles_counts_ranges_and_lists() {
        assert_eq!(parse_threads_from_cpu_cores("8"), Some(8));
        assert_eq!(parse_threads_from_cpu_cores("0-7"), Some(8));
        assert_eq!(parse_threads_from_cpu_cores("0,2,4,6"), Some(4));
        assert_eq!(parse_threads_from_cpu_cores("0-3,8,10-11"), Some(7));
        assert_eq!(parse_threads_from_cpu_cores("0"), None);
        assert_eq!(parse_threads_from_cpu_cores("7-3"), None);
        assert_eq!(parse_threads_from_cpu_cores(""), None);
    }

    #[test]
    fn load_optional_cluster_config_fails_closed_for_explicit_missing_or_invalid() {
        let dir = std::env::temp_dir().join(format!(
            "accord_opt_cfg_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let missing = dir.join("does_not_exist.toml");
        assert!(load_optional_cluster_config(Some(&missing), None).is_err());

        let broken = dir.join("broken.toml");
        fs::write(&broken, "[cluster\nhost = \"unterminated\n").unwrap();
        assert!(load_optional_cluster_config(Some(&broken), None).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_cluster_config_prefers_primary_cluster_toml_with_legacy_fallback() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!(
            "accord_local_cfg_res_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &dir) };

        let primary = default_cluster_config_path().unwrap();
        assert_eq!(primary, dir.join("cluster.toml"));

        // 1. Fresh setup: writable resolves to `<ACCORD_HOME>/cluster.toml`.
        assert_eq!(resolve_writable_cluster_config_path(None).unwrap(), primary);

        // 2. Invalid group name is rejected (path traversal protection).
        assert!(resolve_cluster_config_path(None, Some("../escape")).is_err());

        // 3. Legacy `groups/default.toml` & `groups/work.toml` fallback when `cluster.toml` absent.
        let legacy_def = group_config_path("default").unwrap();
        let legacy_work = group_config_path("work").unwrap();
        fs::write(&legacy_def, "# default").unwrap();
        fs::write(&legacy_work, "# work").unwrap();
        assert_eq!(
            resolve_cluster_config_path(None, Some("work")).unwrap(),
            Some(legacy_work.clone())
        );
        assert_eq!(
            resolve_cluster_config_path(None, None).unwrap(),
            Some(legacy_def.clone())
        );
        assert_eq!(
            resolve_writable_cluster_config_path(None).unwrap(),
            legacy_def
        );

        // 4. Primary `<ACCORD_HOME>/cluster.toml` wins over legacy `groups/*.toml`.
        fs::write(&primary, "# primary").unwrap();
        assert_eq!(
            resolve_cluster_config_path(None, Some("work")).unwrap(),
            Some(primary.clone())
        );
        assert_eq!(
            resolve_writable_cluster_config_path(None).unwrap(),
            primary
        );

        // 5. Explicit `-c` always wins.
        let explicit = dir.join("custom.toml");
        assert_eq!(
            resolve_cluster_config_path(Some(&explicit), Some("work")).unwrap(),
            Some(explicit.clone())
        );
        assert_eq!(
            resolve_writable_cluster_config_path(Some(&explicit)).unwrap(),
            explicit
        );

        match prev_home {
            Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
            None => unsafe { std::env::remove_var("ACCORD_HOME") },
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_local_config_writes_and_overwrites_atomically_without_temp_files() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!(
            "accord_local_cfg_atomic_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &dir) };

        let mut cfg = LocalConfig::default();
        cfg.local.backend = "cpu".into();
        let path1 = save_local_config(&cfg).unwrap();
        assert_eq!(path1, dir.join("local.toml"));
        assert_eq!(load_local_config().unwrap().local.backend, "cpu");

        cfg.local.backend = "vulkan".into();
        cfg.default_model = Some("m1".into());
        let path2 = save_local_config(&cfg).unwrap();
        assert_eq!(path2, path1);
        let loaded = load_local_config().unwrap();
        assert_eq!(loaded.local.backend, "vulkan");
        assert_eq!(loaded.default_model.as_deref(), Some("m1"));

        let entries: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["local.toml".to_string()]);

        match prev_home {
            Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
            None => unsafe { std::env::remove_var("ACCORD_HOME") },
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn render_local_toml_round_trips_all_local_section_fields() {
        let mut cfg = LocalConfig::default();
        cfg.local.engine = "accord-engine-example".into();
        cfg.local.backend = "vulkan".into();
        cfg.local.accept_remote_engine_args = false;
        cfg.local.stage_port = Some(30561);
        cfg.local.expert_port = Some(30562);
        cfg.local.expert_threads = Some(6);
        cfg.local.expert_cache_dir = Some("/var/cache/accord-ep".into());
        cfg.local.expert_cache_max_gib = Some(12.5);
        cfg.local.allowed_model_dirs = vec!["/models".into(), "/srv/gguf".into()];
        cfg.local.engine_args = vec!["--threads".into(), "8".into()];
        cfg.local.tune.insert("max_chunk".into(), "512".into());
        cfg.local.tune.insert("ram_keep_mib".into(), "4096".into());
        cfg.default_model = Some("demo".into());
        cfg.models.insert(
            "demo".into(),
            accord_config::ModelEntry {
                path: PathBuf::from("/models/demo.gguf"),
                draft: Some(PathBuf::from("/models/draft.gguf")),
                mmproj: Some(PathBuf::from("/models/mmproj.gguf")),
            },
        );

        let rendered = render_local_toml(&cfg);
        assert!(
            rendered.contains("accept_remote_engine_args = false"),
            "got:\n{rendered}"
        );
        assert!(
            rendered.contains("stage_port = 30561"),
            "got:\n{rendered}"
        );
        assert!(
            rendered.contains("expert_port = 30562"),
            "got:\n{rendered}"
        );
        assert!(
            rendered.contains("expert_threads = 6"),
            "got:\n{rendered}"
        );
        assert!(
            rendered.contains("expert_cache_dir = \"/var/cache/accord-ep\""),
            "got:\n{rendered}"
        );
        assert!(
            rendered.contains("expert_cache_max_gib = 12.5"),
            "got:\n{rendered}"
        );
        assert!(
            rendered.contains("allowed_model_dirs = [\"/models\", \"/srv/gguf\"]"),
            "got:\n{rendered}"
        );

        let reparsed = LocalConfig::parse_toml(&rendered).unwrap();
        reparsed.validate().unwrap();
        assert_eq!(reparsed.local, cfg.local);
        assert_eq!(reparsed.default_model, cfg.default_model);
        assert_eq!(reparsed.models, cfg.models);
        // Second round-trip is strictly idempotent across the entire LocalConfig struct.
        let rerendered = render_local_toml(&reparsed);
        assert_eq!(LocalConfig::parse_toml(&rerendered).unwrap(), reparsed);

        // Default config omits default-valued accept_remote_engine_args/allowed_model_dirs
        // and round-trips cleanly back to Default.
        let def_cfg = LocalConfig::default();
        let def_rendered = render_local_toml(&def_cfg);
        assert!(!def_rendered.contains("accept_remote_engine_args"));
        assert!(!def_rendered.contains("allowed_model_dirs"));
        assert!(!def_rendered.contains("stage_port"));
        assert!(!def_rendered.contains("expert_port"));
        assert!(!def_rendered.contains("expert_threads"));
        assert!(!def_rendered.contains("expert_cache_dir"));
        assert!(!def_rendered.contains("expert_cache_max_gib"));
        let def_reparsed = LocalConfig::parse_toml(&def_rendered).unwrap();
        def_reparsed.validate().unwrap();
        assert_eq!(def_reparsed, def_cfg);
    }

    #[test]
    fn threads_maps_to_cpu_cores_unless_explicit_cpu_cores_set() {
        let mut only_threads = BTreeMap::new();
        only_threads.insert("threads".to_string(), "8".to_string());
        let rb = KnownTuneOverrides::from_map(&only_threads).unwrap().to_resource_box();
        assert_eq!(rb.cpu_cores.as_deref(), Some("8"));

        let mut both = BTreeMap::new();
        both.insert("cpu_cores".to_string(), "0-7".to_string());
        both.insert("threads".to_string(), "4".to_string());
        let rb_both = KnownTuneOverrides::from_map(&both).unwrap().to_resource_box();
        assert_eq!(rb_both.cpu_cores.as_deref(), Some("0-7"));
    }
}
