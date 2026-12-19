//! Normalized cluster topology structs and identifier/engine/backend field validators.
//!
//! Inputs: raw identifier strings, layer ranges, engine/backend selectors, and validated
//! island/unit records produced during [`crate::ClusterConfig::validate`].
//! Outputs: [`UnitKind`], [`NormalizedUnit`], [`NormalizedIsland`], [`NormalizedCluster`],
//! and strict ASCII/bounds validation predicates.
//! Invariants: enforces safe `accord-engine-*` binary naming, non-empty half-open layer ranges,
//! and discrete-VRAM-first lookup order for compute units on normalized islands.

use super::{
    ByBinding, GatewaySection, GroupConfig, IslandRole, LocalSection, ModelEntry, WireQuant,
};
use crate::budget::{BudgetSpec, WeightSpec};
use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;

pub(crate) fn is_valid_ident(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Validate a free-form backend selector string (e.g. `"cuda"`, `"vulkan"`, `"hip"`, `"cpu"`,
/// `"cuda12"`, or `"auto"`): non-empty ASCII `[A-Za-z0-9_.-]` (<= 64 chars, no whitespace or
/// path separators). Exact backend support is validated against the target engine's capabilities.
pub fn is_valid_backend_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && !s.starts_with('.')
        && !s.contains("..")
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

/// Validate a safe engine plugin binary name (e.g. `accord-engine-example` or `accord-engine-gpu.exe`):
/// must start with `"accord-engine-"` (ASCII `[A-Za-z0-9_.-]`, <= 64 chars, no path separators or
/// traversal) so configs and remote RPCs cannot invoke arbitrary `PATH` executables.
pub fn is_valid_engine_name(s: &str) -> bool {
    if s.is_empty()
        || s.len() > 64
        || s.starts_with('.')
        || s.contains("..")
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return false;
    }
    let lower = s.to_ascii_lowercase();
    let Some(suffix) = lower.strip_prefix("accord-engine-") else {
        return false;
    };
    let stem = suffix.strip_suffix(".exe").unwrap_or(suffix);
    !stem.is_empty() && !stem.starts_with('.')
}

/// Validate opaque `engine_args` raw CLI tokens forwarded to an engine wrapper.
/// Rejects empty tokens, control characters/newlines, or excessive argument counts.
pub fn validate_engine_args(ctx_label: &str, args: &[String]) -> anyhow::Result<()> {
    ensure!(
        args.len() <= 256,
        "{ctx_label} exceeds maximum of 256 engine arguments (got {})",
        args.len()
    );
    for (idx, tok) in args.iter().enumerate() {
        ensure!(!tok.is_empty(), "{ctx_label}[{idx}] must not be empty");
        ensure!(
            tok.len() <= 4096,
            "{ctx_label}[{idx}] exceeds maximum length of 4096 bytes"
        );
        ensure!(
            !tok.chars().any(char::is_control),
            "{ctx_label}[{idx}] must not contain control characters or newlines"
        );
    }
    Ok(())
}

/// Validate an optional unit-level `engine` plugin selector: allowed on enabled compute units
/// (`Vram` or `SysRam`), rejected on `CacheStorage` and `Disabled` units, and checked against
/// [`is_valid_engine_name`].
pub(crate) fn validate_unit_engine(
    island_id: &str,
    unit_id: &str,
    kind: &UnitKind,
    raw: Option<&str>,
) -> anyhow::Result<Option<String>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    ensure!(
        !matches!(kind, UnitKind::CacheStorage | UnitKind::Disabled),
        "island {island_id:?} unit {unit_id:?}: `engine` is only valid on enabled compute units (not cache storage or disabled units)"
    );
    let trimmed = raw.trim();
    ensure!(
        is_valid_engine_name(trimmed),
        "island {island_id:?} unit {unit_id:?}: invalid engine plugin name {raw:?} \
         (use a single ASCII binary name such as \"accord-engine-example\" without path separators)"
    );
    Ok(Some(trimmed.to_string()))
}

/// Validate an optional unit-level `backend` selector: allowed on enabled compute units
/// (`Vram` or `SysRam`), rejected on `CacheStorage` and `Disabled` units, and checked against
/// [`is_valid_backend_name`].
pub(crate) fn validate_unit_backend(
    island_id: &str,
    unit_id: &str,
    kind: &UnitKind,
    raw: Option<&str>,
) -> anyhow::Result<Option<String>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    ensure!(
        !matches!(kind, UnitKind::CacheStorage | UnitKind::Disabled),
        "island {island_id:?} unit {unit_id:?}: `backend` is only valid on enabled compute units (not cache storage or disabled units)"
    );
    let trimmed = raw.trim();
    ensure!(
        is_valid_backend_name(trimmed),
        "island {island_id:?} unit {unit_id:?}: invalid backend name {raw:?} \
         (use an ASCII backend identifier such as \"cuda\", \"vulkan\", \"hip\", \"cpu\", or \"auto\")"
    );
    Ok(Some(trimmed.to_string()))
}

/// Validate an optional island-level `backend` selector against [`is_valid_backend_name`].
pub(crate) fn validate_island_backend(
    island_id: &str,
    raw: Option<&str>,
) -> anyhow::Result<Option<String>> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    ensure!(
        is_valid_backend_name(trimmed),
        "island {island_id:?}: invalid backend name {raw:?} \
         (use an ASCII backend identifier such as \"cuda\", \"vulkan\", \"hip\", \"cpu\", or \"auto\")"
    );
    Ok(Some(trimmed.to_string()))
}

/// Parse a contiguous half-open layer range `"start..end"` (e.g. `"0..38"`).
pub fn parse_layer_range(raw: &str) -> anyhow::Result<(usize, usize)> {
    let s = raw.trim();
    let Some((a, b)) = s.split_once("..") else {
        bail!("invalid layers range {raw:?} (expected \"start..end\", e.g. \"0..38\")");
    };
    let start: usize = a
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid layer range start in {raw:?}"))?;
    let end: usize = b
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid layer range end in {raw:?}"))?;
    ensure!(
        start < end,
        "invalid layers range {raw:?}: start ({start}) must be < end ({end})"
    );
    Ok((start, end))
}

/// Classified role of a validated unit within an Island.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnitKind {
    /// Dedicated GPU VRAM unit (e.g. `gpu1_vram` -> `compute_id = "gpu1"`).
    Vram { compute_id: String },
    /// Host physical RAM unit (`sys_ram` or `*_ram`), optionally hosting UMA/CPU compute.
    SysRam,
    /// Persistent model-slice cache storage (`cache_dir`).
    CacheStorage,
    /// Disabled unit (`use = false`).
    Disabled,
}

/// Validated, normalized unit entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NormalizedUnit {
    pub unit_id: String,
    pub kind: UnitKind,
    pub use_unit: bool,
    pub budget: Option<BudgetSpec>,
    pub max: Option<BudgetSpec>,
    pub spill: BudgetSpec,
    pub cache_dir: Option<PathBuf>,
    pub by: ByBinding,
    #[serde(default)]
    pub layers: Option<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
}

/// Validated, normalized Island entry with group overrides applied.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NormalizedIsland {
    pub island_id: String,
    pub address: String,
    #[serde(default)]
    pub role: IslandRole,
    pub enabled: bool,
    pub tier: u32,
    pub weight: WeightSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    pub units: BTreeMap<String, NormalizedUnit>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tune: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub engine_args: Vec<String>,
}

impl NormalizedIsland {
    /// Return the unit-level `engine` plugin name for the enabled compute unit matching
    /// `compute_id` (`UnitKind::Vram { compute_id }` or a compute-hosting `UnitKind::SysRam`
    /// unit with `by = "cpu" | "igpu" | "metal"`).
    pub fn unit_engine_for_compute(&self, compute_id: &str) -> Option<&str> {
        self.enabled_unit_for_compute(compute_id)
            .and_then(|u| u.engine.as_deref())
    }

    /// Return the unit-level `backend` selector for the enabled compute unit matching
    /// `compute_id` (`UnitKind::Vram { compute_id }` or a compute-hosting `UnitKind::SysRam`
    /// unit with `by = "cpu" | "igpu" | "metal"`).
    pub fn unit_backend_for_compute(&self, compute_id: &str) -> Option<&str> {
        self.enabled_unit_for_compute(compute_id)
            .and_then(|u| u.backend.as_deref())
    }

    /// Return the enabled compute unit matching `compute_id`, preferring discrete VRAM units
    /// before compute-hosting `SysRam` units (`by = "cpu" | "igpu" | "metal"`).
    pub fn enabled_unit_for_compute(&self, compute_id: &str) -> Option<&NormalizedUnit> {
        for unit in self.units.values() {
            if !unit.use_unit {
                continue;
            }
            if let UnitKind::Vram { compute_id: cid } = &unit.kind
                && cid == compute_id
            {
                return Some(unit);
            }
        }
        for unit in self.units.values() {
            if !unit.use_unit {
                continue;
            }
            if unit.kind == UnitKind::SysRam
                && unit.by.is_uma_compute()
                && unit.by.target_compute_id() == Some(compute_id)
            {
                return Some(unit);
            }
        }
        None
    }
}

/// Fully validated cluster configuration produced by [`crate::ClusterConfig::validate`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NormalizedCluster {
    pub host_island: String,
    pub leader_island: String,
    pub leader_compute_id: String,
    pub wire_quant: WireQuant,
    pub session_cache_ram: BudgetSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_group: Option<String>,
    #[serde(default)]
    pub local: LocalSection,
    #[serde(default)]
    pub gateway: GatewaySection,
    #[serde(default)]
    pub models: BTreeMap<String, ModelEntry>,
    pub islands: BTreeMap<String, NormalizedIsland>,
    pub groups: BTreeMap<String, GroupConfig>,
}

impl NormalizedCluster {
    /// Canonical `"<island>.<compute_id>"` identifier of the Leader compute unit.
    pub fn leader_id(&self) -> String {
        format!("{}.{}", self.leader_island, self.leader_compute_id)
    }

    /// Collect all parent directories of registered `[models.*]` paths (`path`, `draft`, `mmproj`)
    /// so cache-vs-source overlap checks prevent overwriting original model files.
    pub fn protected_model_dirs(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for m in self.models.values() {
            for p in [Some(&m.path), m.draft.as_ref(), m.mmproj.as_ref()]
                .into_iter()
                .flatten()
            {
                out.push(crate::validate::effective_parent_dir(p));
            }
        }
        out
    }
}
