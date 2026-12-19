//! Raw and normalized Accord v0.1 cluster configuration types (`[cluster]`, `[islands]`, `[groups]`).
//!
//! Inputs: deserialized TOML/JSON values and string bindings for wire quantization and compute targets.
//! Outputs: raw config section structs (`ClusterConfig`, `LocalConfig`, `IslandConfig`, `UnitConfig`,
//! `GroupConfig`, `GatewaySection`, `ModelEntry`) and re-exported normalized types & validators.
//! Invariants: serde field names, defaults, `deny_unknown_fields` rules, and all `pub` / `pub(crate)`
//! paths under `accord_config::schema` remain strictly preserved.

mod normalized;

pub use normalized::{
    NormalizedCluster, NormalizedIsland, NormalizedUnit, UnitKind, is_valid_backend_name,
    is_valid_engine_name, parse_layer_range, validate_engine_args,
};
pub(crate) use normalized::{
    is_valid_ident, validate_island_backend, validate_unit_backend, validate_unit_engine,
};

use crate::budget::{BudgetSpec, WeightSpec};
use anyhow::{bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

/// Activation wire quantization format on `ACRD v1` edges.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum WireQuant {
    #[default]
    #[serde(rename = "q8_0")]
    Q8_0,
    #[serde(rename = "bf16")]
    Bf16,
    #[serde(rename = "f16")]
    F16,
    #[serde(rename = "f32")]
    F32,
}

impl<'de> Deserialize<'de> for WireQuant {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        raw.parse().map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for WireQuant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Q8_0 => f.write_str("q8_0"),
            Self::Bf16 => f.write_str("bf16"),
            Self::F16 => f.write_str("f16"),
            Self::F32 => f.write_str("f32"),
        }
    }
}

impl FromStr for WireQuant {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "q8_0" | "q8" => Ok(Self::Q8_0),
            "bf16" => Ok(Self::Bf16),
            "f16" | "fp16" => Ok(Self::F16),
            "f32" | "fp32" => Ok(Self::F32),
            other => {
                bail!("invalid wire_quant {other:?} (expected \"q8_0\", \"bf16\", \"f16\", or \"f32\")")
            }
        }
    }
}

/// Logical deployment role of an Island (`"stage"` pipeline worker by default, or `"expert"` EP worker).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum IslandRole {
    #[default]
    #[serde(rename = "stage")]
    Stage,
    #[serde(rename = "expert")]
    Expert,
}

impl<'de> Deserialize<'de> for IslandRole {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(deserializer)?;
        raw.parse().map_err(serde::de::Error::custom)
    }
}

impl fmt::Display for IslandRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stage => f.write_str("stage"),
            Self::Expert => f.write_str("expert"),
        }
    }
}

impl FromStr for IslandRole {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "stage" => Ok(Self::Stage),
            "expert" => Ok(Self::Expert),
            other => bail!("invalid island role {other:?} (expected \"stage\" or \"expert\")"),
        }
    }
}

/// Binding target (`by = ...`) linking a RAM or storage unit to a compute device.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum ByBinding {
    #[default]
    Auto,
    Igpu,
    Metal,
    Cpu,
    None,
    Named(String),
}

impl ByBinding {
    /// Returns the logical compute ID if this binding names a specific compute target.
    pub fn target_compute_id(&self) -> Option<&str> {
        match self {
            Self::Named(s) => Some(s.as_str()),
            Self::Igpu => Some("igpu"),
            Self::Metal => Some("metal"),
            Self::Cpu => Some("cpu"),
            Self::Auto | Self::None => None,
        }
    }

    pub fn is_uma_compute(&self) -> bool {
        matches!(self, Self::Igpu | Self::Metal | Self::Cpu)
    }
}

impl fmt::Display for ByBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Igpu => f.write_str("igpu"),
            Self::Metal => f.write_str("metal"),
            Self::Cpu => f.write_str("cpu"),
            Self::None => f.write_str("none"),
            Self::Named(s) => f.write_str(s),
        }
    }
}

impl From<ByBinding> for String {
    fn from(v: ByBinding) -> Self {
        v.to_string()
    }
}

impl TryFrom<String> for ByBinding {
    type Error = anyhow::Error;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        s.parse()
    }
}

impl FromStr for ByBinding {
    type Err = anyhow::Error;

    fn from_str(raw: &str) -> Result<Self, Self::Err> {
        let s = raw.trim();
        ensure!(!s.is_empty(), "empty `by` binding");
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "igpu" => Ok(Self::Igpu),
            "metal" => Ok(Self::Metal),
            "cpu" => Ok(Self::Cpu),
            "none" => Ok(Self::None),
            _ => {
                ensure!(
                    is_valid_ident(s),
                    "invalid `by` identifier {s:?} (allowed: ASCII letters, digits, '_', '-')"
                );
                Ok(Self::Named(s.to_string()))
            }
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_tier() -> u32 {
    1
}

fn default_auto() -> String {
    "auto".to_string()
}

/// Top-level `[cluster]` section.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterSection {
    #[serde(default)]
    pub host: String,
    #[serde(default)]
    pub leader: String,
    #[serde(default)]
    pub wire_quant: WireQuant,
    #[serde(default)]
    pub session_cache_ram: BudgetSpec,
    /// Optional default model alias from `[models.<name>]` launched by bare `accord up`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    /// Optional active lineup group name from `[groups.<name>]` (`None` or `"all"` means all enabled islands).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_group: Option<String>,
}

/// Named model entry under `[models.<name>]` (explicit paths, zero startup scanning).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelEntry {
    pub path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj: Option<PathBuf>,
}

/// Per-machine `[local]` hardware plugin selector & overrides (defaults to `"auto"`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalSection {
    #[serde(default = "default_auto")]
    pub engine: String,
    #[serde(default = "default_auto")]
    pub backend: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tune: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub engine_args: Vec<String>,
    /// Whether an Island Agent accepts remote `engine_args` forwarded from paired Hosts
    /// (defaults to `true` for compatibility; set `false` on shared workers to ignore/reject remote args).
    #[serde(default = "default_true")]
    pub accept_remote_engine_args: bool,
    /// Optional list of allowed root directories for remote `local_model_override` paths on an
    /// Island Agent. Empty (default) permits any readable local path; non-empty restricts overrides
    /// to canonical descendants of these roots or the agent slice `cache_dir`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_model_dirs: Vec<String>,
    /// Optional fixed TCP port (`1..=65535`) for spawned stage workers on this machine
    /// (useful for USB `adb forward`, SSH port forwarding, or container port mappings;
    /// `None` allocates an ephemeral port automatically).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stage_port: Option<u16>,
    /// Optional fixed TCP port (`1..=65535`) for spawned Expert Fabric workers on this machine
    /// (`None` allocates an ephemeral port automatically).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_port: Option<u16>,
    /// Optional worker-local default CPU thread count (`> 0`) for spawned Expert Fabric workers
    /// when the Host RPC sends `threads: None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_threads: Option<usize>,
    /// Optional worker-local SSD cache directory passed as `--cache-dir` to spawned Expert Fabric
    /// workers (worker-local `local.toml` only; never accepted from remote Host RPC).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_cache_dir: Option<String>,
    /// Optional worker-local finite positive GiB cap passed as `--cache-max-gib` alongside
    /// `expert_cache_dir`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expert_cache_max_gib: Option<f64>,
}

impl Default for LocalSection {
    fn default() -> Self {
        Self {
            engine: default_auto(),
            backend: default_auto(),
            tune: BTreeMap::new(),
            engine_args: Vec::new(),
            accept_remote_engine_args: true,
            allowed_model_dirs: Vec::new(),
            stage_port: None,
            expert_port: None,
            expert_threads: None,
            expert_cache_dir: None,
            expert_cache_max_gib: None,
        }
    }
}

/// Standalone per-machine local configuration (`<ACCORD_HOME>/local.toml`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LocalConfig {
    #[serde(default)]
    pub local: LocalSection,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<String, ModelEntry>,
}

/// Optional `[gateway]` HTTP/SSE guardrails (when omitted, token caps follow `--ctx`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GatewaySection {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_body_bytes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_queue: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_queue_bytes: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_prompt_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_context_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sse_write_timeout_ms: Option<u64>,
}

/// Single hardware resource unit entry under `[islands.<id>.units]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UnitConfig {
    #[serde(rename = "use", default = "default_true")]
    pub use_unit: bool,
    #[serde(default)]
    pub budget: Option<BudgetSpec>,
    #[serde(default)]
    pub max: Option<BudgetSpec>,
    #[serde(default)]
    pub spill: BudgetSpec,
    #[serde(default)]
    pub cache_dir: Option<PathBuf>,
    #[serde(default)]
    pub by: ByBinding,
    /// Optional explicit manual layer range `"start..end"` (e.g. `"0..38"`).
    /// When set on cluster compute units, bypasses the experimental automatic DP planner.
    #[serde(default)]
    pub layers: Option<String>,
    /// Optional stage engine plugin binary name for this compute unit (e.g. `"accord-engine-cpu"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// Optional backend selector for this compute unit (e.g. `"cuda"`, `"vulkan"`, `"hip"`, `"cpu"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
}

impl Default for UnitConfig {
    fn default() -> Self {
        Self {
            use_unit: true,
            budget: None,
            max: None,
            spill: BudgetSpec::Bytes(0),
            cache_dir: None,
            by: ByBinding::Auto,
            layers: None,
            engine: None,
            backend: None,
        }
    }
}

/// `[islands.<id>]` section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IslandConfig {
    #[serde(default)]
    pub address: String,
    #[serde(default)]
    pub role: IslandRole,
    #[serde(default = "default_tier")]
    pub tier: u32,
    #[serde(default)]
    pub weight: WeightSpec,
    /// Optional stage engine plugin binary name for this island (e.g. `"accord-engine-cpu"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub engine: Option<String>,
    /// Optional default backend selector for compute units on this island (e.g. `"cuda"`, `"vulkan"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(default)]
    pub units: BTreeMap<String, UnitConfig>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub tune: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub engine_args: Vec<String>,
}

impl Default for IslandConfig {
    fn default() -> Self {
        Self {
            address: String::new(),
            role: IslandRole::Stage,
            tier: 1,
            weight: WeightSpec::Auto,
            engine: None,
            backend: None,
            units: BTreeMap::new(),
            tune: BTreeMap::new(),
            engine_args: Vec::new(),
        }
    }
}

/// `[groups.<id>]` section.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GroupConfig {
    #[serde(default)]
    pub islands: Vec<String>,
    #[serde(rename = "use", default = "default_true")]
    pub use_group: bool,
    #[serde(default)]
    pub tier: Option<u32>,
}

impl Default for GroupConfig {
    fn default() -> Self {
        Self {
            islands: Vec::new(),
            use_group: true,
            tier: None,
        }
    }
}

/// Unvalidated cluster configuration loaded from `.toml` or `.json`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClusterConfig {
    #[serde(default)]
    pub cluster: ClusterSection,
    #[serde(default)]
    pub local: LocalSection,
    #[serde(default)]
    pub gateway: GatewaySection,
    #[serde(default)]
    pub models: BTreeMap<String, ModelEntry>,
    #[serde(default)]
    pub islands: BTreeMap<String, IslandConfig>,
    #[serde(default)]
    pub groups: BTreeMap<String, GroupConfig>,
}
