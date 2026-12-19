//! Managed Island Agent log-pull and on-demand telemetry RPC payloads (`agent-rpc` feature only).
//!
//! Inputs: `AgentLogsReq` / `AgentTelemetryReq` control queries and optional platform readings.
//! Outputs: bounded, backward-compatible `AgentLogsRsp` / `AgentTelemetryRsp` JSON payloads.
//! Invariants: stays strictly under `#[cfg(feature = "agent-rpc")]` with zero impact on core
//! `ACRD` (`op 1..=27`); all OS-specific telemetry fields remain optional and omitted when `None`.

use crate::bounds::MAX_AGENT_RPC_BYTES;
use anyhow::bail;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// Server-side upper bound on `AgentLogsReq::tail_lines`.
pub const MAX_AGENT_LOG_TAIL_LINES: u32 = 500;
/// Maximum number of retained lines in `AgentLogRing`.
pub const AGENT_LOG_RING_MAX_LINES: usize = 2_000;
/// Maximum total stored text+source bytes in `AgentLogRing`.
pub const AGENT_LOG_RING_MAX_BYTES: usize = 512 * 1024;
/// Maximum UTF-8 byte length of a single log line stored in `AgentLogRing`.
pub const MAX_AGENT_LOG_LINE_BYTES: usize = 4_096;
/// Headroom reserved for the surrounding `AgentControlRsp::Logs` JSON envelope.
const AGENT_LOG_RSP_HEADROOM_BYTES: usize = 8 * 1024;
/// Default safe serialized byte budget for lines inside `AgentLogsRsp`.
pub const AGENT_LOG_RSP_MAX_BYTES: usize = MAX_AGENT_RPC_BYTES - AGENT_LOG_RSP_HEADROOM_BYTES;

fn default_agent_log_tail_lines() -> u32 {
    100
}

fn default_true() -> bool {
    true
}

/// Log stream role filter and producer tag for `AgentLogsReq` / `AgentLogRing`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentLogRole {
    #[default]
    All,
    Agent,
    Stage,
    Expert,
}

impl AgentLogRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Agent => "agent",
            Self::Stage => "stage",
            Self::Expert => "expert",
        }
    }
}

impl fmt::Display for AgentLogRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AgentLogRole {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "all" => Ok(Self::All),
            "agent" => Ok(Self::Agent),
            "stage" => Ok(Self::Stage),
            "expert" => Ok(Self::Expert),
            _ => bail!("unknown agent log role {s:?}; expected all|agent|stage|expert"),
        }
    }
}

/// Single timestamped, monotonically sequenced log entry returned by `AgentLogsRsp`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentLogLine {
    pub seq: u64,
    pub ts_ms: u64,
    pub source: String,
    pub text: String,
}

/// Pull request for bounded worker/agent logs (`AgentControlReq::GetLogs`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentLogsReq {
    #[serde(default)]
    pub role: AgentLogRole,
    #[serde(default = "default_agent_log_tail_lines")]
    pub tail_lines: u32,
    /// When `Some(s)`, returns matching lines with `line.seq >= s`. Pass the previous
    /// response's `next_seq` to fetch strictly new lines without duplicates.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since_seq: Option<u64>,
}

impl Default for AgentLogsReq {
    fn default() -> Self {
        Self {
            role: AgentLogRole::All,
            tail_lines: default_agent_log_tail_lines(),
            since_seq: None,
        }
    }
}

/// Pull response containing bounded log lines and the next polling cursor (`AgentControlRsp::Logs`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentLogsRsp {
    #[serde(default)]
    pub lines: Vec<AgentLogLine>,
    /// Strictly monotonic cursor (`last_assigned_seq + 1`, starting at `1`) for the next `since_seq`.
    #[serde(default)]
    pub next_seq: u64,
    /// `true` if older lines were evicted before `since_seq`, or results were trimmed by
    /// `tail_lines` / `MAX_AGENT_RPC_BYTES`.
    #[serde(default)]
    pub truncated: bool,
}

/// Instantaneous CPU frequency reading for a core cluster or aggregate CPU domain.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuClusterFreq {
    pub label: String,
    pub cur_mhz: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_mhz: Option<u32>,
}

/// Summary of the most recent self-test or inference performance measurement on an island.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PerfSummary {
    #[serde(default)]
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eff_bw_gbs: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub median_us: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ts_ms: Option<u64>,
}

/// Single opt-in telemetry ring sample collected when `--sample-telemetry` is enabled.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TelemetrySample {
    pub ts_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_max_mhz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_freq_mhz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp_c: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_avail_bytes: Option<u64>,
}

/// On-demand pull request for island hardware/runtime telemetry (`AgentControlReq::GetTelemetry`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentTelemetryReq {
    #[serde(default = "default_true")]
    pub include_clocks: bool,
    #[serde(default)]
    pub include_ring_samples: bool,
}

impl Default for AgentTelemetryReq {
    fn default() -> Self {
        Self {
            include_clocks: true,
            include_ring_samples: false,
        }
    }
}

/// On-demand island telemetry snapshot (`AgentControlRsp::Telemetry`).
/// OS-specific or permission-gated fields are `Option` so unsupported platforms omit them cleanly.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct AgentTelemetryRsp {
    #[serde(default)]
    pub os: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_freq_mhz: Option<Vec<CpuClusterFreq>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_freq_mhz: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_temp_c: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_power_w: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_util_pct: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thermal_state: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub battery_pct: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub battery_temp_c: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub charging: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_avail_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mem_total_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swap_used_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_rss_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metal_working_set_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_perf_summary: Option<PerfSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ring_samples: Option<Vec<TelemetrySample>>,
}
