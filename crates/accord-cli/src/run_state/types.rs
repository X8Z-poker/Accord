//! Data transfer types and traits for local runtime state (`<ACCORD_HOME>/run/{up,agent}.json`)
//! and the loopback control server (`STOP`, `PAUSE`, `RESUME`, `STATUS`).
//!
//! Role: defines serializable state structs, stage placement snapshots, live status payloads,
//! stop outcomes, and the `ControlHooks` callback trait used by `run_state` and `status_watch`.
//! Inputs: process metadata, stage placement views, and idle timer values.
//! Outputs: JSON-serializable DTOs (`StagePlacementView`, `UpRunState`, `AgentRunState`,
//! `ServiceLiveStatus`, `UpControlMeta`, `LocalStopOutcome`).
//! Invariants: secret token fields (`control_token_hex`, `ZeroizeToken`) are zeroized on `Drop`
//! and redacted in `Debug`; optional fields remain serde-backward-compatible with older JSON.

use accord_wire::{SHA256_BYTES, zeroize_bytes};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::fs;
use std::path::Path;

/// Per-stage placement and memory usage summary persisted for `accord ps` and `accord status -s`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StagePlacementView {
    pub stage_id: u16,
    pub island_id: String,
    pub compute_id: String,
    pub first_layer: usize,
    pub end_layer: usize,
    #[serde(default)]
    pub vram_used_bytes: u64,
    #[serde(default)]
    pub ram_used_bytes: u64,
}

/// Persisted runtime state for a live `accord up` process (`<ACCORD_HOME>/run/up.json`).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpRunState {
    pub pid: u32,
    pub started_unix_ms: u64,
    pub group: String,
    pub gateway_bind: String,
    pub model: String,
    pub control_addr: String,
    pub control_token_hex: String,
    #[serde(default)]
    pub paused: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_unload_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<StagePlacementView>,
}

impl fmt::Debug for UpRunState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpRunState")
            .field("pid", &self.pid)
            .field("started_unix_ms", &self.started_unix_ms)
            .field("group", &self.group)
            .field("gateway_bind", &self.gateway_bind)
            .field("model", &self.model)
            .field("control_addr", &self.control_addr)
            .field("control_token_hex", &"[REDACTED]")
            .field("paused", &self.paused)
            .field("idle_unload_secs", &self.idle_unload_secs)
            .field("stages", &self.stages)
            .finish()
    }
}

impl Drop for UpRunState {
    fn drop(&mut self) {
        unsafe {
            zeroize_bytes(self.control_token_hex.as_bytes_mut());
        }
    }
}

/// Persisted runtime state for a live `accord link` standby agent (`<ACCORD_HOME>/run/agent.json`).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentRunState {
    pub pid: u32,
    pub started_unix_ms: u64,
    pub bind: String,
    #[serde(default)]
    pub groups: Vec<String>,
    pub control_addr: String,
    pub control_token_hex: String,
}

impl fmt::Debug for AgentRunState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentRunState")
            .field("pid", &self.pid)
            .field("started_unix_ms", &self.started_unix_ms)
            .field("bind", &self.bind)
            .field("groups", &self.groups)
            .field("control_addr", &self.control_addr)
            .field("control_token_hex", &"[REDACTED]")
            .finish()
    }
}

impl Drop for AgentRunState {
    fn drop(&mut self) {
        unsafe {
            zeroize_bytes(self.control_token_hex.as_bytes_mut());
        }
    }
}

/// Live status JSON returned by the `STATUS` local control command.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServiceLiveStatus {
    pub state: String,
    pub pid: u32,
    pub group: String,
    pub model: String,
    pub gateway_bind: String,
    pub idle_secs: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_unload_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_idle_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<StagePlacementView>,
}

/// Compute remaining seconds until idle unload (`None` when paused or when `idle_unload_secs` is unset).
pub fn compute_remaining_idle_secs(
    is_paused: bool,
    idle_secs: u64,
    idle_unload_secs: Option<u64>,
) -> Option<u64> {
    if is_paused {
        None
    } else {
        idle_unload_secs.map(|lim| lim.saturating_sub(idle_secs))
    }
}

impl ServiceLiveStatus {
    /// Build a live status response snapshot from persisted `UpRunState` and current hook values.
    pub(crate) fn from_up_state(st: &UpRunState, is_paused: bool, idle_secs: u64) -> Self {
        Self {
            state: if is_paused { "paused" } else { "running" }.to_string(),
            pid: st.pid,
            group: st.group.clone(),
            model: st.model.clone(),
            gateway_bind: st.gateway_bind.clone(),
            idle_secs,
            idle_unload_secs: st.idle_unload_secs,
            remaining_idle_secs: compute_remaining_idle_secs(
                is_paused,
                idle_secs,
                st.idle_unload_secs,
            ),
            stages: st.stages.clone(),
        }
    }
}

/// Result of attempting to stop a local `accord up` or `accord link` daemon.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum LocalStopOutcome {
    NotRunning,
    CleanedStale { pid: u32 },
    StoppedGracefully { pid: u32 },
    ForceTerminated { pid: u32 },
}

/// Optional hooks invoked by `LocalControlServer` when `PAUSE`, `RESUME`, or `STATUS` arrives.
pub trait ControlHooks: Send + Sync {
    fn on_pause(&self) -> Result<()> {
        Ok(())
    }
    fn on_resume(&self) -> Result<()> {
        Ok(())
    }
    fn is_paused(&self) -> bool {
        false
    }
    fn idle_secs(&self) -> u64 {
        0
    }
}

impl ControlHooks for () {}

/// Metadata required to register a live `accord up` process in `<ACCORD_HOME>/run/up.json`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpControlMeta {
    pub group: String,
    pub gateway_bind: String,
    pub model: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_unload_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<StagePlacementView>,
}

pub(crate) struct ZeroizeToken(pub(crate) [u8; SHA256_BYTES]);

impl Drop for ZeroizeToken {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

/// Read and deserialize a secret-bearing JSON state file, scrubbing the raw buffer immediately.
pub(crate) fn read_secret_json_opt<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<Option<T>> {
    if !path.exists() {
        return Ok(None);
    }
    let mut raw =
        fs::read_to_string(path).with_context(|| format!("failed to read {}", path.display()))?;
    let parsed: Result<T> =
        serde_json::from_str(&raw).with_context(|| format!("malformed {}", path.display()));
    unsafe {
        zeroize_bytes(raw.as_bytes_mut());
    }
    Ok(Some(parsed?))
}
