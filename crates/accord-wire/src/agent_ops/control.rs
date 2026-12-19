//! Authenticated Island Agent control RPC payloads (`WireOp::AgentRpc`), binary slice upload
//! chunks (`WireOp::SliceChunk`), `ResourceBox` constraints, and per-edge secret derivation.
//!
//! Inputs: control requests/responses, slice chunk offsets/bytes, and `(island_secret, edge_nonce)`.
//! Outputs: bounded JSON/binary wire frames and locally derived 32-byte worker edge keys.
//! Invariants: derived edge secrets never traverse the wire in plaintext; `AgentControlReq` and
//! `AgentControlRsp` enforce `MAX_AGENT_RPC_BYTES` and preserve backward-compatible serde defaults.

use super::telemetry::{AgentLogsReq, AgentLogsRsp, AgentTelemetryReq, AgentTelemetryRsp};
use crate::bounds::{MAX_AGENT_RPC_BYTES, MAX_SLICE_CHUNK_BYTES, SLICE_CHUNK_HEADER_BYTES};
use crate::crypto::{NONCE_BYTES, SHA256_BYTES, hmac_sha256_parts};
use crate::cursor::read_u64_le;
use crate::handshake::StageRole;
use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};

/// Derive a per-stage or per-expert 32-byte edge secret locally on both Host and Island Agent from
/// their shared `island_secret`, a fresh random 32-byte `edge_nonce`, and `stage_id` (`0` for EP).
///
/// Only `edge_nonce` travels inside `WorkerStarted`; the derived edge secret never appears in
/// plaintext on the wire.
pub fn derive_edge_secret(
    island_secret: &[u8],
    edge_nonce: &[u8; NONCE_BYTES],
    stage_id: u16,
) -> [u8; SHA256_BYTES] {
    hmac_sha256_parts(
        island_secret,
        &[b"acrd-edge-v1\0", edge_nonce, &stage_id.to_le_bytes()],
    )
}

/// Binary slice upload chunk (`WireOp::SliceChunk = 33`): `offset: u64 (8B LE) || data`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SliceChunkPayload {
    pub offset: u64,
    pub data: Vec<u8>,
}

impl SliceChunkPayload {
    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        ensure!(
            !self.data.is_empty() && self.data.len() <= MAX_SLICE_CHUNK_BYTES,
            "SliceChunkPayload data len {} out of range 1..={MAX_SLICE_CHUNK_BYTES}",
            self.data.len()
        );
        Ok(encode_slice_chunk(self.offset, &self.data))
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        let (offset, data) = decode_slice_chunk(buf)?;
        Ok(Self {
            offset,
            data: data.to_vec(),
        })
    }
}

/// Encode `offset: u64 (8B LE) || data`.
pub fn encode_slice_chunk(offset: u64, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(SLICE_CHUNK_HEADER_BYTES + data.len());
    out.extend_from_slice(&offset.to_le_bytes());
    out.extend_from_slice(data);
    out
}

/// Zero-copy decode of `SliceChunk` frame bytes into `(offset, data_slice)`.
pub fn decode_slice_chunk(buf: &[u8]) -> anyhow::Result<(u64, &[u8])> {
    ensure!(
        buf.len() >= SLICE_CHUNK_HEADER_BYTES,
        "SliceChunk payload shorter than 8-byte offset header ({} bytes)",
        buf.len()
    );
    let mut off = 0usize;
    let offset = read_u64_le(buf, &mut off)?;
    let data = &buf[off..];
    ensure!(
        !data.is_empty() && data.len() <= MAX_SLICE_CHUNK_BYTES,
        "SliceChunk data len {} out of range 1..={MAX_SLICE_CHUNK_BYTES}",
        data.len()
    );
    Ok((offset, data))
}

/// Engine-neutral outer resource constraints ("Resource Box") derived from Accord's
/// standard `[islands.<id>.units]` budgets and common CLI overrides.
/// Omitted (`None`) fields leave the engine plugin's own automatic defaults untouched.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceBox {
    /// Maximum VRAM bytes the stage may allocate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_budget_bytes: Option<u64>,
    /// Minimum VRAM headroom (MiB) reserved for OS / desktop apps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_reserve_mib: Option<u64>,
    /// Maximum host RAM bytes the stage may use (`Some(0)` forbids host RAM caching).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_budget_bytes: Option<u64>,
    /// Minimum free host RAM headroom (MiB) reserved for OS / desktop apps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_keep_mib: Option<u64>,
    /// Maximum storage spill bytes (`Some(0)` forbids SSD spill during inference).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spill_budget_bytes: Option<u64>,
    /// CPU core budget / affinity spec (e.g. `"8"`, `"0-7"`, or `"0,2,4,6"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_cores: Option<String>,
    /// Explicit prefill chunk ceiling override (`None` = engine default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_chunk: Option<u32>,
    /// Explicit speculative window ceiling override (`None` = engine default).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_window: Option<u32>,
}

impl ResourceBox {
    pub fn is_empty(&self) -> bool {
        self.vram_budget_bytes.is_none()
            && self.vram_reserve_mib.is_none()
            && self.ram_budget_bytes.is_none()
            && self.ram_keep_mib.is_none()
            && self.spill_budget_bytes.is_none()
            && self.cpu_cores.is_none()
            && self.max_chunk.is_none()
            && self.max_window.is_none()
    }
}

/// Authenticated Host -> Island Agent control commands (`WireOp::AgentRpc`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum AgentControlReq {
    Probe,
    HasSlice {
        slice_sha256: String,
        expected_bytes: u64,
    },
    BeginSliceUpload {
        slice_sha256: String,
        expected_bytes: u64,
    },
    CommitSliceUpload {
        slice_sha256: String,
    },
    StartWorker {
        stage_id: u16,
        role: StageRole,
        first_layer: u32,
        end_layer: u32,
        manifest_id_hex: String,
        slice_sha256_hex: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        local_model_override: Option<String>,
        plan_epoch: u64,
        backend: String,
        device: usize,
        /// Optional ordered list of device indices when multiple same-host GPUs are coalesced
        /// into a single worker process (`len >= 2`). Empty/single-element uses `device`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        devices: Vec<usize>,
        /// Optional per-device VRAM budget caps in bytes aligned 1:1 with `devices`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        device_vram_budgets: Vec<u64>,
        /// Optional explicit internal split layer boundaries for coalesced `devices` (empty = engine `auto`).
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        device_splits: Vec<u32>,
        wire_quant: String,
        ctx_len: usize,
        tap_layers: Vec<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        drafter: Option<String>,
        /// Optional SHA-256 hex digest of a companion draft model GGUF cached on this agent
        /// (`<sha256>.gguf`), passed as `--draft-model` when this stage owns drafting.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        draft_slice_sha256: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        adapter_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kv_cache: Option<String>,
        #[serde(default, skip_serializing_if = "ResourceBox::is_empty")]
        resource_box: ResourceBox,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        engine_args: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        trace_stage: Option<bool>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        engine: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        group: Option<String>,
    },
    /// Launch an Expert Fabric (`--accord-expert-worker`) worker on this Island Agent.
    /// Replies with `AgentControlRsp::WorkerStarted` using `stage_id = 0` for `derive_edge_secret`.
    StartExpertWorker {
        #[serde(default)]
        backend: String,
        #[serde(default)]
        device: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        threads: Option<usize>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_ram_bytes: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        io_timeout_secs: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        engine: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        engine_args: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        group: Option<String>,
    },
    StopWorker,
    ShutdownAgent,
    RevokeLink {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        group: Option<String>,
    },
    GetLogs(AgentLogsReq),
    GetTelemetry(AgentTelemetryReq),
}

fn default_max_active_stages() -> u32 {
    1
}

impl AgentControlReq {
    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let b = serde_json::to_vec(self).context("serialize AgentControlReq")?;
        ensure!(
            b.len() <= MAX_AGENT_RPC_BYTES,
            "AgentControlReq exceeds max bytes"
        );
        Ok(b)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            buf.len() <= MAX_AGENT_RPC_BYTES,
            "AgentControlReq exceeds max bytes"
        );
        serde_json::from_slice(buf).context("deserialize AgentControlReq")
    }
}

/// Authenticated Island Agent -> Host control replies (`WireOp::AgentRpc`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum AgentControlRsp {
    Probe {
        island_id: String,
        cache_dir: String,
        has_engine_bin: bool,
        hardware_json: String,
        #[serde(default = "default_max_active_stages")]
        max_active_stages: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        protocol_version: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        accord_version: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        plugins_json: Option<String>,
        #[serde(default)]
        worker_busy: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active_group: Option<String>,
    },
    SliceStatus {
        cached: bool,
    },
    UploadAck,
    WorkerStarted {
        stage_addr: String,
        responder_id: String,
        edge_nonce_hex: String,
    },
    WorkerStopped,
    AgentShuttingDown,
    LinkRevoked,
    Logs(AgentLogsRsp),
    Telemetry(AgentTelemetryRsp),
    Error {
        message: String,
    },
}

impl AgentControlRsp {
    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let b = serde_json::to_vec(self).context("serialize AgentControlRsp")?;
        ensure!(
            b.len() <= MAX_AGENT_RPC_BYTES,
            "AgentControlRsp exceeds max bytes"
        );
        Ok(b)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            buf.len() <= MAX_AGENT_RPC_BYTES,
            "AgentControlRsp exceeds max bytes"
        );
        serde_json::from_slice(buf).context("deserialize AgentControlRsp")
    }
}
