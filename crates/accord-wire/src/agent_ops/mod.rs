//! Managed Island Agent control RPCs (`WireOp::AgentRpc`, `WireOp::SliceChunk`) and one-time
//! pairing envelopes (`WireOp::PairInit`, `WireOp::PairAccept`).
//!
//! Inputs: pairing codes, nonces, raw slice chunks, and control RPC request/response structs.
//! Outputs: bounded JSON/binary wire frames and derived per-stage/per-expert edge secrets.
//! Invariants: re-exports all public `agent_ops` items from `pairing`, `control`, and `telemetry`
//! submodules under the `agent-rpc` Cargo feature without altering `op 1..=27` core wire payloads.

mod control;
mod log_ring;
mod pairing;
mod telemetry;
#[cfg(test)]
mod tests;

pub use crate::bounds::{
    MAX_AGENT_RPC_BYTES, MAX_PAIR_FRAME_BYTES, MAX_SLICE_CHUNK_BYTES, SLICE_CHUNK_HEADER_BYTES,
};
pub use control::{
    AgentControlReq, AgentControlRsp, ResourceBox, SliceChunkPayload, decode_slice_chunk,
    derive_edge_secret, encode_slice_chunk,
};
pub use log_ring::AgentLogRing;
pub use pairing::{
    PAIR_KDF_ITERS, PairAcceptPayload, PairInitPayload, normalize_pairing_code,
    stretch_pairing_key, xor_mask_secret_32,
};
pub use telemetry::{
    AGENT_LOG_RING_MAX_BYTES, AGENT_LOG_RING_MAX_LINES, AGENT_LOG_RSP_MAX_BYTES, AgentLogLine,
    AgentLogRole, AgentLogsReq, AgentLogsRsp, AgentTelemetryReq, AgentTelemetryRsp, CpuClusterFreq,
    MAX_AGENT_LOG_LINE_BYTES, MAX_AGENT_LOG_TAIL_LINES, PerfSummary, TelemetrySample,
};
