//! Geometry-derived pre-allocation payload bounds (`FrameBounds`) and `MAX_FRAME_PAYLOAD_BYTES`
//! (`256 MiB` `u32`-safe ceiling) for `ACRD v1` frames.
//!
//! Input: stage tensor geometry (`hidden_dim`, `hc_n`, `max_chunk`, `max_window`, `max_owned_taps`),
//! frame opcodes, direction, and wire flag bits.
//! Output: strict upper bounds on inbound/outbound payload byte sizes before heap allocation.
//! Invariants: all arithmetic is overflow-checked and capped at `MAX_FRAME_PAYLOAD_BYTES`.

mod validate;

use crate::aux_tap::MAX_AUX_SECTION_BYTES;
use crate::codec::{
    ALLOWED_WIRE_FLAGS, FLAG_HAS_AUX, FLAG_HAS_TOKEN_IDS, WireDType, align_up_64, compute_row_width,
};
use crate::control::{
    ErrorRspPayload, FinalizeTurnReq, FinalizeTurnRsp, ResetSessionReq, ResetSessionRsp,
    RestoreStateReq, RestoreStateRsp, SaveStateReq, SaveStateRsp,
};
use crate::expert::{
    ExpertAssignReq, ExpertAssignRsp, ExpertEvalReq, ExpertEvalRsp, ExpertHelloReq, ExpertHelloRsp,
    ExpertLoadRsp, MAX_EXPERT_LOAD_FRAME_BYTES,
};
use crate::frame::{
    MAX_ERROR_MSG_BYTES, MAX_LEADER_CHAT_BYTES, MAX_LEADER_PIECE_BYTES, MAX_LEADER_RECENT_TOKENS,
    MAX_OWNED_TAPS, OP_HEADER_BYTES, TAP_DESC_BYTES, WireOp,
};
use crate::leader_ops::{LogprobEntry, MAX_TOP_LOGPROBS};
use crate::protocol::{ActivationRsp, ForwardWindowReq, PrefillChunkReq, ReadyAck};
use crate::stage_output_step::{StageOutputStepReq, StageOutputStepRsp};
use anyhow::{Context, ensure};

pub use validate::authorize_request_role;

/// Absolute ceiling (`256 MiB`) on any single `ACRD v1` frame payload, guaranteeing that
/// `FrameBounds` never overflows `u32::MAX` (`4 GiB`) or triggers multi-GiB pre-allocations.
pub const MAX_FRAME_PAYLOAD_BYTES: usize = 256 * 1024 * 1024;
/// Strict pre-allocation payload ceiling (`1 KiB`) for `AuthInit` and `AuthReply` frames.
pub const MAX_AUTH_FRAME_PAYLOAD_BYTES: usize = 1024;
/// Payload bounds reserved for Accord Agent Control Extension frames (`op = 32..35`).
#[cfg(feature = "agent-rpc")]
pub const MAX_AGENT_RPC_BYTES: usize = 1024 * 1024;
#[cfg(feature = "agent-rpc")]
pub const MAX_SLICE_CHUNK_BYTES: usize = 4 * 1024 * 1024;
#[cfg(feature = "agent-rpc")]
pub const MAX_PAIR_FRAME_BYTES: usize = 16 * 1024;
#[cfg(feature = "agent-rpc")]
pub const SLICE_CHUNK_HEADER_BYTES: usize = 8;

/// Geometry-derived pre-allocation payload bounds for `ACRD v1` frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameBounds {
    pub hidden_dim: u32,
    pub hc_n: u32,
    pub max_chunk: u32,
    pub max_window: u32,
    pub max_owned_taps: usize,
    pub max_tap_width: u32,
}

impl FrameBounds {
    pub fn new(
        hidden_dim: u32,
        hc_n: u32,
        max_chunk: u32,
        max_window: u32,
        max_owned_taps: usize,
    ) -> anyhow::Result<Self> {
        let row_width = compute_row_width(hidden_dim, hc_n)?;
        let max_tap_width = u32::try_from(row_width).context("row_width exceeds u32::MAX")?;
        ensure!(max_chunk > 0, "max_chunk must be > 0");
        ensure!(max_window > 0, "max_window must be > 0");
        ensure!(
            max_owned_taps <= MAX_OWNED_TAPS,
            "max_owned_taps exceeds limit {MAX_OWNED_TAPS}"
        );
        Ok(Self {
            hidden_dim,
            hc_n: hc_n.max(1),
            max_chunk,
            max_window,
            max_owned_taps,
            max_tap_width,
        })
    }

    pub fn handshake_only() -> Self {
        Self {
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 1,
            max_window: 1,
            max_owned_taps: 0,
            max_tap_width: 32,
        }
    }

    /// Pre-allocation frame bounds profile for standalone Expert Fabric workers (`op = 24..=27`).
    pub fn expert_worker() -> Self {
        Self::handshake_only()
    }

    /// Compute the strict upper bound on `payload_len` BEFORE any buffer allocation,
    /// capped at `MAX_FRAME_PAYLOAD_BYTES` (`256 MiB`, well within `u32::MAX`).
    pub fn max_payload_bytes(
        &self,
        op: WireOp,
        is_request: bool,
        flags: u32,
    ) -> anyhow::Result<usize> {
        ensure!(
            (flags & !ALLOWED_WIRE_FLAGS) == 0,
            "unknown or reserved wire flag bits 0x{flags:08x}"
        );
        let row_width = compute_row_width(self.hidden_dim, self.hc_n)?;
        let tap_width = usize::try_from(self.max_tap_width).context("tap_width overflow")?;

        let raw_bound = match op {
            WireOp::Ping => 256,
            WireOp::AuthInit | WireOp::AuthReply => MAX_AUTH_FRAME_PAYLOAD_BYTES,
            WireOp::HelloReady => {
                if is_request {
                    0
                } else {
                    ReadyAck::FIXED_BYTES + MAX_OWNED_TAPS * 4
                }
            }
            WireOp::PrefillChunk => self.activation_bound(
                PrefillChunkReq::FIXED_BYTES,
                self.max_chunk as usize,
                row_width,
                tap_width,
                is_request,
                flags,
            )?,
            WireOp::ForwardWindow => self.activation_bound(
                ForwardWindowReq::FIXED_BYTES,
                self.max_window as usize,
                row_width,
                tap_width,
                is_request,
                flags,
            )?,
            WireOp::FinalizeTurn => {
                let dt = WireDType::from_flags(flags)?;
                let fixed = if is_request {
                    FinalizeTurnReq::FIXED_BYTES
                } else {
                    FinalizeTurnRsp::FIXED_BYTES
                };
                let row_max = dt.encoded_matrix_bytes(1, row_width)?;
                fixed
                    .checked_add(row_max)
                    .context("FinalizeTurn bound overflow")?
            }
            WireOp::SaveState => {
                if is_request {
                    SaveStateReq::BYTES
                } else {
                    SaveStateRsp::BYTES
                }
            }
            WireOp::RestoreState => {
                if is_request {
                    RestoreStateReq::BYTES
                } else {
                    RestoreStateRsp::BYTES
                }
            }
            WireOp::ResetSession => {
                if is_request {
                    ResetSessionReq::BYTES
                } else {
                    ResetSessionRsp::BYTES
                }
            }
            WireOp::Shutdown => OP_HEADER_BYTES,
            WireOp::LeaderChatPrepare => MAX_LEADER_CHAT_BYTES,
            WireOp::StageOutputStep => {
                let aux_max = if (flags & FLAG_HAS_AUX) != 0 {
                    MAX_AUX_SECTION_BYTES
                } else {
                    0
                };
                if is_request {
                    let dt = WireDType::from_flags(flags)?;
                    let max_tok = self.max_chunk.max(self.max_window) as usize;
                    let per_tap_max = WireDType::F32
                        .encoded_matrix_bytes(max_tok, tap_width)?
                        .checked_add(TAP_DESC_BYTES + 4)
                        .context("StageOutputStep per-tap bound overflow")?;
                    // `StageOutputStepReq` carries upstream `remote_taps` (up to `MAX_OWNED_TAPS`),
                    // not only this stage's local `owned_tap_layers.len()` (which is often 0 on Tail).
                    let taps_total = MAX_OWNED_TAPS
                        .saturating_mul(per_tap_max)
                        .min(MAX_FRAME_PAYLOAD_BYTES);
                    let pre_hidden = StageOutputStepReq::FIXED_BYTES
                        .checked_add(MAX_LEADER_RECENT_TOKENS * 4)
                        .and_then(|v| v.checked_add(max_tok.checked_mul(4)?))
                        .and_then(|v| v.checked_add(4))
                        .and_then(|v| v.checked_add(taps_total))
                        .context("StageOutputStep req prefix overflow")?;
                    if dt == WireDType::None {
                        pre_hidden
                            .checked_add(aux_max)
                            .context("StageOutputStep req bound overflow")?
                    } else {
                        let hidden_max = dt.encoded_matrix_bytes(max_tok, row_width)?;
                        let aligned_start = align_up_64(
                            pre_hidden
                                .checked_add(4)
                                .context("StageOutputStep hidden_len bound overflow")?,
                        );
                        aligned_start
                            .checked_add(hidden_max)
                            .and_then(|v| v.checked_add(aux_max))
                            .context("StageOutputStep req bound overflow")?
                    }
                } else {
                    let per_emitted = 12usize
                        + MAX_LEADER_PIECE_BYTES
                        + (MAX_TOP_LOGPROBS as usize) * LogprobEntry::BYTES;
                    let max_win = self.max_window as usize;
                    StageOutputStepRsp::FIXED_BYTES
                        .checked_add(max_win.checked_mul(per_emitted).context("emitted overflow")?)
                        .and_then(|v| v.checked_add(max_win.checked_mul(4)?))
                        .and_then(|v| v.checked_add(aux_max))
                        .context("StageOutputStep rsp bound overflow")?
                }
            }
            WireOp::ExpertHello => {
                if is_request {
                    ExpertHelloReq::BYTES
                } else {
                    ExpertHelloRsp::MAX_PAYLOAD_BYTES
                }
            }
            WireOp::ExpertAssign => {
                if is_request {
                    ExpertAssignReq::MAX_PAYLOAD_BYTES
                } else {
                    ExpertAssignRsp::MAX_PAYLOAD_BYTES
                }
            }
            WireOp::ExpertLoad => {
                if is_request {
                    MAX_EXPERT_LOAD_FRAME_BYTES
                } else {
                    ExpertLoadRsp::BYTES
                }
            }
            WireOp::ExpertEval => {
                let dt = WireDType::from_flags_non_none(flags)?;
                if is_request {
                    ExpertEvalReq::max_payload_bytes(dt)?
                } else {
                    ExpertEvalRsp::max_payload_bytes(dt)?
                }
            }
            #[cfg(feature = "agent-rpc")]
            WireOp::AgentRpc => MAX_AGENT_RPC_BYTES,
            #[cfg(feature = "agent-rpc")]
            WireOp::SliceChunk => SLICE_CHUNK_HEADER_BYTES + MAX_SLICE_CHUNK_BYTES,
            #[cfg(feature = "agent-rpc")]
            WireOp::PairInit | WireOp::PairAccept => MAX_PAIR_FRAME_BYTES,
            WireOp::ErrorRsp => ErrorRspPayload::FIXED_BYTES + MAX_ERROR_MSG_BYTES,
        };
        Ok(raw_bound.min(MAX_FRAME_PAYLOAD_BYTES))
    }

    fn activation_bound(
        &self,
        req_fixed: usize,
        max_tok: usize,
        row_width: usize,
        tap_width: usize,
        is_request: bool,
        flags: u32,
    ) -> anyhow::Result<usize> {
        let aux_max = if (flags & FLAG_HAS_AUX) != 0 {
            MAX_AUX_SECTION_BYTES
        } else {
            0
        };
        if is_request {
            let dt = WireDType::from_flags(flags)?;
            let tap_desc_max = self
                .max_owned_taps
                .checked_mul(TAP_DESC_BYTES)
                .context("tap desc bound overflow")?;
            let token_ids_max = if (flags & FLAG_HAS_TOKEN_IDS) != 0 {
                max_tok.checked_mul(4).context("token_ids bound overflow")?
            } else {
                0
            };
            let pre_hidden = req_fixed
                .checked_add(tap_desc_max)
                .and_then(|v| v.checked_add(token_ids_max))
                .context("activation req prefix overflow")?;
            if dt == WireDType::None {
                ensure!(
                    (flags & FLAG_HAS_TOKEN_IDS) != 0,
                    "WireDType::None on activation request requires FLAG_HAS_TOKEN_IDS"
                );
                pre_hidden
                    .checked_add(aux_max)
                    .context("activation req bound overflow")
            } else {
                let hidden_max = dt.encoded_matrix_bytes(max_tok, row_width)?;
                let aligned_start = align_up_64(
                    pre_hidden
                        .checked_add(4)
                        .context("hidden_len bound overflow")?,
                );
                aligned_start
                    .checked_add(hidden_max)
                    .and_then(|v| v.checked_add(aux_max))
                    .context("activation req bound overflow")
            }
        } else {
            let dt = WireDType::from_flags(flags)?;
            let hidden_max = if dt == WireDType::None {
                0
            } else {
                dt.encoded_matrix_bytes(max_tok, row_width)?
            };
            let per_tap_max = WireDType::F32
                .encoded_matrix_bytes(max_tok, tap_width)?
                .checked_add(TAP_DESC_BYTES + 4)
                .context("per-tap bound overflow")?;
            let taps_total = self
                .max_owned_taps
                .checked_mul(per_tap_max)
                .context("taps total bound overflow")?;
            ActivationRsp::HIDDEN_OFFSET
                .checked_add(hidden_max)
                .and_then(|v| v.checked_add(taps_total))
                .and_then(|v| v.checked_add(aux_max))
                .context("activation rsp bound overflow")
        }
    }
}
