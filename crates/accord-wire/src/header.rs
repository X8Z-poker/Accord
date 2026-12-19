//! `ACRD v1` universal 32-byte `OpHeader` and `ReadyAck` (`114 + 4 * n_taps` B with
//! `capabilities: u64` negotiation mask).
//!
//! Input: wire byte slices and stage metadata (`OpHeader`, `ReadyAck`).
//! Output: canonical little-endian byte encodings and validated decoded structs.
//! Invariants: reserved `op_flags` bits and reserved header bytes must be zero, and
//! `hidden_dim > 0`, `hc_n >= 1`, `max_chunk >= 1`, `max_window >= 1`, and `n_taps <= MAX_OWNED_TAPS`.

use crate::aux_tap::MAX_OWNED_TAPS;
use crate::codec::WireDType;
use crate::crypto::SHA256_BYTES;
use crate::handshake::StageRole;
use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};

pub const OP_HEADER_BYTES: usize = 32;
pub const NO_PENDING_TOKEN: u32 = u32::MAX;

pub const OP_FLAG_TAIL_REDUCE: u8 = 0x01;
pub const OP_FLAG_PARK: u8 = 0x02;
pub const OP_FLAG_CLEAR_SNAPS: u8 = 0x04;
pub const OP_FLAG_FLUSHED: u8 = 0x08;
pub const OP_FLAG_NO_HIDDEN_OUT: u8 = 0x10;
pub const OP_FLAG_PREFILL_FINAL: u8 = 0x20;
pub const ALLOWED_OP_FLAGS: u8 = OP_FLAG_TAIL_REDUCE
    | OP_FLAG_PARK
    | OP_FLAG_CLEAR_SNAPS
    | OP_FLAG_FLUSHED
    | OP_FLAG_NO_HIDDEN_OUT
    | OP_FLAG_PREFILL_FINAL;

/// Capability bits advertised in `ReadyAck::capabilities` (`u64` LE).
/// Unrecognized bits MUST be ignored by baseline peers unless required by an opt-in feature.
/// Bit 0 (`1 << 0`) is reserved / unassigned in `ACRD 0.6.0`.
pub const CAP_IN_PLACE_HEAD_EMBED: u64 = 1 << 1;
pub const CAP_MULTI_SLOT: u64 = 1 << 2;
/// `ACRD 0.6.0`: Stage owns tokenizer (`LeaderChatPrepare` + piece detokenization).
pub const CAP_TOKENIZER: u64 = 1 << 3;
/// `ACRD 0.6.0`: Stage owns final output head (`output_norm` + `output.weight` + sampling).
pub const CAP_OUTPUT_HEAD: u64 = 1 << 4;
/// `ACRD 0.6.0`: Stage owns native drafter (MTP / draft block / companion draft model).
pub const CAP_NATIVE_DRAFT: u64 = 1 << 5;
/// `ACRD 0.6.0`: Stage supports `WireOp::StageOutputStep` (`op = 23`) in-GPU 1-shot completion.
pub const CAP_STAGE_OUTPUT_STEP: u64 = 1 << 6;
/// `ACRD 0.6.0`: Stage loads `[first_layer, end_layer)` directly from full GGUF (virtual slice).
pub const CAP_VIRTUAL_SLICE: u64 = 1 << 7;
/// `ACRD 0.6.0`: Stage accepts `OP_FLAG_NO_HIDDEN_OUT` on intermediate `PrefillChunk` requests.
pub const CAP_NO_HIDDEN_OUT: u64 = 1 << 8;
/// `ACRD 0.6.0` Expert Fabric: Worker supports `ExpertHello`/`ExpertAssign`/`ExpertLoad`/`ExpertEval` (`op = 24..=27`).
pub const CAP_EXPERT_FABRIC: u64 = 1 << 9;
/// `ACRD 0.6.0` Expert Fabric: Worker honors SwiGLU clamp limit encoded in `ExpertLayerSpec::flags[31:16]`.
pub const CAP_EXPERT_SWIGLU_CLAMP: u64 = 1 << 10;

/// Universal 32-byte little-endian operation header shared by all post-handshake data,
/// control, and Leader envelopes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpHeader {
    pub plan_epoch: u64,
    pub req_id: u64,
    pub op_seq: u64,
    pub position: u32,
    pub slot_id: u16,
    pub dtype: WireDType,
    pub op_flags: u8,
}

impl OpHeader {
    pub const fn new(
        plan_epoch: u64,
        req_id: u64,
        op_seq: u64,
        position: u32,
        slot_id: u16,
        dtype: WireDType,
        op_flags: u8,
    ) -> Self {
        Self {
            plan_epoch,
            req_id,
            op_seq,
            position,
            slot_id,
            dtype,
            op_flags,
        }
    }

    pub const fn control(
        plan_epoch: u64,
        req_id: u64,
        op_seq: u64,
        position: u32,
        slot_id: u16,
    ) -> Self {
        Self::new(
            plan_epoch,
            req_id,
            op_seq,
            position,
            slot_id,
            WireDType::None,
            0,
        )
    }

    pub const fn with_flags(mut self, op_flags: u8) -> Self {
        self.op_flags = op_flags;
        self
    }

    pub const fn tail_reduce(&self) -> bool {
        (self.op_flags & OP_FLAG_TAIL_REDUCE) != 0
    }

    pub const fn is_park(&self) -> bool {
        (self.op_flags & OP_FLAG_PARK) != 0
    }

    pub const fn clear_snaps(&self) -> bool {
        (self.op_flags & OP_FLAG_CLEAR_SNAPS) != 0
    }

    pub const fn flushed(&self) -> bool {
        (self.op_flags & OP_FLAG_FLUSHED) != 0
    }

    pub const fn no_hidden_out(&self) -> bool {
        (self.op_flags & OP_FLAG_NO_HIDDEN_OUT) != 0
    }

    pub const fn prefill_final(&self) -> bool {
        (self.op_flags & OP_FLAG_PREFILL_FINAL) != 0
    }

    pub fn encode(&self) -> anyhow::Result<[u8; OP_HEADER_BYTES]> {
        ensure!(
            (self.op_flags & !ALLOWED_OP_FLAGS) == 0,
            "unknown reserved OpHeader op_flags bits in 0x{:02x}",
            self.op_flags
        );
        let mut out = [0u8; OP_HEADER_BYTES];
        out[0..8].copy_from_slice(&self.plan_epoch.to_le_bytes());
        out[8..16].copy_from_slice(&self.req_id.to_le_bytes());
        out[16..24].copy_from_slice(&self.op_seq.to_le_bytes());
        out[24..28].copy_from_slice(&self.position.to_le_bytes());
        out[28..30].copy_from_slice(&self.slot_id.to_le_bytes());
        out[30] = self.dtype.as_u8();
        out[31] = self.op_flags;
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() >= OP_HEADER_BYTES, "buffer too short for OpHeader");
        let plan_epoch = u64::from_le_bytes(buf[0..8].try_into().unwrap());
        let req_id = u64::from_le_bytes(buf[8..16].try_into().unwrap());
        let op_seq = u64::from_le_bytes(buf[16..24].try_into().unwrap());
        let position = u32::from_le_bytes(buf[24..28].try_into().unwrap());
        let slot_id = u16::from_le_bytes([buf[28], buf[29]]);
        let dtype = WireDType::from_u8(buf[30])?;
        let op_flags = buf[31];
        ensure!(
            (op_flags & !ALLOWED_OP_FLAGS) == 0,
            "unknown reserved OpHeader op_flags bits in 0x{op_flags:02x}"
        );
        Ok(Self {
            plan_epoch,
            req_id,
            op_seq,
            position,
            slot_id,
            dtype,
            op_flags,
        })
    }
}

const fn default_max_slots() -> u16 {
    1
}

/// Stage readiness binding (`WireOp::HelloReady`, `114 + 4 * n_taps` bytes).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadyAck {
    pub stage_id: u16,
    pub role: StageRole,
    #[serde(default = "default_max_slots")]
    pub max_slots: u16,
    pub first_layer: u32,
    pub end_layer: u32,
    pub slice_sha256: [u8; SHA256_BYTES],
    pub manifest_id: [u8; SHA256_BYTES],
    pub plan_epoch: u64,
    #[serde(default)]
    pub capabilities: u64,
    /// Hidden dimension per residual stream (must be `>= 1`).
    pub hidden_dim: u32,
    /// Residual stream multiplier per token (`1` for standard dense/MoE models,
    /// `> 1` for multi-stream / Hyper-Connection architectures; `row_width = hidden_dim * hc_n`).
    pub hc_n: u32,
    pub max_chunk: u32,
    pub max_window: u32,
    pub owned_tap_layers: Vec<u32>,
}

impl ReadyAck {
    pub const FIXED_BYTES: usize = 114;

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        ensure!(self.max_slots >= 1, "ReadyAck max_slots must be >= 1");
        ensure!(self.first_layer <= self.end_layer, "ReadyAck invalid layer range");
        ensure!(self.hidden_dim > 0 && self.hc_n >= 1, "ReadyAck invalid geometry");
        ensure!(self.max_chunk >= 1 && self.max_window >= 1, "ReadyAck invalid chunk/window");
        ensure!(self.owned_tap_layers.len() <= MAX_OWNED_TAPS, "ReadyAck too many taps");

        let mut out = Vec::with_capacity(Self::FIXED_BYTES + self.owned_tap_layers.len() * 4);
        out.extend_from_slice(&self.stage_id.to_le_bytes());
        out.push(self.role as u8);
        out.push(0u8);
        out.extend_from_slice(&self.max_slots.to_le_bytes());
        out.extend_from_slice(&self.first_layer.to_le_bytes());
        out.extend_from_slice(&self.end_layer.to_le_bytes());
        out.extend_from_slice(&self.slice_sha256);
        out.extend_from_slice(&self.manifest_id);
        out.extend_from_slice(&self.plan_epoch.to_le_bytes());
        out.extend_from_slice(&self.capabilities.to_le_bytes());
        out.extend_from_slice(&self.hidden_dim.to_le_bytes());
        out.extend_from_slice(&self.hc_n.to_le_bytes());
        out.extend_from_slice(&self.max_chunk.to_le_bytes());
        out.extend_from_slice(&self.max_window.to_le_bytes());
        out.extend_from_slice(&(self.owned_tap_layers.len() as u32).to_le_bytes());
        for &layer in &self.owned_tap_layers {
            out.extend_from_slice(&layer.to_le_bytes());
        }
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() >= Self::FIXED_BYTES, "ReadyAck payload too short");
        let stage_id = u16::from_le_bytes([buf[0], buf[1]]);
        let role = StageRole::from_u8(buf[2])?;
        ensure!(buf[3] == 0, "ReadyAck reserved byte must be 0");
        let max_slots = u16::from_le_bytes([buf[4], buf[5]]);
        ensure!(max_slots >= 1, "ReadyAck max_slots must be >= 1");
        let first_layer = u32::from_le_bytes(buf[6..10].try_into().unwrap());
        let end_layer = u32::from_le_bytes(buf[10..14].try_into().unwrap());
        ensure!(first_layer <= end_layer, "ReadyAck invalid layer range");
        let mut slice_sha256 = [0u8; SHA256_BYTES];
        slice_sha256.copy_from_slice(&buf[14..46]);
        let mut manifest_id = [0u8; SHA256_BYTES];
        manifest_id.copy_from_slice(&buf[46..78]);
        let plan_epoch = u64::from_le_bytes(buf[78..86].try_into().unwrap());
        let capabilities = u64::from_le_bytes(buf[86..94].try_into().unwrap());
        let hidden_dim = u32::from_le_bytes(buf[94..98].try_into().unwrap());
        let hc_n = u32::from_le_bytes(buf[98..102].try_into().unwrap());
        let max_chunk = u32::from_le_bytes(buf[102..106].try_into().unwrap());
        let max_window = u32::from_le_bytes(buf[106..110].try_into().unwrap());
        let n_taps = u32::from_le_bytes(buf[110..114].try_into().unwrap()) as usize;
        ensure!(hidden_dim > 0 && hc_n >= 1, "ReadyAck invalid geometry");
        ensure!(max_chunk >= 1 && max_window >= 1, "ReadyAck invalid chunk/window");
        ensure!(n_taps <= MAX_OWNED_TAPS, "ReadyAck too many tap layers");
        let expected_len = Self::FIXED_BYTES
            .checked_add(n_taps.checked_mul(4).context("tap len overflow")?)
            .context("ReadyAck len overflow")?;
        ensure!(buf.len() == expected_len, "ReadyAck length mismatch");
        let mut owned_tap_layers = Vec::with_capacity(n_taps);
        let mut off = Self::FIXED_BYTES;
        for _ in 0..n_taps {
            owned_tap_layers.push(u32::from_le_bytes(buf[off..off + 4].try_into().unwrap()));
            off += 4;
        }
        Ok(Self {
            stage_id,
            role,
            max_slots,
            first_layer,
            end_layer,
            slice_sha256,
            manifest_id,
            plan_epoch,
            capabilities,
            hidden_dim,
            hc_n,
            max_chunk,
            max_window,
            owned_tap_layers,
        })
    }
}
