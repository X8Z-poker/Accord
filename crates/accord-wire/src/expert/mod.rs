//! Expert Fabric wire codecs (`op = 24..=27`: `ExpertHello`, `ExpertAssign`,
//! `ExpertLoad`, and `ExpertEval`) for remote MoE expert evaluation over `ACRD v1`.
//!
//! Input: little-endian wire payload slices, frame flags (`WireDType`), and expert geometry/tensors.
//! Output: validated request/response structs, zero-copy borrowed views, and 64-byte-aligned buffers.
//! Invariants: strict pre-allocation length checks, unaligned-safe LE decoding, zero-padded 64-byte
//! activation boundaries, and exact trailing-byte rejection on all payloads.

mod assign;
mod eval;
mod eval_rsp;

pub use assign::{
    ASSIGN_FLAG_HAS_MODEL_HASH, ASSIGN_FLAG_KEEP_EXISTING, ASSIGN_FLAG_RESET, EXPERT_ACT_GEGLU,
    EXPERT_ACT_MASK, EXPERT_ACT_RELU2, EXPERT_ACT_SILU_NO_GATE, EXPERT_ACT_SWIGLU,
    EXPERT_ASSIGN_ALLOWED_FLAGS, EXPERT_CLAMP_F16_MASK, EXPERT_CLAMP_F16_SHIFT,
    EXPERT_RESERVED_FLAGS_MASK, ExpertAssignKeepExisting, ExpertAssignReq, ExpertAssignRsp,
    ExpertIdPair, ExpertLayerSpec, expert_assign_bitmap_bytes, validate_expert_assign_bitmap,
};
pub use eval::{
    ExpertEvalPair, ExpertEvalReq, ExpertEvalReqHeader, ExpertEvalReqRef,
    decode_expert_eval_req_into, encode_expert_eval_req_f32_append, encode_expert_eval_req_into,
};
pub use eval_rsp::{
    ExpertEvalRsp, ExpertEvalRspRef, encode_expert_eval_rsp_f32_append,
    encode_expert_eval_rsp_into,
};

use crate::cursor::{read_bytes, read_u16_le, read_u32_le, read_u64_le};
use crate::header::CAP_EXPERT_FABRIC;
use anyhow::{Context, ensure};

/// Current Expert Fabric payload protocol version (`ExpertHelloReq/Rsp`).
pub const EXPERT_PROTOCOL_VERSION: u32 = 1;
/// `ExpertLoadReq::flags` bit 0: final load chunk in the current `plan_epoch`.
pub const EXPERT_LOAD_FLAG_FINAL: u32 = 1 << 0;

/// Maximum format IDs advertised in `ExpertHelloRsp`.
pub const MAX_EXPERT_HELLO_FORMATS: usize = 256;
/// Maximum model layers accepted in `ExpertAssignReq`.
pub const MAX_EXPERT_LAYERS: usize = 4096;
/// Maximum `(layer_id, expert_id)` entries per `ExpertAssignReq` frame.
pub const MAX_EXPERT_ASSIGNMENTS_PER_FRAME: usize = 65_536;
/// Maximum expert weight items per `ExpertLoadReq` frame.
pub const MAX_EXPERT_LOAD_ITEMS_PER_FRAME: usize = 4096;
/// Maximum `ExpertLoadReq` payload bytes (`64 MiB`, well under `MAX_FRAME_PAYLOAD_BYTES`).
pub const MAX_EXPERT_LOAD_FRAME_BYTES: usize = 64 * 1024 * 1024;
/// Maximum deduplicated active tokens per `ExpertEvalReq`.
pub const MAX_EXPERT_EVAL_ACTIVE_TOKENS: u16 = 1024;
/// Maximum `(active_tok_idx, expert_id)` evaluation pairs per `ExpertEvalReq`.
pub const MAX_EXPERT_EVAL_PAIRS: u16 = 8192;
/// Maximum embedding dimension supported by Expert Fabric frames.
pub const MAX_EXPERT_N_EMBD: u32 = 65_536;

/// `ExpertHello` request (`op = 24`, 8 B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertHelloReq {
    pub client_version: u32,
    pub reserved: u32,
}

impl ExpertHelloReq {
    pub const BYTES: usize = 8;

    pub const fn new() -> Self {
        Self {
            client_version: EXPERT_PROTOCOL_VERSION,
            reserved: 0,
        }
    }

    pub fn encode(&self) -> anyhow::Result<[u8; Self::BYTES]> {
        ensure!(
            self.client_version == EXPERT_PROTOCOL_VERSION,
            "ExpertHelloReq unsupported client_version {}",
            self.client_version
        );
        ensure!(
            self.reserved == 0,
            "ExpertHelloReq reserved field must be 0, got {}",
            self.reserved
        );
        let mut out = [0u8; Self::BYTES];
        out[0..4].copy_from_slice(&self.client_version.to_le_bytes());
        out[4..8].copy_from_slice(&self.reserved.to_le_bytes());
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            buf.len() == Self::BYTES,
            "ExpertHelloReq length {} != {}",
            buf.len(),
            Self::BYTES
        );
        let mut off = 0usize;
        let client_version = read_u32_le(buf, &mut off)?;
        let reserved = read_u32_le(buf, &mut off)?;
        ensure!(
            client_version == EXPERT_PROTOCOL_VERSION,
            "ExpertHelloReq unsupported client_version {client_version}"
        );
        ensure!(reserved == 0, "ExpertHelloReq reserved must be 0, got {reserved}");
        Ok(Self {
            client_version,
            reserved,
        })
    }
}

impl Default for ExpertHelloReq {
    fn default() -> Self {
        Self::new()
    }
}

fn validate_format_ids(format_ids: &[u32]) -> anyhow::Result<()> {
    ensure!(
        format_ids.len() <= MAX_EXPERT_HELLO_FORMATS,
        "ExpertHelloRsp n_formats {} exceeds {MAX_EXPERT_HELLO_FORMATS}",
        format_ids.len()
    );
    for (idx, &fmt_id) in format_ids.iter().enumerate() {
        ensure!(
            !format_ids[..idx].contains(&fmt_id),
            "ExpertHelloRsp duplicate format_id 0x{fmt_id:08x}"
        );
    }
    Ok(())
}

/// `ExpertHello` response (`op = 24`, 32 B fixed header + `4 * n_formats` B).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertHelloRsp {
    pub server_version: u32,
    pub cpu_threads: u32,
    pub max_ram_bytes: u64,
    pub capabilities: u64,
    pub max_batch_tokens: u32,
    pub format_ids: Vec<u32>,
    pub reserved: u16,
}

impl ExpertHelloRsp {
    pub const FIXED_BYTES: usize = 32;
    pub const MAX_PAYLOAD_BYTES: usize = Self::FIXED_BYTES + MAX_EXPERT_HELLO_FORMATS * 4;

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        ensure!(
            self.server_version == EXPERT_PROTOCOL_VERSION,
            "ExpertHelloRsp unsupported server_version {}",
            self.server_version
        );
        ensure!(
            (self.capabilities & CAP_EXPERT_FABRIC) != 0,
            "ExpertHelloRsp capabilities must advertise CAP_EXPERT_FABRIC"
        );
        ensure!(
            (1..=MAX_EXPERT_EVAL_ACTIVE_TOKENS as u32).contains(&self.max_batch_tokens),
            "ExpertHelloRsp max_batch_tokens {} out of range 1..={MAX_EXPERT_EVAL_ACTIVE_TOKENS}",
            self.max_batch_tokens
        );
        ensure!(
            self.reserved == 0,
            "ExpertHelloRsp reserved field must be 0, got {}",
            self.reserved
        );
        validate_format_ids(&self.format_ids)?;

        let total = Self::FIXED_BYTES + self.format_ids.len() * 4;
        let mut out = Vec::with_capacity(total);
        out.extend_from_slice(&self.server_version.to_le_bytes());
        out.extend_from_slice(&self.cpu_threads.to_le_bytes());
        out.extend_from_slice(&self.max_ram_bytes.to_le_bytes());
        out.extend_from_slice(&self.capabilities.to_le_bytes());
        out.extend_from_slice(&self.max_batch_tokens.to_le_bytes());
        out.extend_from_slice(&(self.format_ids.len() as u16).to_le_bytes());
        out.extend_from_slice(&self.reserved.to_le_bytes());
        for &fmt_id in &self.format_ids {
            out.extend_from_slice(&fmt_id.to_le_bytes());
        }
        debug_assert_eq!(out.len(), total);
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            buf.len() >= Self::FIXED_BYTES,
            "ExpertHelloRsp length {} < {}",
            buf.len(),
            Self::FIXED_BYTES
        );
        let mut off = 0usize;
        let server_version = read_u32_le(buf, &mut off)?;
        let cpu_threads = read_u32_le(buf, &mut off)?;
        let max_ram_bytes = read_u64_le(buf, &mut off)?;
        let capabilities = read_u64_le(buf, &mut off)?;
        let max_batch_tokens = read_u32_le(buf, &mut off)?;
        let n_formats = read_u16_le(buf, &mut off)? as usize;
        let reserved = read_u16_le(buf, &mut off)?;

        ensure!(
            server_version == EXPERT_PROTOCOL_VERSION,
            "ExpertHelloRsp unsupported server_version {server_version}"
        );
        ensure!(
            (capabilities & CAP_EXPERT_FABRIC) != 0,
            "ExpertHelloRsp missing required CAP_EXPERT_FABRIC"
        );
        ensure!(
            (1..=MAX_EXPERT_EVAL_ACTIVE_TOKENS as u32).contains(&max_batch_tokens),
            "ExpertHelloRsp max_batch_tokens {max_batch_tokens} out of range 1..={MAX_EXPERT_EVAL_ACTIVE_TOKENS}"
        );
        ensure!(reserved == 0, "ExpertHelloRsp reserved must be 0, got {reserved}");
        ensure!(
            n_formats <= MAX_EXPERT_HELLO_FORMATS,
            "ExpertHelloRsp n_formats {n_formats} exceeds {MAX_EXPERT_HELLO_FORMATS}"
        );
        let expected_len = Self::FIXED_BYTES + n_formats * 4;
        ensure!(
            buf.len() == expected_len,
            "ExpertHelloRsp length {} != expected {expected_len}",
            buf.len()
        );
        let mut format_ids = Vec::with_capacity(n_formats);
        for _ in 0..n_formats {
            format_ids.push(read_u32_le(buf, &mut off)?);
        }
        validate_format_ids(&format_ids)?;
        debug_assert_eq!(off, buf.len());
        Ok(Self {
            server_version,
            cpu_threads,
            max_ram_bytes,
            capabilities,
            max_batch_tokens,
            format_ids,
            reserved,
        })
    }
}

/// Owned quantized expert weight item inside `ExpertLoadReq`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertLoadItem {
    pub layer_id: u16,
    pub expert_id: u16,
    pub gate_bytes: Vec<u8>,
    pub up_bytes: Vec<u8>,
    pub down_bytes: Vec<u8>,
    pub extra_bytes: Vec<u8>,
}

/// Borrowed zero-copy quantized expert weight item inside `ExpertLoadReqRef`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertLoadItemRef<'a> {
    pub layer_id: u16,
    pub expert_id: u16,
    pub gate_bytes: &'a [u8],
    pub up_bytes: &'a [u8],
    pub down_bytes: &'a [u8],
    pub extra_bytes: &'a [u8],
}

impl ExpertLoadItem {
    pub const HEADER_BYTES: usize = 20;

    pub fn as_ref(&self) -> ExpertLoadItemRef<'_> {
        ExpertLoadItemRef {
            layer_id: self.layer_id,
            expert_id: self.expert_id,
            gate_bytes: &self.gate_bytes,
            up_bytes: &self.up_bytes,
            down_bytes: &self.down_bytes,
            extra_bytes: &self.extra_bytes,
        }
    }
}

/// Borrowed zero-copy view of `ExpertLoad` request (`op = 26`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertLoadReqRef<'a> {
    pub plan_epoch: u64,
    pub flags: u32,
    pub items: Vec<ExpertLoadItemRef<'a>>,
}

impl<'a> ExpertLoadReqRef<'a> {
    pub fn decode(buf: &'a [u8]) -> anyhow::Result<Self> {
        ensure!(
            buf.len() <= MAX_EXPERT_LOAD_FRAME_BYTES,
            "ExpertLoadReq length {} exceeds max {MAX_EXPERT_LOAD_FRAME_BYTES}",
            buf.len()
        );
        ensure!(buf.len() >= ExpertLoadReq::FIXED_BYTES, "ExpertLoadReq too short");
        let mut off = 0usize;
        let plan_epoch = read_u64_le(buf, &mut off)?;
        let n_items = read_u32_le(buf, &mut off)? as usize;
        let flags = read_u32_le(buf, &mut off)?;
        ensure!(
            (flags & !EXPERT_LOAD_FLAG_FINAL) == 0,
            "ExpertLoadReq unknown flags 0x{flags:08x}"
        );
        ensure!(
            n_items <= MAX_EXPERT_LOAD_ITEMS_PER_FRAME,
            "ExpertLoadReq n_items {n_items} exceeds {MAX_EXPERT_LOAD_ITEMS_PER_FRAME}"
        );
        let min_items_bytes = n_items
            .checked_mul(ExpertLoadItem::HEADER_BYTES)
            .context("ExpertLoadReq item header bytes overflow")?;
        ensure!(
            buf.len().saturating_sub(off) >= min_items_bytes,
            "ExpertLoadReq truncated item headers"
        );
        let mut items = Vec::with_capacity(n_items);
        for _ in 0..n_items {
            let layer_id = read_u16_le(buf, &mut off)?;
            let expert_id = read_u16_le(buf, &mut off)?;
            let gate_len = read_u32_le(buf, &mut off)? as usize;
            let up_len = read_u32_le(buf, &mut off)? as usize;
            let down_len = read_u32_le(buf, &mut off)? as usize;
            let extra_len = read_u32_le(buf, &mut off)? as usize;
            let gate_bytes = read_bytes(buf, &mut off, gate_len, "ExpertLoad gate_bytes")?;
            let up_bytes = read_bytes(buf, &mut off, up_len, "ExpertLoad up_bytes")?;
            let down_bytes = read_bytes(buf, &mut off, down_len, "ExpertLoad down_bytes")?;
            let extra_bytes = read_bytes(buf, &mut off, extra_len, "ExpertLoad extra_bytes")?;
            items.push(ExpertLoadItemRef {
                layer_id,
                expert_id,
                gate_bytes,
                up_bytes,
                down_bytes,
                extra_bytes,
            });
        }
        ensure!(
            off == buf.len(),
            "ExpertLoadReq trailing bytes ({} remaining)",
            buf.len() - off
        );
        Ok(Self {
            plan_epoch,
            flags,
            items,
        })
    }
}

/// Encode a borrowed `ExpertLoad` request directly into `out` without cloning tensor slices.
pub fn encode_expert_load_req_refs(
    plan_epoch: u64,
    flags: u32,
    items: &[ExpertLoadItemRef<'_>],
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    ensure!(
        (flags & !EXPERT_LOAD_FLAG_FINAL) == 0,
        "ExpertLoadReq unknown flags 0x{flags:08x}"
    );
    ensure!(
        items.len() <= MAX_EXPERT_LOAD_ITEMS_PER_FRAME,
        "ExpertLoadReq n_items {} exceeds {MAX_EXPERT_LOAD_ITEMS_PER_FRAME}",
        items.len()
    );
    let mut total = ExpertLoadReq::FIXED_BYTES;
    for item in items {
        let _ = u32::try_from(item.gate_bytes.len()).context("gate_len exceeds u32::MAX")?;
        let _ = u32::try_from(item.up_bytes.len()).context("up_len exceeds u32::MAX")?;
        let _ = u32::try_from(item.down_bytes.len()).context("down_len exceeds u32::MAX")?;
        let _ = u32::try_from(item.extra_bytes.len()).context("extra_len exceeds u32::MAX")?;
        total = total
            .checked_add(ExpertLoadItem::HEADER_BYTES)
            .and_then(|v| v.checked_add(item.gate_bytes.len()))
            .and_then(|v| v.checked_add(item.up_bytes.len()))
            .and_then(|v| v.checked_add(item.down_bytes.len()))
            .and_then(|v| v.checked_add(item.extra_bytes.len()))
            .context("ExpertLoadReq total byte length overflow")?;
    }
    ensure!(
        total <= MAX_EXPERT_LOAD_FRAME_BYTES,
        "ExpertLoadReq total {total} exceeds max {MAX_EXPERT_LOAD_FRAME_BYTES}"
    );
    out.clear();
    out.reserve(total);
    out.extend_from_slice(&plan_epoch.to_le_bytes());
    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    for item in items {
        out.extend_from_slice(&item.layer_id.to_le_bytes());
        out.extend_from_slice(&item.expert_id.to_le_bytes());
        out.extend_from_slice(&(item.gate_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(item.up_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(item.down_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&(item.extra_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(item.gate_bytes);
        out.extend_from_slice(item.up_bytes);
        out.extend_from_slice(item.down_bytes);
        out.extend_from_slice(item.extra_bytes);
    }
    debug_assert_eq!(out.len(), total);
    Ok(())
}

/// Owned `ExpertLoad` request (`op = 26`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertLoadReq {
    pub plan_epoch: u64,
    pub flags: u32,
    pub items: Vec<ExpertLoadItem>,
}

impl ExpertLoadReq {
    pub const FIXED_BYTES: usize = 16;

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let refs: Vec<ExpertLoadItemRef<'_>> =
            self.items.iter().map(ExpertLoadItem::as_ref).collect();
        let mut out = Vec::new();
        encode_expert_load_req_refs(self.plan_epoch, self.flags, &refs, &mut out)?;
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        let view = ExpertLoadReqRef::decode(buf)?;
        Ok(Self {
            plan_epoch: view.plan_epoch,
            flags: view.flags,
            items: view
                .items
                .into_iter()
                .map(|it| ExpertLoadItem {
                    layer_id: it.layer_id,
                    expert_id: it.expert_id,
                    gate_bytes: it.gate_bytes.to_vec(),
                    up_bytes: it.up_bytes.to_vec(),
                    down_bytes: it.down_bytes.to_vec(),
                    extra_bytes: it.extra_bytes.to_vec(),
                })
                .collect(),
        })
    }
}

/// `ExpertLoad` response (`op = 26`, 24 B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertLoadRsp {
    pub plan_epoch: u64,
    pub loaded_items: u32,
    pub total_loaded: u32,
    pub loaded_bytes: u64,
}

impl ExpertLoadRsp {
    pub const BYTES: usize = 24;

    pub fn encode(&self) -> [u8; Self::BYTES] {
        let mut out = [0u8; Self::BYTES];
        out[0..8].copy_from_slice(&self.plan_epoch.to_le_bytes());
        out[8..12].copy_from_slice(&self.loaded_items.to_le_bytes());
        out[12..16].copy_from_slice(&self.total_loaded.to_le_bytes());
        out[16..24].copy_from_slice(&self.loaded_bytes.to_le_bytes());
        out
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            buf.len() == Self::BYTES,
            "ExpertLoadRsp length {} != {}",
            buf.len(),
            Self::BYTES
        );
        let mut off = 0usize;
        Ok(Self {
            plan_epoch: read_u64_le(buf, &mut off)?,
            loaded_items: read_u32_le(buf, &mut off)?,
            total_loaded: read_u32_le(buf, &mut off)?,
            loaded_bytes: read_u64_le(buf, &mut off)?,
        })
    }
}
