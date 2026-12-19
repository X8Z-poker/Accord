//! `ExpertAssign` (`op = 25`) request/response codecs, `KEEP_EXISTING` delta bitmap validation,
//! `HAS_MODEL_HASH` 32-byte model identity extension, and `ExpertLayerSpec` activation validation.
//!
//! Input: wire payload slices, `ExpertAssignReq` geometry/assignments, and optional `model_hash`.
//! Output: validated request/response structs and exact little-endian wire payloads.
//! Invariants: unknown request flag bits, non-zero reserved `ExpertLayerSpec.flags[15:4]`,
//! reserved `act_type`, invalid `swiglu_clamp` (non-SwiGLU, negative, Inf, or NaN),
//! `KEEP_EXISTING` without `RESET`, mismatched `bitmap_bytes`, and trailing bitmap bits are rejected.

use super::{MAX_EXPERT_ASSIGNMENTS_PER_FRAME, MAX_EXPERT_LAYERS, MAX_EXPERT_N_EMBD};
use crate::cursor::{read_bytes, read_u16_le, read_u32_le, read_u64_le};
use anyhow::{Context, ensure};

/// `ExpertAssignReq::flags` bit 0: reset/replace existing worker arena (`0` = append).
pub const ASSIGN_FLAG_RESET: u32 = 1 << 0;
/// `ExpertAssignReq::flags` bit 1: retain already-loaded experts matching `model_hash`, geometry,
/// and per-layer specs, returning `missing_bitmap` in `ExpertAssignRsp` (requires `RESET`).
pub const ASSIGN_FLAG_KEEP_EXISTING: u32 = 1 << 1;
/// `ExpertAssignReq::flags` bit 2: 32-byte `model_hash` follows the fixed header before `layer_specs[]`.
pub const ASSIGN_FLAG_HAS_MODEL_HASH: u32 = 1 << 2;
/// All defined bits in `ExpertAssignReq::flags` (`0x07`).
pub const EXPERT_ASSIGN_ALLOWED_FLAGS: u32 =
    ASSIGN_FLAG_RESET | ASSIGN_FLAG_KEEP_EXISTING | ASSIGN_FLAG_HAS_MODEL_HASH;

/// `ExpertLayerSpec::flags` lower 4 bits encode activation function (`act_type`).
pub const EXPERT_ACT_MASK: u32 = 0x0F;
/// `silu(gate) * up` (default MoE SwiGLU).
pub const EXPERT_ACT_SWIGLU: u32 = 0;
/// `gelu(gate) * up`.
pub const EXPERT_ACT_GEGLU: u32 = 1;
/// `ReGLU`: `relu(gate) * up`.
pub const EXPERT_ACT_RELU2: u32 = 2;
/// `SiLU_NoGate`: `silu(gate)` with `up_len == 0`.
pub const EXPERT_ACT_SILU_NO_GATE: u32 = 3;
/// `ExpertLayerSpec::flags` reserved bits `[15:4]` (MUST be `0`) and `[31:16]` (binary16 SwiGLU clamp).
pub const EXPERT_RESERVED_FLAGS_MASK: u32 = 0x0000_FFF0;
pub const EXPERT_CLAMP_F16_SHIFT: u32 = 16;
pub const EXPERT_CLAMP_F16_MASK: u32 = 0xFFFF_0000;

/// Per-layer quantization format IDs and activation metadata (`16 B`) inside `ExpertAssignReq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertLayerSpec {
    pub gate_format_id: u32,
    pub up_format_id: u32,
    pub down_format_id: u32,
    pub flags: u32,
}

impl ExpertLayerSpec {
    pub const BYTES: usize = 16;

    /// Extract the activation type (`0 = SwiGLU`, `1 = GeGLU`, `2 = ReGLU`, `3 = SiLU_NoGate`).
    #[inline]
    pub const fn act_type(self) -> u32 { self.flags & EXPERT_ACT_MASK }

    /// Extract raw IEEE-754 binary16 SwiGLU clamp bits (`0x0000` = unclamped / `+INF`).
    #[inline]
    pub const fn clamp_f16_bits(self) -> u16 {
        ((self.flags & EXPERT_CLAMP_F16_MASK) >> EXPERT_CLAMP_F16_SHIFT) as u16
    }

    /// Decode SwiGLU clamp limit as `f32`, or `None` when unclamped (`0x0000`).
    #[inline]
    pub fn swiglu_clamp(self) -> Option<f32> {
        let bits = self.clamp_f16_bits();
        (bits != 0).then(|| half::f16::from_bits(bits).to_f32())
    }

    /// Validate reserved bits `[15:4]`, `act_type` (`0..=3`), and optional positive finite binary16 clamp.
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            (self.flags & EXPERT_RESERVED_FLAGS_MASK) == 0,
            "ExpertLayerSpec reserved flags bits [15:4] must be 0 (flags=0x{:08x})",
            self.flags
        );
        let act = self.act_type();
        ensure!(
            act <= EXPERT_ACT_SILU_NO_GATE,
            "ExpertLayerSpec reserved act_type {act} (expected 0..={EXPERT_ACT_SILU_NO_GATE})"
        );
        let clamp = self.clamp_f16_bits();
        if clamp != 0 {
            ensure!(
                act == EXPERT_ACT_SWIGLU,
                "ExpertLayerSpec non-zero swiglu_clamp 0x{clamp:04x} requires SwiGLU act_type=0, got {act}"
            );
            ensure!(
                (clamp & 0x8000) == 0 && (clamp & 0x7C00) != 0x7C00,
                "ExpertLayerSpec swiglu_clamp 0x{clamp:04x} must be positive finite binary16"
            );
        }
        Ok(())
    }
}

/// `(layer_id, expert_id)` assignment entry (`4 B`) inside `ExpertAssignReq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertIdPair {
    pub layer_id: u16,
    pub expert_id: u16,
}

impl ExpertIdPair {
    pub const BYTES: usize = 4;
}

/// Compute the exact byte length of `ExpertAssignRsp`'s `missing_bitmap` for `n_assignments`.
#[inline]
pub const fn expert_assign_bitmap_bytes(n_assignments: usize) -> usize {
    n_assignments.div_ceil(8)
}

/// `ExpertAssign` request (`op = 25`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertAssignReq {
    pub plan_epoch: u64,
    pub n_layers: u32,
    pub n_experts: u32,
    pub n_embd: u32,
    pub ff_dim: u32,
    pub flags: u32,
    /// Optional 32-byte model identity hash present iff `(flags & ASSIGN_FLAG_HAS_MODEL_HASH) != 0`.
    pub model_hash: Option<[u8; 32]>,
    pub layer_specs: Vec<ExpertLayerSpec>,
    pub assignments: Vec<ExpertIdPair>,
}

impl ExpertAssignReq {
    pub const FIXED_BYTES: usize = 36;
    pub const MODEL_HASH_BYTES: usize = 32;
    pub const MAX_PAYLOAD_BYTES: usize = Self::FIXED_BYTES
        + Self::MODEL_HASH_BYTES
        + MAX_EXPERT_LAYERS * ExpertLayerSpec::BYTES
        + MAX_EXPERT_ASSIGNMENTS_PER_FRAME * ExpertIdPair::BYTES;

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> anyhow::Result<()> {
        validate_assign_header(
            self.n_layers, self.n_experts, self.n_embd, self.ff_dim,
            self.flags, self.layer_specs.len(), self.assignments.len(),
        )?;
        let has_hash = (self.flags & ASSIGN_FLAG_HAS_MODEL_HASH) != 0;
        ensure!(
            has_hash == self.model_hash.is_some(),
            "ExpertAssignReq HAS_MODEL_HASH flag ({has_hash}) must match model_hash.is_some() ({})",
            self.model_hash.is_some()
        );
        for spec in &self.layer_specs {
            spec.validate()?;
        }
        for a in &self.assignments {
            ensure!(
                (a.layer_id as u32) < self.n_layers && (a.expert_id as u32) < self.n_experts,
                "ExpertAssignReq assignment ({}, {}) out of bounds ({}, {})",
                a.layer_id, a.expert_id, self.n_layers, self.n_experts
            );
        }
        let hash_bytes = if has_hash { Self::MODEL_HASH_BYTES } else { 0 };
        let total = Self::FIXED_BYTES
            + hash_bytes
            + self.layer_specs.len() * ExpertLayerSpec::BYTES
            + self.assignments.len() * ExpertIdPair::BYTES;
        out.clear();
        out.reserve(total);
        out.extend_from_slice(&self.plan_epoch.to_le_bytes());
        out.extend_from_slice(&self.n_layers.to_le_bytes());
        out.extend_from_slice(&self.n_experts.to_le_bytes());
        out.extend_from_slice(&self.n_embd.to_le_bytes());
        out.extend_from_slice(&self.ff_dim.to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&(self.layer_specs.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.assignments.len() as u32).to_le_bytes());
        if let Some(hash) = &self.model_hash {
            out.extend_from_slice(hash);
        }
        for s in &self.layer_specs {
            out.extend_from_slice(&s.gate_format_id.to_le_bytes());
            out.extend_from_slice(&s.up_format_id.to_le_bytes());
            out.extend_from_slice(&s.down_format_id.to_le_bytes());
            out.extend_from_slice(&s.flags.to_le_bytes());
        }
        for a in &self.assignments {
            out.extend_from_slice(&a.layer_id.to_le_bytes());
            out.extend_from_slice(&a.expert_id.to_le_bytes());
        }
        debug_assert_eq!(out.len(), total);
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() >= Self::FIXED_BYTES, "ExpertAssignReq too short");
        let mut off = 0usize;
        let plan_epoch = read_u64_le(buf, &mut off)?;
        let n_layers = read_u32_le(buf, &mut off)?;
        let n_experts = read_u32_le(buf, &mut off)?;
        let n_embd = read_u32_le(buf, &mut off)?;
        let ff_dim = read_u32_le(buf, &mut off)?;
        let flags = read_u32_le(buf, &mut off)?;
        let n_layer_specs = read_u32_le(buf, &mut off)? as usize;
        let n_assignments = read_u32_le(buf, &mut off)? as usize;

        validate_assign_header(
            n_layers, n_experts, n_embd, ff_dim, flags, n_layer_specs, n_assignments,
        )?;
        let hash_bytes = if (flags & ASSIGN_FLAG_HAS_MODEL_HASH) != 0 { Self::MODEL_HASH_BYTES } else { 0 };
        let specs_bytes = n_layer_specs
            .checked_mul(ExpertLayerSpec::BYTES)
            .context("ExpertAssignReq layer_specs byte overflow")?;
        let assign_bytes = n_assignments
            .checked_mul(ExpertIdPair::BYTES)
            .context("ExpertAssignReq assignments byte overflow")?;
        let expected_len = Self::FIXED_BYTES
            .checked_add(hash_bytes)
            .and_then(|v| v.checked_add(specs_bytes))
            .and_then(|v| v.checked_add(assign_bytes))
            .context("ExpertAssignReq total byte overflow")?;
        ensure!(
            buf.len() == expected_len,
            "ExpertAssignReq length {} != expected {expected_len}",
            buf.len()
        );

        let model_hash = if hash_bytes != 0 {
            let slice =
                read_bytes(buf, &mut off, Self::MODEL_HASH_BYTES, "ExpertAssign model_hash")?;
            let mut h = [0u8; Self::MODEL_HASH_BYTES];
            h.copy_from_slice(slice);
            Some(h)
        } else {
            None
        };

        let mut layer_specs = Vec::with_capacity(n_layer_specs);
        for _ in 0..n_layer_specs {
            let spec = ExpertLayerSpec {
                gate_format_id: read_u32_le(buf, &mut off)?,
                up_format_id: read_u32_le(buf, &mut off)?,
                down_format_id: read_u32_le(buf, &mut off)?,
                flags: read_u32_le(buf, &mut off)?,
            };
            spec.validate()?;
            layer_specs.push(spec);
        }
        let mut assignments = Vec::with_capacity(n_assignments);
        for _ in 0..n_assignments {
            let layer_id = read_u16_le(buf, &mut off)?;
            let expert_id = read_u16_le(buf, &mut off)?;
            ensure!(
                (layer_id as u32) < n_layers && (expert_id as u32) < n_experts,
                "ExpertAssignReq assignment ({layer_id}, {expert_id}) out of bounds ({n_layers}, {n_experts})"
            );
            assignments.push(ExpertIdPair { layer_id, expert_id });
        }
        debug_assert_eq!(off, buf.len());
        Ok(Self {
            plan_epoch, n_layers, n_experts, n_embd, ff_dim, flags,
            model_hash, layer_specs, assignments,
        })
    }
}

fn validate_assign_header(
    n_layers: u32,
    n_experts: u32,
    n_embd: u32,
    ff_dim: u32,
    flags: u32,
    n_layer_specs: usize,
    n_assignments: usize,
) -> anyhow::Result<()> {
    ensure!(
        n_layers > 0 && (n_layers as usize) <= MAX_EXPERT_LAYERS,
        "ExpertAssignReq invalid n_layers {n_layers} (1..={MAX_EXPERT_LAYERS})"
    );
    ensure!(
        n_experts > 0 && n_experts <= (u16::MAX as u32) + 1,
        "ExpertAssignReq invalid n_experts {n_experts}"
    );
    ensure!(
        n_embd > 0 && n_embd <= MAX_EXPERT_N_EMBD,
        "ExpertAssignReq invalid n_embd {n_embd} (1..={MAX_EXPERT_N_EMBD})"
    );
    ensure!(ff_dim > 0, "ExpertAssignReq ff_dim must be > 0");
    ensure!(
        (flags & !EXPERT_ASSIGN_ALLOWED_FLAGS) == 0,
        "ExpertAssignReq unknown flags 0x{flags:08x}"
    );
    if (flags & ASSIGN_FLAG_KEEP_EXISTING) != 0 {
        ensure!(
            (flags & ASSIGN_FLAG_RESET) != 0,
            "ExpertAssignReq KEEP_EXISTING requires RESET flag"
        );
    }
    if (flags & ASSIGN_FLAG_RESET) != 0 {
        ensure!(
            n_layer_specs == n_layers as usize,
            "ExpertAssignReq reset requires n_layer_specs ({n_layer_specs}) == n_layers ({n_layers})"
        );
    } else {
        ensure!(
            n_layer_specs == 0,
            "ExpertAssignReq append requires n_layer_specs == 0, got {n_layer_specs}"
        );
    }
    ensure!(
        n_assignments <= MAX_EXPERT_ASSIGNMENTS_PER_FRAME,
        "ExpertAssignReq n_assignments {n_assignments} exceeds {MAX_EXPERT_ASSIGNMENTS_PER_FRAME}"
    );
    Ok(())
}

/// Validate `KEEP_EXISTING` response fields against `n_assignments`.
pub fn validate_expert_assign_bitmap(
    n_assignments: usize,
    already_loaded_count: u32,
    missing_bitmap: &[u8],
) -> anyhow::Result<()> {
    ensure!(
        n_assignments <= MAX_EXPERT_ASSIGNMENTS_PER_FRAME,
        "ExpertAssignRsp n_assignments {n_assignments} exceeds {MAX_EXPERT_ASSIGNMENTS_PER_FRAME}"
    );
    ensure!(
        (already_loaded_count as usize) <= n_assignments,
        "ExpertAssignRsp already_loaded_count {already_loaded_count} exceeds n_assignments {n_assignments}"
    );
    let expected_bytes = expert_assign_bitmap_bytes(n_assignments);
    ensure!(
        missing_bitmap.len() == expected_bytes,
        "ExpertAssignRsp bitmap_bytes {} != expected {expected_bytes} for {n_assignments} assignments",
        missing_bitmap.len()
    );
    let rem_bits = n_assignments & 7;
    if rem_bits != 0 {
        let valid_mask = (1u8 << rem_bits) - 1;
        let last = missing_bitmap[expected_bytes - 1];
        ensure!(
            (last & !valid_mask) == 0,
            "ExpertAssignRsp trailing unused bitmap bits must be zero (last=0x{last:02x}, mask=0x{valid_mask:02x})"
        );
    }
    Ok(())
}

/// Optional `KEEP_EXISTING` delta-sync suffix appended to `ExpertAssignRsp`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertAssignKeepExisting {
    pub already_loaded_count: u32,
    pub missing_bitmap: Vec<u8>,
}

/// `ExpertAssign` response (`op = 25`, 24 B fixed header + optional `KEEP_EXISTING` bitmap).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertAssignRsp {
    pub plan_epoch: u64,
    pub accepted_count: u32,
    pub total_assigned: u32,
    pub allocated_bytes: u64,
    /// Present iff the request set `ASSIGN_FLAG_KEEP_EXISTING`.
    pub keep_existing: Option<ExpertAssignKeepExisting>,
}

impl ExpertAssignRsp {
    pub const BYTES: usize = 24;
    pub const FIXED_BYTES: usize = Self::BYTES;
    pub const KEEP_EXISTING_HEADER_BYTES: usize = 8;
    pub const MAX_BITMAP_BYTES: usize =
        expert_assign_bitmap_bytes(MAX_EXPERT_ASSIGNMENTS_PER_FRAME);
    pub const MAX_PAYLOAD_BYTES: usize =
        Self::FIXED_BYTES + Self::KEEP_EXISTING_HEADER_BYTES + Self::MAX_BITMAP_BYTES;

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> anyhow::Result<()> {
        let extra = if let Some(ref ke) = self.keep_existing {
            validate_expert_assign_bitmap(
                self.accepted_count as usize,
                ke.already_loaded_count,
                &ke.missing_bitmap,
            )?;
            Self::KEEP_EXISTING_HEADER_BYTES + ke.missing_bitmap.len()
        } else {
            0
        };
        let total = Self::FIXED_BYTES + extra;
        out.clear();
        out.reserve(total);
        out.extend_from_slice(&self.plan_epoch.to_le_bytes());
        out.extend_from_slice(&self.accepted_count.to_le_bytes());
        out.extend_from_slice(&self.total_assigned.to_le_bytes());
        out.extend_from_slice(&self.allocated_bytes.to_le_bytes());
        if let Some(ref ke) = self.keep_existing {
            out.extend_from_slice(&ke.already_loaded_count.to_le_bytes());
            out.extend_from_slice(&(ke.missing_bitmap.len() as u32).to_le_bytes());
            out.extend_from_slice(&ke.missing_bitmap);
        }
        debug_assert_eq!(out.len(), total);
        Ok(())
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            buf.len() >= Self::FIXED_BYTES,
            "ExpertAssignRsp length {} < {}",
            buf.len(),
            Self::FIXED_BYTES
        );
        let mut off = 0usize;
        let plan_epoch = read_u64_le(buf, &mut off)?;
        let accepted_count = read_u32_le(buf, &mut off)?;
        let total_assigned = read_u32_le(buf, &mut off)?;
        let allocated_bytes = read_u64_le(buf, &mut off)?;
        if buf.len() == Self::FIXED_BYTES {
            return Ok(Self {
                plan_epoch, accepted_count, total_assigned, allocated_bytes, keep_existing: None,
            });
        }
        let min_ext = Self::FIXED_BYTES + Self::KEEP_EXISTING_HEADER_BYTES;
        ensure!(
            buf.len() >= min_ext,
            "ExpertAssignRsp extended length {} < {min_ext}",
            buf.len()
        );
        let already_loaded_count = read_u32_le(buf, &mut off)?;
        let bitmap_bytes = read_u32_le(buf, &mut off)? as usize;
        ensure!(
            (accepted_count as usize) <= MAX_EXPERT_ASSIGNMENTS_PER_FRAME,
            "ExpertAssignRsp accepted_count {accepted_count} exceeds {MAX_EXPERT_ASSIGNMENTS_PER_FRAME}"
        );
        let expected_bitmap = expert_assign_bitmap_bytes(accepted_count as usize);
        ensure!(
            bitmap_bytes == expected_bitmap,
            "ExpertAssignRsp bitmap_bytes {bitmap_bytes} != expected {expected_bitmap}"
        );
        let expected_len = min_ext
            .checked_add(bitmap_bytes)
            .context("ExpertAssignRsp total length overflow")?;
        ensure!(
            buf.len() == expected_len,
            "ExpertAssignRsp length {} != expected {expected_len}",
            buf.len()
        );
        let bitmap_slice =
            read_bytes(buf, &mut off, bitmap_bytes, "ExpertAssignRsp missing_bitmap")?;
        validate_expert_assign_bitmap(accepted_count as usize, already_loaded_count, bitmap_slice)?;
        debug_assert_eq!(off, buf.len());
        Ok(Self {
            plan_epoch, accepted_count, total_assigned, allocated_bytes,
            keep_existing: Some(ExpertAssignKeepExisting {
                already_loaded_count,
                missing_bitmap: bitmap_slice.to_vec(),
            }),
        })
    }

    pub fn decode_for_request(
        buf: &[u8],
        expect_keep_existing: bool,
        expected_n_assignments: usize,
    ) -> anyhow::Result<Self> {
        if !expect_keep_existing {
            ensure!(
                buf.len() == Self::FIXED_BYTES,
                "ExpertAssignRsp without KEEP_EXISTING must be {} B, got {}",
                Self::FIXED_BYTES, buf.len()
            );
            return Self::decode(buf);
        }
        ensure!(
            buf.len() >= Self::FIXED_BYTES + Self::KEEP_EXISTING_HEADER_BYTES,
            "ExpertAssignRsp with KEEP_EXISTING missing bitmap suffix (len {})", buf.len()
        );
        let rsp = Self::decode(buf)?;
        ensure!(
            rsp.accepted_count as usize == expected_n_assignments,
            "ExpertAssignRsp accepted_count {} != expected n_assignments {expected_n_assignments}",
            rsp.accepted_count
        );
        let ke = rsp.keep_existing.as_ref().context("ExpertAssignRsp missing KEEP_EXISTING payload")?;
        validate_expert_assign_bitmap(expected_n_assignments, ke.already_loaded_count, &ke.missing_bitmap)?;
        Ok(rsp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{AuthenticatedChannel, FrameBounds, WireOp};
    use crate::handshake::{
        EdgeKind, PeerCredentialPolicy, ReplayGuard, SecurityProfile, StageRole,
    };
    use std::net::{TcpListener, TcpStream};
    use std::thread;

    fn sample_spec() -> ExpertLayerSpec {
        ExpertLayerSpec {
            gate_format_id: 23,
            up_format_id: 23,
            down_format_id: 12,
            flags: EXPERT_ACT_SWIGLU,
        }
    }

    #[test]
    fn assign_24b_rsp_and_act_type_validation() {
        for act in [
            EXPERT_ACT_SWIGLU,
            EXPERT_ACT_GEGLU,
            EXPERT_ACT_RELU2,
            EXPERT_ACT_SILU_NO_GATE,
        ] {
            let mut spec = sample_spec();
            spec.flags = act;
            assert_eq!(spec.act_type(), act);
            let req = ExpertAssignReq {
                plan_epoch: 101,
                n_layers: 1,
                n_experts: 8,
                n_embd: 2560,
                ff_dim: 640,
                flags: ASSIGN_FLAG_RESET,
                model_hash: None,
                layer_specs: vec![spec],
                assignments: vec![
                    ExpertIdPair { layer_id: 0, expert_id: 1 },
                    ExpertIdPair { layer_id: 0, expert_id: 4 },
                ],
            };
            let req_bytes = req.encode().unwrap();
            assert_eq!(req_bytes.len(), 36 + 16 + 8);
            assert_eq!(ExpertAssignReq::decode(&req_bytes).unwrap(), req);
        }

        // Reject reserved act_type (4..=15) and non-zero reserved bits [15:4] on encode & decode.
        for bad_spec_flags in [4u32, 15, 0x10, 0x100, 0x8000, 0x4900_0010, 0x4900_FFF0, u32::MAX] {
            let mut spec = sample_spec();
            spec.flags = bad_spec_flags;
            let bad_req = ExpertAssignReq {
                plan_epoch: 101,
                n_layers: 1,
                n_experts: 8,
                n_embd: 2560,
                ff_dim: 640,
                flags: ASSIGN_FLAG_RESET,
                model_hash: None,
                layer_specs: vec![spec],
                assignments: vec![],
            };
            assert!(bad_req.encode().is_err(), "expected encode err for flags=0x{bad_spec_flags:08x}");

            let ok_req = ExpertAssignReq {
                layer_specs: vec![sample_spec()],
                ..bad_req
            };
            let mut raw = ok_req.encode().unwrap();
            raw[36 + 12..36 + 16].copy_from_slice(&bad_spec_flags.to_le_bytes());
            assert!(
                ExpertAssignReq::decode(&raw).is_err(),
                "expected decode err for flags=0x{bad_spec_flags:08x}"
            );
        }

        let rsp = ExpertAssignRsp {
            plan_epoch: 101,
            accepted_count: 2,
            total_assigned: 2,
            allocated_bytes: 8192,
            keep_existing: None,
        };
        let rsp_bytes = rsp.encode().unwrap();
        assert_eq!(rsp_bytes.len(), 24);
        assert_eq!(ExpertAssignRsp::decode(&rsp_bytes).unwrap(), rsp);
        assert_eq!(
            ExpertAssignRsp::decode_for_request(&rsp_bytes, false, 2).unwrap(),
            rsp
        );
        assert!(ExpertAssignRsp::decode_for_request(&rsp_bytes, true, 2).is_err());
    }

    #[test]
    fn swiglu_clamp_roundtrip_and_strict_validation() {
        use crate::expert::ExpertHelloRsp;
        use crate::header::{CAP_EXPERT_FABRIC, CAP_EXPERT_SWIGLU_CLAMP};

        assert_eq!(CAP_EXPERT_SWIGLU_CLAMP, 1u64 << 10);
        let hello = ExpertHelloRsp {
            server_version: 1,
            cpu_threads: 8,
            max_ram_bytes: 16 << 30,
            capabilities: CAP_EXPERT_FABRIC | CAP_EXPERT_SWIGLU_CLAMP,
            max_batch_tokens: 16,
            format_ids: vec![8, 12],
            reserved: 0,
        };
        let hello_bytes = hello.encode().unwrap();
        assert_eq!(ExpertHelloRsp::decode(&hello_bytes).unwrap(), hello);

        // Valid positive finite binary16 SwiGLU clamps (0x4900 = 10.0f, min subnormal 0x0001, max 0x7BFF).
        for (bits, expected_f32) in [
            (0x4900u16, Some(10.0f32)),
            (0x0001u16, Some(half::f16::from_bits(0x0001).to_f32())),
            (0x7BFFu16, Some(65_504.0f32)),
            (0x0000u16, None),
        ] {
            let mut spec = sample_spec();
            spec.flags = ((bits as u32) << EXPERT_CLAMP_F16_SHIFT) | EXPERT_ACT_SWIGLU;
            assert_eq!(spec.clamp_f16_bits(), bits);
            assert_eq!(spec.swiglu_clamp(), expected_f32);
            if bits == 0x4900 {
                assert_eq!(spec.flags, 0x4900_0000);
            }
            let req = ExpertAssignReq {
                plan_epoch: 202,
                n_layers: 1,
                n_experts: 4,
                n_embd: 1024,
                ff_dim: 512,
                flags: ASSIGN_FLAG_RESET,
                model_hash: None,
                layer_specs: vec![spec],
                assignments: vec![ExpertIdPair { layer_id: 0, expert_id: 0 }],
            };
            let raw = req.encode().unwrap();
            assert_eq!(raw.len(), 36 + 16 + 4);
            let dec = ExpertAssignReq::decode(&raw).unwrap();
            assert_eq!(dec, req);
            assert_eq!(dec.layer_specs[0].swiglu_clamp(), expected_f32);
        }

        // Reject non-SwiGLU clamp, +Inf, -Inf, NaN, -0.0, negative finite, and reserved [15:4].
        let invalid_flags = [
            0x4900_0001u32, // GeGLU + clamp
            0x4900_0002u32, // ReGLU + clamp
            0x4900_0003u32, // SiLU_NoGate + clamp
            0x7C00_0000u32, // +Inf
            0x7C01_0000u32, // +sNaN
            0x7E00_0000u32, // +qNaN
            0x7FFF_0000u32, // +NaN max
            0x8000_0000u32, // -0.0
            0x8001_0000u32, // -min subnormal
            0xC900_0000u32, // -10.0
            0xFBFF_0000u32, // -65504.0
            0xFC00_0000u32, // -Inf
            0xFC01_0000u32, // -NaN
            0xFFFF_0000u32, // -NaN max
            0x4900_0010u32, // reserved bit 4
            0x4900_8000u32, // reserved bit 15
            0x0000_00F0u32, // reserved bits [7:4]
        ];
        let base_ok = ExpertAssignReq {
            plan_epoch: 202,
            n_layers: 1,
            n_experts: 4,
            n_embd: 1024,
            ff_dim: 512,
            flags: ASSIGN_FLAG_RESET,
            model_hash: None,
            layer_specs: vec![sample_spec()],
            assignments: vec![],
        };
        let base_raw = base_ok.encode().unwrap();
        for bad_flags in invalid_flags {
            let mut bad = base_ok.clone();
            bad.layer_specs[0].flags = bad_flags;
            assert!(
                bad.encode().is_err(),
                "expected encode failure for flags=0x{bad_flags:08x}"
            );
            let mut raw = base_raw.clone();
            raw[36 + 12..36 + 16].copy_from_slice(&bad_flags.to_le_bytes());
            assert!(
                ExpertAssignReq::decode(&raw).is_err(),
                "expected decode failure for flags=0x{bad_flags:08x}"
            );
        }
    }

    #[test]
    fn keep_existing_and_model_hash_roundtrip_edge_sizes() {
        let hash = [0xA5u8; 32];
        for n in [0usize, 1, 7, 8, 9, 13, 16] {
            let assignments: Vec<ExpertIdPair> = (0..n)
                .map(|i| ExpertIdPair {
                    layer_id: 0,
                    expert_id: i as u16,
                })
                .collect();
            let req = ExpertAssignReq {
                plan_epoch: 77,
                n_layers: 1,
                n_experts: 32,
                n_embd: 2560,
                ff_dim: 640,
                flags: ASSIGN_FLAG_RESET | ASSIGN_FLAG_KEEP_EXISTING | ASSIGN_FLAG_HAS_MODEL_HASH,
                model_hash: Some(hash),
                layer_specs: vec![sample_spec()],
                assignments,
            };
            let req_bytes = req.encode().unwrap();
            assert_eq!(req_bytes.len(), 36 + 32 + 16 + n * 4);
            assert_eq!(&req_bytes[36..68], &hash);
            assert_eq!(ExpertAssignReq::decode(&req_bytes).unwrap(), req);

            let bm_len = expert_assign_bitmap_bytes(n);
            let mut bitmap = vec![0u8; bm_len];
            let mut loaded = 0u32;
            for i in 0..n {
                if i % 2 == 0 {
                    bitmap[i >> 3] |= 1u8 << (i & 7);
                } else {
                    loaded += 1;
                }
            }
            let rsp = ExpertAssignRsp {
                plan_epoch: 77,
                accepted_count: n as u32,
                total_assigned: n as u32,
                allocated_bytes: (n as u64) * 4096,
                keep_existing: Some(ExpertAssignKeepExisting {
                    already_loaded_count: loaded,
                    missing_bitmap: bitmap,
                }),
            };
            let rsp_bytes = rsp.encode().unwrap();
            assert_eq!(rsp_bytes.len(), 24 + 8 + bm_len);
            assert_eq!(ExpertAssignRsp::decode(&rsp_bytes).unwrap(), rsp);
            assert_eq!(
                ExpertAssignRsp::decode_for_request(&rsp_bytes, true, n).unwrap(),
                rsp
            );
            assert!(ExpertAssignRsp::decode_for_request(&rsp_bytes, false, n).is_err());
        }
    }

    #[test]
    fn rejects_invalid_flags_missing_hash_and_corrupt_bitmaps() {
        let base_req = ExpertAssignReq {
            plan_epoch: 1,
            n_layers: 1,
            n_experts: 8,
            n_embd: 64,
            ff_dim: 32,
            flags: ASSIGN_FLAG_RESET,
            model_hash: None,
            layer_specs: vec![sample_spec()],
            assignments: vec![ExpertIdPair { layer_id: 0, expert_id: 0 }],
        };

        for bad_flag in [0x08u32, 0x80, 0x100, u32::MAX] {
            let mut r = base_req.clone();
            r.flags = ASSIGN_FLAG_RESET | bad_flag;
            assert!(r.encode().is_err());
        }
        let mut raw_req = base_req.encode().unwrap();
        raw_req[24..28].copy_from_slice(&(ASSIGN_FLAG_RESET | 0x08u32).to_le_bytes());
        assert!(ExpertAssignReq::decode(&raw_req).is_err());

        let mut no_reset = base_req.clone();
        no_reset.flags = ASSIGN_FLAG_KEEP_EXISTING;
        no_reset.layer_specs.clear();
        assert!(no_reset.encode().is_err());

        let mut flag_no_hash = base_req.clone();
        flag_no_hash.flags = ASSIGN_FLAG_RESET | ASSIGN_FLAG_HAS_MODEL_HASH;
        assert!(flag_no_hash.encode().is_err());

        let mut hash_no_flag = base_req.clone();
        hash_no_flag.model_hash = Some([0x11; 32]);
        assert!(hash_no_flag.encode().is_err());

        let valid_rsp = ExpertAssignRsp {
            plan_epoch: 9,
            accepted_count: 3,
            total_assigned: 3,
            allocated_bytes: 1024,
            keep_existing: Some(ExpertAssignKeepExisting {
                already_loaded_count: 1,
                missing_bitmap: vec![0b0000_0101],
            }),
        };
        let valid_bytes = valid_rsp.encode().unwrap();

        let mut bad_loaded = valid_rsp.clone();
        bad_loaded.keep_existing.as_mut().unwrap().already_loaded_count = 4;
        assert!(bad_loaded.encode().is_err());

        let mut bad_trail = valid_rsp.clone();
        bad_trail.keep_existing.as_mut().unwrap().missing_bitmap = vec![0b0000_1001];
        assert!(bad_trail.encode().is_err());

        let mut raw_bm_bomb = valid_bytes.clone();
        raw_bm_bomb[28..32].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(ExpertAssignRsp::decode(&raw_bm_bomb).is_err());

        assert!(ExpertAssignRsp::decode_for_request(&valid_bytes, true, 4).is_err());
    }

    #[test]
    fn authenticated_channel_accepts_tail_role_for_expert_ops() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let secret = b"ef2-assign-bitmap-bounds-secret!".to_vec();
        let bounds = FrameBounds::expert_worker();

        let srv_secret = secret.clone();
        let srv = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let mut guard = ReplayGuard::default();
            let policy = PeerCredentialPolicy {
                expected_responder_id: "accord-expert-worker".to_owned(),
                expected_responder_role: StageRole::Stage,
                expected_edge_kind: EdgeKind::HostToWorker,
                allowed_initiator_id: None,
                allowed_initiator_roles: vec![
                    StageRole::Host,
                    StageRole::Head,
                    StageRole::Stage,
                    StageRole::Tail,
                ],
                min_security_profile: SecurityProfile::TrustedBus,
            };
            let mut ch = AuthenticatedChannel::accept_responder(
                sock,
                &srv_secret,
                &policy,
                bounds,
                &mut guard,
            )
            .unwrap();
            let (fh, pay) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(fh.op, WireOp::ExpertAssign);
            let req = ExpertAssignReq::decode(pay).unwrap();
            assert_eq!(req.model_hash, Some([0x5Au8; 32]));
            let n = req.assignments.len();
            let rsp = ExpertAssignRsp {
                plan_epoch: req.plan_epoch,
                accepted_count: n as u32,
                total_assigned: n as u32,
                allocated_bytes: 65_536,
                keep_existing: Some(ExpertAssignKeepExisting {
                    already_loaded_count: n as u32,
                    missing_bitmap: vec![0u8; expert_assign_bitmap_bytes(n)],
                }),
            };
            ch.send_frame(WireOp::ExpertAssign, 0, &rsp.encode().unwrap())
                .unwrap();
        });

        let sock = TcpStream::connect(addr).unwrap();
        let mut cli = AuthenticatedChannel::connect_initiator(
            sock,
            &secret,
            EdgeKind::HostToWorker,
            StageRole::Tail,
            StageRole::Stage,
            "accord-expert-client",
            "accord-expert-worker",
            bounds,
        )
        .unwrap();

        let assignments: Vec<ExpertIdPair> = (0..100)
            .map(|i| ExpertIdPair {
                layer_id: 0,
                expert_id: i,
            })
            .collect();
        let req = ExpertAssignReq {
            plan_epoch: 5,
            n_layers: 1,
            n_experts: 128,
            n_embd: 2560,
            ff_dim: 640,
            flags: ASSIGN_FLAG_RESET | ASSIGN_FLAG_KEEP_EXISTING | ASSIGN_FLAG_HAS_MODEL_HASH,
            model_hash: Some([0x5Au8; 32]),
            layer_specs: vec![sample_spec()],
            assignments,
        };
        cli.send_frame(WireOp::ExpertAssign, 0, &req.encode().unwrap())
            .unwrap();
        let (rh, rp) = cli.recv_frame().unwrap().unwrap();
        assert_eq!(rh.op, WireOp::ExpertAssign);
        let rsp = ExpertAssignRsp::decode_for_request(rp, true, 100).unwrap();
        let ke = rsp.keep_existing.unwrap();
        assert_eq!(ke.already_loaded_count, 100);
        assert_eq!(ke.missing_bitmap, vec![0u8; 13]);
        drop(cli);
        srv.join().unwrap();
    }
}
