//! `ACRD v1` session control envelopes (`FinalizeTurn`, `SaveState` + `OP_FLAG_PARK`,
//! `RestoreState` + `OP_FLAG_PARK`, `ResetSession`, `Shutdown`, and `ErrorRspPayload`).
//!
//! Input: control headers, optional flushed hidden rows, error diagnostics, or wire bytes.
//! Output: validated control request/response structs and bounded wire encodings.
//! Invariants: strict `OP_FLAG_FLUSHED`/dtype consistency, exact fixed-size checks, and
//! UTF-8 safe `ErrorRspPayload` truncation at `MAX_ERROR_MSG_BYTES`.

mod state_ops;

use crate::codec::{WireDType, encode_rows_append};
use crate::cursor::{read_bool, read_u16_le, read_u32_le, read_u64_le};
use crate::frame::MAC_BYTES;
use crate::protocol::{NO_PENDING_TOKEN, OP_FLAG_FLUSHED, OP_HEADER_BYTES, OpHeader};
use anyhow::{Context, bail, ensure};

pub use state_ops::{
    ResetSessionReq, ResetSessionRsp, RestoreStateReq, RestoreStateRsp, SaveStateReq,
    SaveStateRsp,
};

pub const MAX_ERROR_MSG_BYTES: usize = 4096;
/// Sentinel `slot_id` value (`u16::MAX`) instructing `ResetSession` to reset all active slots.
pub const RESET_ALL_SLOTS: u16 = u16::MAX;

/// Borrowed zero-copy view of `FinalizeTurnReq` (`op = 7`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FinalizeTurnReqRef<'a> {
    pub hdr: OpHeader,
    pub flush_pending_token: u32,
    pub row_width: u32,
    pub pending_hidden_encoded: &'a [u8],
}

impl<'a> FinalizeTurnReqRef<'a> {
    pub const fn wire_flags(&self) -> u32 {
        self.hdr.dtype.flag_bits()
    }

    pub fn decode(buf: &'a [u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() >= FinalizeTurnReq::FIXED_BYTES, "FinalizeTurnReq too short");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        let mut off = OP_HEADER_BYTES;
        let flush_pending_token = read_u32_le(buf, &mut off)?;
        let row_width = read_u32_le(buf, &mut off)?;
        let hidden_len = read_u32_le(buf, &mut off)? as usize;
        ensure!(
            buf.len().saturating_sub(off) == hidden_len,
            "FinalizeTurnReq length mismatch"
        );
        if flush_pending_token == NO_PENDING_TOKEN {
            ensure!(
                !hdr.flushed(),
                "OP_FLAG_FLUSHED forbidden when flush_pending_token == NO_PENDING_TOKEN"
            );
            ensure!(
                hdr.dtype == WireDType::None && hidden_len == 0,
                "unexpected pending hidden or dtype when no pending token"
            );
        } else {
            ensure!(
                hdr.flushed(),
                "OP_FLAG_FLUSHED required when flush_pending_token != NO_PENDING_TOKEN"
            );
            if hdr.dtype == WireDType::None {
                ensure!(
                    hidden_len == 0,
                    "FinalizeTurnReq with WireDType::None must have hidden_len == 0"
                );
            } else {
                let exp = hdr.dtype.encoded_matrix_bytes(1, row_width as usize)?;
                ensure!(hidden_len == exp, "FinalizeTurnReq flush hidden_len mismatch");
            }
        }
        Ok(Self {
            hdr,
            flush_pending_token,
            row_width,
            pending_hidden_encoded: &buf[off..],
        })
    }

    pub fn decode_with_flags(buf: &'a [u8], flags: u32) -> anyhow::Result<Self> {
        let flag_dt = WireDType::from_flags(flags)?;
        let parsed = Self::decode(buf)?;
        ensure!(
            parsed.hdr.dtype == flag_dt,
            "FinalizeTurnReq OpHeader.dtype {:?} != frame flags dtype {:?}",
            parsed.hdr.dtype,
            flag_dt
        );
        Ok(parsed)
    }

    pub fn to_owned_req(&self) -> FinalizeTurnReq {
        FinalizeTurnReq {
            hdr: self.hdr,
            flush_pending_token: self.flush_pending_token,
            row_width: self.row_width,
            pending_hidden_encoded: self.pending_hidden_encoded.to_vec(),
        }
    }
}

/// Request envelope for `WireOp::FinalizeTurn` (`op = 7`).
///
/// Supports three modes:
/// 1. No flush: `flush_pending_token == NO_PENDING_TOKEN`, `hdr.dtype == WireDType::None`, `0B` hidden.
/// 2. Head in-place flush: `flush_pending_token != NO_PENDING_TOKEN`, `hdr.dtype == WireDType::None`,
///    `OP_FLAG_FLUSHED`, `0B` hidden (Head embeds `flush_pending_token` on-GPU).
/// 3. Downstream stage flush: `flush_pending_token != NO_PENDING_TOKEN`, numeric `hdr.dtype`,
///    `OP_FLAG_FLUSHED`, and `[1, row_width]` `pending_hidden_encoded`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinalizeTurnReq {
    pub hdr: OpHeader,
    pub flush_pending_token: u32,
    pub row_width: u32,
    pub pending_hidden_encoded: Vec<u8>,
}

impl FinalizeTurnReq {
    pub const FIXED_BYTES: usize = OP_HEADER_BYTES + 12;

    pub const fn no_flush(hdr: OpHeader, row_width: u32) -> Self {
        Self {
            hdr,
            flush_pending_token: NO_PENDING_TOKEN,
            row_width,
            pending_hidden_encoded: Vec::new(),
        }
    }

    pub fn flush(
        mut hdr: OpHeader,
        flush_pending_token: u32,
        row_width: u32,
        pending_hidden_encoded: Vec<u8>,
    ) -> Self {
        hdr.op_flags |= OP_FLAG_FLUSHED;
        Self {
            hdr,
            flush_pending_token,
            row_width,
            pending_hidden_encoded,
        }
    }

    pub const fn wire_flags(&self) -> u32 {
        self.hdr.dtype.flag_bits()
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> anyhow::Result<()> {
        if self.flush_pending_token == NO_PENDING_TOKEN {
            ensure!(
                !self.hdr.flushed(),
                "OP_FLAG_FLUSHED forbidden when flush_pending_token == NO_PENDING_TOKEN"
            );
            ensure!(
                self.hdr.dtype == WireDType::None,
                "FinalizeTurnReq dtype must be WireDType::None when not flushing"
            );
            ensure!(
                self.pending_hidden_encoded.is_empty(),
                "pending_hidden_encoded must be empty when flush_pending_token is None"
            );
        } else {
            ensure!(
                self.hdr.flushed(),
                "OP_FLAG_FLUSHED required when flush_pending_token != NO_PENDING_TOKEN"
            );
            if self.hdr.dtype == WireDType::None {
                ensure!(
                    self.pending_hidden_encoded.is_empty(),
                    "FinalizeTurnReq with WireDType::None (Head in-place flush) must have empty hidden"
                );
            } else {
                let exp = self.hdr.dtype.encoded_matrix_bytes(1, self.row_width as usize)?;
                ensure!(
                    self.pending_hidden_encoded.len() == exp,
                    "FinalizeTurnReq hidden len {} != expected {exp}",
                    self.pending_hidden_encoded.len()
                );
            }
        }
        let hidden_len_u32 =
            u32::try_from(self.pending_hidden_encoded.len()).context("hidden_len overflow")?;
        let total = Self::FIXED_BYTES + self.pending_hidden_encoded.len();
        let payload_start = out.len();
        out.reserve(total + if payload_start > 0 { MAC_BYTES } else { 0 });
        out.extend_from_slice(&self.hdr.encode()?);
        out.extend_from_slice(&self.flush_pending_token.to_le_bytes());
        out.extend_from_slice(&self.row_width.to_le_bytes());
        out.extend_from_slice(&hidden_len_u32.to_le_bytes());
        out.extend_from_slice(&self.pending_hidden_encoded);
        Ok(())
    }

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        Ok(FinalizeTurnReqRef::decode(buf)?.to_owned_req())
    }

    pub fn decode_with_flags(buf: &[u8], flags: u32) -> anyhow::Result<Self> {
        Ok(FinalizeTurnReqRef::decode_with_flags(buf, flags)?.to_owned_req())
    }
}

fn validate_and_write_finalize_turn_rsp_hdr(
    hdr: &OpHeader, flushed: bool, row_width: u32, out: &mut Vec<u8>,
) -> anyhow::Result<usize> {
    ensure!(hdr.flushed() == flushed, "FinalizeTurnRsp OP_FLAG_FLUSHED != flushed");
    let exp = if !flushed {
        ensure!(hdr.dtype == WireDType::None, "FinalizeTurnRsp dtype must be None when flushed == false");
        0
    } else {
        ensure!(hdr.dtype != WireDType::None, "FinalizeTurnRsp dtype must be numeric when flushed == true");
        hdr.dtype.encoded_matrix_bytes(1, row_width as usize)?
    };
    let hidden_len_u32 = u32::try_from(exp).context("hidden_len overflow")?;
    let total = FinalizeTurnRsp::FIXED_BYTES.checked_add(exp).context("FinalizeTurnRsp len overflow")?;
    let hdr_bytes = hdr.encode()?;
    out.reserve(total.checked_add(if out.is_empty() { 0 } else { MAC_BYTES }).context("reserve overflow")?);
    out.extend_from_slice(&hdr_bytes);
    out.push(u8::from(flushed));
    out.extend_from_slice(&row_width.to_le_bytes());
    out.extend_from_slice(&hidden_len_u32.to_le_bytes());
    Ok(exp)
}

/// Encode a `FinalizeTurnRsp` directly from slices into `out` (supports prefixed buffers such as
/// `AuthenticatedChannel::send_frame_with`).
pub fn encode_finalize_turn_rsp_from_slices_into(
    hdr: &OpHeader, flushed: bool, row_width: u32, flushed_hidden_encoded: &[u8], out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let start = out.len();
    let exp = validate_and_write_finalize_turn_rsp_hdr(hdr, flushed, row_width, out)?;
    if flushed_hidden_encoded.len() != exp {
        out.truncate(start);
        bail!("FinalizeTurnRsp hidden len {} != expected {exp}", flushed_hidden_encoded.len());
    }
    out.extend_from_slice(flushed_hidden_encoded);
    Ok(())
}

/// Encode a `FinalizeTurnRsp` directly from `f32` rows into `out` without an intermediate
/// encoded activation buffer (rolls back `out` to its original length on error).
pub fn encode_finalize_turn_rsp_f32_append(
    hdr: &OpHeader, flushed: bool, row_width: u32, flushed_hidden_f32: &[f32], out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let want_elems = if flushed { row_width as usize } else { 0 };
    ensure!(flushed_hidden_f32.len() == want_elems, "FinalizeTurnRsp f32 len {} != {want_elems}", flushed_hidden_f32.len());
    let start = out.len();
    validate_and_write_finalize_turn_rsp_hdr(hdr, flushed, row_width, out)?;
    if flushed && let Err(e) = encode_rows_append(hdr.dtype, flushed_hidden_f32, 1, row_width as usize, out) {
        out.truncate(start);
        return Err(e);
    }
    Ok(())
}

/// Response envelope for `WireOp::FinalizeTurn` (`op = 7`), where `hdr.position = final_forwarded_pos`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinalizeTurnRsp {
    pub hdr: OpHeader,
    pub flushed: bool,
    pub row_width: u32,
    pub flushed_hidden_encoded: Vec<u8>,
}

impl FinalizeTurnRsp {
    pub const FIXED_BYTES: usize = OP_HEADER_BYTES + 9;

    pub const fn wire_flags(&self) -> u32 {
        self.hdr.dtype.flag_bits()
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> anyhow::Result<()> {
        encode_finalize_turn_rsp_from_slices_into(
            &self.hdr,
            self.flushed,
            self.row_width,
            &self.flushed_hidden_encoded,
            out,
        )
    }

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() >= Self::FIXED_BYTES, "FinalizeTurnRsp too short");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        let mut off = OP_HEADER_BYTES;
        let flushed = read_bool(buf, &mut off, "flushed")?;
        let row_width = read_u32_le(buf, &mut off)?;
        let hidden_len = read_u32_le(buf, &mut off)? as usize;
        ensure!(
            buf.len().saturating_sub(off) == hidden_len,
            "FinalizeTurnRsp length mismatch"
        );
        ensure!(
            hdr.flushed() == flushed,
            "FinalizeTurnRsp OP_FLAG_FLUSHED ({}) != flushed ({flushed})",
            hdr.flushed()
        );
        if !flushed {
            ensure!(
                hdr.dtype == WireDType::None && hidden_len == 0,
                "unexpected flushed hidden bytes when flushed == false"
            );
        } else {
            ensure!(
                hdr.dtype != WireDType::None,
                "FinalizeTurnRsp dtype must be numeric (1..=4) when flushed == true"
            );
            let exp = hdr.dtype.encoded_matrix_bytes(1, row_width as usize)?;
            ensure!(hidden_len == exp, "FinalizeTurnRsp flush hidden_len mismatch");
        }
        Ok(Self {
            hdr,
            flushed,
            row_width,
            flushed_hidden_encoded: buf[off..].to_vec(),
        })
    }

    pub fn decode_with_flags(buf: &[u8], flags: u32) -> anyhow::Result<Self> {
        let flag_dt = WireDType::from_flags(flags)?;
        let parsed = Self::decode(buf)?;
        ensure!(
            parsed.hdr.dtype == flag_dt,
            "FinalizeTurnRsp OpHeader.dtype {:?} != frame flags dtype {:?}",
            parsed.hdr.dtype,
            flag_dt
        );
        Ok(parsed)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShutdownReq {
    pub hdr: OpHeader,
}

impl ShutdownReq {
    pub const BYTES: usize = OP_HEADER_BYTES;

    pub fn encode(&self) -> anyhow::Result<[u8; Self::BYTES]> {
        self.hdr.encode()
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() == Self::BYTES, "ShutdownReq length mismatch");
        Ok(Self {
            hdr: OpHeader::decode(buf)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShutdownRsp {
    pub hdr: OpHeader,
}

impl ShutdownRsp {
    pub const BYTES: usize = OP_HEADER_BYTES;

    pub fn encode(&self) -> anyhow::Result<[u8; Self::BYTES]> {
        self.hdr.encode()
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() == Self::BYTES, "ShutdownRsp length mismatch");
        Ok(Self {
            hdr: OpHeader::decode(buf)?,
        })
    }
}

#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireErrorCode {
    ProtocolViolation = 1,
    AuthFailed = 2,
    EpochTainted = 3,
    EpochMismatch = 4,
    ManifestMismatch = 5,
    BoundsExceeded = 6,
    NonFiniteData = 7,
    SnapshotMissing = 8,
    BudgetExhausted = 9,
    InternalError = 10,
}

impl WireErrorCode {
    pub fn from_u16(v: u16) -> anyhow::Result<Self> {
        Ok(match v {
            1 => Self::ProtocolViolation,
            2 => Self::AuthFailed,
            3 => Self::EpochTainted,
            4 => Self::EpochMismatch,
            5 => Self::ManifestMismatch,
            6 => Self::BoundsExceeded,
            7 => Self::NonFiniteData,
            8 => Self::SnapshotMissing,
            9 => Self::BudgetExhausted,
            10 => Self::InternalError,
            other => bail!("unknown WireErrorCode {other}"),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorRspPayload {
    pub code: WireErrorCode,
    pub plan_epoch: u64,
    pub req_id: u64,
    pub op_seq: u64,
    pub slot_id: u16,
    pub message: String,
}

impl ErrorRspPayload {
    pub const FIXED_BYTES: usize = 30;

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let msg_bytes = self.message.as_bytes();
        let trimmed = if msg_bytes.len() > MAX_ERROR_MSG_BYTES {
            let mut end = MAX_ERROR_MSG_BYTES;
            while !self.message.is_char_boundary(end) {
                end -= 1;
            }
            &msg_bytes[..end]
        } else {
            msg_bytes
        };
        let mut out = Vec::with_capacity(Self::FIXED_BYTES + trimmed.len());
        out.extend_from_slice(&(self.code as u16).to_le_bytes());
        out.extend_from_slice(&self.slot_id.to_le_bytes());
        out.extend_from_slice(&self.plan_epoch.to_le_bytes());
        out.extend_from_slice(&self.req_id.to_le_bytes());
        out.extend_from_slice(&self.op_seq.to_le_bytes());
        out.extend_from_slice(&(trimmed.len() as u16).to_le_bytes());
        out.extend_from_slice(trimmed);
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() >= Self::FIXED_BYTES, "ErrorRspPayload too short");
        let mut off = 0usize;
        let code = WireErrorCode::from_u16(read_u16_le(buf, &mut off)?)?;
        let slot_id = read_u16_le(buf, &mut off)?;
        let plan_epoch = read_u64_le(buf, &mut off)?;
        let req_id = read_u64_le(buf, &mut off)?;
        let op_seq = read_u64_le(buf, &mut off)?;
        let msg_len = read_u16_le(buf, &mut off)? as usize;
        ensure!(msg_len <= MAX_ERROR_MSG_BYTES, "ErrorRspPayload message too long");
        ensure!(buf.len() == off + msg_len, "ErrorRspPayload length mismatch");
        let message = std::str::from_utf8(&buf[off..])
            .context("invalid UTF-8 in ErrorRspPayload")?
            .to_string();
        Ok(Self {
            code,
            plan_epoch,
            req_id,
            op_seq,
            slot_id,
            message,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::OP_FLAG_PARK;

    #[test]
    fn control_envelopes_park_finalize_reset_shutdown_and_error_roundtrip() {
        let park_hdr = OpHeader::new(3, 7, 11, 20, 2, WireDType::None, OP_FLAG_PARK);
        let sreq = SaveStateReq {
            hdr: park_hdr,
            snapshot_id: 99,
            prefix_hash: [0xAB; 32],
            ram_budget_bytes: 4096,
        };
        assert!(sreq.is_park());
        let sreq_bytes = sreq.encode().unwrap();
        assert_eq!(sreq_bytes.len(), SaveStateReq::BYTES);
        assert_eq!(SaveStateReq::decode(&sreq_bytes).unwrap(), sreq);

        let srsp = SaveStateRsp {
            hdr: park_hdr,
            snapshot_id: 99,
            prefix_hash: [0xAB; 32],
            saved: true,
            used_ram_bytes: 1024,
        };
        let mut srsp_bytes = srsp.encode().unwrap();
        assert_eq!(SaveStateRsp::decode(&srsp_bytes).unwrap(), srsp);
        srsp_bytes[OP_HEADER_BYTES + 8 + 32] = 2; // invalid bool
        assert!(SaveStateRsp::decode(&srsp_bytes).is_err());

        let rreq = RestoreStateReq {
            hdr: park_hdr,
            snapshot_id: 99,
            expected_prefix_hash: [0xAB; 32],
        };
        assert!(rreq.is_park());
        assert_eq!(RestoreStateReq::decode(&rreq.encode().unwrap()).unwrap(), rreq);
        let rrsp = RestoreStateRsp {
            hdr: park_hdr,
            snapshot_id: 99,
            restored: true,
            prefix_hash: [0xAB; 32],
        };
        assert_eq!(RestoreStateRsp::decode(&rrsp.encode().unwrap()).unwrap(), rrsp);

        // ResetSession all slots + clear_snapshots.
        let reset = ResetSessionReq::new(OpHeader::control(3, 8, 12, 0, RESET_ALL_SLOTS), true);
        assert!(reset.resets_all_slots());
        assert!(reset.should_clear_snapshots());
        assert_eq!(ResetSessionReq::decode(&reset.encode().unwrap()).unwrap(), reset);
        let reset_rsp = ResetSessionRsp {
            hdr: OpHeader::control(3, 8, 12, 0, RESET_ALL_SLOTS),
            cleared_snapshots: true,
            quarantine_lifted: true,
        };
        assert_eq!(ResetSessionRsp::decode(&reset_rsp.encode().unwrap()).unwrap(), reset_rsp);

        // ShutdownReq/Rsp.
        let shut_req = ShutdownReq {
            hdr: OpHeader::control(3, 9, 13, 0, 0),
        };
        assert_eq!(ShutdownReq::decode(&shut_req.encode().unwrap()).unwrap(), shut_req);
        let shut_rsp = ShutdownRsp { hdr: shut_req.hdr };
        assert_eq!(ShutdownRsp::decode(&shut_rsp.encode().unwrap()).unwrap(), shut_rsp);

        // FinalizeTurn: (1) no flush, (2) Head in-place flush (WireDType::None), (3) Q8_0 flush.
        let base_hdr = OpHeader::control(3, 10, 14, 20, 1);
        let f_none = FinalizeTurnReq::no_flush(base_hdr, 32);
        assert_eq!(
            FinalizeTurnReq::decode_with_flags(&f_none.encode().unwrap(), f_none.wire_flags())
                .unwrap(),
            f_none
        );

        let f_head = FinalizeTurnReq::flush(base_hdr, 12345, 32, vec![]);
        assert_eq!(f_head.wire_flags(), 0);
        assert_eq!(
            FinalizeTurnReq::decode_with_flags(&f_head.encode().unwrap(), f_head.wire_flags())
                .unwrap(),
            f_head
        );

        let q8_hdr = OpHeader::new(3, 10, 14, 20, 1, WireDType::Q8_0, OP_FLAG_FLUSHED);
        let f_q8 = FinalizeTurnReq::flush(q8_hdr, 12345, 32, vec![0u8; 34]);
        let f_q8_enc = f_q8.encode().unwrap();
        assert_eq!(
            FinalizeTurnReq::decode_with_flags(&f_q8_enc, f_q8.wire_flags()).unwrap(),
            f_q8
        );
        let f_q8_ref = FinalizeTurnReqRef::decode_with_flags(&f_q8_enc, f_q8.wire_flags()).unwrap();
        assert_eq!(
            f_q8_ref.pending_hidden_encoded.as_ptr(),
            f_q8_enc[FinalizeTurnReq::FIXED_BYTES..].as_ptr()
        );
        assert_eq!(f_q8_ref.to_owned_req(), f_q8);

        let frsp = FinalizeTurnRsp {
            hdr: OpHeader::new(3, 10, 14, 21, 1, WireDType::Q8_0, OP_FLAG_FLUSHED),
            flushed: true,
            row_width: 32,
            flushed_hidden_encoded: vec![0u8; 34],
        };
        let frsp_enc = frsp.encode().unwrap();
        let mut frsp_prefixed = vec![0xEEu8; crate::frame::HEADER_BYTES];
        encode_finalize_turn_rsp_from_slices_into(
            &frsp.hdr,
            frsp.flushed,
            frsp.row_width,
            &frsp.flushed_hidden_encoded,
            &mut frsp_prefixed,
        )
        .unwrap();
        assert_eq!(&frsp_prefixed[crate::frame::HEADER_BYTES..], frsp_enc.as_slice());
        assert_eq!(
            FinalizeTurnRsp::decode_with_flags(&frsp_enc, frsp.wire_flags()).unwrap(),
            frsp
        );

        let mut frsp_f32_buf = vec![0xEEu8; crate::frame::HEADER_BYTES];
        encode_finalize_turn_rsp_f32_append(&frsp.hdr, true, 32, &[0.0f32; 32], &mut frsp_f32_buf)
            .unwrap();
        assert_eq!(frsp_f32_buf, frsp_prefixed);
        let nf_hdr = OpHeader::control(3, 10, 14, 21, 1);
        let mut nf_expected = vec![0xAAu8; crate::frame::HEADER_BYTES];
        encode_finalize_turn_rsp_from_slices_into(&nf_hdr, false, 32, &[], &mut nf_expected)
            .unwrap();
        let mut nf_actual = vec![0xAAu8; crate::frame::HEADER_BYTES];
        encode_finalize_turn_rsp_f32_append(&nf_hdr, false, 32, &[], &mut nf_actual).unwrap();
        assert_eq!(nf_actual, nf_expected);
        let mut nan_buf = vec![0xBBu8; crate::frame::HEADER_BYTES];
        let mut bad_row = [0.0f32; 32];
        bad_row[0] = f32::NAN;
        assert!(encode_finalize_turn_rsp_f32_append(&frsp.hdr, true, 32, &bad_row, &mut nan_buf).is_err());
        assert_eq!(nan_buf.len(), crate::frame::HEADER_BYTES);

        // ErrorRspPayload with canonical §7.1 byte offsets (`code | slot_id | plan_epoch | req_id | op_seq | msg_len`).
        let err = ErrorRspPayload {
            code: WireErrorCode::SnapshotMissing,
            plan_epoch: 3,
            req_id: 7,
            op_seq: 11,
            slot_id: 2,
            message: "missing snap".into(),
        };
        let mut err_b = err.encode().unwrap();
        assert_eq!(&err_b[0..2], &(WireErrorCode::SnapshotMissing as u16).to_le_bytes());
        assert_eq!(&err_b[2..4], &2u16.to_le_bytes());
        assert_eq!(&err_b[4..12], &3u64.to_le_bytes());
        assert_eq!(&err_b[12..20], &7u64.to_le_bytes());
        assert_eq!(&err_b[20..28], &11u64.to_le_bytes());
        assert_eq!(&err_b[28..30], &12u16.to_le_bytes());
        assert_eq!(ErrorRspPayload::decode(&err_b).unwrap(), err);
        err_b.push(0);
        assert!(ErrorRspPayload::decode(&err_b).is_err());

        // FinalizeTurnReq/Rsp reject missing OP_FLAG_FLUSHED or dtype=None when flushed=true.
        let bad_freq = FinalizeTurnReq {
            hdr: OpHeader::control(3, 10, 14, 20, 1),
            flush_pending_token: 55,
            row_width: 32,
            pending_hidden_encoded: vec![],
        };
        assert!(bad_freq.encode().is_err());
        let bad_frsp = FinalizeTurnRsp {
            hdr: OpHeader::new(3, 10, 14, 21, 1, WireDType::None, OP_FLAG_FLUSHED),
            flushed: true,
            row_width: 32,
            flushed_hidden_encoded: vec![],
        };
        assert!(bad_frsp.encode().is_err());
    }
}
