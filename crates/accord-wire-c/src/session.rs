//! Stage worker protocol session state machine and validation helpers for `accord-wire-c`.
//!
//! Tracks `plan_epoch`, `max_slots`, monotonic `(req_id, op_seq)`, `EpochTainted` quarantine,
//! and the encoded `ReadyAck` payload for `acrd_serve_stage_tcp`.
//! Input: incoming `OpHeader`, `ResetSessionReq`, and raw stage frame payload slices.
//! Output: structured `ErrorRsp` frames and validated bounds/session transitions.
//! Invariants: rejects out-of-range slots, stale epochs, non-monotonic sequences, tainted
//! sessions (until a strictly newer `RESET_ALL_SLOTS` reset), and oversized token counts
//! before allocating activation buffers or invoking C callbacks.

use crate::ffi_types::AcrdOutputStepResult;
use accord_wire::{
    AuthenticatedChannel, ErrorRspPayload, FLAG_HAS_ROLLBACK, LeaderDraftTokenOutRef,
    MAX_LEADER_PIECE_BYTES, OP_HEADER_BYTES, OpHeader, ReadyAck, ResetSessionReq,
    StageOutputStepReq, WireDType, WireErrorCode, WireOp,
};
use anyhow::{Context, ensure};
use std::io::{Read, Write};

/// Per-stage protocol state persisted across accepted connections of a stage worker server.
pub(crate) struct StageSessionState {
    stage_id: u16,
    plan_epoch: u64,
    max_slots: u16,
    last_req_id: u64,
    last_op_seq: Option<u64>,
    tainted: bool,
    ready_ack: ReadyAck,
    ready_bytes: Vec<u8>,
}

impl StageSessionState {
    pub(crate) fn new(ready_ack: ReadyAck) -> anyhow::Result<Self> {
        let ready_bytes = ready_ack.encode()?;
        Ok(Self {
            stage_id: ready_ack.stage_id,
            plan_epoch: ready_ack.plan_epoch,
            max_slots: ready_ack.max_slots.max(1),
            last_req_id: 0,
            last_op_seq: None,
            tainted: false,
            ready_ack,
            ready_bytes,
        })
    }

    #[inline]
    pub(crate) fn plan_epoch(&self) -> u64 {
        self.plan_epoch
    }

    #[inline]
    pub(crate) fn is_tainted(&self) -> bool {
        self.tainted
    }

    #[inline]
    pub(crate) fn mark_tainted(&mut self) {
        self.tainted = true;
    }

    #[inline]
    pub(crate) fn ready_bytes(&self) -> &[u8] {
        &self.ready_bytes
    }

    pub(crate) fn fallback_header(&self, payload: &[u8]) -> OpHeader {
        if payload.len() >= OP_HEADER_BYTES
            && let Ok(hdr) = OpHeader::decode(&payload[..OP_HEADER_BYTES])
        {
            return hdr;
        }
        OpHeader::control(self.plan_epoch, 0, 0, 0, 0)
    }

    pub(crate) fn check_op_header(&self, hdr: &OpHeader) -> Result<(), (WireErrorCode, String)> {
        if self.tainted {
            return Err((
                WireErrorCode::EpochTainted,
                format!("stage {} epoch {} is tainted", self.stage_id, self.plan_epoch),
            ));
        }
        if hdr.plan_epoch != self.plan_epoch {
            return Err((
                WireErrorCode::EpochMismatch,
                format!(
                    "OpHeader plan_epoch {} != active {}",
                    hdr.plan_epoch, self.plan_epoch
                ),
            ));
        }
        if hdr.slot_id >= self.max_slots {
            return Err((
                WireErrorCode::BoundsExceeded,
                format!(
                    "OpHeader slot_id {} >= stage max_slots {}",
                    hdr.slot_id, self.max_slots
                ),
            ));
        }
        if hdr.req_id < self.last_req_id {
            return Err((
                WireErrorCode::ProtocolViolation,
                format!("stale req_id {} < active {}", hdr.req_id, self.last_req_id),
            ));
        }
        if hdr.req_id == self.last_req_id
            && let Some(prev) = self.last_op_seq
            && hdr.op_seq <= prev
        {
            return Err((
                WireErrorCode::ProtocolViolation,
                format!("non-monotonic op_seq {} <= {prev}", hdr.op_seq),
            ));
        }
        Ok(())
    }

    pub(crate) fn commit_op_header(&mut self, hdr: &OpHeader) {
        self.last_req_id = hdr.req_id;
        self.last_op_seq = Some(hdr.op_seq);
    }

    pub(crate) fn check_reset(&self, req: &ResetSessionReq) -> Result<(), (WireErrorCode, String)> {
        let resets_all = req.resets_all_slots();
        if !resets_all && req.hdr.slot_id >= self.max_slots {
            return Err((
                WireErrorCode::BoundsExceeded,
                "ResetSession slot_id exceeds stage max_slots".to_owned(),
            ));
        }
        if (self.tainted || req.hdr.plan_epoch > self.plan_epoch) && !resets_all {
            return Err((
                WireErrorCode::ProtocolViolation,
                "ResetSession advancing plan_epoch or lifting taint requires slot_id == RESET_ALL_SLOTS"
                    .to_owned(),
            ));
        }
        if self.tainted {
            if req.hdr.plan_epoch <= self.plan_epoch {
                return Err((
                    WireErrorCode::EpochMismatch,
                    "tainted ResetSession requires strictly newer plan_epoch".to_owned(),
                ));
            }
        } else if req.hdr.plan_epoch == self.plan_epoch {
            if req.hdr.req_id < self.last_req_id
                || (req.hdr.req_id == self.last_req_id
                    && self.last_op_seq.is_some_and(|p| req.hdr.op_seq <= p))
            {
                return Err((
                    WireErrorCode::ProtocolViolation,
                    "ResetSession non-monotonic req_id/op_seq".to_owned(),
                ));
            }
        } else if req.hdr.plan_epoch < self.plan_epoch {
            return Err((
                WireErrorCode::EpochMismatch,
                "stale plan_epoch".to_owned(),
            ));
        }
        Ok(())
    }

    pub(crate) fn apply_reset(&mut self, hdr: &OpHeader) -> anyhow::Result<()> {
        if hdr.plan_epoch != self.plan_epoch {
            self.ready_ack.plan_epoch = hdr.plan_epoch;
            self.ready_bytes = self.ready_ack.encode()?;
        }
        self.plan_epoch = hdr.plan_epoch;
        self.last_req_id = hdr.req_id;
        self.last_op_seq = Some(hdr.op_seq);
        self.tainted = false;
        Ok(())
    }
}

/// Send a structured `WireOp::ErrorRsp` frame, propagating transport write errors to the caller.
pub(crate) fn send_stage_error<S: Read + Write>(
    ch: &mut AuthenticatedChannel<S>,
    code: WireErrorCode,
    hdr: &OpHeader,
    msg: &str,
) -> anyhow::Result<()> {
    let payload = ErrorRspPayload {
        code,
        slot_id: hdr.slot_id,
        plan_epoch: hdr.plan_epoch,
        req_id: hdr.req_id,
        op_seq: hdr.op_seq,
        message: msg.to_owned(),
    };
    let bytes = payload.encode()?;
    ch.send_frame(WireOp::ErrorRsp, 0, &bytes)?;
    Ok(())
}

pub(crate) fn is_non_finite_error(err: &anyhow::Error) -> bool {
    let text = format!("{err:#}");
    text.contains("non-finite") || text.contains("NaN") || text.contains("Inf")
}

pub(crate) fn decode_error_code(err: &anyhow::Error) -> WireErrorCode {
    if is_non_finite_error(err) {
        WireErrorCode::NonFiniteData
    } else {
        WireErrorCode::ProtocolViolation
    }
}

pub(crate) fn encode_error_code(err: &anyhow::Error) -> WireErrorCode {
    if is_non_finite_error(err) {
        WireErrorCode::NonFiniteData
    } else {
        WireErrorCode::InternalError
    }
}

/// Peek the fixed header of `StageOutputStepReq` (`OpHeader`, `rollback_tokens`, `n_tokens`,
/// `row_width`) without allocating variable-length token or tap vectors.
pub(crate) fn peek_stage_output_step_fixed(
    buf: &[u8],
) -> anyhow::Result<(OpHeader, u32, u32, u32)> {
    ensure!(
        buf.len() >= StageOutputStepReq::FIXED_BYTES,
        "StageOutputStepReq too short"
    );
    let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
    let rb = u32::from_le_bytes(buf[OP_HEADER_BYTES..OP_HEADER_BYTES + 4].try_into()?);
    let n_tokens = u32::from_le_bytes(buf[OP_HEADER_BYTES + 4..OP_HEADER_BYTES + 8].try_into()?);
    let row_width = u32::from_le_bytes(buf[OP_HEADER_BYTES + 8..OP_HEADER_BYTES + 12].try_into()?);
    Ok((hdr, rb, n_tokens, row_width))
}

/// Validate session header, dtype role, rollback flag consistency, token count, and row geometry
/// before decoding variable-length sections or allocating activation scratch buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_activation_preamble(
    session: &StageSessionState,
    allows_in_place_embed: bool,
    op_name: &str,
    frame_flags: u32,
    check_rollback_flag: bool,
    hdr: &OpHeader,
    rollback_tokens: u32,
    n_tokens: u32,
    max_tokens: u32,
    row_width: u32,
    expected_row_width: u32,
    expected_row_width_usize: usize,
) -> Result<(), (WireErrorCode, String)> {
    session.check_op_header(hdr)?;
    if hdr.dtype == WireDType::None && !allows_in_place_embed {
        return Err((
            WireErrorCode::ProtocolViolation,
            format!("{op_name} WireDType::None input requires Head or single-stage Tail with in-place embed"),
        ));
    }
    if check_rollback_flag && ((frame_flags & FLAG_HAS_ROLLBACK) != 0) != (rollback_tokens > 0) {
        return Err((
            WireErrorCode::ProtocolViolation,
            format!("{op_name} FLAG_HAS_ROLLBACK inconsistent with rollback_tokens"),
        ));
    }
    if n_tokens == 0 || n_tokens > max_tokens {
        return Err((
            WireErrorCode::BoundsExceeded,
            format!("{op_name} n_tokens {n_tokens} exceeds stage bound 1..={max_tokens}"),
        ));
    }
    if row_width != expected_row_width || hdr.position.checked_add(n_tokens).is_none() {
        return Err((
            WireErrorCode::ProtocolViolation,
            format!("{op_name} pos/width mismatch"),
        ));
    }
    let ok_elems = usize::try_from(n_tokens)
        .ok()
        .and_then(|n| n.checked_mul(expected_row_width_usize))
        .is_some();
    if !ok_elems {
        return Err((
            WireErrorCode::BoundsExceeded,
            format!("{op_name} n_tokens * row_width overflow"),
        ));
    }
    Ok(())
}

/// Validate and copy `AcrdOutputStepResult` pointers returned by `on_stage_output_step`.
///
/// # Safety
/// Caller guarantees `out_res` was populated by a successful `on_stage_output_step` call whose
/// borrowed slices remain valid for lifetime `'a`.
pub(crate) unsafe fn collect_output_step_result<'a>(
    out_res: &'a AcrdOutputStepResult,
    no_hidden_out: bool,
    max_rows: usize,
    max_window: u32,
) -> anyhow::Result<(Vec<LeaderDraftTokenOutRef<'a>>, &'a [u32])> {
    if no_hidden_out {
        ensure!(
            out_res.emitted_count == 0
                && out_res.next_window_len == 0
                && out_res.accepted_count == 0
                && out_res.upstream_rollback_tokens == 0,
            "on_stage_output_step with OP_FLAG_NO_HIDDEN_OUT must return empty emitted/next_window and 0 accepted/rollback"
        );
        return Ok((Vec::new(), &[]));
    }
    let max_emitted = max_rows.saturating_add(1);
    ensure!(
        out_res.emitted_count > 0 && !out_res.emitted.is_null() && out_res.emitted.is_aligned(),
        "on_stage_output_step returned empty, null, or unaligned emitted list"
    );
    ensure!(
        out_res.emitted_count <= max_emitted,
        "on_stage_output_step emitted_count {} exceeds bound {max_emitted}",
        out_res.emitted_count
    );
    let max_next_win = (max_window as usize).max(1);
    ensure!(
        out_res.next_window_len <= max_next_win,
        "on_stage_output_step next_window_len {} exceeds max_window {max_next_win}",
        out_res.next_window_len
    );
    // SAFETY: `out_res.emitted` is non-null, aligned, bounded, and readable for `'a`.
    let raw_emitted = unsafe { std::slice::from_raw_parts(out_res.emitted, out_res.emitted_count) };
    let mut emitted = Vec::with_capacity(raw_emitted.len());
    for item in raw_emitted {
        ensure!(
            item.piece_len <= MAX_LEADER_PIECE_BYTES,
            "on_stage_output_step piece_len {} exceeds {MAX_LEADER_PIECE_BYTES}",
            item.piece_len
        );
        let piece_bytes: &[u8] = if item.piece_len == 0 {
            &[]
        } else {
            ensure!(!item.piece_utf8.is_null(), "on_stage_output_step null piece_utf8");
            // SAFETY: `item.piece_utf8` is non-null (`u8` align 1) and bounded.
            unsafe { std::slice::from_raw_parts(item.piece_utf8, item.piece_len) }
        };
        emitted.push(LeaderDraftTokenOutRef {
            token_id: item.token_id,
            is_eos: (item.item_flags & 1) != 0,
            is_stop: (item.item_flags & 2) != 0,
            piece_bytes,
            logprobs: &[],
        });
    }
    let next_window_tokens = if out_res.next_window_len == 0 {
        &[]
    } else {
        ensure!(
            !out_res.next_window_tokens.is_null() && out_res.next_window_tokens.is_aligned(),
            "on_stage_output_step null/unaligned next_window_tokens"
        );
        // SAFETY: `out_res.next_window_tokens` is non-null, aligned, and bounded for `'a`.
        unsafe { std::slice::from_raw_parts(out_res.next_window_tokens, out_res.next_window_len) }
    };
    Ok((emitted, next_window_tokens))
}

pub(crate) fn callback_err_msg(label: &str, rc: i32, err_buf: &[u8]) -> String {
    let msg = crate::c_err_to_string(err_buf);
    if msg.is_empty() {
        format!("{label} callback failed with code {rc}")
    } else {
        msg
    }
}

pub(crate) fn send_frame_or_taint<S: Read + Write, T, F>(
    ch: &mut AuthenticatedChannel<S>,
    session: &mut StageSessionState,
    res: F,
) -> anyhow::Result<()>
where
    F: FnOnce(&mut AuthenticatedChannel<S>) -> anyhow::Result<T>,
{
    if let Err(e) = res(ch) {
        session.mark_tainted();
        return Err(e);
    }
    Ok(())
}

/// Encode and transmit a frame directly inside `ch`'s reusable buffer, marking `session` tainted
/// on failure. When encoding fails before the channel is poisoned (e.g. non-finite `f32` output),
/// replies with a structured `ErrorRsp` instead of dropping the TCP connection.
pub(crate) fn send_encoded_frame_or_taint<S: Read + Write, F>(
    ch: &mut AuthenticatedChannel<S>,
    session: &mut StageSessionState,
    hdr: &OpHeader,
    op: WireOp,
    flags: u32,
    write_payload: F,
) -> anyhow::Result<()>
where
    F: FnOnce(&mut Vec<u8>) -> anyhow::Result<()>,
{
    if let Err(e) = ch.send_frame_with(op, flags, write_payload) {
        session.mark_tainted();
        if !ch.is_poisoned() {
            return send_stage_error(ch, encode_error_code(&e), hdr, &format!("{e:#}"));
        }
        return Err(e);
    }
    Ok(())
}

pub(crate) fn check_checked_elems(rows: u32, row_width: usize) -> anyhow::Result<usize> {
    usize::try_from(rows)
        .ok()
        .and_then(|r| r.checked_mul(row_width))
        .context("rows * row_width overflow")
}
