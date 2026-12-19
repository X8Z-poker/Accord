//! Control-plane and chat-prepare C-ABI frame handlers for `accord-wire-c`.
//!
//! Handles `FinalizeTurn`, `SaveState`, `RestoreState`, `ResetSession`, and
//! `LeaderChatPrepare` opcodes by validating `StageSessionState`, decoding `ACRD 0.6.0`
//! payloads, invoking optional C callbacks, and sending encoded responses or `ErrorRsp`.
//! Input: authenticated `AuthenticatedChannel`, `DispatchRuntime`, `ScratchBufs`, and `StageSessionState`.
//! Output: encoded control response frames written to the channel.
//! Invariants: reuses `ScratchBufs`, taints the session on post-mutation failures, and keeps
//! missing optional callbacks no-op after header and payload validation.

use crate::session::{
    StageSessionState, callback_err_msg, decode_error_code, send_encoded_frame_or_taint,
    send_frame_or_taint, send_stage_error,
};
use crate::{DispatchRuntime, ScratchBufs};
use accord_wire::{
    AuthenticatedChannel, FinalizeTurnReqRef, FrameHeader, MAX_LEADER_CHAT_BYTES, NO_PENDING_TOKEN,
    OP_FLAG_CLEAR_SNAPS, OP_FLAG_FLUSHED, OpHeader, RESET_ALL_SLOTS, ResetSessionReq,
    ResetSessionRsp, RestoreStateReq, RestoreStateRsp, SaveStateReq, SaveStateRsp, StageRole,
    WireDType, WireErrorCode, WireOp, decode_rows, encode_finalize_turn_rsp_f32_append,
};
use std::ffi::c_char;

pub(crate) fn handle_finalize_turn<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    rt: &DispatchRuntime<'_>,
    scratch: &mut ScratchBufs,
    session: &mut StageSessionState,
    fh: FrameHeader,
    rx_payload: &[u8],
) -> anyhow::Result<()> {
    let req = match FinalizeTurnReqRef::decode_with_flags(rx_payload, fh.flags) {
        Ok(r) => r,
        Err(e) => {
            let hdr = session.fallback_header(rx_payload);
            return send_stage_error(ch, WireErrorCode::ProtocolViolation, &hdr, &format!("{e:#}"));
        }
    };
    if let Err((code, msg)) = session.check_op_header(&req.hdr) {
        return send_stage_error(ch, code, &req.hdr, &msg);
    }
    if req.row_width != rt.row_width_u32 {
        return send_stage_error(
            ch,
            WireErrorCode::ProtocolViolation,
            &req.hdr,
            &format!("FinalizeTurn row_width {} != expected {}", req.row_width, rt.row_width_u32),
        );
    }
    let has_flush = req.flush_pending_token != NO_PENDING_TOKEN;
    if has_flush && req.hdr.dtype == WireDType::None && !rt.allows_in_place_embed {
        return send_stage_error(
            ch,
            WireErrorCode::ProtocolViolation,
            &req.hdr,
            "FinalizeTurn WireDType::None in-place flush requires Head or single-stage Tail with in-place embed",
        );
    }
    if req.hdr.position.checked_add(u32::from(has_flush)).is_none() {
        return send_stage_error(
            ch,
            WireErrorCode::ProtocolViolation,
            &req.hdr,
            "FinalizeTurn position overflow",
        );
    }
    let in_ptr = if has_flush && req.hdr.dtype != WireDType::None {
        if scratch.f32_in.len() < rt.row_width {
            scratch.f32_in.resize(rt.row_width, 0.0);
        }
        if let Err(e) = decode_rows(
            req.hdr.dtype,
            req.pending_hidden_encoded,
            1,
            rt.row_width,
            &mut scratch.f32_in[..rt.row_width],
        ) {
            return send_stage_error(ch, decode_error_code(&e), &req.hdr, &format!("{e:#}"));
        }
        scratch.f32_in.as_ptr()
    } else {
        std::ptr::null()
    };
    let mut flushed = 0u8;
    let mut final_pos = req.hdr.position;
    session.commit_op_header(&req.hdr);
    if let Some(on_fin) = rt.cb.on_finalize_turn {
        scratch.err_buf[0] = 0;
        let (out_ptr, out_hidden_cap) = if has_flush {
            scratch.ensure_f32_out(rt.row_width);
            (scratch.f32_out.as_mut_ptr(), scratch.f32_out.len())
        } else {
            (std::ptr::null_mut(), 0usize)
        };
        // SAFETY: `on_fin` and `rt.cb.user_ctx` are caller-provided C-ABI callbacks; `in_ptr`
        // (null or `rt.row_width` floats), `out_ptr` (null/0 when no flush, else `scratch.f32_out`),
        // `flushed`, `final_pos`, and `scratch.err_buf` are valid buffers for this call.
        let rc = unsafe {
            on_fin(
                rt.cb.user_ctx,
                req.hdr.slot_id,
                req.hdr.position,
                req.flush_pending_token,
                in_ptr,
                out_ptr,
                out_hidden_cap,
                &mut flushed,
                &mut final_pos,
                scratch.err_buf.as_mut_ptr() as *mut c_char,
                scratch.err_buf.len(),
            )
        };
        if rc != 0 {
            session.mark_tainted();
            let msg = callback_err_msg("on_finalize_turn", rc, &scratch.err_buf);
            return send_stage_error(ch, WireErrorCode::InternalError, &req.hdr, &msg);
        }
    }
    let (rsp_hdr, rsp_flushed, rsp_hidden_f32): (OpHeader, bool, &[f32]) =
        if flushed != 0 && has_flush {
            if scratch.f32_out.len() < rt.row_width {
                session.mark_tainted();
                return send_stage_error(
                    ch,
                    WireErrorCode::InternalError,
                    &req.hdr,
                    "on_finalize_turn f32_out capacity smaller than row_width",
                );
            }
            (
                OpHeader::new(
                    req.hdr.plan_epoch,
                    req.hdr.req_id,
                    req.hdr.op_seq,
                    final_pos,
                    req.hdr.slot_id,
                    rt.out_quant,
                    OP_FLAG_FLUSHED,
                ),
                true,
                &scratch.f32_out[..rt.row_width],
            )
        } else {
            (
                OpHeader::control(
                    req.hdr.plan_epoch,
                    req.hdr.req_id,
                    req.hdr.op_seq,
                    final_pos,
                    req.hdr.slot_id,
                ),
                false,
                &[],
            )
        };
    let rsp_flags = rsp_hdr.dtype.flag_bits();
    send_encoded_frame_or_taint(ch, session, &req.hdr, WireOp::FinalizeTurn, rsp_flags, |buf| {
        encode_finalize_turn_rsp_f32_append(
            &rsp_hdr,
            rsp_flushed,
            rt.row_width_u32,
            rsp_hidden_f32,
            buf,
        )
    })
}

pub(crate) fn handle_save_state<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    rt: &DispatchRuntime<'_>,
    scratch: &mut ScratchBufs,
    session: &mut StageSessionState,
    rx_payload: &[u8],
) -> anyhow::Result<()> {
    let req = match SaveStateReq::decode(rx_payload) {
        Ok(r) => r,
        Err(e) => {
            let hdr = session.fallback_header(rx_payload);
            return send_stage_error(ch, WireErrorCode::ProtocolViolation, &hdr, &format!("{e:#}"));
        }
    };
    if let Err((code, msg)) = session.check_op_header(&req.hdr) {
        return send_stage_error(ch, code, &req.hdr, &msg);
    }
    session.commit_op_header(&req.hdr);
    let mut used_bytes = 0u64;
    let mut saved = 0u8;
    if let Some(on_save) = rt.cb.on_save_state {
        scratch.err_buf[0] = 0;
        // SAFETY: `on_save` and `rt.cb.user_ctx` are caller-provided C-ABI callbacks;
        // `prefix_hash` (32 bytes), `used_bytes`, `saved`, and `scratch.err_buf` are valid.
        let rc = unsafe {
            on_save(
                rt.cb.user_ctx,
                req.hdr.slot_id,
                req.snapshot_id,
                req.prefix_hash.as_ptr(),
                req.ram_budget_bytes,
                &mut used_bytes,
                &mut saved,
                scratch.err_buf.as_mut_ptr() as *mut c_char,
                scratch.err_buf.len(),
            )
        };
        if rc != 0 {
            session.mark_tainted();
            let msg = callback_err_msg("on_save_state", rc, &scratch.err_buf);
            return send_stage_error(ch, WireErrorCode::InternalError, &req.hdr, &msg);
        }
    }
    let rsp = SaveStateRsp {
        hdr: req.hdr,
        snapshot_id: req.snapshot_id,
        prefix_hash: req.prefix_hash,
        saved: saved != 0,
        used_ram_bytes: used_bytes,
    };
    let bytes = rsp.encode()?;
    send_frame_or_taint(ch, session, |ch| ch.send_frame(WireOp::SaveState, 0, &bytes))
}

pub(crate) fn handle_restore_state<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    rt: &DispatchRuntime<'_>,
    scratch: &mut ScratchBufs,
    session: &mut StageSessionState,
    rx_payload: &[u8],
) -> anyhow::Result<()> {
    let req = match RestoreStateReq::decode(rx_payload) {
        Ok(r) => r,
        Err(e) => {
            let hdr = session.fallback_header(rx_payload);
            return send_stage_error(ch, WireErrorCode::ProtocolViolation, &hdr, &format!("{e:#}"));
        }
    };
    if let Err((code, msg)) = session.check_op_header(&req.hdr) {
        return send_stage_error(ch, code, &req.hdr, &msg);
    }
    session.commit_op_header(&req.hdr);
    let mut out_pos = req.hdr.position;
    let mut restored = 0u8;
    if let Some(on_restore) = rt.cb.on_restore_state {
        scratch.err_buf[0] = 0;
        // SAFETY: `on_restore` and `rt.cb.user_ctx` are caller-provided C-ABI callbacks;
        // `expected_prefix_hash` (32 bytes), `out_pos`, `restored`, and `scratch.err_buf` are valid.
        let rc = unsafe {
            on_restore(
                rt.cb.user_ctx,
                req.hdr.slot_id,
                req.snapshot_id,
                req.expected_prefix_hash.as_ptr(),
                &mut out_pos,
                &mut restored,
                scratch.err_buf.as_mut_ptr() as *mut c_char,
                scratch.err_buf.len(),
            )
        };
        if rc != 0 {
            session.mark_tainted();
            let msg = callback_err_msg("on_restore_state", rc, &scratch.err_buf);
            return send_stage_error(ch, WireErrorCode::InternalError, &req.hdr, &msg);
        }
    }
    let rsp = RestoreStateRsp {
        hdr: OpHeader::control(
            req.hdr.plan_epoch,
            req.hdr.req_id,
            req.hdr.op_seq,
            out_pos,
            req.hdr.slot_id,
        ),
        snapshot_id: req.snapshot_id,
        restored: restored != 0,
        prefix_hash: req.expected_prefix_hash,
    };
    let bytes = rsp.encode()?;
    send_frame_or_taint(ch, session, |ch| ch.send_frame(WireOp::RestoreState, 0, &bytes))
}

pub(crate) fn handle_reset_session<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    rt: &DispatchRuntime<'_>,
    scratch: &mut ScratchBufs,
    session: &mut StageSessionState,
    rx_payload: &[u8],
) -> anyhow::Result<()> {
    let req = match ResetSessionReq::decode(rx_payload) {
        Ok(r) => r,
        Err(e) => {
            let hdr = session.fallback_header(rx_payload);
            return send_stage_error(ch, WireErrorCode::ProtocolViolation, &hdr, &format!("{e:#}"));
        }
    };
    if let Err((code, msg)) = session.check_reset(&req) {
        return send_stage_error(ch, code, &req.hdr, &msg);
    }
    let clear_snaps = req.should_clear_snapshots();
    if let Some(on_reset) = rt.cb.on_reset {
        scratch.err_buf[0] = 0;
        // SAFETY: `on_reset` and `rt.cb.user_ctx` are caller-provided C-ABI callbacks;
        // `scratch.err_buf` is valid for `scratch.err_buf.len()` bytes during this call.
        let rc = unsafe {
            on_reset(
                rt.cb.user_ctx,
                req.hdr.slot_id,
                u8::from(clear_snaps),
                scratch.err_buf.as_mut_ptr() as *mut c_char,
                scratch.err_buf.len(),
            )
        };
        if rc != 0 {
            session.mark_tainted();
            let msg = callback_err_msg("on_reset", rc, &scratch.err_buf);
            return send_stage_error(ch, WireErrorCode::InternalError, &req.hdr, &msg);
        }
    }
    if let Err(e) = session.apply_reset(&req.hdr) {
        session.mark_tainted();
        return send_stage_error(ch, WireErrorCode::InternalError, &req.hdr, &format!("{e:#}"));
    }
    let out_slot = if req.resets_all_slots() {
        RESET_ALL_SLOTS
    } else {
        req.hdr.slot_id
    };
    let rsp = ResetSessionRsp {
        hdr: OpHeader::new(
            session.plan_epoch(),
            req.hdr.req_id,
            req.hdr.op_seq,
            0,
            out_slot,
            WireDType::None,
            if clear_snaps { OP_FLAG_CLEAR_SNAPS } else { 0 },
        ),
        cleared_snapshots: clear_snaps,
        quarantine_lifted: true,
    };
    let bytes = rsp.encode()?;
    send_frame_or_taint(ch, session, |ch| ch.send_frame(WireOp::ResetSession, 0, &bytes))
}

pub(crate) fn handle_chat_prepare<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    rt: &DispatchRuntime<'_>,
    scratch: &mut ScratchBufs,
    session: &StageSessionState,
    rx_payload: &[u8],
) -> anyhow::Result<()> {
    let dummy = OpHeader::control(session.plan_epoch(), 0, 0, 0, 0);
    if rt.role == StageRole::Stage {
        return send_stage_error(
            ch,
            WireErrorCode::ProtocolViolation,
            &dummy,
            "LeaderChatPrepare is forbidden on StageRole::Stage",
        );
    }
    if session.is_tainted() {
        return send_stage_error(
            ch,
            WireErrorCode::EpochTainted,
            &dummy,
            "stage session is tainted",
        );
    }
    let Some(on_chat) = rt.cb.on_chat_prepare_json else {
        return send_stage_error(
            ch,
            WireErrorCode::ProtocolViolation,
            &dummy,
            "on_chat_prepare_json callback not registered",
        );
    };
    if scratch.chat_rsp_buf.len() < MAX_LEADER_CHAT_BYTES {
        scratch.chat_rsp_buf.resize(MAX_LEADER_CHAT_BYTES, 0);
    }
    let mut out_len = 0usize;
    scratch.err_buf[0] = 0;
    // SAFETY: `on_chat` and `rt.cb.user_ctx` are caller-provided C-ABI callbacks; `rx_payload`,
    // `chat_rsp_buf`, `out_len`, and `scratch.err_buf` are valid, disjoint buffers for this call.
    let rc = unsafe {
        on_chat(
            rt.cb.user_ctx,
            rx_payload.as_ptr() as *const c_char,
            rx_payload.len(),
            scratch.chat_rsp_buf.as_mut_ptr() as *mut c_char,
            scratch.chat_rsp_buf.len(),
            &mut out_len,
            scratch.err_buf.as_mut_ptr() as *mut c_char,
            scratch.err_buf.len(),
        )
    };
    if rc != 0 || out_len > scratch.chat_rsp_buf.len() {
        let msg = callback_err_msg("on_chat_prepare_json", rc, &scratch.err_buf);
        return send_stage_error(ch, WireErrorCode::InternalError, &dummy, &msg);
    }
    ch.send_frame(WireOp::LeaderChatPrepare, 0, &scratch.chat_rsp_buf[..out_len])?;
    Ok(())
}
