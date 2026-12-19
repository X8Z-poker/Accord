//! Frame router and hot-path inference opcode handlers for `accord-wire-c`.
//!
//! Dispatches incoming `ACRD 0.6.0` frames to `PrefillChunk`/`ForwardWindow` (`handle_forward`),
//! `StageOutputStep` (`handle_stage_output_step`), session control handlers in `ops_control`,
//! and transport control frames (`Ping`, `HelloReady`, `Shutdown`).
//! Input: authenticated `FrameHeader`, reusable `ScratchBufs`, `StageSessionState`, and `DispatchRuntime`.
//! Output: encoded `ACRD` response frames or `ErrorRsp` frames, plus a boolean shutdown flag.
//! Invariants: reuses `ScratchBufs` across frames without extra per-frame heap allocations, and
//! validates session state and token bounds before decoding variable payloads or calling C callbacks.

use crate::ffi_types::{AcrdForwardView, AcrdOutputStepResult, AcrdSamplingParams};
use crate::ops_control;
use crate::session::{
    StageSessionState, callback_err_msg, check_checked_elems, collect_output_step_result,
    decode_error_code, peek_stage_output_step_fixed, send_encoded_frame_or_taint,
    send_frame_or_taint, send_stage_error, validate_activation_preamble,
};
use crate::taps::{
    decode_remote_taps_from_aux, decode_remote_taps_from_blocks, maybe_collect_forward_taps,
};
use crate::{DispatchRuntime, ScratchBufs};
use accord_wire::{
    ActivationRsp, AuthenticatedChannel, ForwardWindowReq, ForwardWindowReqRef, FrameHeader,
    OP_FLAG_NO_HIDDEN_OUT, OpHeader, PrefillChunkReq, PrefillChunkReqRef, ShutdownReq,
    ShutdownRsp, StageOutputStepReqRef, StageOutputStepRsp, StageRole, WireDType, WireErrorCode,
    WireOp, decode_rows, encode_activation_rsp_f32_append,
    encode_stage_output_step_rsp_from_slices_into,
};
use std::ffi::c_char;

#[inline]
fn slice_ptr_or_null<T>(slice: &[T]) -> *const T {
    if slice.is_empty() {
        std::ptr::null()
    } else {
        slice.as_ptr()
    }
}

fn decode_hidden_in(
    dtype: WireDType,
    encoded: &[u8],
    n_tokens: u32,
    row_width: usize,
    f32_in: &mut Vec<f32>,
) -> anyhow::Result<*const f32> {
    if dtype == WireDType::None {
        return Ok(std::ptr::null());
    }
    let in_elems = check_checked_elems(n_tokens, row_width)?;
    if f32_in.len() < in_elems {
        f32_in.resize(in_elems, 0.0);
    }
    decode_rows(dtype, encoded, n_tokens as usize, row_width, &mut f32_in[..in_elems])?;
    Ok(f32_in.as_ptr())
}

/// Dispatch one authenticated frame. Returns `Ok(true)` when `WireOp::Shutdown` was handled.
pub(crate) fn dispatch_frame<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    rt: &DispatchRuntime<'_>,
    scratch: &mut ScratchBufs,
    session: &mut StageSessionState,
    fh: FrameHeader,
    rx_payload: &[u8],
) -> anyhow::Result<bool> {
    match fh.op {
        WireOp::Ping => {
            ch.send_frame(WireOp::Ping, 0, rx_payload)?;
        }
        WireOp::HelloReady => {
            ch.send_frame(WireOp::HelloReady, 0, session.ready_bytes())?;
        }
        WireOp::PrefillChunk | WireOp::ForwardWindow => {
            handle_forward(ch, rt, scratch, session, fh, rx_payload)?;
        }
        WireOp::StageOutputStep => {
            handle_stage_output_step(ch, rt, scratch, session, fh, rx_payload)?;
        }
        WireOp::FinalizeTurn => {
            ops_control::handle_finalize_turn(ch, rt, scratch, session, fh, rx_payload)?;
        }
        WireOp::SaveState => {
            ops_control::handle_save_state(ch, rt, scratch, session, rx_payload)?;
        }
        WireOp::RestoreState => {
            ops_control::handle_restore_state(ch, rt, scratch, session, rx_payload)?;
        }
        WireOp::ResetSession => {
            ops_control::handle_reset_session(ch, rt, scratch, session, rx_payload)?;
        }
        WireOp::LeaderChatPrepare => {
            ops_control::handle_chat_prepare(ch, rt, scratch, session, rx_payload)?;
        }
        WireOp::Shutdown => {
            let req = match ShutdownReq::decode(rx_payload) {
                Ok(r) => r,
                Err(e) => {
                    let hdr = session.fallback_header(rx_payload);
                    send_stage_error(ch, WireErrorCode::ProtocolViolation, &hdr, &format!("{e:#}"))?;
                    return Ok(false);
                }
            };
            let rsp = ShutdownRsp {
                hdr: OpHeader::control(
                    session.plan_epoch(),
                    req.hdr.req_id,
                    req.hdr.op_seq,
                    0,
                    req.hdr.slot_id,
                ),
            };
            ch.send_frame(WireOp::Shutdown, 0, &rsp.encode()?)?;
            return Ok(true);
        }
        other => {
            let dummy = OpHeader::control(session.plan_epoch(), 0, 0, 0, 0);
            send_stage_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &dummy,
                &format!("unsupported op {other:?} on accord-wire-c stage worker"),
            )?;
        }
    }
    Ok(false)
}

fn handle_forward<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    rt: &DispatchRuntime<'_>,
    scratch: &mut ScratchBufs,
    session: &mut StageSessionState,
    fh: FrameHeader,
    rx_payload: &[u8],
) -> anyhow::Result<()> {
    let is_prefill = fh.op == WireOp::PrefillChunk;
    let op_name = if is_prefill { "PrefillChunk" } else { "ForwardWindow" };
    let peek = if is_prefill {
        PrefillChunkReq::peek_fixed(rx_payload).map(|(h, nt, rw, _)| (h, 0u32, nt, rw))
    } else {
        ForwardWindowReq::peek_fixed(rx_payload).map(|(h, rb, nt, rw, _)| (h, rb, nt, rw))
    };
    let (peek_hdr, peek_rb, peek_ntok, peek_rw) = match peek {
        Ok(v) => v,
        Err(e) => {
            let hdr = session.fallback_header(rx_payload);
            return send_stage_error(ch, WireErrorCode::ProtocolViolation, &hdr, &format!("{e:#}"));
        }
    };
    let max_tokens = if is_prefill { rt.cfg.max_chunk } else { rt.cfg.max_window };
    if let Err((code, msg)) = validate_activation_preamble(
        session, rt.allows_in_place_embed, op_name, fh.flags, !is_prefill, &peek_hdr, peek_rb,
        peek_ntok, max_tokens, peek_rw, rt.row_width_u32, rt.row_width,
    ) {
        return send_stage_error(ch, code, &peek_hdr, &msg);
    }
    let decoded = if is_prefill {
        PrefillChunkReqRef::decode(rx_payload, fh.flags, rt.cfg.hidden_dim)
            .map(|r| (r.hdr, 0u32, r.n_tokens, r.row_width, r.requested_taps, r.token_ids, r.hidden_encoded, r.aux))
    } else {
        ForwardWindowReqRef::decode(rx_payload, fh.flags, rt.cfg.hidden_dim)
            .map(|r| (r.hdr, r.rollback_tokens, r.n_tokens, r.row_width, r.requested_taps, r.token_ids, r.hidden_encoded, r.aux))
    };
    let (hdr, rollback_tokens, n_tokens, rw, requested_taps, token_ids, hidden_encoded, aux) =
        match decoded {
            Ok(v) => v,
            Err(e) => {
                return send_stage_error(
                    ch,
                    decode_error_code(&e),
                    &peek_hdr,
                    &format!("{e:#}"),
                );
            }
        };
    let Some(on_fwd) = rt.cb.on_forward else {
        return send_stage_error(
            ch,
            WireErrorCode::ProtocolViolation,
            &hdr,
            "on_forward callback not registered",
        );
    };
    if let Err(e) = decode_remote_taps_from_aux(
        &aux,
        n_tokens,
        rt.row_width_u32,
        &mut scratch.tap_f32_buf,
        &mut scratch.tap_views,
    ) {
        return send_stage_error(
            ch,
            decode_error_code(&e),
            &hdr,
            &format!("invalid remote_taps in aux: {e:#}"),
        );
    }
    let in_ptr = match decode_hidden_in(
        hdr.dtype,
        hidden_encoded,
        n_tokens,
        rt.row_width,
        &mut scratch.f32_in,
    ) {
        Ok(p) => p,
        Err(e) => return send_stage_error(ch, decode_error_code(&e), &hdr, &format!("{e:#}")),
    };
    let out_rows_init = if hdr.no_hidden_out() {
        0u32
    } else if hdr.tail_reduce() {
        1u32
    } else {
        n_tokens
    };
    let (out_ptr, out_hidden_cap) = if hdr.no_hidden_out() {
        (std::ptr::null_mut(), 0usize)
    } else {
        let need_elems = match check_checked_elems(out_rows_init, rt.row_width) {
            Ok(n) => n,
            Err(e) => return send_stage_error(ch, WireErrorCode::BoundsExceeded, &hdr, &format!("{e:#}")),
        };
        scratch.ensure_f32_out(need_elems);
        (scratch.f32_out.as_mut_ptr(), scratch.f32_out.len())
    };
    let view = AcrdForwardView {
        req_id: hdr.req_id,
        position: hdr.position,
        slot_id: hdr.slot_id,
        op_flags: hdr.op_flags,
        is_prefill: u8::from(is_prefill),
        rollback_tokens,
        n_tokens,
        row_width: rw,
        token_ids: slice_ptr_or_null(&token_ids),
        hidden_in_f32: in_ptr,
        remote_taps: slice_ptr_or_null(&scratch.tap_views),
        n_remote_taps: scratch.tap_views.len(),
    };
    let mut out_rows = out_rows_init;
    let mut new_pos = hdr.position.saturating_add(n_tokens);
    scratch.err_buf[0] = 0;
    session.commit_op_header(&hdr);
    // SAFETY: `on_fwd` and `rt.cb.user_ctx` are caller-provided C-ABI callbacks; `view`,
    // `out_ptr` (null with `out_hidden_cap == 0` when `NO_HIDDEN_OUT`, else `scratch.f32_out`),
    // `out_rows`, `new_pos`, and `scratch.err_buf` are valid, non-overlapping buffers.
    let rc = unsafe {
        on_fwd(
            rt.cb.user_ctx,
            &view,
            out_ptr,
            out_hidden_cap,
            &mut out_rows,
            &mut new_pos,
            scratch.err_buf.as_mut_ptr() as *mut c_char,
            scratch.err_buf.len(),
        )
    };
    if rc != 0 {
        session.mark_tainted();
        let msg = callback_err_msg("on_forward", rc, &scratch.err_buf);
        return send_stage_error(ch, WireErrorCode::InternalError, &hdr, &msg);
    }
    // SAFETY: `rt.cb` pointers are caller-provided and `view` stays valid across the callback.
    let collected_taps = match unsafe {
        maybe_collect_forward_taps(
            rt.cb.on_collect_taps,
            rt.cb.user_ctx,
            &view,
            &requested_taps,
            rt.owned_tap_layers,
            rt.cfg.stage_id,
            rt.out_quant,
            n_tokens,
            rt.row_width_u32,
            &mut scratch.err_buf,
        )
    } {
        Ok(t) => t,
        Err((code, msg)) => {
            session.mark_tainted();
            return send_stage_error(ch, code, &hdr, &msg);
        }
    };
    let (rsp_hdr, rsp_out_rows, rsp_hidden_f32): (OpHeader, u32, &[f32]) = if hdr.no_hidden_out() {
        (
            OpHeader::new(
                hdr.plan_epoch, hdr.req_id, hdr.op_seq, new_pos,
                hdr.slot_id, WireDType::None, OP_FLAG_NO_HIDDEN_OUT,
            ),
            0,
            &[],
        )
    } else {
        let n_elems = match check_checked_elems(out_rows, rt.row_width) {
            Ok(n) if (out_rows as usize) <= rt.max_rows && n <= scratch.f32_out.len() => n,
            _ => {
                session.mark_tainted();
                return send_stage_error(
                    ch,
                    WireErrorCode::InternalError,
                    &hdr,
                    &format!("on_forward returned out_rows {out_rows} exceeding stage bounds"),
                );
            }
        };
        (
            OpHeader::new(
                hdr.plan_epoch, hdr.req_id, hdr.op_seq, new_pos,
                hdr.slot_id, rt.out_quant, hdr.op_flags & accord_wire::OP_FLAG_TAIL_REDUCE,
            ),
            out_rows,
            &scratch.f32_out[..n_elems],
        )
    };
    let rsp_flags = ActivationRsp::wire_flags_for(rsp_hdr.dtype, false);
    send_encoded_frame_or_taint(ch, session, &hdr, fh.op, rsp_flags, |buf| {
        encode_activation_rsp_f32_append(
            &rsp_hdr, rsp_out_rows, rw, rsp_hidden_f32,
            collected_taps.as_slice(), &[], rt.cfg.hidden_dim, buf,
        )
    })
}

fn handle_stage_output_step<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    rt: &DispatchRuntime<'_>,
    scratch: &mut ScratchBufs,
    session: &mut StageSessionState,
    fh: FrameHeader,
    rx_payload: &[u8],
) -> anyhow::Result<()> {
    let (peek_hdr, peek_rb, peek_ntok, peek_rw) = match peek_stage_output_step_fixed(rx_payload) {
        Ok(v) => v,
        Err(e) => {
            let hdr = session.fallback_header(rx_payload);
            return send_stage_error(ch, WireErrorCode::ProtocolViolation, &hdr, &format!("{e:#}"));
        }
    };
    if let Err((code, msg)) = session.check_op_header(&peek_hdr) {
        return send_stage_error(ch, code, &peek_hdr, &msg);
    }
    if rt.role == StageRole::Stage {
        return send_stage_error(
            ch,
            WireErrorCode::ProtocolViolation,
            &peek_hdr,
            "StageOutputStep forbidden on StageRole::Stage",
        );
    }
    let is_prefill = peek_hdr.prefill_final() || peek_hdr.no_hidden_out();
    let max_tokens = if is_prefill { rt.cfg.max_chunk } else { rt.cfg.max_window };
    if let Err((code, msg)) = validate_activation_preamble(
        session, rt.allows_in_place_embed, "StageOutputStep", fh.flags, true, &peek_hdr, peek_rb,
        peek_ntok, max_tokens, peek_rw, rt.row_width_u32, rt.row_width,
    ) {
        return send_stage_error(ch, code, &peek_hdr, &msg);
    }
    let req = match StageOutputStepReqRef::decode(rx_payload, fh.flags, rt.cfg.hidden_dim) {
        Ok(r) => r,
        Err(e) => return send_stage_error(ch, decode_error_code(&e), &peek_hdr, &format!("{e:#}")),
    };
    let Some(on_step) = rt.cb.on_stage_output_step else {
        return send_stage_error(
            ch,
            WireErrorCode::ProtocolViolation,
            &req.hdr,
            "on_stage_output_step callback not registered",
        );
    };
    if let Err(e) = decode_remote_taps_from_blocks(
        &req.remote_taps,
        req.n_tokens,
        rt.row_width_u32,
        &mut scratch.tap_f32_buf,
        &mut scratch.tap_views,
    ) {
        return send_stage_error(
            ch,
            decode_error_code(&e),
            &req.hdr,
            &format!("invalid remote_taps: {e:#}"),
        );
    }
    let hidden_rows = if req.hdr.dtype == WireDType::None {
        0u32
    } else if req.hdr.tail_reduce() {
        1u32
    } else {
        req.n_tokens
    };
    let in_ptr = match decode_hidden_in(
        req.hdr.dtype,
        req.hidden_encoded,
        hidden_rows,
        rt.row_width,
        &mut scratch.f32_in,
    ) {
        Ok(p) => p,
        Err(e) => return send_stage_error(ch, decode_error_code(&e), &req.hdr, &format!("{e:#}")),
    };
    let view = AcrdForwardView {
        req_id: req.hdr.req_id,
        position: req.hdr.position,
        slot_id: req.hdr.slot_id,
        op_flags: req.hdr.op_flags,
        is_prefill: u8::from(is_prefill),
        rollback_tokens: req.rollback_tokens,
        n_tokens: req.n_tokens,
        row_width: req.row_width,
        token_ids: req.token_ids.as_ptr(),
        hidden_in_f32: in_ptr,
        remote_taps: slice_ptr_or_null(&scratch.tap_views),
        n_remote_taps: scratch.tap_views.len(),
    };
    let sampling = AcrdSamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        min_p: req.min_p,
        top_k: req.top_k,
        repeat_penalty: req.repeat_penalty,
        seed: req.seed,
        top_logprobs: req.top_logprobs,
        recent_tokens: slice_ptr_or_null(&req.recent_tokens),
        n_recent: req.recent_tokens.len(),
    };
    let mut out_res = AcrdOutputStepResult {
        new_committed_pos: req.hdr.position,
        accepted_count: 0,
        upstream_rollback_tokens: 0,
        emitted: std::ptr::null(),
        emitted_count: 0,
        next_window_tokens: std::ptr::null(),
        next_window_len: 0,
    };
    scratch.err_buf[0] = 0;
    session.commit_op_header(&req.hdr);
    // SAFETY: `on_step` and `rt.cb.user_ctx` are caller-provided C-ABI callbacks; `view`,
    // `sampling`, `out_res`, and `scratch.err_buf` are valid, aligned buffers for this call.
    let rc = unsafe {
        on_step(
            rt.cb.user_ctx,
            &view,
            &sampling,
            req.max_draft_tokens,
            &mut out_res,
            scratch.err_buf.as_mut_ptr() as *mut c_char,
            scratch.err_buf.len(),
        )
    };
    if rc != 0 {
        session.mark_tainted();
        let msg = callback_err_msg("on_stage_output_step", rc, &scratch.err_buf);
        return send_stage_error(ch, WireErrorCode::InternalError, &req.hdr, &msg);
    }
    let no_hidden_out = req.hdr.no_hidden_out();
    // SAFETY: `on_step` succeeded and guarantees borrowed output slices remain valid until next call.
    let (emitted, next_window_tokens) = match unsafe {
        collect_output_step_result(&out_res, no_hidden_out, rt.max_rows, rt.cfg.max_window)
    } {
        Ok(v) => v,
        Err(e) => {
            session.mark_tainted();
            return send_stage_error(ch, WireErrorCode::InternalError, &req.hdr, &format!("{e:#}"));
        }
    };
    let rsp_hdr = OpHeader::new(
        req.hdr.plan_epoch, req.hdr.req_id, req.hdr.op_seq,
        out_res.new_committed_pos, req.hdr.slot_id, WireDType::None,
        if no_hidden_out { OP_FLAG_NO_HIDDEN_OUT } else { 0 },
    );
    let rsp_flags = StageOutputStepRsp::wire_flags_for(false);
    send_frame_or_taint(ch, session, |ch| {
        ch.send_frame_with(WireOp::StageOutputStep, rsp_flags, |buf| {
            encode_stage_output_step_rsp_from_slices_into(
                &rsp_hdr, out_res.accepted_count, &emitted, next_window_tokens,
                out_res.upstream_rollback_tokens, &[], buf,
            )
        })
    })
}
