//! `StageWorkerSession` dispatch for chat preparation (`WireOp::LeaderChatPrepare`, `op = 16`),
//! `StageOutputStep` (`op = 23`), and shared reference embedding / deterministic token sampling.
//!
//! Inputs: authenticated frames, `StageBackend` implementations, and stage tensor geometry.
//! Outputs: encoded `LeaderChatPrepareRsp` / `StageOutputStepRsp` frames or `ErrorRsp` replies.
//! Invariants: validates `OpHeader`, slot bounds, rollback underflow, and updates `forwarded_pos`.

use crate::worker::{StageBackend, StageWorkerSession};
use crate::worker_snapshot::send_error;
use accord_wire::{
    AuthenticatedChannel, LeaderChatPrepareReq, LeaderChatPrepareRsp, LeaderDraftTokenOut,
    LogprobEntry, OP_FLAG_NO_HIDDEN_OUT, OpHeader, StageOutputStepReq, StageOutputStepRsp,
    StageRole, WireDType, WireErrorCode, WireOp, decode_rows,
};
use anyhow::{Context, ensure};
use std::io::{Read, Write};

pub(crate) fn default_prepare_chat(req: &LeaderChatPrepareReq) -> LeaderChatPrepareRsp {
    let mut rendered = String::new();
    for m in &req.messages {
        rendered.push_str("<|im_start|>");
        rendered.push_str(&m.role);
        rendered.push('\n');
        rendered.push_str(&m.content);
        rendered.push_str("<|im_end|>\n");
    }
    let suffix = "<|im_start|>assistant\n";
    rendered.push_str(suffix);
    let prompt_ids: Vec<u32> = rendered.bytes().map(|b| (b as u32) + 10).collect();
    let generation_suffix_ids: Vec<u32> = suffix.bytes().map(|b| (b as u32) + 10).collect();
    LeaderChatPrepareRsp {
        prompt_ids,
        generation_suffix_ids,
        eos_ids: vec![2],
        vocab_size: 1024,
        open_reasoning_close_tag: None,
    }
}

pub(crate) fn default_embed(token_ids: &[u32], row_width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(token_ids.len() * row_width);
    for &tok in token_ids {
        for col in 0..row_width {
            let v = (((tok as usize).wrapping_add(col * 17)) % 64) as f32;
            out.push((v - 32.0) * 0.03125);
        }
    }
    out
}

/// Deterministic mock token sampler used by `ReferenceStageBackend::stage_output_step`.
pub(crate) fn deterministic_sample_token(
    hidden_row: &[f32],
    recent_len: usize,
    top_logprobs: u8,
) -> LeaderDraftTokenOut {
    let sum: f32 = hidden_row.iter().copied().sum();
    let idx = ((sum.abs() * 100.0) as u32).wrapping_add(recent_len as u32) % 26;
    let token_id = 100 + idx;
    let mut logprobs = Vec::with_capacity(top_logprobs as usize);
    for k in 0..(top_logprobs as usize) {
        logprobs.push(LogprobEntry {
            token_id: token_id.wrapping_add(k as u32),
            logprob: -0.125 - (k as f32) * 0.5,
        });
    }
    LeaderDraftTokenOut {
        token_id,
        is_eos: false,
        is_stop: false,
        piece_bytes: vec![b'a' + (idx as u8)],
        logprobs,
    }
}

/// Shared mock `StageOutputStep` (`op = 23`) execution helper for reference backends.
pub(crate) fn run_reference_stage_output_step<B: StageBackend>(
    backend: &mut B,
    req: &StageOutputStepReq,
    row_width: usize,
    hidden_dim: usize,
    first_layer: u32,
    end_layer: u32,
    x_in: &[f32],
) -> anyhow::Result<StageOutputStepRsp> {
    if req.hdr.no_hidden_out() {
        let new_pos = req
            .hdr
            .position
            .checked_add(req.n_tokens)
            .context("StageOutputStep no_hidden_out position overflow")?;
        return Ok(StageOutputStepRsp {
            hdr: OpHeader::new(
                req.hdr.plan_epoch,
                req.hdr.req_id,
                req.hdr.op_seq,
                new_pos,
                req.hdr.slot_id,
                WireDType::None,
                OP_FLAG_NO_HIDDEN_OUT,
            ),
            accepted_count: 0,
            emitted: Vec::new(),
            next_window_tokens: Vec::new(),
            upstream_rollback_tokens: 0,
            aux_out: Vec::new(),
        });
    }
    let is_head_return = first_layer == 0 && req.hdr.dtype != WireDType::None;
    let ple_in = crate::worker_activation::extract_ple_from_aux(
        &req.aux,
        req.n_tokens,
        hidden_dim as u32,
        first_layer,
        end_layer,
    )?;
    let (sample_row, new_pos, upstream_rollback) = if req.hdr.prefill_final() {
        let last_row = if req.hdr.tail_reduce() {
            x_in[..row_width].to_vec()
        } else if is_head_return {
            let last_start = (req.n_tokens as usize - 1) * row_width;
            x_in[last_start..last_start + row_width].to_vec()
        } else if req.rollback_tokens > 0 {
            let (full, _, _) = backend.forward_window(
                req.hdr.position,
                req.rollback_tokens,
                req.n_tokens,
                row_width,
                &req.token_ids,
                x_in,
                ple_in.as_deref(),
                &[],
            )?;
            let last_start = (req.n_tokens as usize - 1) * row_width;
            full[last_start..last_start + row_width].to_vec()
        } else {
            let (last_row, _, _, _) = backend.prefill_chunk(
                req.hdr.position,
                req.n_tokens,
                row_width,
                &req.token_ids,
                x_in,
                ple_in.as_deref(),
                &[],
                true,
            )?;
            last_row
        };
        let new_pos = req
            .hdr
            .position
            .checked_add(req.n_tokens)
            .context("StageOutputStep prefill position overflow")?;
        (last_row, new_pos, 0u32)
    } else if is_head_return {
        let keep_pos = req
            .hdr
            .position
            .checked_add(1)
            .context("StageOutputStep decode position overflow")?;
        let rb = req.n_tokens.saturating_sub(1);
        if rb > 0 {
            let _ = backend.finalize_turn(keep_pos, None, row_width)?;
        }
        (x_in[..row_width].to_vec(), keep_pos, rb)
    } else {
        let (x_out, _, _) = backend.forward_window(
            req.hdr.position,
            req.rollback_tokens,
            req.n_tokens,
            row_width,
            &req.token_ids,
            x_in,
            ple_in.as_deref(),
            &[],
        )?;
        let keep_pos = req
            .hdr
            .position
            .checked_add(1)
            .context("StageOutputStep decode position overflow")?;
        let rb = req.n_tokens.saturating_sub(1);
        if rb > 0 {
            let _ = backend.finalize_turn(keep_pos, None, row_width)?;
        }
        (x_out[..row_width].to_vec(), keep_pos, rb)
    };
    let emitted =
        deterministic_sample_token(&sample_row, req.recent_tokens.len(), req.top_logprobs);
    let next_tok = emitted.token_id;
    Ok(StageOutputStepRsp {
        hdr: OpHeader::control(
            req.hdr.plan_epoch,
            req.hdr.req_id,
            req.hdr.op_seq,
            new_pos,
            req.hdr.slot_id,
        ),
        accepted_count: 0,
        emitted: vec![emitted],
        next_window_tokens: vec![next_tok],
        upstream_rollback_tokens: upstream_rollback,
        aux_out: Vec::new(),
    })
}

impl<B: StageBackend> StageWorkerSession<B> {
    pub(crate) fn handle_leader_chat_prepare<S: Read + Write>(
        &mut self,
        ch: &mut AuthenticatedChannel<S>,
        flags: u32,
        payload: &[u8],
    ) -> anyhow::Result<()> {
        let zero_hdr = OpHeader::control(self.plan_epoch, 0, 0, 0, 0);
        if !matches!(self.cfg.role, StageRole::Head | StageRole::Tail) {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &zero_hdr,
                "LeaderChatPrepare is only supported on StageRole::Head or StageRole::Tail",
            );
        }
        if self.is_tainted() {
            return send_error(
                ch,
                WireErrorCode::EpochTainted,
                &zero_hdr,
                &format!("stage {} epoch {} is tainted", self.cfg.stage_id, self.plan_epoch),
            );
        }
        ensure!(flags == 0, "LeaderChatPrepare requires flags == 0");
        let req = LeaderChatPrepareReq::decode(payload)?;
        let rsp = self.backend.leader_prepare_chat(&req)?;
        ch.send_frame(WireOp::LeaderChatPrepare, 0, &rsp.encode()?)?;
        Ok(())
    }

    pub(crate) fn handle_stage_output_step<S: Read + Write>(
        &mut self,
        ch: &mut AuthenticatedChannel<S>,
        flags: u32,
        payload: &[u8],
        row_width: usize,
        x_in: &mut Vec<f32>,
    ) -> anyhow::Result<()> {
        let req = StageOutputStepReq::decode(payload, flags, self.cfg.hidden_dim)?;
        let slot_idx = match self.check_op_header(&req.hdr) {
            Ok(idx) => idx,
            Err((code, msg)) => return send_error(ch, code, &req.hdr, &msg),
        };
        if !matches!(self.cfg.role, StageRole::Head | StageRole::Tail) {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &req.hdr,
                "StageOutputStep requires StageRole::Tail or single-stage Head",
            );
        }
        let max_tok = self.cfg.max_chunk.max(self.cfg.max_window);
        if req.n_tokens == 0 || req.n_tokens > max_tok {
            return send_error(
                ch,
                WireErrorCode::BoundsExceeded,
                &req.hdr,
                "StageOutputStep n_tokens exceeds stage bounds",
            );
        }
        let Some(rolled_pos) = self.slots[slot_idx]
            .forwarded_pos
            .checked_sub(req.rollback_tokens)
        else {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &req.hdr,
                "StageOutputStep rollback underflow",
            );
        };
        let head_return_end = req.hdr.position.checked_add(req.n_tokens);
        let is_head_overlapped_feed = self.cfg.role == StageRole::Head
            && req.hdr.no_hidden_out()
            && req.rollback_tokens == 0
            && head_return_end.is_some_and(|end| end <= rolled_pos);
        let is_head_return = self.cfg.role == StageRole::Head
            && (req.hdr.dtype != WireDType::None || req.hdr.no_hidden_out())
            && req.rollback_tokens == 0
            && (head_return_end == Some(rolled_pos) || is_head_overlapped_feed);
        if req.row_width as usize != row_width
            || (req.hdr.position != rolled_pos && !is_head_return)
        {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &req.hdr,
                "StageOutputStep pos/width mismatch",
            );
        }

        let hidden_rows = if req.hdr.dtype == WireDType::None {
            0usize
        } else if req.hdr.tail_reduce() {
            1usize
        } else {
            req.n_tokens as usize
        };
        let in_elems = hidden_rows
            .checked_mul(row_width)
            .context("StageOutputStep in_elems overflow")?;
        if req.hdr.dtype != WireDType::None {
            x_in.resize(in_elems, 0.0);
            if let Err(e) = decode_rows(
                req.hdr.dtype,
                &req.hidden_encoded,
                hidden_rows,
                row_width,
                x_in,
            ) {
                return send_error(ch, WireErrorCode::NonFiniteData, &req.hdr, &e.to_string());
            }
        }

        self.commit_op_header(&req.hdr, true);
        self.backend.select_slot(req.hdr.slot_id)?;
        if req.hdr.dtype == WireDType::None && !req.hdr.no_hidden_out() {
            let full_elems = (req.n_tokens as usize)
                .checked_mul(row_width)
                .context("StageOutputStep full_elems overflow")?;
            let emb = self.backend.leader_embed(&req.token_ids, row_width)?;
            ensure!(emb.len() == full_elems, "leader_embed length mismatch");
            x_in.clear();
            x_in.extend_from_slice(&emb);
        }

        let rsp: StageOutputStepRsp = match self.backend.stage_output_step(
            &req,
            row_width,
            self.cfg.hidden_dim as usize,
            x_in,
        ) {
            Ok(r) => r,
            Err(e) => {
                self.set_tainted(true);
                return send_error(ch, WireErrorCode::InternalError, &req.hdr, &e.to_string());
            }
        };
        if is_head_overlapped_feed {
            self.slots[slot_idx].forwarded_pos =
                self.slots[slot_idx].forwarded_pos.max(rsp.hdr.position);
        } else {
            self.slots[slot_idx].forwarded_pos = rsp.hdr.position;
        }
        ch.send_frame_with(WireOp::StageOutputStep, rsp.wire_flags(), |buf| {
            rsp.encode_into(buf)
        })?;
        Ok(())
    }
}
