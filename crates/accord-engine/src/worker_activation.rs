//! `StageWorkerSession` activation & turn-finalization handlers (`PrefillChunk`,
//! `ForwardWindow`, `FinalizeTurn`), supporting `StageRole::Head` in-place embedding
//! (`WireDType::None` + `token_ids`) and generalized `AuxBlock` (`Ple`, `PositionNd`, etc.) sidebands.

use crate::worker::{StageBackend, StageWorkerSession};
use crate::worker_snapshot::send_error;
use accord_wire::{
    ActivationRsp, AuthenticatedChannel, AuxBlock, AuxBlockRef, AuxKind, FLAG_HAS_ROLLBACK,
    FinalizeTurnReqRef, ForwardWindowReq, ForwardWindowReqRef, NO_PENDING_TOKEN, OP_FLAG_FLUSHED,
    OP_FLAG_NO_HIDDEN_OUT, OP_FLAG_TAIL_REDUCE, OpHeader, PrefillChunkReq, PrefillChunkReqRef,
    StageRole, TapBlock, TapDescriptor, WireDType, WireErrorCode, WireOp, decode_rows,
    encode_activation_rsp_from_slices_into, encode_finalize_turn_rsp_from_slices_into, encode_rows,
};
use anyhow::{Context, ensure};
use std::io::{Read, Write};

pub(crate) fn encode_taps(taps: &[(TapDescriptor, Vec<f32>)]) -> anyhow::Result<Vec<TapBlock>> {
    let mut out = Vec::with_capacity(taps.len());
    for (desc, vals) in taps {
        out.push(TapBlock::from_f32(*desc, vals)?);
    }
    Ok(out)
}

pub(crate) fn extract_ple_from_aux_ref(
    aux: &[AuxBlockRef<'_>],
    expected_rows: u32,
    hidden_dim: u32,
    first_layer: u32,
    end_layer: u32,
) -> anyhow::Result<Option<Vec<f32>>> {
    for block in aux {
        if block.kind == AuxKind::Ple
            && (block.target_layer == u32::MAX
                || (first_layer..end_layer).contains(&block.target_layer))
        {
            ensure!(
                block.dim0 == expected_rows && block.dim1 == hidden_dim,
                "AuxKind::Ple shape ({}, {}) != expected ({expected_rows}, {hidden_dim})",
                block.dim0,
                block.dim1
            );
            return Ok(Some(block.decode_f32()?));
        }
    }
    Ok(None)
}

pub(crate) fn extract_ple_from_aux(
    aux: &[AuxBlock],
    expected_rows: u32,
    hidden_dim: u32,
    first_layer: u32,
    end_layer: u32,
) -> anyhow::Result<Option<Vec<f32>>> {
    let refs: Vec<AuxBlockRef<'_>> = aux.iter().map(AuxBlock::as_ref).collect();
    extract_ple_from_aux_ref(&refs, expected_rows, hidden_dim, first_layer, end_layer)
}

pub(crate) fn merge_aux_out_ref(
    aux_in: &[AuxBlockRef<'_>],
    ple_out: Option<&[f32]>,
    out_dtype: WireDType,
    out_rows: u32,
    hidden_dim: u32,
) -> anyhow::Result<Vec<AuxBlock>> {
    let mut out = Vec::with_capacity(aux_in.len() + usize::from(ple_out.is_some()));
    for block in aux_in {
        if block.kind == AuxKind::Ple && ple_out.is_some() {
            continue;
        }
        // Consumed remote tap sidebands (`AUX_KIND_REMOTE_TAP_TAG = 6`) are point-to-point
        // inputs for this stage's drafter and must never be echoed back in `ActivationRsp::aux`.
        if block.is_remote_tap() {
            continue;
        }
        out.push(block.to_owned_block());
    }
    if let Some(ple) = ple_out {
        out.push(AuxBlock::from_f32(
            AuxKind::Ple,
            out_dtype,
            u32::MAX,
            out_rows,
            hidden_dim,
            ple,
        )?);
    }
    Ok(out)
}

#[cfg(test)]
pub(crate) fn merge_aux_out(
    aux_in: &[AuxBlock],
    ple_out: Option<&[f32]>,
    out_dtype: WireDType,
    out_rows: u32,
    hidden_dim: u32,
) -> anyhow::Result<Vec<AuxBlock>> {
    let refs: Vec<AuxBlockRef<'_>> = aux_in.iter().map(AuxBlock::as_ref).collect();
    merge_aux_out_ref(&refs, ple_out, out_dtype, out_rows, hidden_dim)
}

impl<B: StageBackend> StageWorkerSession<B> {
    pub(crate) fn handle_prefill<S: Read + Write>(
        &mut self,
        ch: &mut AuthenticatedChannel<S>,
        flags: u32,
        payload: &[u8],
        row_width: usize,
        x_in: &mut Vec<f32>,
        enc_buf: &mut Vec<u8>,
    ) -> anyhow::Result<()> {
        let (peek_hdr, peek_ntok, peek_rw, peek_ntaps) = PrefillChunkReq::peek_fixed(payload)?;
        let slot_idx = match self.check_op_header(&peek_hdr) {
            Ok(idx) => idx,
            Err((code, msg)) => return send_error(ch, code, &peek_hdr, &msg),
        };
        if peek_hdr.dtype == WireDType::None && self.cfg.role != StageRole::Head {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &peek_hdr,
                "PrefillChunk WireDType::None in-place embed requires StageRole::Head",
            );
        }
        if peek_ntok == 0
            || peek_ntok > self.cfg.max_chunk
            || peek_ntaps > self.cfg.owned_tap_layers.len()
        {
            return send_error(
                ch,
                WireErrorCode::BoundsExceeded,
                &peek_hdr,
                "PrefillChunk exceeds stage bounds",
            );
        }
        let slot_pos = self.slots[slot_idx].forwarded_pos;
        if peek_rw as usize != row_width
            || peek_hdr.position != slot_pos
            || peek_hdr.position.checked_add(peek_ntok).is_none()
        {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &peek_hdr,
                "PrefillChunk pos/width mismatch",
            );
        }
        let req = PrefillChunkReqRef::decode(payload, flags, self.cfg.hidden_dim)?;
        if let Err((code, msg)) = self.validate_requested_taps(&req.requested_taps, row_width) {
            return send_error(ch, code, &req.hdr, &msg);
        }

        let in_elems = (req.n_tokens as usize)
            .checked_mul(row_width)
            .context("in_elems overflow")?;
        if req.hdr.dtype != WireDType::None {
            x_in.resize(in_elems, 0.0);
            if let Err(e) = decode_rows(
                req.hdr.dtype,
                req.hidden_encoded,
                req.n_tokens as usize,
                row_width,
                x_in,
            ) {
                return send_error(ch, WireErrorCode::NonFiniteData, &req.hdr, &e.to_string());
            }
        }

        let ple_in = match extract_ple_from_aux_ref(
            &req.aux,
            req.n_tokens,
            self.cfg.hidden_dim,
            self.cfg.first_layer,
            self.cfg.end_layer,
        ) {
            Ok(v) => v,
            Err(e) => {
                return send_error(ch, WireErrorCode::NonFiniteData, &req.hdr, &e.to_string());
            }
        };

        self.commit_op_header(&req.hdr, true);
        self.backend.select_slot(req.hdr.slot_id)?;
        if req.hdr.dtype == WireDType::None {
            let emb = self.backend.leader_embed(&req.token_ids, row_width)?;
            ensure!(emb.len() == in_elems, "leader_embed length mismatch");
            x_in.clear();
            x_in.extend_from_slice(&emb);
        }

        let no_hidden_out = req.hdr.no_hidden_out();
        let tail_reduce = !no_hidden_out && req.hdr.tail_reduce();
        let reduce_backend = tail_reduce || no_hidden_out;
        let (x_out, out_rows, taps, ple_out) = self.backend.prefill_chunk(
            req.hdr.position,
            req.n_tokens,
            row_width,
            &req.token_ids,
            x_in,
            ple_in.as_deref(),
            &req.requested_taps,
            reduce_backend,
        )?;
        let expected_out = if reduce_backend { 1 } else { req.n_tokens };
        ensure!(
            out_rows == expected_out,
            "backend out_rows {out_rows} != expected {expected_out}"
        );

        let new_pos = req.hdr.position + req.n_tokens;
        self.slots[slot_idx].forwarded_pos = new_pos;
        let out_dtype = if req.hdr.dtype == WireDType::None {
            self.active_wire_dtype
        } else {
            req.hdr.dtype
        };
        let aux_out = merge_aux_out_ref(
            &req.aux,
            ple_out.as_deref(),
            out_dtype,
            out_rows,
            self.cfg.hidden_dim,
        )?;
        let (wire_dtype, wire_flags, wire_rows, hidden_slice): (WireDType, u8, u32, &[u8]) =
            if no_hidden_out {
                (WireDType::None, OP_FLAG_NO_HIDDEN_OUT, 0, &[])
            } else {
                encode_rows(out_dtype, &x_out, out_rows as usize, row_width, enc_buf)?;
                let op_flags = if tail_reduce { OP_FLAG_TAIL_REDUCE } else { 0 };
                (out_dtype, op_flags, out_rows, enc_buf.as_slice())
            };
        let rsp_hdr = OpHeader::new(
            self.plan_epoch, req.hdr.req_id, req.hdr.op_seq, new_pos,
            req.hdr.slot_id, wire_dtype, wire_flags,
        );
        let encoded_taps = encode_taps(&taps)?;
        let rsp_flags = ActivationRsp::wire_flags_for(wire_dtype, !aux_out.is_empty());
        ch.send_frame_with(WireOp::PrefillChunk, rsp_flags, |buf| {
            encode_activation_rsp_from_slices_into(
                &rsp_hdr, wire_rows, req.row_width, hidden_slice,
                &encoded_taps, &aux_out, self.cfg.hidden_dim, buf,
            )
        })?;
        Ok(())
    }

    pub(crate) fn handle_window<S: Read + Write>(
        &mut self,
        ch: &mut AuthenticatedChannel<S>,
        flags: u32,
        payload: &[u8],
        row_width: usize,
        x_in: &mut Vec<f32>,
        enc_buf: &mut Vec<u8>,
    ) -> anyhow::Result<()> {
        let (peek_hdr, peek_rb, peek_ntok, peek_rw, peek_ntaps) =
            ForwardWindowReq::peek_fixed(payload)?;
        let slot_idx = match self.check_op_header(&peek_hdr) {
            Ok(idx) => idx,
            Err((code, msg)) => return send_error(ch, code, &peek_hdr, &msg),
        };
        if peek_hdr.dtype == WireDType::None && self.cfg.role != StageRole::Head {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &peek_hdr,
                "ForwardWindow WireDType::None in-place embed requires StageRole::Head",
            );
        }
        let has_rb_flag = (flags & FLAG_HAS_ROLLBACK) != 0;
        if has_rb_flag != (peek_rb > 0) {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &peek_hdr,
                "FLAG_HAS_ROLLBACK inconsistent with rollback_tokens",
            );
        }
        if peek_ntok == 0
            || peek_ntok > self.cfg.max_window
            || peek_ntaps > self.cfg.owned_tap_layers.len()
        {
            return send_error(
                ch,
                WireErrorCode::BoundsExceeded,
                &peek_hdr,
                "ForwardWindow exceeds stage bounds",
            );
        }
        let Some(rolled_pos) = self.slots[slot_idx].forwarded_pos.checked_sub(peek_rb) else {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &peek_hdr,
                "rollback underflow",
            );
        };
        if peek_rw as usize != row_width
            || peek_hdr.position != rolled_pos
            || peek_hdr.position.checked_add(peek_ntok).is_none()
        {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &peek_hdr,
                "ForwardWindow pos/width mismatch",
            );
        }
        let req = ForwardWindowReqRef::decode(payload, flags, self.cfg.hidden_dim)?;
        if let Err((code, msg)) = self.validate_requested_taps(&req.requested_taps, row_width) {
            return send_error(ch, code, &req.hdr, &msg);
        }

        let in_elems = (req.n_tokens as usize)
            .checked_mul(row_width)
            .context("in_elems overflow")?;
        if req.hdr.dtype != WireDType::None {
            x_in.resize(in_elems, 0.0);
            if let Err(e) = decode_rows(
                req.hdr.dtype,
                req.hidden_encoded,
                req.n_tokens as usize,
                row_width,
                x_in,
            ) {
                return send_error(ch, WireErrorCode::NonFiniteData, &req.hdr, &e.to_string());
            }
        }

        let ple_in = match extract_ple_from_aux_ref(
            &req.aux,
            req.n_tokens,
            self.cfg.hidden_dim,
            self.cfg.first_layer,
            self.cfg.end_layer,
        ) {
            Ok(v) => v,
            Err(e) => {
                return send_error(ch, WireErrorCode::NonFiniteData, &req.hdr, &e.to_string());
            }
        };

        self.commit_op_header(&req.hdr, true);
        self.backend.select_slot(req.hdr.slot_id)?;
        if req.hdr.dtype == WireDType::None {
            let emb = self.backend.leader_embed(&req.token_ids, row_width)?;
            ensure!(emb.len() == in_elems, "leader_embed length mismatch");
            x_in.clear();
            x_in.extend_from_slice(&emb);
        }

        let (x_out, taps, ple_out) = self.backend.forward_window(
            req.hdr.position,
            req.rollback_tokens,
            req.n_tokens,
            row_width,
            &req.token_ids,
            x_in,
            ple_in.as_deref(),
            &req.requested_taps,
        )?;
        let new_pos = req.hdr.position + req.n_tokens;
        self.slots[slot_idx].forwarded_pos = new_pos;
        let out_dtype = if req.hdr.dtype == WireDType::None {
            self.active_wire_dtype
        } else {
            req.hdr.dtype
        };
        encode_rows(out_dtype, &x_out, req.n_tokens as usize, row_width, enc_buf)?;
        let aux_out = merge_aux_out_ref(
            &req.aux,
            ple_out.as_deref(),
            out_dtype,
            req.n_tokens,
            self.cfg.hidden_dim,
        )?;
        let rsp_hdr = OpHeader::new(
            self.plan_epoch, req.hdr.req_id, req.hdr.op_seq, new_pos,
            req.hdr.slot_id, out_dtype, 0,
        );
        let encoded_taps = encode_taps(&taps)?;
        let rsp_flags = ActivationRsp::wire_flags_for(out_dtype, !aux_out.is_empty());
        ch.send_frame_with(WireOp::ForwardWindow, rsp_flags, |buf| {
            encode_activation_rsp_from_slices_into(
                &rsp_hdr, req.n_tokens, req.row_width, enc_buf,
                &encoded_taps, &aux_out, self.cfg.hidden_dim, buf,
            )
        })?;
        Ok(())
    }

    pub(crate) fn handle_finalize<S: Read + Write>(
        &mut self,
        ch: &mut AuthenticatedChannel<S>,
        flags: u32,
        payload: &[u8],
        row_width: usize,
        x_in: &mut Vec<f32>,
        enc_buf: &mut Vec<u8>,
    ) -> anyhow::Result<()> {
        let req = FinalizeTurnReqRef::decode_with_flags(payload, flags)?;
        let slot_idx = match self.check_op_header(&req.hdr) {
            Ok(idx) => idx,
            Err((code, msg)) => return send_error(ch, code, &req.hdr, &msg),
        };
        let slot_pos = self.slots[slot_idx].forwarded_pos;
        if req.row_width as usize != row_width || req.hdr.position > slot_pos {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &req.hdr,
                "FinalizeTurn pos/width mismatch",
            );
        }
        let flushed = req.flush_pending_token != NO_PENDING_TOKEN;
        if flushed && req.hdr.dtype == WireDType::None && self.cfg.role != StageRole::Head {
            return send_error(
                ch,
                WireErrorCode::ProtocolViolation,
                &req.hdr,
                "FinalizeTurn WireDType::None in-place flush requires StageRole::Head",
            );
        }
        let expected_final_pos = req
            .hdr
            .position
            .checked_add(u32::from(flushed))
            .context("FinalizeTurn pos overflow")?;

        if flushed && req.hdr.dtype != WireDType::None {
            x_in.resize(row_width, 0.0);
            if let Err(e) =
                decode_rows(req.hdr.dtype, req.pending_hidden_encoded, 1, row_width, x_in)
            {
                return send_error(
                    ch,
                    WireErrorCode::NonFiniteData,
                    &req.hdr,
                    &e.to_string(),
                );
            }
        }

        self.commit_op_header(&req.hdr, true);
        self.backend.select_slot(req.hdr.slot_id)?;
        let (final_pos, out_dtype, out_hidden): (u32, WireDType, &[u8]) = if flushed {
            let out_dt = if req.hdr.dtype == WireDType::None {
                let emb = self
                    .backend
                    .leader_embed(&[req.flush_pending_token], row_width)?;
                ensure!(emb.len() == row_width, "leader_embed length mismatch");
                x_in.clear();
                x_in.extend_from_slice(&emb);
                self.active_wire_dtype
            } else {
                req.hdr.dtype
            };
            let (p, out_row) = self.backend.finalize_turn(
                req.hdr.position,
                Some((req.flush_pending_token, x_in)),
                row_width,
            )?;
            let row = out_row.context("backend must emit flushed row")?;
            encode_rows(out_dt, &row, 1, row_width, enc_buf)?;
            (p, out_dt, enc_buf.as_slice())
        } else {
            let (p, _) = self
                .backend
                .finalize_turn(req.hdr.position, None, row_width)?;
            (p, WireDType::None, &[])
        };
        ensure!(
            final_pos == expected_final_pos,
            "backend FinalizeTurn pos {final_pos} != expected {expected_final_pos}"
        );
        self.slots[slot_idx].forwarded_pos = final_pos;
        let rsp_hdr = OpHeader::new(
            self.plan_epoch, req.hdr.req_id, req.hdr.op_seq, final_pos,
            req.hdr.slot_id, out_dtype, if flushed { OP_FLAG_FLUSHED } else { 0 },
        );
        let rsp_flags = rsp_hdr.dtype.flag_bits();
        ch.send_frame_with(WireOp::FinalizeTurn, rsp_flags, |buf| {
            encode_finalize_turn_rsp_from_slices_into(&rsp_hdr, flushed, req.row_width, out_hidden, buf)
        })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::merge_aux_out;
    use accord_wire::{AUX_FLAG_OPTIONAL, AuxBlock, AuxKind, TapBlock, TapDescriptor, WireDType};

    #[test]
    fn merge_aux_out_strips_remote_tap_blocks_while_preserving_other_aux() {
        let tap = TapBlock::from_f32(
            TapDescriptor {
                layer_id: 3,
                tap_order: 0,
                dtype: WireDType::F32,
                owner_stage_id: 0,
                tap_width: 32,
                n_rows: 2,
            },
            &vec![0.5f32; 64],
        )
        .unwrap();
        let remote_tap = AuxBlock::remote_tap_from_block(&tap).unwrap();
        let pos_nd = AuxBlock {
            kind: AuxKind::PositionNd,
            dtype: WireDType::None,
            aux_flags: 0,
            target_layer: u32::MAX,
            dim0: 1,
            dim1: 2,
            data: [10u32, 11].iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let other_opt = AuxBlock {
            kind: AuxKind::UnknownOptional(99),
            dtype: WireDType::None,
            aux_flags: AUX_FLAG_OPTIONAL,
            target_layer: u32::MAX,
            dim0: 1,
            dim1: 4,
            data: vec![1, 2, 3, 4],
        };

        let merged = merge_aux_out(
            &[remote_tap, pos_nd.clone(), other_opt.clone()],
            None,
            WireDType::F32,
            2,
            32,
        )
        .unwrap();
        assert_eq!(merged, vec![pos_nd, other_opt]);
    }

    #[test]
    fn stage_worker_handle_prefill_honors_no_hidden_out() {
        use crate::ref_backend::ReferenceStageBackend;
        use crate::worker::{StageWorkerConfig, StageWorkerSession};
        use accord_wire::{
            ACRD_VERSION, ActivationRsp, AuthenticatedChannel, CAP_NO_HIDDEN_OUT, EdgeKind,
            OP_FLAG_NO_HIDDEN_OUT, OpHeader, PeerCredentialPolicy, PrefillChunkReq, ReplayGuard,
            ShutdownReq, StageRole, WireDType, WireOp, encode_rows, sha256,
        };
        use std::net::{TcpListener, TcpStream};
        use std::thread;

        let secret = b"no-hidden-out-test-secret-32byte".to_vec();
        let sha = sha256(b"no-hidden-out-slice");
        let mid = sha256(b"no-hidden-out-manifest");
        let cfg = StageWorkerConfig {
            stage_id: 1,
            role: StageRole::Tail,
            first_layer: 2,
            end_layer: 4,
            slice_sha256: sha,
            manifest_id: mid,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 16,
            max_window: 4,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let bounds = cfg.frame_bounds().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let sec_srv = secret.clone();
        let srv = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host", "w1.s1", StageRole::Tail);
            let mut replay = ReplayGuard::new(32);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            let mut sess = StageWorkerSession::new(cfg, ReferenceStageBackend::new(1, 2, 4, 32));
            sess.serve(&mut ch).unwrap();
        });

        let sock = TcpStream::connect(addr).unwrap();
        let mut ch = AuthenticatedChannel::connect_initiator(
            sock,
            &secret,
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Tail,
            "host",
            "w1.s1",
            bounds,
        )
        .unwrap();
        let mut enc = Vec::new();
        encode_rows(WireDType::Q8_0, &vec![0.25f32; 4 * 32], 4, 32, &mut enc).unwrap();
        let req = PrefillChunkReq {
            hdr: OpHeader::new(1, 1, 1, 0, 0, WireDType::Q8_0, OP_FLAG_NO_HIDDEN_OUT),
            n_tokens: 4,
            row_width: 32,
            requested_taps: vec![],
            token_ids: vec![1, 2, 3, 4],
            hidden_encoded: enc,
            aux: vec![],
        };
        ch.send_frame(WireOp::PrefillChunk, req.wire_flags(), &req.encode(32).unwrap())
            .unwrap();
        let (fh, pay) = ch.recv_frame().unwrap().unwrap();
        assert_eq!(fh.op, WireOp::PrefillChunk);
        assert_eq!(fh.flags, WireDType::None.flag_bits());
        let rsp = ActivationRsp::decode(pay, fh.flags, 32).unwrap();
        assert_eq!(rsp.out_rows, 0);
        assert_eq!(rsp.hdr.dtype, WireDType::None);
        assert_eq!(rsp.hdr.op_flags, OP_FLAG_NO_HIDDEN_OUT);
        assert_eq!(rsp.hdr.position, 4);
        assert!(rsp.hidden_encoded.is_empty());
        let _ = (ACRD_VERSION, CAP_NO_HIDDEN_OUT);

        let sd = ShutdownReq {
            hdr: OpHeader::control(1, 1, 2, 4, 0),
        };
        ch.send_frame(WireOp::Shutdown, 0, &sd.encode().unwrap()).unwrap();
        let _ = ch.recv_frame().unwrap();
        srv.join().unwrap();
    }

    #[test]
    fn stage_worker_handle_prefill_no_hidden_out_preserves_ple_and_position_nd() {
        use crate::ref_backend::ReferenceStageBackend;
        use crate::worker::{StageWorkerConfig, StageWorkerSession};
        use accord_wire::{
            ActivationRsp, AuthenticatedChannel, EdgeKind, FLAG_HAS_AUX, OP_FLAG_NO_HIDDEN_OUT,
            OpHeader, PeerCredentialPolicy, PrefillChunkReq, ReplayGuard, ShutdownReq, StageRole,
            WireDType, WireOp, encode_rows, sha256,
        };
        use std::net::{TcpListener, TcpStream};
        use std::thread;

        let secret = b"no-hidden-aux-test-secret-32byte".to_vec();
        let sha = sha256(b"no-hidden-aux-slice");
        let mid = sha256(b"no-hidden-aux-manifest");
        let cfg = StageWorkerConfig {
            stage_id: 1,
            role: StageRole::Tail,
            first_layer: 2,
            end_layer: 4,
            slice_sha256: sha,
            manifest_id: mid,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 16,
            max_window: 4,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let bounds = cfg.frame_bounds().unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let sec_srv = secret.clone();
        let srv = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host", "w1.s1", StageRole::Tail);
            let mut replay = ReplayGuard::new(32);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            let mut sess = StageWorkerSession::new(cfg, ReferenceStageBackend::new(1, 2, 4, 32));
            sess.serve(&mut ch).unwrap();
        });

        let sock = TcpStream::connect(addr).unwrap();
        let mut ch = AuthenticatedChannel::connect_initiator(
            sock,
            &secret,
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Tail,
            "host",
            "w1.s1",
            bounds,
        )
        .unwrap();
        let ple = AuxBlock::from_f32(
            AuxKind::Ple,
            WireDType::F32,
            u32::MAX,
            4,
            32,
            &vec![0.125f32; 4 * 32],
        )
        .unwrap();
        let pos_nd = AuxBlock {
            kind: AuxKind::PositionNd,
            dtype: WireDType::None,
            aux_flags: 0,
            target_layer: u32::MAX,
            dim0: 1,
            dim1: 2,
            data: [10u32, 11].iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let tap = TapBlock::from_f32(
            TapDescriptor {
                layer_id: 1,
                tap_order: 0,
                dtype: WireDType::F32,
                owner_stage_id: 0,
                tap_width: 32,
                n_rows: 4,
            },
            &vec![0.5f32; 4 * 32],
        )
        .unwrap();
        let remote_tap = AuxBlock::remote_tap_from_block(&tap).unwrap();

        let mut enc = Vec::new();
        encode_rows(WireDType::Q8_0, &vec![0.25f32; 4 * 32], 4, 32, &mut enc).unwrap();
        let req = PrefillChunkReq {
            hdr: OpHeader::new(1, 1, 1, 0, 0, WireDType::Q8_0, OP_FLAG_NO_HIDDEN_OUT),
            n_tokens: 4,
            row_width: 32,
            requested_taps: vec![],
            token_ids: vec![1, 2, 3, 4],
            hidden_encoded: enc,
            aux: vec![ple.clone(), pos_nd.clone(), remote_tap],
        };
        ch.send_frame(WireOp::PrefillChunk, req.wire_flags(), &req.encode(32).unwrap())
            .unwrap();
        let (fh, pay) = ch.recv_frame().unwrap().unwrap();
        assert_eq!(fh.op, WireOp::PrefillChunk);
        assert_eq!(fh.flags, WireDType::None.flag_bits() | FLAG_HAS_AUX);
        let rsp = ActivationRsp::decode(pay, fh.flags, 32).unwrap();
        assert_eq!(rsp.out_rows, 0);
        assert!(rsp.hidden_encoded.is_empty());
        assert_eq!(rsp.aux, vec![ple, pos_nd]);

        let sd = ShutdownReq {
            hdr: OpHeader::control(1, 1, 2, 4, 0),
        };
        ch.send_frame(WireOp::Shutdown, 0, &sd.encode().unwrap()).unwrap();
        let _ = ch.recv_frame().unwrap();
        srv.join().unwrap();
    }
}
