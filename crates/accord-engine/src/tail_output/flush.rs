//! Pending-token turn flush helpers for `ACRD 0.6.0` `HeadOutput` and `TailOutput` pipelines.
//!
//! Inputs: pending token ID, `Stage0Input`, quantization, positions, and active coordinator state.
//! Outputs: encoded final hidden row (when returned, decoded lazily on demand) after advancing the pending token.
//! Invariants:
//! - `HeadOutput`: `Stage 0` gets `rollback = 0`, `Stage 1..N-1` get `pending_remote_rollback`,
//!   and `Stage 0` advances its drafter via `StageOutputStep(OP_FLAG_NO_HIDDEN_OUT)` only when
//!   `CAP_NATIVE_DRAFT` is active.
//! - `TailOutput`: upstream `Stage 0..N-1` get `pending_remote_rollback`, and final `Stage N-1`
//!   (already rolled back to `start_pos`) advances via `PrefillChunk` (no rollback) carrying any
//!   `AuxBlock` sidebands and packed upstream remote taps actively requested by the drafter.

use crate::coordinator::{ClusterCoordinator, Stage0Input};
use crate::leader_client::LeaderSampleParams;
use crate::prefill::pack_remote_taps_into_aux;
use crate::stage_client::ConnectedStage;
use accord_wire::{
    AuxBlock, AuxKind, CAP_NO_HIDDEN_OUT, ForwardWindowReq, OP_FLAG_NO_HIDDEN_OUT,
    OP_FLAG_TAIL_REDUCE, PrefillChunkReq, StageOutputStepReq, TapBlock, TapDescriptor, WireDType,
    WireOp, encode_forward_window_req_from_slices_into,
    encode_prefill_chunk_req_from_slices_into, encode_rows,
    encode_stage_output_step_req_from_slices_into,
};
use anyhow::{bail, ensure};

fn stage_flush_tap_descriptors(
    stage: &ConnectedStage,
    active_requested_taps: &[TapDescriptor],
) -> Vec<TapDescriptor> {
    let mut taps = stage.filter_owned_taps(active_requested_taps);
    for tap in &mut taps {
        tap.n_rows = 1;
    }
    taps
}

impl ClusterCoordinator {
    /// Flush `pending_token` across `HeadOutput` stages before parallel `FinalizeTurn(NO_PENDING_TOKEN)`:
    /// `Stage 0` (`ForwardWindow`, 1 tok, `rb = 0`) -> `Stage 1..N-1` (`ForwardWindow`, 1 tok,
    /// `rb = pending_remote_rollback`), followed by `Stage 0` (`StageOutputStep`, 1 tok,
    /// `OP_FLAG_NO_HIDDEN_OUT`, `rb = 0`) only when `CAP_NATIVE_DRAFT` is advertised.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flush_pending_head_output<E>(
        &mut self,
        tok: u32,
        stage0_in: &mut Stage0Input<'_, E>,
        quant: WireDType,
        start_pos: u32,
        expected_final_pos: u32,
        row_width: usize,
        row_width_u32: u32,
        need_hidden_for_caller: bool,
        mutated: &mut bool,
    ) -> anyhow::Result<Option<Vec<u8>>>
    where
        E: FnMut(&[u32], usize) -> Vec<f32>,
    {
        let hidden_dim = self.manifest.body.hidden_dim;
        let pending_remote_rb = self.slot().uncommitted_spec_tail;
        let has_native_draft = self.tail_supports_native_draft();
        let active_taps = if has_native_draft {
            self.slot().active_requested_taps.clone()
        } else {
            Vec::new()
        };
        let has_remote_taps = has_native_draft
            && self.stages[1..]
                .iter()
                .any(|s| !s.filter_owned_taps(&active_taps).is_empty());
        let last_idx = self.stages.len() - 1;
        let need_hidden_for_stage0 = has_native_draft && !has_remote_taps;
        let last_no_hidden = pending_remote_rb == 0
            && !(need_hidden_for_stage0 || need_hidden_for_caller)
            && (self.stages[last_idx].ready.capabilities & CAP_NO_HIDDEN_OUT) != 0;
        let toks = [tok];
        let mut cur_hidden: Vec<u8> = match stage0_in {
            Stage0Input::HostEmbed(embed_fn) => {
                let row = embed_fn(&toks, row_width);
                let mut enc = Vec::new();
                encode_rows(quant, &row, 1, row_width, &mut enc)?;
                enc
            }
            Stage0Input::HeadInPlace => Vec::new(),
        };
        let mut cur_dtype = if cur_hidden.is_empty() {
            WireDType::None
        } else {
            quant
        };
        let mut cur_aux = Vec::<AuxBlock>::new();
        let mut collected_taps = Vec::<TapBlock>::new();

        for si in 0..self.stages.len() {
            ensure!(!self.cancel_token.is_cancelled(), "FinalizeTurn cancelled");
            let stage_rb = if si == 0 { 0 } else { pending_remote_rb };
            let stage_taps = if si > 0 && has_remote_taps {
                stage_flush_tap_descriptors(&self.stages[si], &active_taps)
            } else {
                Vec::new()
            };
            let req_tokens: &[u32] = if si == 0 { &toks } else { &[] };
            let req_hidden: &[u8] = if si == 0 && cur_dtype == WireDType::None {
                &[]
            } else {
                &cur_hidden
            };
            let use_prefill_no_hidden = si == last_idx && last_no_hidden;
            let op_flags = if use_prefill_no_hidden {
                OP_FLAG_NO_HIDDEN_OUT
            } else {
                0
            };
            let hdr = self.next_op_header_at(start_pos, cur_dtype, op_flags)?;
            *mutated = true;
            // `accord-wire` permits `WireDType::None` responses (`OP_FLAG_NO_HIDDEN_OUT`) on
            // `PrefillChunk`, not `ForwardWindow`, so use `PrefillChunk` on the final stage when
            // no rollback is pending and the caller/drafter does not need the hidden row.
            let fwd_rsp = if use_prefill_no_hidden {
                let req_flags = PrefillChunkReq::wire_flags_for(cur_dtype, false, !cur_aux.is_empty());
                self.stages[si].exchange_activation_with(
                    WireOp::PrefillChunk,
                    req_flags,
                    quant.flag_bits(),
                    &hdr,
                    0,
                    1,
                    row_width_u32,
                    hidden_dim,
                    expected_final_pos,
                    &stage_taps,
                    quant,
                    |buf| {
                        encode_prefill_chunk_req_from_slices_into(
                            &hdr,
                            1,
                            row_width_u32,
                            &stage_taps,
                            &[],
                            req_hidden,
                            &cur_aux,
                            hidden_dim,
                            buf,
                        )
                    },
                )?
            } else {
                let req_flags = ForwardWindowReq::wire_flags_for(
                    cur_dtype,
                    stage_rb,
                    !req_tokens.is_empty(),
                    !cur_aux.is_empty(),
                );
                self.stages[si].exchange_activation_with(
                    WireOp::ForwardWindow,
                    req_flags,
                    quant.flag_bits(),
                    &hdr,
                    1,
                    1,
                    row_width_u32,
                    hidden_dim,
                    expected_final_pos,
                    &stage_taps,
                    quant,
                    |buf| {
                        encode_forward_window_req_from_slices_into(
                            &hdr,
                            stage_rb,
                            1,
                            row_width_u32,
                            &stage_taps,
                            req_tokens,
                            req_hidden,
                            &cur_aux,
                            hidden_dim,
                            buf,
                        )
                    },
                )?
            };
            collected_taps.extend(fwd_rsp.taps);
            cur_hidden = fwd_rsp.hidden_encoded;
            cur_dtype = fwd_rsp.hdr.dtype;
            cur_aux = fwd_rsp.aux;
        }
        if !has_native_draft {
            return Ok((!last_no_hidden).then_some(cur_hidden));
        }
        if collected_taps.len() > 1 {
            collected_taps.sort_by_key(|t| (t.desc.tap_order, t.desc.layer_id));
        }

        let (step_dtype, step_hidden): (WireDType, &[u8]) = if has_remote_taps {
            (WireDType::None, &[])
        } else {
            (cur_dtype, &cur_hidden)
        };
        let step_hdr = self.next_op_header_at(start_pos, step_dtype, OP_FLAG_NO_HIDDEN_OUT)?;
        let step_flags = StageOutputStepReq::wire_flags_for(step_dtype, 0, !cur_aux.is_empty());
        let max_window = self.max_window;
        let default_params = LeaderSampleParams::default();
        let res = self.stages[0].exchange_stage_output_step_with(
            &step_hdr,
            step_flags,
            max_window,
            |buf| {
                encode_stage_output_step_req_from_slices_into(
                    &step_hdr,
                    0,
                    1,
                    row_width_u32,
                    0,
                    default_params.temperature,
                    default_params.top_p,
                    default_params.min_p,
                    default_params.top_k,
                    default_params.repeat_penalty,
                    default_params.seed,
                    default_params.top_logprobs,
                    &[],
                    &toks,
                    &collected_taps,
                    step_hidden,
                    &cur_aux,
                    hidden_dim,
                    buf,
                )
            },
        );
        let rsp = match res {
            Ok(r) => r,
            Err(e) => {
                self.taint_stage_and_drop_channel(0);
                return Err(e);
            }
        };
        if rsp.hdr.position != expected_final_pos {
            self.taint_stage_and_drop_channel(0);
            bail!(
                "HeadOutput flush StageOutputStep pos {} != expected {expected_final_pos}",
                rsp.hdr.position
            );
        }
        Ok((!last_no_hidden).then_some(cur_hidden))
    }

    /// True when `TailOutput` has a native drafter on the final stage and at least one upstream
    /// stage owns an actively requested tap layer that must be forwarded during turn flush.
    pub(crate) fn tail_output_has_upstream_taps(&self) -> bool {
        let tail_idx = self.stages.len().saturating_sub(1);
        let active_taps = &self.slot().active_requested_taps;
        self.tail_supports_native_draft()
            && !active_taps.is_empty()
            && self.stages[..tail_idx]
                .iter()
                .any(|s| !s.filter_owned_taps(active_taps).is_empty())
    }

    /// Flush `pending_token` across `TailOutput` stages when PLE sidebands or upstream remote taps
    /// are active: upstream `0..N-1` run `ForwardWindow` with `rollback = uncommitted_spec_tail`,
    /// then final stage `N-1` (already rolled back to `start_pos`) runs `PrefillChunk` (no rollback)
    /// carrying `AuxBlock` sidebands and packed remote taps so the tail drafter stays synchronized.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn flush_pending_tail_output<E>(
        &mut self,
        tok: u32,
        stage0_in: &mut Stage0Input<'_, E>,
        quant: WireDType,
        start_pos: u32,
        expected_final_pos: u32,
        row_width: usize,
        row_width_u32: u32,
        mutated: &mut bool,
    ) -> anyhow::Result<Option<Vec<u8>>>
    where
        E: FnMut(&[u32], usize) -> Vec<f32>,
    {
        let hidden_dim = self.manifest.body.hidden_dim;
        let tail_idx = self.stages.len() - 1;
        let pending_remote_rb = self.slot().uncommitted_spec_tail;
        let active_taps = if self.tail_supports_native_draft() {
            self.slot().active_requested_taps.clone()
        } else {
            Vec::new()
        };
        let toks = [tok];
        let mut cur_hidden: Vec<u8> = match stage0_in {
            Stage0Input::HostEmbed(embed_fn) => {
                let row = embed_fn(&toks, row_width);
                let mut enc = Vec::new();
                encode_rows(quant, &row, 1, row_width, &mut enc)?;
                enc
            }
            Stage0Input::HeadInPlace => Vec::new(),
        };
        let mut cur_dtype = if cur_hidden.is_empty() {
            WireDType::None
        } else {
            quant
        };
        let mut cur_aux = Vec::<AuxBlock>::new();
        let mut collected_taps = Vec::<TapBlock>::new();

        for si in 0..tail_idx {
            ensure!(!self.cancel_token.is_cancelled(), "FinalizeTurn cancelled");
            let stage_taps = if !active_taps.is_empty() {
                stage_flush_tap_descriptors(&self.stages[si], &active_taps)
            } else {
                Vec::new()
            };
            let req_tokens: &[u32] = if si == 0 { &toks } else { &[] };
            let req_hidden: &[u8] = if si == 0 && cur_dtype == WireDType::None {
                &[]
            } else {
                &cur_hidden
            };
            let hdr = self.next_op_header_at(start_pos, cur_dtype, 0)?;
            let req_flags = ForwardWindowReq::wire_flags_for(
                cur_dtype,
                pending_remote_rb,
                !req_tokens.is_empty(),
                !cur_aux.is_empty(),
            );
            *mutated = true;
            let fwd_rsp = self.stages[si].exchange_activation_with(
                WireOp::ForwardWindow,
                req_flags,
                quant.flag_bits(),
                &hdr,
                1,
                1,
                row_width_u32,
                hidden_dim,
                expected_final_pos,
                &stage_taps,
                quant,
                |buf| {
                    encode_forward_window_req_from_slices_into(
                        &hdr,
                        pending_remote_rb,
                        1,
                        row_width_u32,
                        &stage_taps,
                        req_tokens,
                        req_hidden,
                        &cur_aux,
                        hidden_dim,
                        buf,
                    )
                },
            )?;
            if fwd_rsp.aux.iter().any(|b| b.kind == AuxKind::Ple) {
                self.slot_mut().saw_ple_sideband = true;
            }
            collected_taps.extend(fwd_rsp.taps);
            cur_hidden = fwd_rsp.hidden_encoded;
            cur_dtype = fwd_rsp.hdr.dtype;
            cur_aux = fwd_rsp.aux;
        }
        if collected_taps.len() > 1 {
            collected_taps.sort_by_key(|t| (t.desc.tap_order, t.desc.layer_id));
        }
        pack_remote_taps_into_aux(&mut cur_aux, collected_taps)?;

        ensure!(!self.cancel_token.is_cancelled(), "FinalizeTurn cancelled");
        let tail_no_hidden = (self.stages[tail_idx].ready.capabilities & CAP_NO_HIDDEN_OUT) != 0;
        let tail_op_flags = if tail_no_hidden {
            OP_FLAG_NO_HIDDEN_OUT
        } else {
            OP_FLAG_TAIL_REDUCE
        };
        let tail_dtype = cur_dtype;
        let tail_hidden: &[u8] = if tail_idx == 0 && tail_dtype == WireDType::None {
            &[]
        } else {
            &cur_hidden
        };
        let tail_hdr = self.next_op_header_at(start_pos, tail_dtype, tail_op_flags)?;
        let tail_flags =
            PrefillChunkReq::wire_flags_for(tail_dtype, true, !cur_aux.is_empty());
        let expected_rows = if tail_no_hidden { 0 } else { 1 };
        *mutated = true;
        let tail_rsp = self.stages[tail_idx].exchange_activation_with(
            WireOp::PrefillChunk,
            tail_flags,
            quant.flag_bits(),
            &tail_hdr,
            expected_rows,
            1,
            row_width_u32,
            hidden_dim,
            expected_final_pos,
            &[],
            quant,
            |buf| {
                encode_prefill_chunk_req_from_slices_into(
                    &tail_hdr,
                    1,
                    row_width_u32,
                    &[],
                    &toks,
                    tail_hidden,
                    &cur_aux,
                    hidden_dim,
                    buf,
                )
            },
        )?;
        if tail_rsp.aux.iter().any(|b| b.kind == AuxKind::Ple) {
            self.slot_mut().saw_ple_sideband = true;
        }
        Ok((!tail_no_hidden).then_some(tail_rsp.hidden_encoded))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordinator::{PipelineRoutingMode, StageConnectTarget};
    use crate::ref_backend::ReferenceStageBackend;
    use crate::vault_cache::{ClusterManifest, ManifestBody, ManifestStageSpec};
    use crate::worker::{StageWorkerConfig, StageWorkerSession};
    use accord_wire::{
        ACRD_VERSION, ActivationRsp, AuthenticatedChannel, CAP_NATIVE_DRAFT, CAP_OUTPUT_HEAD,
        CAP_STAGE_OUTPUT_STEP, CAP_TOKENIZER, FinalizeTurnReq, FinalizeTurnRsp, FrameBounds,
        LeaderDraftTokenOut, NO_PENDING_TOKEN, OP_FLAG_FLUSHED, OpHeader, PeerCredentialPolicy,
        ReadyAck, ReplayGuard, ShutdownReq, ShutdownRsp, StageOutputStepRsp, StageRole,
        hex_encode_32, sha256,
    };
    use std::collections::BTreeMap;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    #[derive(Default)]
    struct TailFlushAudit {
        saw_forward_window: bool,
        prefill_ops: Vec<(u32, u32, u8, bool, Vec<u32>)>,
        finalize_ops: Vec<(u32, bool)>,
    }

    fn run_tail_output_finalize_case(emit_ple: bool, stage0_taps: Vec<u32>, reject_tail: u32) {
        let hidden_dim = 32u32;
        let sec0 = b"tail-flush-sec0-32-bytes!!!!!!!!".to_vec();
        let sec1 = b"tail-flush-sec1-32-bytes!!!!!!!!".to_vec();
        let sha0 = sha256(b"tail-flush-s0");
        let sha1 = sha256(b"tail-flush-s1");
        let manifest = ClusterManifest::from_body(ManifestBody {
            protocol_version: ACRD_VERSION,
            model_id: "tail-flush-test".into(),
            arch: "qwen35moe".into(),
            hidden_dim,
            hc_n: 1,
            wire_quant: WireDType::Q8_0,
            source_shard_digests: vec![hex_encode_32(&[0x44; 32])],
            auxiliary_digests: BTreeMap::new(),
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "w0".into(),
                    unit_id: "cpu0".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 4,
                    slice_sha256: hex_encode_32(&sha0),
                    owned_tap_layers: stage0_taps.clone(),
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "w1".into(),
                    unit_id: "gpu0".into(),
                    role: StageRole::Tail,
                    first_layer: 4,
                    end_layer: 8,
                    slice_sha256: hex_encode_32(&sha1),
                    owned_tap_layers: Vec::new(),
                    disk_spill: false,
                },
            ],
        })
        .unwrap();
        let mid = manifest.manifest_id;

        // Stage 0: real StageWorkerSession (enforces exact rollback_tokens and emits optional PLE).
        let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a0 = l0.local_addr().unwrap();
        let sec0_srv = sec0.clone();
        let taps0 = stage0_taps.clone();
        let t0 = thread::spawn(move || {
            let (sock, _) = l0.accept().unwrap();
            let cfg = StageWorkerConfig {
                stage_id: 0,
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 4,
                slice_sha256: sha0,
                manifest_id: mid,
                initial_plan_epoch: 1,
                hidden_dim,
                hc_n: 1,
                max_chunk: 16,
                max_window: 8,
                max_slots: 1,
                owned_tap_layers: taps0,
            };
            let bounds = cfg.frame_bounds().unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host", "w0.s0", StageRole::Head);
            let mut replay = ReplayGuard::new(32);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec0_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            let mut backend = ReferenceStageBackend::new(0, 0, 4, hidden_dim as usize);
            backend.emit_ple_sideband = emit_ple;
            let mut sess = StageWorkerSession::new(cfg, backend);
            sess.serve(&mut ch).unwrap();
        });

        // Stage 1: strict TailOutput mock tracking committed KV position and rejecting ForwardWindow
        // duplicate rollback.
        let audit = Arc::new(Mutex::new(TailFlushAudit::default()));
        let audit_srv = Arc::clone(&audit);
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a1 = l1.local_addr().unwrap();
        let sec1_srv = sec1.clone();
        let t1 = thread::spawn(move || {
            let (sock, _) = l1.accept().unwrap();
            let bounds = FrameBounds::new(hidden_dim, 1, 16, 8, 4).unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host", "w1.s1", StageRole::Tail);
            let mut replay = ReplayGuard::new(32);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec1_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            let mut cur_pos = 0u32;
            while let Some((fh, pay)) = ch.recv_frame().unwrap() {
                match fh.op {
                    WireOp::HelloReady => {
                        let ready = ReadyAck {
                            stage_id: 1,
                            role: StageRole::Tail,
                            max_slots: 1,
                            first_layer: 4,
                            end_layer: 8,
                            slice_sha256: sha1,
                            manifest_id: mid,
                            plan_epoch: 1,
                            capabilities: CAP_STAGE_OUTPUT_STEP
                                | CAP_OUTPUT_HEAD
                                | CAP_TOKENIZER
                                | CAP_NATIVE_DRAFT
                                | CAP_NO_HIDDEN_OUT,
                            hidden_dim,
                            hc_n: 1,
                            max_chunk: 16,
                            max_window: 8,
                            owned_tap_layers: Vec::new(),
                        };
                        ch.send_frame(WireOp::HelloReady, 0, &ready.encode().unwrap()).unwrap();
                    }
                    WireOp::ForwardWindow => {
                        let req = ForwardWindowReq::decode(pay, fh.flags, hidden_dim).unwrap();
                        audit_srv.lock().unwrap().saw_forward_window = true;
                        let rolled = cur_pos.checked_sub(req.rollback_tokens);
                        assert_eq!(rolled, Some(req.hdr.position), "double rollback on TailOutput");
                        cur_pos = req.hdr.position + req.n_tokens;
                        let mut enc = Vec::new();
                        encode_rows(req.hdr.dtype, &vec![0.0; hidden_dim as usize], 1, hidden_dim as usize, &mut enc).unwrap();
                        let rsp = ActivationRsp {
                            hdr: OpHeader::new(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0, req.hdr.dtype, 0),
                            out_rows: 1,
                            row_width: hidden_dim,
                            hidden_encoded: enc,
                            taps: Vec::new(),
                            aux: Vec::new(),
                        };
                        ch.send_frame(WireOp::ForwardWindow, rsp.wire_flags(), &rsp.encode(hidden_dim).unwrap()).unwrap();
                    }
                    WireOp::PrefillChunk => {
                        let req = PrefillChunkReq::decode(pay, fh.flags, hidden_dim).unwrap();
                        assert_eq!(req.hdr.position, cur_pos, "Tail PrefillChunk pos mismatch");
                        let has_ple = req.aux.iter().any(|b| b.kind == AuxKind::Ple);
                        let tap_layers: Vec<u32> = req
                            .aux
                            .iter()
                            .filter(|b| b.is_remote_tap())
                            .map(|b| b.target_layer)
                            .collect();
                        audit_srv.lock().unwrap().prefill_ops.push((
                            req.hdr.position,
                            req.n_tokens,
                            req.hdr.op_flags,
                            has_ple,
                            tap_layers,
                        ));
                        cur_pos += req.n_tokens;
                        let no_hid = req.hdr.no_hidden_out();
                        let (dt, rows, fl, hid) = if no_hid {
                            (WireDType::None, 0, OP_FLAG_NO_HIDDEN_OUT, Vec::new())
                        } else {
                            let mut enc = Vec::new();
                            encode_rows(req.hdr.dtype, &vec![0.0; hidden_dim as usize], 1, hidden_dim as usize, &mut enc).unwrap();
                            (req.hdr.dtype, 1, OP_FLAG_TAIL_REDUCE, enc)
                        };
                        let rsp = ActivationRsp {
                            hdr: OpHeader::new(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0, dt, fl),
                            out_rows: rows,
                            row_width: hidden_dim,
                            hidden_encoded: hid,
                            taps: Vec::new(),
                            aux: Vec::new(),
                        };
                        ch.send_frame(WireOp::PrefillChunk, rsp.wire_flags(), &rsp.encode(hidden_dim).unwrap()).unwrap();
                    }
                    WireOp::StageOutputStep => {
                        let req = StageOutputStepReq::decode(pay, fh.flags, hidden_dim).unwrap();
                        assert_eq!(req.hdr.position, cur_pos, "Tail StageOutputStep pos mismatch");
                        assert_eq!(req.rollback_tokens, 0);
                        let (acc, rb, emitted, next_win) = if req.hdr.prefill_final() {
                            cur_pos += req.n_tokens;
                            (
                                0,
                                0,
                                vec![LeaderDraftTokenOut {
                                    token_id: 50,
                                    is_eos: false,
                                    is_stop: false,
                                    piece_bytes: b"A".to_vec(),
                                    logprobs: Vec::new(),
                                }],
                                vec![50, 51, 52, 53],
                            )
                        } else {
                            let kept = req.n_tokens - reject_tail;
                            cur_pos += kept;
                            let mut emitted = Vec::with_capacity(kept as usize);
                            for i in 0..kept {
                                let token_id = if i + 1 == kept { 77 } else { 51 + i };
                                emitted.push(LeaderDraftTokenOut {
                                    token_id,
                                    is_eos: false,
                                    is_stop: false,
                                    piece_bytes: b"B".to_vec(),
                                    logprobs: Vec::new(),
                                });
                            }
                            (kept - 1, reject_tail, emitted, vec![77, 78, 79, 80])
                        };
                        let rsp = StageOutputStepRsp {
                            hdr: OpHeader::control(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0),
                            accepted_count: acc,
                            emitted,
                            next_window_tokens: next_win,
                            upstream_rollback_tokens: rb,
                            aux_out: Vec::new(),
                        };
                        ch.send_frame(WireOp::StageOutputStep, rsp.wire_flags(), &rsp.encode().unwrap()).unwrap();
                    }
                    WireOp::FinalizeTurn => {
                        let req = FinalizeTurnReq::decode_with_flags(pay, fh.flags).unwrap();
                        let flushed = req.flush_pending_token != NO_PENDING_TOKEN;
                        assert_eq!(req.hdr.position, cur_pos, "Tail FinalizeTurn pos mismatch");
                        audit_srv.lock().unwrap().finalize_ops.push((req.hdr.position, flushed));
                        let (dt, fl, hid) = if flushed {
                            cur_pos += 1;
                            let mut enc = Vec::new();
                            encode_rows(req.hdr.dtype, &vec![0.0; hidden_dim as usize], 1, hidden_dim as usize, &mut enc).unwrap();
                            (req.hdr.dtype, OP_FLAG_FLUSHED, enc)
                        } else {
                            (WireDType::None, 0, Vec::new())
                        };
                        let rsp = FinalizeTurnRsp {
                            hdr: OpHeader::new(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0, dt, fl),
                            flushed,
                            row_width: hidden_dim,
                            flushed_hidden_encoded: hid,
                        };
                        ch.send_frame(WireOp::FinalizeTurn, rsp.wire_flags(), &rsp.encode().unwrap()).unwrap();
                    }
                    WireOp::Shutdown => {
                        let req = ShutdownReq::decode(pay).unwrap();
                        let rsp = ShutdownRsp { hdr: req.hdr };
                        ch.send_frame(WireOp::Shutdown, 0, &rsp.encode().unwrap()).unwrap();
                        break;
                    }
                    other => panic!("unexpected op {other:?} on TailOutput mock"),
                }
            }
        });

        let targets = vec![
            StageConnectTarget::tcp(0, "w0", "w0.s0", StageRole::Head, a0, sec0),
            StageConnectTarget::tcp(1, "w1", "w1.s1", StageRole::Tail, a1, sec1),
        ];
        let mut coord = ClusterCoordinator::connect(
            "host",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            16,
            8,
            Duration::from_secs(5),
        )
        .unwrap();
        let params = LeaderSampleParams::default();
        let req_taps: Vec<TapDescriptor> = stage0_taps
            .iter()
            .map(|&layer_id| TapDescriptor {
                layer_id,
                tap_order: 0,
                dtype: WireDType::Q8_0,
                owner_stage_id: 0,
                tap_width: hidden_dim,
                n_rows: 1,
            })
            .collect();
        let pf = coord
            .prefill_tail_output(&[1, 2, 3, 4], WireDType::Q8_0, &req_taps, &params, 3, &[])
            .unwrap();
        assert_eq!(coord.forwarded_pos(), 4);
        assert_eq!(coord.slot().saw_ple_sideband, emit_ple);

        let st = coord
            .step_tail_output(&pf.next_window_tokens, WireDType::Q8_0, &req_taps, &params, 3, &[])
            .unwrap();
        assert_eq!(st.upstream_rollback_tokens, reject_tail);
        let expected_committed = 4 + (4 - reject_tail);
        assert_eq!(coord.forwarded_pos(), expected_committed);
        assert_eq!(coord.slot().pending_token, Some(77));
        assert_eq!(coord.slot().uncommitted_spec_tail, reject_tail);

        let (fin_pos, _) = coord
            .finalize_turn_with_leader_embed(WireDType::Q8_0, None)
            .expect("TailOutput finalize_turn must not fault or taint");
        assert!(!coord.is_tainted());
        assert_eq!(fin_pos, expected_committed + 1);
        assert_eq!(coord.forwarded_pos(), expected_committed + 1);
        assert_eq!(coord.slot().pending_token, None);
        assert_eq!(coord.slot().uncommitted_spec_tail, 0);
        assert_eq!(coord.committed_tokens().last(), Some(&77));

        coord.shutdown_all();
        t0.join().unwrap();
        t1.join().unwrap();

        let a = audit.lock().unwrap();
        assert!(!a.saw_forward_window, "Tail stage must not receive ForwardWindow rollback");
        assert_eq!(
            a.prefill_ops,
            vec![(expected_committed, 1, OP_FLAG_NO_HIDDEN_OUT, emit_ple, stage0_taps)]
        );
        assert_eq!(a.finalize_ops, vec![(expected_committed + 1, false)]);
    }

    #[test]
    fn tail_output_finalize_ple_and_spec_tail_avoids_double_rollback() {
        run_tail_output_finalize_case(true, vec![], 2);
    }

    #[test]
    fn tail_output_finalize_ple_and_remote_taps_feeds_both_without_taint() {
        run_tail_output_finalize_case(true, vec![2], 2);
    }

    #[test]
    fn tail_output_finalize_non_ple_feeds_upstream_remote_taps_to_tail() {
        run_tail_output_finalize_case(false, vec![2], 1);
    }

    #[derive(Default)]
    struct HeadFlushAudit {
        stage0_step_ops: Vec<(u8, bool, Vec<u32>)>,
        stage1_fwd_ops: Vec<(u8, Vec<u32>)>,
    }

    fn run_head_output_flush_case(
        native_draft: bool,
        stage1_owned_taps: Vec<u32>,
        requested_tap_layers: Vec<u32>,
    ) -> HeadFlushAudit {
        use accord_wire::{CAP_IN_PLACE_HEAD_EMBED, OP_FLAG_PREFILL_FINAL};

        let hidden_dim = 32u32;
        let sec0 = b"head-flush-sec0-32-bytes!!!!!!!!".to_vec();
        let sec1 = b"head-flush-sec1-32-bytes!!!!!!!!".to_vec();
        let sha0 = sha256(b"head-flush-s0");
        let sha1 = sha256(b"head-flush-s1");
        let manifest = ClusterManifest::from_body(ManifestBody {
            protocol_version: ACRD_VERSION,
            model_id: "head-flush-test".into(),
            arch: "qwen35moe".into(),
            hidden_dim,
            hc_n: 1,
            wire_quant: WireDType::Q8_0,
            source_shard_digests: vec![hex_encode_32(&[0x55; 32])],
            auxiliary_digests: BTreeMap::new(),
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "w0".into(),
                    unit_id: "gpu0".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 4,
                    slice_sha256: hex_encode_32(&sha0),
                    owned_tap_layers: Vec::new(),
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "w1".into(),
                    unit_id: "cpu0".into(),
                    role: StageRole::Stage,
                    first_layer: 4,
                    end_layer: 8,
                    slice_sha256: hex_encode_32(&sha1),
                    owned_tap_layers: stage1_owned_taps.clone(),
                    disk_spill: false,
                },
            ],
        })
        .unwrap();
        let mid = manifest.manifest_id;
        let audit = Arc::new(Mutex::new(HeadFlushAudit::default()));

        let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a0 = l0.local_addr().unwrap();
        let sec0_srv = sec0.clone();
        let audit0 = Arc::clone(&audit);
        let t0 = thread::spawn(move || {
            let (sock, _) = l0.accept().unwrap();
            let bounds = FrameBounds::new(hidden_dim, 1, 16, 8, 4).unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host", "w0.s0", StageRole::Head);
            let mut replay = ReplayGuard::new(32);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec0_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            let mut cur_pos = 0u32;
            while let Some((fh, pay)) = ch.recv_frame().unwrap() {
                match fh.op {
                    WireOp::HelloReady => {
                        let caps = CAP_IN_PLACE_HEAD_EMBED
                            | CAP_STAGE_OUTPUT_STEP
                            | CAP_OUTPUT_HEAD
                            | CAP_TOKENIZER
                            | CAP_NO_HIDDEN_OUT
                            | if native_draft { CAP_NATIVE_DRAFT } else { 0 };
                        let ready = ReadyAck {
                            stage_id: 0,
                            role: StageRole::Head,
                            max_slots: 1,
                            first_layer: 0,
                            end_layer: 4,
                            slice_sha256: sha0,
                            manifest_id: mid,
                            plan_epoch: 1,
                            capabilities: caps,
                            hidden_dim,
                            hc_n: 1,
                            max_chunk: 16,
                            max_window: 8,
                            owned_tap_layers: Vec::new(),
                        };
                        ch.send_frame(WireOp::HelloReady, 0, &ready.encode().unwrap()).unwrap();
                    }
                    WireOp::PrefillChunk => {
                        let req = PrefillChunkReq::decode(pay, fh.flags, hidden_dim).unwrap();
                        cur_pos = req.hdr.position + req.n_tokens;
                        let mut enc = Vec::new();
                        encode_rows(
                            WireDType::Q8_0,
                            &vec![0.0; (req.n_tokens * hidden_dim) as usize],
                            req.n_tokens as usize,
                            hidden_dim as usize,
                            &mut enc,
                        )
                        .unwrap();
                        let rsp = ActivationRsp {
                            hdr: OpHeader::new(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0, WireDType::Q8_0, 0),
                            out_rows: req.n_tokens,
                            row_width: hidden_dim,
                            hidden_encoded: enc,
                            taps: Vec::new(),
                            aux: Vec::new(),
                        };
                        ch.send_frame(WireOp::PrefillChunk, rsp.wire_flags(), &rsp.encode(hidden_dim).unwrap()).unwrap();
                    }
                    WireOp::ForwardWindow => {
                        let req = ForwardWindowReq::decode(pay, fh.flags, hidden_dim).unwrap();
                        cur_pos = req.hdr.position + req.n_tokens;
                        let mut enc = Vec::new();
                        encode_rows(
                            WireDType::Q8_0,
                            &vec![0.0; (req.n_tokens * hidden_dim) as usize],
                            req.n_tokens as usize,
                            hidden_dim as usize,
                            &mut enc,
                        )
                        .unwrap();
                        let rsp = ActivationRsp {
                            hdr: OpHeader::new(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0, WireDType::Q8_0, 0),
                            out_rows: req.n_tokens,
                            row_width: hidden_dim,
                            hidden_encoded: enc,
                            taps: Vec::new(),
                            aux: Vec::new(),
                        };
                        ch.send_frame(WireOp::ForwardWindow, rsp.wire_flags(), &rsp.encode(hidden_dim).unwrap()).unwrap();
                    }
                    WireOp::StageOutputStep => {
                        let req = StageOutputStepReq::decode(pay, fh.flags, hidden_dim).unwrap();
                        let taps: Vec<u32> = req.remote_taps.iter().map(|t| t.desc.layer_id).collect();
                        audit0.lock().unwrap().stage0_step_ops.push((
                            req.hdr.op_flags,
                            !req.hidden_encoded.is_empty(),
                            taps,
                        ));
                        let (op_flags, emitted, next_win) = if req.hdr.no_hidden_out() {
                            (OP_FLAG_NO_HIDDEN_OUT, Vec::new(), Vec::new())
                        } else {
                            let fl = if req.hdr.prefill_final() { OP_FLAG_PREFILL_FINAL } else { 0 };
                            (
                                fl,
                                vec![LeaderDraftTokenOut {
                                    token_id: 99,
                                    is_eos: false,
                                    is_stop: false,
                                    piece_bytes: b"X".to_vec(),
                                    logprobs: Vec::new(),
                                }],
                                vec![99],
                            )
                        };
                        let rsp = StageOutputStepRsp {
                            hdr: OpHeader::new(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0, WireDType::None, op_flags),
                            accepted_count: 0,
                            emitted,
                            next_window_tokens: next_win,
                            upstream_rollback_tokens: 0,
                            aux_out: Vec::new(),
                        };
                        ch.send_frame(WireOp::StageOutputStep, rsp.wire_flags(), &rsp.encode().unwrap()).unwrap();
                    }
                    WireOp::FinalizeTurn => {
                        let req = FinalizeTurnReq::decode_with_flags(pay, fh.flags).unwrap();
                        let rsp = FinalizeTurnRsp {
                            hdr: OpHeader::control(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0),
                            flushed: false,
                            row_width: hidden_dim,
                            flushed_hidden_encoded: Vec::new(),
                        };
                        ch.send_frame(WireOp::FinalizeTurn, rsp.wire_flags(), &rsp.encode().unwrap()).unwrap();
                    }
                    WireOp::Shutdown => {
                        let req = ShutdownReq::decode(pay).unwrap();
                        let rsp = ShutdownRsp { hdr: req.hdr };
                        ch.send_frame(WireOp::Shutdown, 0, &rsp.encode().unwrap()).unwrap();
                        break;
                    }
                    other => panic!("unexpected op {other:?} on Head mock"),
                }
            }
        });

        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a1 = l1.local_addr().unwrap();
        let sec1_srv = sec1.clone();
        let owned1 = stage1_owned_taps.clone();
        let audit1 = Arc::clone(&audit);
        let t1 = thread::spawn(move || {
            let (sock, _) = l1.accept().unwrap();
            let bounds = FrameBounds::new(hidden_dim, 1, 16, 8, 4).unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host", "w1.s1", StageRole::Stage);
            let mut replay = ReplayGuard::new(32);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec1_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            let mut cur_pos = 0u32;
            while let Some((fh, pay)) = ch.recv_frame().unwrap() {
                match fh.op {
                    WireOp::HelloReady => {
                        let ready = ReadyAck {
                            stage_id: 1,
                            role: StageRole::Stage,
                            max_slots: 1,
                            first_layer: 4,
                            end_layer: 8,
                            slice_sha256: sha1,
                            manifest_id: mid,
                            plan_epoch: 1,
                            capabilities: CAP_NO_HIDDEN_OUT,
                            hidden_dim,
                            hc_n: 1,
                            max_chunk: 16,
                            max_window: 8,
                            owned_tap_layers: owned1.clone(),
                        };
                        ch.send_frame(WireOp::HelloReady, 0, &ready.encode().unwrap()).unwrap();
                    }
                    WireOp::PrefillChunk => {
                        let req = PrefillChunkReq::decode(pay, fh.flags, hidden_dim).unwrap();
                        if req.hdr.position == 3 {
                            let req_ids: Vec<u32> = req.requested_taps.iter().map(|t| t.layer_id).collect();
                            audit1.lock().unwrap().stage1_fwd_ops.push((req.hdr.op_flags, req_ids));
                        }
                        cur_pos = req.hdr.position + req.n_tokens;
                        let taps: Vec<TapBlock> = req
                            .requested_taps
                            .iter()
                            .copied()
                            .map(|desc| {
                                let mut data = Vec::new();
                                encode_rows(
                                    desc.dtype,
                                    &vec![0.0; (desc.n_rows * desc.tap_width) as usize],
                                    desc.n_rows as usize,
                                    desc.tap_width as usize,
                                    &mut data,
                                )
                                .unwrap();
                                TapBlock { desc, data }
                            })
                            .collect();
                        let (dt, out_rows, fl, enc) = if req.hdr.no_hidden_out() {
                            (WireDType::None, 0, OP_FLAG_NO_HIDDEN_OUT, Vec::new())
                        } else {
                            let rows = if req.hdr.tail_reduce() { 1 } else { req.n_tokens };
                            let mut enc = Vec::new();
                            encode_rows(
                                WireDType::Q8_0,
                                &vec![0.0; (rows * hidden_dim) as usize],
                                rows as usize,
                                hidden_dim as usize,
                                &mut enc,
                            )
                            .unwrap();
                            let fl = if req.hdr.tail_reduce() { OP_FLAG_TAIL_REDUCE } else { 0 };
                            (WireDType::Q8_0, rows, fl, enc)
                        };
                        let rsp = ActivationRsp {
                            hdr: OpHeader::new(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0, dt, fl),
                            out_rows,
                            row_width: hidden_dim,
                            hidden_encoded: enc,
                            taps,
                            aux: Vec::new(),
                        };
                        ch.send_frame(WireOp::PrefillChunk, rsp.wire_flags(), &rsp.encode(hidden_dim).unwrap()).unwrap();
                    }
                    WireOp::ForwardWindow => {
                        let req = ForwardWindowReq::decode(pay, fh.flags, hidden_dim).unwrap();
                        let req_ids: Vec<u32> = req.requested_taps.iter().map(|t| t.layer_id).collect();
                        audit1.lock().unwrap().stage1_fwd_ops.push((req.hdr.op_flags, req_ids));
                        cur_pos = req.hdr.position + req.n_tokens;
                        let taps: Vec<TapBlock> = req
                            .requested_taps
                            .iter()
                            .copied()
                            .map(|desc| {
                                let mut data = Vec::new();
                                encode_rows(
                                    desc.dtype,
                                    &vec![0.0; (desc.n_rows * desc.tap_width) as usize],
                                    desc.n_rows as usize,
                                    desc.tap_width as usize,
                                    &mut data,
                                )
                                .unwrap();
                                TapBlock { desc, data }
                            })
                            .collect();
                        let (dt, rows, fl, hid) = if req.hdr.no_hidden_out() {
                            (WireDType::None, 0, OP_FLAG_NO_HIDDEN_OUT, Vec::new())
                        } else {
                            let mut enc = Vec::new();
                            encode_rows(WireDType::Q8_0, &vec![0.0; hidden_dim as usize], 1, hidden_dim as usize, &mut enc).unwrap();
                            (WireDType::Q8_0, 1, 0, enc)
                        };
                        let rsp = ActivationRsp {
                            hdr: OpHeader::new(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0, dt, fl),
                            out_rows: rows,
                            row_width: hidden_dim,
                            hidden_encoded: hid,
                            taps,
                            aux: Vec::new(),
                        };
                        ch.send_frame(WireOp::ForwardWindow, rsp.wire_flags(), &rsp.encode(hidden_dim).unwrap()).unwrap();
                    }
                    WireOp::FinalizeTurn => {
                        let req = FinalizeTurnReq::decode_with_flags(pay, fh.flags).unwrap();
                        let rsp = FinalizeTurnRsp {
                            hdr: OpHeader::control(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0),
                            flushed: false,
                            row_width: hidden_dim,
                            flushed_hidden_encoded: Vec::new(),
                        };
                        ch.send_frame(WireOp::FinalizeTurn, rsp.wire_flags(), &rsp.encode().unwrap()).unwrap();
                    }
                    WireOp::Shutdown => {
                        let req = ShutdownReq::decode(pay).unwrap();
                        let rsp = ShutdownRsp { hdr: req.hdr };
                        ch.send_frame(WireOp::Shutdown, 0, &rsp.encode().unwrap()).unwrap();
                        break;
                    }
                    other => panic!("unexpected op {other:?} on Stage 1 mock"),
                }
            }
        });

        let targets = vec![
            StageConnectTarget::tcp(0, "w0", "w0.s0", StageRole::Head, a0, sec0),
            StageConnectTarget::tcp(1, "w1", "w1.s1", StageRole::Stage, a1, sec1),
        ];
        let mut coord = ClusterCoordinator::connect(
            "host",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            16,
            8,
            Duration::from_secs(5),
        )
        .unwrap();
        let req_taps: Vec<TapDescriptor> = requested_tap_layers
            .iter()
            .enumerate()
            .map(|(i, &layer_id)| TapDescriptor {
                layer_id,
                tap_order: i as u8,
                dtype: WireDType::Q8_0,
                owner_stage_id: 1,
                tap_width: hidden_dim,
                n_rows: 1,
            })
            .collect();
        let params = LeaderSampleParams::default();
        let _ = coord
            .prefill_tail_output(&[1, 2, 3], WireDType::Q8_0, &req_taps, &params, 0, &[])
            .unwrap();
        assert_eq!(coord.slot().pending_token, Some(99));
        let (fin_pos, _) = coord.finalize_turn_with_leader_embed(WireDType::Q8_0, None).unwrap();
        assert_eq!(fin_pos, 4);
        assert!(!coord.is_tainted());
        coord.shutdown_all();
        t0.join().unwrap();
        t1.join().unwrap();
        std::mem::take(&mut *audit.lock().unwrap())
    }

    #[test]
    fn head_output_flush_skips_rpc_without_native_draft_and_filters_active_taps() {
        // 1. Without CAP_NATIVE_DRAFT: no StageOutputStep flush RPC, 0 taps, NO_HIDDEN_OUT on Stage 1.
        let no_draft = run_head_output_flush_case(false, vec![5, 6], vec![]);
        assert_eq!(no_draft.stage0_step_ops.len(), 1, "only prefill_final; no flush RPC");
        assert_eq!(no_draft.stage1_fwd_ops, vec![(OP_FLAG_NO_HIDDEN_OUT, vec![])]);

        // 2. Native draft with 0-tap MTP: StageOutputStep flush runs with hidden, 0 taps shipped.
        let mtp = run_head_output_flush_case(true, vec![5, 6], vec![]);
        assert_eq!(mtp.stage0_step_ops.len(), 2);
        assert_eq!(mtp.stage0_step_ops[1], (OP_FLAG_NO_HIDDEN_OUT, true, vec![]));
        assert_eq!(mtp.stage1_fwd_ops, vec![(0, vec![])]);

        // 3. Native draft with subset-tap drafter ([5] of [5, 6]): only [5] shipped, hidden skipped.
        let subset = run_head_output_flush_case(true, vec![5, 6], vec![5]);
        assert_eq!(subset.stage0_step_ops.len(), 2);
        assert_eq!(subset.stage0_step_ops[1], (OP_FLAG_NO_HIDDEN_OUT, false, vec![5]));
        assert_eq!(subset.stage1_fwd_ops, vec![(OP_FLAG_NO_HIDDEN_OUT, vec![5])]);
    }

    struct EosAuditBackend {
        inner: ReferenceStageBackend,
        prefills: Arc<Mutex<Vec<(u32, u32)>>>,
        finalizes: Arc<Mutex<Vec<(u32, bool)>>>,
        resets: Arc<Mutex<u32>>,
    }

    impl crate::worker::StageBackend for EosAuditBackend {
        fn prefill_chunk(
            &mut self,
            pos: u32,
            n_tokens: u32,
            row_width: usize,
            token_ids: &[u32],
            x_in: &[f32],
            ple_in: Option<&[f32]>,
            requested_taps: &[TapDescriptor],
            tail_reduce: bool,
        ) -> anyhow::Result<(Vec<f32>, u32, Vec<(TapDescriptor, Vec<f32>)>, Option<Vec<f32>>)> {
            self.prefills.lock().unwrap().push((pos, n_tokens));
            self.inner.prefill_chunk(
                pos,
                n_tokens,
                row_width,
                token_ids,
                x_in,
                ple_in,
                requested_taps,
                tail_reduce,
            )
        }

        fn forward_window(
            &mut self,
            pos: u32,
            rollback_tokens: u32,
            n_tokens: u32,
            row_width: usize,
            token_ids: &[u32],
            x_in: &[f32],
            ple_in: Option<&[f32]>,
            requested_taps: &[TapDescriptor],
        ) -> anyhow::Result<(Vec<f32>, Vec<(TapDescriptor, Vec<f32>)>, Option<Vec<f32>>)> {
            self.inner.forward_window(
                pos,
                rollback_tokens,
                n_tokens,
                row_width,
                token_ids,
                x_in,
                ple_in,
                requested_taps,
            )
        }

        fn finalize_turn(
            &mut self,
            target_pos: u32,
            pending_row: Option<(u32, &[f32])>,
            row_width: usize,
        ) -> anyhow::Result<(u32, Option<Vec<f32>>)> {
            self.finalizes
                .lock()
                .unwrap()
                .push((target_pos, pending_row.is_some()));
            self.inner.finalize_turn(target_pos, pending_row, row_width)
        }

        fn save_snapshot(
            &mut self,
            snapshot_id: u64,
            forwarded_pos: u32,
            prefix_hash: [u8; 32],
            ram_budget_bytes: u64,
        ) -> anyhow::Result<crate::worker::SnapshotSaveOutcome> {
            self.inner
                .save_snapshot(snapshot_id, forwarded_pos, prefix_hash, ram_budget_bytes)
        }

        fn restore_snapshot(
            &mut self,
            snapshot_id: u64,
            expected_prefix_hash: [u8; 32],
        ) -> anyhow::Result<Option<(u32, [u8; 32])>> {
            self.inner
                .restore_snapshot(snapshot_id, expected_prefix_hash)
        }

        fn park_snapshot(
            &mut self,
            snapshot_id: u64,
            forwarded_pos: u32,
            prefix_hash: [u8; 32],
            ram_budget_bytes: u64,
        ) -> anyhow::Result<crate::worker::SnapshotSaveOutcome> {
            self.inner
                .park_snapshot(snapshot_id, forwarded_pos, prefix_hash, ram_budget_bytes)
        }

        fn unpark_snapshot(
            &mut self,
            snapshot_id: u64,
            expected_prefix_hash: [u8; 32],
        ) -> anyhow::Result<Option<(u32, [u8; 32])>> {
            self.inner
                .unpark_snapshot(snapshot_id, expected_prefix_hash)
        }

        fn discard_snapshot(&mut self, snapshot_id: u64) -> anyhow::Result<u64> {
            self.inner.discard_snapshot(snapshot_id)
        }

        fn reset_session(&mut self, clear_snapshots: bool) -> anyhow::Result<()> {
            *self.resets.lock().unwrap() += 1;
            self.inner.reset_session(clear_snapshots)
        }
    }

    fn run_tail_output_eos_rollback_case(finalize_before_next_turn: bool) {
        let hidden_dim = 32u32;
        let sec0 = b"eos-rb-sec0-32-bytes!!!!!!!!!!!!".to_vec();
        let sec1 = b"eos-rb-sec1-32-bytes!!!!!!!!!!!!".to_vec();
        let sha0 = sha256(b"eos-rb-s0");
        let sha1 = sha256(b"eos-rb-s1");
        let manifest = ClusterManifest::from_body(ManifestBody {
            protocol_version: ACRD_VERSION,
            model_id: "eos-rb-test".into(),
            arch: "qwen35moe".into(),
            hidden_dim,
            hc_n: 1,
            wire_quant: WireDType::Q8_0,
            source_shard_digests: vec![hex_encode_32(&[0x55; 32])],
            auxiliary_digests: BTreeMap::new(),
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "w0".into(),
                    unit_id: "cpu0".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 4,
                    slice_sha256: hex_encode_32(&sha0),
                    owned_tap_layers: Vec::new(),
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "w1".into(),
                    unit_id: "gpu0".into(),
                    role: StageRole::Tail,
                    first_layer: 4,
                    end_layer: 8,
                    slice_sha256: hex_encode_32(&sha1),
                    owned_tap_layers: Vec::new(),
                    disk_spill: false,
                },
            ],
        })
        .unwrap();
        let mid = manifest.manifest_id;

        let s0_prefills = Arc::new(Mutex::new(Vec::new()));
        let s0_finalizes = Arc::new(Mutex::new(Vec::new()));
        let s0_resets = Arc::new(Mutex::new(0u32));
        let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a0 = l0.local_addr().unwrap();
        let sec0_srv = sec0.clone();
        let s0_pf_srv = Arc::clone(&s0_prefills);
        let s0_fin_srv = Arc::clone(&s0_finalizes);
        let s0_rst_srv = Arc::clone(&s0_resets);
        let t0 = thread::spawn(move || {
            let (sock, _) = l0.accept().unwrap();
            let cfg = StageWorkerConfig {
                stage_id: 0,
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 4,
                slice_sha256: sha0,
                manifest_id: mid,
                initial_plan_epoch: 1,
                hidden_dim,
                hc_n: 1,
                max_chunk: 16,
                max_window: 8,
                max_slots: 1,
                owned_tap_layers: Vec::new(),
            };
            let bounds = cfg.frame_bounds().unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host", "w0.s0", StageRole::Head);
            let mut replay = ReplayGuard::new(32);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec0_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            let backend = EosAuditBackend {
                inner: ReferenceStageBackend::new(0, 0, 4, hidden_dim as usize),
                prefills: s0_pf_srv,
                finalizes: s0_fin_srv,
                resets: s0_rst_srv,
            };
            let mut sess = StageWorkerSession::new(cfg, backend);
            sess.serve(&mut ch).unwrap();
        });

        let tail_finalizes = Arc::new(Mutex::new(Vec::new()));
        let tail_fin_srv = Arc::clone(&tail_finalizes);
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a1 = l1.local_addr().unwrap();
        let sec1_srv = sec1.clone();
        let t1 = thread::spawn(move || {
            let (sock, _) = l1.accept().unwrap();
            let bounds = FrameBounds::new(hidden_dim, 1, 16, 8, 4).unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host", "w1.s1", StageRole::Tail);
            let mut replay = ReplayGuard::new(32);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec1_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            let mut cur_pos = 0u32;
            while let Some((fh, pay)) = ch.recv_frame().unwrap() {
                match fh.op {
                    WireOp::HelloReady => {
                        let ready = ReadyAck {
                            stage_id: 1,
                            role: StageRole::Tail,
                            max_slots: 1,
                            first_layer: 4,
                            end_layer: 8,
                            slice_sha256: sha1,
                            manifest_id: mid,
                            plan_epoch: 1,
                            capabilities: CAP_STAGE_OUTPUT_STEP
                                | CAP_OUTPUT_HEAD
                                | CAP_TOKENIZER
                                | CAP_NATIVE_DRAFT
                                | CAP_NO_HIDDEN_OUT,
                            hidden_dim,
                            hc_n: 1,
                            max_chunk: 16,
                            max_window: 8,
                            owned_tap_layers: Vec::new(),
                        };
                        ch.send_frame(WireOp::HelloReady, 0, &ready.encode().unwrap()).unwrap();
                    }
                    WireOp::PrefillChunk => {
                        let req = PrefillChunkReq::decode(pay, fh.flags, hidden_dim).unwrap();
                        assert_eq!(req.hdr.position, cur_pos, "Tail PrefillChunk pos mismatch");
                        cur_pos += req.n_tokens;
                        let rsp = ActivationRsp {
                            hdr: OpHeader::new(
                                1,
                                req.hdr.req_id,
                                req.hdr.op_seq,
                                cur_pos,
                                0,
                                WireDType::None,
                                OP_FLAG_NO_HIDDEN_OUT,
                            ),
                            out_rows: 0,
                            row_width: hidden_dim,
                            hidden_encoded: Vec::new(),
                            taps: Vec::new(),
                            aux: Vec::new(),
                        };
                        ch.send_frame(WireOp::PrefillChunk, rsp.wire_flags(), &rsp.encode(hidden_dim).unwrap()).unwrap();
                    }
                    WireOp::StageOutputStep => {
                        let req = StageOutputStepReq::decode(pay, fh.flags, hidden_dim).unwrap();
                        assert_eq!(req.hdr.position, cur_pos, "Tail StageOutputStep pos mismatch");
                        assert_eq!(req.rollback_tokens, 0);
                        let (acc, rb, emitted, next_win) = if req.hdr.prefill_final() {
                            cur_pos += req.n_tokens;
                            let tok = if cur_pos == 4 { 50 } else { 91 };
                            (
                                0,
                                0,
                                vec![LeaderDraftTokenOut {
                                    token_id: tok,
                                    is_eos: false,
                                    is_stop: false,
                                    piece_bytes: b"A".to_vec(),
                                    logprobs: Vec::new(),
                                }],
                                vec![tok, 51, 52, 53],
                            )
                        } else {
                            // Keep 2 of 4 tokens (accepted_count=1, bonus=EOS), leaving 2 unaccepted drafts.
                            cur_pos += 2;
                            (
                                1,
                                req.n_tokens - 2,
                                vec![
                                    LeaderDraftTokenOut {
                                        token_id: 50,
                                        is_eos: false,
                                        is_stop: false,
                                        piece_bytes: b"B".to_vec(),
                                        logprobs: Vec::new(),
                                    },
                                    LeaderDraftTokenOut {
                                        token_id: 2,
                                        is_eos: true,
                                        is_stop: false,
                                        piece_bytes: Vec::new(),
                                        logprobs: Vec::new(),
                                    },
                                ],
                                Vec::new(),
                            )
                        };
                        let rsp = StageOutputStepRsp {
                            hdr: OpHeader::control(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0),
                            accepted_count: acc,
                            emitted,
                            next_window_tokens: next_win,
                            upstream_rollback_tokens: rb,
                            aux_out: Vec::new(),
                        };
                        ch.send_frame(WireOp::StageOutputStep, rsp.wire_flags(), &rsp.encode().unwrap()).unwrap();
                    }
                    WireOp::FinalizeTurn => {
                        let req = FinalizeTurnReq::decode_with_flags(pay, fh.flags).unwrap();
                        let flushed = req.flush_pending_token != NO_PENDING_TOKEN;
                        assert_eq!(req.hdr.position, cur_pos, "Tail FinalizeTurn pos mismatch");
                        tail_fin_srv.lock().unwrap().push((req.hdr.position, flushed));
                        let rsp = FinalizeTurnRsp {
                            hdr: OpHeader::new(1, req.hdr.req_id, req.hdr.op_seq, cur_pos, 0, WireDType::None, 0),
                            flushed: false,
                            row_width: hidden_dim,
                            flushed_hidden_encoded: Vec::new(),
                        };
                        ch.send_frame(WireOp::FinalizeTurn, rsp.wire_flags(), &rsp.encode().unwrap()).unwrap();
                    }
                    WireOp::ResetSession => {
                        let req = accord_wire::ResetSessionReq::decode(pay).unwrap();
                        cur_pos = 0;
                        let rsp = accord_wire::ResetSessionRsp {
                            hdr: OpHeader::control(1, req.hdr.req_id, req.hdr.op_seq, 0, req.hdr.slot_id),
                            cleared_snapshots: false,
                            quarantine_lifted: true,
                        };
                        ch.send_frame(WireOp::ResetSession, 0, &rsp.encode().unwrap()).unwrap();
                    }
                    WireOp::Shutdown => {
                        let req = ShutdownReq::decode(pay).unwrap();
                        let rsp = ShutdownRsp { hdr: req.hdr };
                        ch.send_frame(WireOp::Shutdown, 0, &rsp.encode().unwrap()).unwrap();
                        break;
                    }
                    other => panic!("unexpected op {other:?} on TailOutput EOS mock"),
                }
            }
        });

        let targets = vec![
            StageConnectTarget::tcp(0, "w0", "w0.s0", StageRole::Head, a0, sec0),
            StageConnectTarget::tcp(1, "w1", "w1.s1", StageRole::Tail, a1, sec1),
        ];
        let mut coord = ClusterCoordinator::connect(
            "host",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            16,
            8,
            Duration::from_secs(5),
        )
        .unwrap();
        let params = LeaderSampleParams::default();
        let pf = coord
            .prefill_tail_output_for_owner("alice", &[1, 2, 3, 4], WireDType::Q8_0, &[], &params, 3, &[])
            .unwrap();
        let st = coord
            .step_tail_output(&pf.next_window_tokens, WireDType::Q8_0, &[], &params, 3, &[])
            .unwrap();
        assert!(st.next_window_tokens.is_empty());
        assert_eq!(st.upstream_rollback_tokens, 2);
        assert_eq!(coord.forwarded_pos(), 6);
        assert_eq!(coord.slot().pending_token, None);
        assert_eq!(coord.slot().uncommitted_spec_tail, 2);
        assert!(coord.slot().tail_stage_rolled_back);

        if finalize_before_next_turn {
            let (fin_pos, _) = coord.finalize_turn_with_leader_embed(WireDType::Q8_0, None).unwrap();
            assert_eq!(fin_pos, 6);
            assert_eq!(coord.slot().uncommitted_spec_tail, 0);
            assert!(!coord.slot().tail_stage_rolled_back);
        }

        // Start next turn extending the committed prefix [1, 2, 3, 4, 50, 51].
        let _pf2 = coord
            .prefill_tail_output_for_owner(
                "alice",
                &[1, 2, 3, 4, 50, 51, 90],
                WireDType::Q8_0,
                &[],
                &params,
                3,
                &[],
            )
            .unwrap();
        assert!(!coord.is_tainted());
        assert_eq!(coord.forwarded_pos(), 7);

        coord.shutdown_all();
        t0.join().unwrap();
        t1.join().unwrap();

        if finalize_before_next_turn {
            // Stage 0 rolled back from pos 8 -> 6 via FinalizeTurn(NO_PENDING_TOKEN), then reused live prefix.
            assert_eq!(*s0_finalizes.lock().unwrap(), vec![(6, false)]);
            assert_eq!(*tail_finalizes.lock().unwrap(), vec![(6, false)]);
            assert_eq!(*s0_resets.lock().unwrap(), 0);
            assert_eq!(*s0_prefills.lock().unwrap(), vec![(0, 4), (6, 1)]);
        } else {
            // Skipping FinalizeTurn leaves uncommitted_spec_tail > 0, blocking live reuse and resetting Stage 0.
            assert!(s0_finalizes.lock().unwrap().is_empty());
            assert_eq!(*s0_resets.lock().unwrap(), 1);
            assert_eq!(*s0_prefills.lock().unwrap(), vec![(0, 4), (0, 7)]);
        }
    }

    #[test]
    fn tail_output_eos_stop_rolls_back_upstream_on_finalize_and_resets_without_finalize() {
        run_tail_output_eos_rollback_case(true);
        run_tail_output_eos_rollback_case(false);
    }
}
