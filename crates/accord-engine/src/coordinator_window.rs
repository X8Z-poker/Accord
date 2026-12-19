//! `ClusterCoordinator` speculative verification window (`ForwardWindow`) and
//! turn-finalization (`FinalizeTurn`) execution with zero intermediate Host `F32` re-quantization.
//!
//! Inputs: draft token windows, `Stage0Input`, quant, tap descriptors, aux blocks, and park specs.
//! Outputs: `SpeculativeWindowOutcome` or finalized `(forwarded_pos, parked_snapshot_id)`.
//! Invariants: taints the coordinator epoch on any post-mutation failure or cancellation.

use crate::coordinator::{ClusterCoordinator, SpeculativeWindowOutcome, Stage0Input};
use crate::slot_state::slice_encoded_row;
use crate::stage_client::{ControlReply, correlate_op_header, decode_taps};
use accord_wire::{
    ActivationQuant, AuxBlock, AuxKind, FinalizeTurnReq, FinalizeTurnRsp, ForwardWindowReq,
    NO_PENDING_TOKEN, OP_FLAG_FLUSHED, TapDescriptor, WireDType, WireOp, compute_row_width,
    decode_rows, encode_forward_window_req_from_slices_into, encode_rows,
};
use anyhow::{Context, bail, ensure};

impl ClusterCoordinator {
    /// Execute one speculative verification window across all stages.
    pub fn run_speculative_window<E, V>(
        &mut self,
        draft_tokens: &[u32],
        mut embed_fn: E,
        quant: ActivationQuant,
        requested_taps: &[TapDescriptor],
        verify_fn: V,
    ) -> anyhow::Result<SpeculativeWindowOutcome>
    where
        E: FnMut(&[u32], usize) -> Vec<f32>,
        V: FnOnce(&[u32], &[f32], &[(TapDescriptor, Vec<f32>)]) -> (usize, Option<u32>),
    {
        self.run_speculative_window_with_aux(
            draft_tokens,
            &mut embed_fn,
            quant,
            requested_taps,
            &[],
            verify_fn,
        )
    }

    /// Execute one speculative verification window with optional `AuxBlock` sidebands.
    pub fn run_speculative_window_with_aux<E, V>(
        &mut self,
        draft_tokens: &[u32],
        mut embed_fn: E,
        quant: ActivationQuant,
        requested_taps: &[TapDescriptor],
        aux_in: &[AuxBlock],
        verify_fn: V,
    ) -> anyhow::Result<SpeculativeWindowOutcome>
    where
        E: FnMut(&[u32], usize) -> Vec<f32>,
        V: FnOnce(&[u32], &[f32], &[(TapDescriptor, Vec<f32>)]) -> (usize, Option<u32>),
    {
        self.run_window_inner(
            draft_tokens,
            Stage0Input::HostEmbed(&mut embed_fn),
            quant,
            requested_taps,
            aux_in,
            verify_fn,
        )
    }

    pub(crate) fn run_window_inner<E, V>(
        &mut self,
        draft_tokens: &[u32],
        mut stage0_in: Stage0Input<'_, E>,
        quant: WireDType,
        requested_taps: &[TapDescriptor],
        aux_in: &[AuxBlock],
        verify_fn: V,
    ) -> anyhow::Result<SpeculativeWindowOutcome>
    where
        E: FnMut(&[u32], usize) -> Vec<f32>,
        V: FnOnce(&[u32], &[f32], &[(TapDescriptor, Vec<f32>)]) -> (usize, Option<u32>),
    {
        self.ensure_healthy()?;
        self.check_quant(quant)?;
        self.validate_requested_taps_against_manifest(requested_taps)?;
        ensure!(
            draft_tokens.iter().all(|&t| t != NO_PENDING_TOKEN),
            "reserved NO_PENDING_TOKEN (u32::MAX) forbidden in draft_tokens"
        );

        let mut window_tokens = Vec::with_capacity(draft_tokens.len() + 1);
        if let Some(pending) = self.slot().pending_token {
            window_tokens.push(pending);
        }
        window_tokens.extend_from_slice(draft_tokens);
        ensure!(
            !window_tokens.is_empty() && window_tokens.len() <= self.max_window as usize,
            "speculative window len {} out of bounds 1..={}",
            window_tokens.len(),
            self.max_window
        );

        let row_width = compute_row_width(self.manifest.body.hidden_dim, self.manifest.body.hc_n)?;
        let row_width_u32 = u32::try_from(row_width).context("row_width exceeds u32::MAX")?;
        let n_tokens = u32::try_from(window_tokens.len()).context("window len overflow")?;
        let window_start_pos = self.slot().forwarded_pos;
        let expected_end_pos = window_start_pos
            .checked_add(n_tokens)
            .context("ForwardWindow pos overflow")?;
        let rollback_tokens = self.slot().uncommitted_spec_tail;
        let hidden_dim = self.manifest.body.hidden_dim;

        let mut cur_hidden_opt: Option<Vec<u8>> = match &mut stage0_in {
            Stage0Input::HostEmbed(embed_fn) => {
                let h = embed_fn(&window_tokens, row_width);
                let mut enc = Vec::new();
                encode_rows(quant, &h, n_tokens as usize, row_width, &mut enc)?;
                Some(enc)
            }
            Stage0Input::HeadInPlace => None,
        };
        let mut cur_aux = aux_in.to_vec();
        let mut collected_tap_blocks = Vec::new();
        let mut mutated = false;

        let res = (|| -> anyhow::Result<(
            Vec<f32>,
            Vec<u8>,
            Vec<(TapDescriptor, Vec<f32>)>,
            usize,
            Option<u32>,
        )> {
            for stage_idx in 0..self.stages.len() {
                ensure!(!self.cancel_token.is_cancelled(), "window cancelled mid-flight");
                let req_dtype = if stage_idx == 0 && cur_hidden_opt.is_none() {
                    WireDType::None
                } else {
                    quant
                };
                let hdr = self.next_op_header_at(window_start_pos, req_dtype, 0)?;
                let mut stage_taps = self.stages[stage_idx].filter_owned_taps(requested_taps);
                for st_tap in &mut stage_taps {
                    st_tap.n_rows = n_tokens;
                }
                let req_hidden = cur_hidden_opt.take().unwrap_or_default();
                let req_flags = ForwardWindowReq::wire_flags_for(
                    req_dtype,
                    rollback_tokens,
                    !window_tokens.is_empty(),
                    !cur_aux.is_empty(),
                );
                mutated = true;
                let rsp = self.stages[stage_idx].exchange_activation_with(
                    WireOp::ForwardWindow,
                    req_flags,
                    quant.flag_bits(),
                    &hdr,
                    n_tokens,
                    n_tokens,
                    row_width_u32,
                    hidden_dim,
                    expected_end_pos,
                    &stage_taps,
                    quant,
                    |buf| {
                        encode_forward_window_req_from_slices_into(
                            &hdr,
                            rollback_tokens,
                            n_tokens,
                            row_width_u32,
                            &stage_taps,
                            &window_tokens,
                            &req_hidden,
                            &cur_aux,
                            hidden_dim,
                            buf,
                        )
                    },
                )?;
                if rsp.aux.iter().any(|b| b.kind == AuxKind::Ple) {
                    self.slot_mut().saw_ple_sideband = true;
                }
                cur_hidden_opt = Some(rsp.hidden_encoded);
                cur_aux = rsp.aux;
                collected_tap_blocks.extend(rsp.taps);
            }
            let tail_hidden_encoded = cur_hidden_opt.unwrap_or_default();
            let mut tail_hidden = vec![0.0f32; (n_tokens as usize) * row_width];
            decode_rows(
                quant,
                &tail_hidden_encoded,
                n_tokens as usize,
                row_width,
                &mut tail_hidden,
            )?;
            let mut collected_taps = Vec::with_capacity(collected_tap_blocks.len());
            decode_taps(&collected_tap_blocks, &mut collected_taps)?;

            let (accepted_n, correction) = verify_fn(&window_tokens, &tail_hidden, &collected_taps);
            ensure!(
                accepted_n <= window_tokens.len(),
                "verify_fn accepted > window len"
            );
            ensure!(
                correction != Some(NO_PENDING_TOKEN),
                "verify_fn returned reserved NO_PENDING_TOKEN (u32::MAX)"
            );
            Ok((
                tail_hidden,
                tail_hidden_encoded,
                collected_taps,
                accepted_n,
                correction,
            ))
        })();

        let (tail_hidden, tail_hidden_encoded, collected_taps, accepted_n, correction) =
            self.finish_mutated(res, mutated)?;

        let accepted_tokens = window_tokens[..accepted_n].to_vec();
        if accepted_n > 0 {
            let row_enc = slice_encoded_row(
                &tail_hidden_encoded,
                window_tokens.len(),
                accepted_n - 1,
                row_width,
                quant,
            )?;
            let off = (accepted_n - 1) * row_width;
            let slot = self.slot_mut();
            slot.last_tail_hidden = Some((tail_hidden[off..off + row_width].to_vec(), 1));
            slot.last_tail_hidden_encoded = Some((row_enc, quant));
        }
        let slot = self.slot_mut();
        slot.committed_tokens.extend_from_slice(&accepted_tokens);
        slot.forwarded_pos = window_start_pos + (accepted_n as u32);
        slot.uncommitted_spec_tail = (window_tokens.len() - accepted_n) as u32;
        slot.tail_stage_rolled_back = false;
        slot.pending_token = correction;
        let committed_pos = slot.forwarded_pos;
        let pending_out = slot.pending_token;
        let tail_out = slot.uncommitted_spec_tail;

        Ok(SpeculativeWindowOutcome {
            forwarded_tokens: window_tokens,
            accepted_tokens,
            committed_forwarded_pos: committed_pos,
            pending_token: pending_out,
            uncommitted_spec_tail: tail_out,
            tail_hidden,
            tail_hidden_encoded,
            tail_hidden_dtype: quant,
            collected_taps,
            collected_tap_blocks,
            aux_out: cur_aux,
        })
    }

    /// Flush `pending_token` (chaining stage `i`'s output row into stage `i+1` opaquely) and trim
    /// uncommitted speculative tail across ALL stages.
    pub fn finalize_turn<E>(
        &mut self,
        mut embed_fn: E,
        quant: ActivationQuant,
        park_spec: Option<(&str, &[u32], u64)>,
    ) -> anyhow::Result<(u32, Option<u64>)>
    where
        E: FnMut(&[u32], usize) -> Vec<f32>,
    {
        self.finalize_turn_inner(Stage0Input::HostEmbed(&mut embed_fn), quant, park_spec)
    }

    pub(crate) fn finalize_turn_inner<E>(
        &mut self,
        mut stage0_in: Stage0Input<'_, E>,
        quant: WireDType,
        park_spec: Option<(&str, &[u32], u64)>,
    ) -> anyhow::Result<(u32, Option<u64>)>
    where
        E: FnMut(&[u32], usize) -> Vec<f32>,
    {
        self.ensure_healthy()?;
        self.check_quant(quant)?;
        let row_width = compute_row_width(self.manifest.body.hidden_dim, self.manifest.body.hc_n)?;
        let row_width_u32 = u32::try_from(row_width).context("row_width exceeds u32::MAX")?;
        let pending = self.slot().pending_token;
        let expected_final_pos = self
            .slot()
            .forwarded_pos
            .checked_add(u32::from(pending.is_some()))
            .context("FinalizeTurn pos overflow")?;

        if let Some((owner_id, full_turn_ids, _)) = park_spec {
            ensure!(
                self.slot().active_owner_id.as_deref() == Some(owner_id),
                "park owner_id {owner_id:?} does not match active request owner {:?}",
                self.slot().active_owner_id
            );
            let mut expected_history = self.slot().committed_tokens.clone();
            if let Some(tok) = pending {
                expected_history.push(tok);
            }
            ensure!(
                full_turn_ids == expected_history.as_slice(),
                "park full_turn_ids does not match live committed token history"
            );
        }

        let topo = self.detect_output_topology().ok();
        let is_head_output = topo == Some(crate::tail_output::OutputTopology::HeadOutput);
        let tail_rolled_back = topo == Some(crate::tail_output::OutputTopology::TailOutput)
            && self.slot().tail_stage_rolled_back;
        let tail_sideband_flush = tail_rolled_back
            && (self.slot().saw_ple_sideband || self.tail_output_has_upstream_taps());
        let pending = if !is_head_output && !tail_rolled_back && self.slot().saw_ple_sideband && pending.is_some() {
            let reborrowed = match &mut stage0_in {
                Stage0Input::HostEmbed(f) => Stage0Input::HostEmbed(*f),
                Stage0Input::HeadInPlace => Stage0Input::HeadInPlace,
            };
            let _ = self.run_window_inner(&[], reborrowed, quant, &[], &[], |_, _, _| (1, None))?;
            None
        } else {
            pending
        };

        let start_pos = self.slot().forwarded_pos;
        let mut cur_encoded_opt: Option<Vec<u8>> = match (is_head_output || tail_sideband_flush, pending, &mut stage0_in) {
            (false, Some(tok), Stage0Input::HostEmbed(embed_fn)) => {
                let row = embed_fn(&[tok], row_width);
                let mut enc = Vec::new();
                encode_rows(quant, &row, 1, row_width, &mut enc)?;
                Some(enc)
            }
            _ => None,
        };

        let need_tail_hidden = park_spec.is_some_and(|(_, _, ram_budget)| ram_budget > 0);
        let mut mutated = false;
        let flush_res = (|| -> anyhow::Result<Option<Vec<u8>>> {
            let (already_flushed, pre_flushed) = match (is_head_output, tail_sideband_flush, pending) {
                (true, _, Some(tok)) => (true, self.flush_pending_head_output(
                    tok, &mut stage0_in, quant, start_pos, expected_final_pos,
                    row_width, row_width_u32, need_tail_hidden, &mut mutated,
                )?),
                (false, true, Some(tok)) => (true, self.flush_pending_tail_output(
                    tok, &mut stage0_in, quant, start_pos, expected_final_pos,
                    row_width, row_width_u32, &mut mutated,
                )?),
                _ => (false, None),
            };
            let fin_pos = if already_flushed { expected_final_pos } else { start_pos };
            let fin_pending = if already_flushed { None } else { pending };
            if fin_pending.is_none() && self.stages.len() > 1 {
                ensure!(!self.cancel_token.is_cancelled(), "FinalizeTurn cancelled");
                let mut reqs = Vec::with_capacity(self.stages.len());
                for _ in 0..self.stages.len() {
                    let hdr = self.next_op_header_at(fin_pos, WireDType::None, 0)?;
                    let req = FinalizeTurnReq::no_flush(hdr, row_width_u32);
                    let req_flags = req.wire_flags();
                    let payload = req.encode()?;
                    reqs.push((req, req_flags, payload));
                }
                mutated = true;
                let results: Vec<anyhow::Result<()>> = std::thread::scope(|sc| {
                    let handles: Vec<_> = self
                        .stages
                        .iter_mut()
                        .zip(reqs)
                        .map(|(stage, (req, req_flags, payload))| {
                            sc.spawn(move || -> anyhow::Result<()> {
                                let ControlReply::Ok(rsp_bytes) = stage.send_and_recv_control(
                                    WireOp::FinalizeTurn,
                                    req_flags,
                                    0,
                                    &req.hdr,
                                    &payload,
                                )?
                                else {
                                    bail!("unexpected SnapshotMissing on FinalizeTurn");
                                };
                                let rsp = FinalizeTurnRsp::decode_with_flags(&rsp_bytes, 0)?;
                                correlate_op_header(&rsp.hdr, &req.hdr, expected_final_pos)?;
                                ensure!(
                                    rsp.row_width == row_width_u32,
                                    "FinalizeTurn rsp.row_width {} != expected {row_width_u32}",
                                    rsp.row_width
                                );
                                ensure!(
                                    !rsp.flushed,
                                    "FinalizeTurn rsp.flushed true != expected false"
                                );
                                Ok(())
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join().unwrap_or_else(|_| {
                                Err(anyhow::anyhow!("FinalizeTurn worker panicked"))
                            })
                        })
                        .collect()
                });
                for r in results { r?; }
                return Ok(pre_flushed);
            }
            for stage_idx in 0..self.stages.len() {
                ensure!(!self.cancel_token.is_cancelled(), "FinalizeTurn cancelled");
                let (req, expected_rsp_flags) = if let Some(tok) = fin_pending {
                    if stage_idx == 0 && cur_encoded_opt.is_none() {
                        let hdr = self.next_op_header_at(fin_pos, WireDType::None, OP_FLAG_FLUSHED)?;
                        (FinalizeTurnReq::flush(hdr, tok, row_width_u32, Vec::new()), quant.flag_bits())
                    } else {
                        let hdr = self.next_op_header_at(fin_pos, quant, OP_FLAG_FLUSHED)?;
                        let enc = cur_encoded_opt.take().unwrap_or_default();
                        (FinalizeTurnReq::flush(hdr, tok, row_width_u32, enc), quant.flag_bits())
                    }
                } else {
                    let hdr = self.next_op_header_at(fin_pos, WireDType::None, 0)?;
                    (FinalizeTurnReq::no_flush(hdr, row_width_u32), 0)
                };
                let req_flags = req.wire_flags();
                let payload = req.encode()?;
                mutated = true;
                let ControlReply::Ok(rsp_bytes) = self.stages[stage_idx].send_and_recv_control(
                    WireOp::FinalizeTurn, req_flags, expected_rsp_flags, &req.hdr, &payload,
                )? else { bail!("unexpected SnapshotMissing on FinalizeTurn"); };
                let rsp = FinalizeTurnRsp::decode_with_flags(&rsp_bytes, expected_rsp_flags)?;
                correlate_op_header(&rsp.hdr, &req.hdr, expected_final_pos)?;
                ensure!(
                    rsp.row_width == row_width_u32,
                    "FinalizeTurn rsp.row_width {} != expected {row_width_u32}", rsp.row_width
                );
                ensure!(
                    rsp.flushed == fin_pending.is_some(),
                    "FinalizeTurn rsp.flushed {} != expected {}", rsp.flushed, fin_pending.is_some()
                );
                if fin_pending.is_some() {
                    ensure!(
                        rsp.hdr.dtype == quant,
                        "FinalizeTurn rsp.hdr.dtype {:?} != expected {quant:?}", rsp.hdr.dtype
                    );
                    cur_encoded_opt = Some(rsp.flushed_hidden_encoded);
                }
            }
            if fin_pending.is_some() {
                Ok(Some(cur_encoded_opt.unwrap_or_default()))
            } else {
                Ok(pre_flushed)
            }
        })();

        let flushed_enc = self.finish_mutated(flush_res, mutated)?;

        let slot = self.slot_mut();
        if let Some(tok) = pending {
            slot.committed_tokens.push(tok);
        }
        if let Some(enc) = flushed_enc {
            slot.set_tail_hidden_encoded(enc, quant);
        }
        slot.forwarded_pos = expected_final_pos;
        slot.pending_token = None;
        slot.uncommitted_spec_tail = 0;
        slot.tail_stage_rolled_back = false;

        let parked_id = if let Some((owner_id, full_turn_ids, ram_budget)) = park_spec {
            if ram_budget > 0 {
                let term = self.last_tail_hidden_row().map(|h| (h.to_vec(), 1));
                self.try_save_all_stages(
                    owner_id,
                    full_turn_ids,
                    expected_final_pos,
                    ram_budget,
                    true,
                    term,
                )?
            } else {
                None
            }
        } else {
            None
        };
        Ok((expected_final_pos, parked_id))
    }
}
