//! Sequential per-chunk `HeadOutput` prefill and last-stage sub-chunk execution helpers.
//!
//! Inputs: connected stages (`Stage 0` owns `CAP_STAGE_OUTPUT_STEP`), `OpSeqAllocator`,
//! macro-chunk slices, remote tap descriptors, aux blocks, and optional `TailOutputFinalStep`.
//! Outputs: `TailOutputPipelineOut` containing the final `StageOutputStepRsp` from `Stage 0`.
//! Invariants: `Stage 0` never exports wire taps (`requested_taps = []`), and sequential fallback
//! handles single-chunk (`chunks.len() == 1`) or `ACCORD_PREFILL_PIPELINE=0` execution.

use super::sideband::{concat_aux_blocks, concat_tap_blocks, slice_per_token_aux};
use super::tail_subchunk::run_tail_upstream_stage_subchunked;
use super::tail_wire::{
    TailOutputFinalStep, TailOutputPipelineOut, send_final_stage_output_step,
};
use super::{OpSeqAllocator, PrefillOutMode};
use crate::leader_client::LeaderSampleParams;
use crate::stage_client::{CancellationToken, ConnectedStage};
use accord_wire::{
    AuxBlock, AuxKind, CAP_NATIVE_DRAFT, CAP_NO_HIDDEN_OUT, OP_FLAG_NO_HIDDEN_OUT,
    OP_FLAG_PREFILL_FINAL, OP_FLAG_TAIL_REDUCE, OpHeader, PrefillChunkReq, TapBlock,
    TapDescriptor, WireDType, WireOp, encode_prefill_chunk_req_from_slices_into,
};
use anyhow::{Context, ensure};

#[allow(clippy::too_many_arguments)]
fn send_head_last_prefill_subchunk(
    stage: &mut ConnectedStage,
    hdr: OpHeader,
    n_tokens: u32,
    expected_end: u32,
    row_width_u32: u32,
    hidden_dim: u32,
    quant: WireDType,
    requested_taps: &[TapDescriptor],
    hidden_encoded: &[u8],
    aux: &[AuxBlock],
    tail_reduce: bool,
) -> anyhow::Result<(Vec<u8>, Vec<AuxBlock>, Vec<TapBlock>, bool)> {
    let mut stage_taps = stage.filter_owned_taps(requested_taps);
    for st_tap in &mut stage_taps {
        st_tap.n_rows = n_tokens;
    }
    let req_flags = PrefillChunkReq::wire_flags_for(hdr.dtype, false, !aux.is_empty());
    let expected_rows = if hdr.no_hidden_out() {
        0
    } else if tail_reduce {
        1
    } else {
        n_tokens
    };
    let rsp = stage.exchange_activation_with(
        WireOp::PrefillChunk,
        req_flags,
        quant.flag_bits(),
        &hdr,
        expected_rows,
        n_tokens,
        row_width_u32,
        hidden_dim,
        expected_end,
        &stage_taps,
        quant,
        |buf| {
            encode_prefill_chunk_req_from_slices_into(
                &hdr,
                n_tokens,
                row_width_u32,
                &stage_taps,
                &[],
                hidden_encoded,
                aux,
                hidden_dim,
                buf,
            )
        },
    )?;
    let saw_ple = rsp.aux.iter().any(|b| b.kind == AuxKind::Ple);
    Ok((rsp.hidden_encoded, rsp.aux, rsp.taps, saw_ple))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_head_output_last_stage_subchunked(
    stage: &mut ConnectedStage,
    sub_headers: &[(OpHeader, bool)],
    out_mode: PrefillOutMode,
    cancel: &CancellationToken,
    block_len: usize,
    in_hidden_encoded: Vec<u8>,
    in_aux: Vec<AuxBlock>,
    row_width_u32: u32,
    hidden_dim: u32,
    quant: WireDType,
    requested_taps: &[TapDescriptor],
) -> anyhow::Result<(Vec<u8>, Vec<AuxBlock>, Vec<TapBlock>, bool)> {
    ensure!(!sub_headers.is_empty(), "last-stage sub_headers must not be empty");
    let discard = matches!(out_mode, PrefillOutMode::Discard { .. });
    let tail_reduce_final = matches!(out_mode, PrefillOutMode::TailReduce { .. });
    if sub_headers.len() == 1 {
        let (hdr, sub_tr) = sub_headers[0];
        let n_tok = u32::try_from(block_len).context("chunk len overflow")?;
        let next_pos = hdr.position.checked_add(n_tok).context("prefill pos overflow")?;
        let (h_enc, aux, taps, saw_ple) = send_head_last_prefill_subchunk(
            stage,
            hdr,
            n_tok,
            next_pos,
            row_width_u32,
            hidden_dim,
            quant,
            requested_taps,
            &in_hidden_encoded,
            &in_aux,
            sub_tr,
        )?;
        return Ok((if discard { Vec::new() } else { h_enc }, aux, taps, saw_ple));
    }

    let c_s = (stage.ready.max_chunk as usize).max(1);
    let row_bytes = quant.encoded_matrix_bytes(1, row_width_u32 as usize)?;
    let expected_in = row_bytes
        .checked_mul(block_len)
        .context("HeadOutput last-stage hidden len overflow")?;
    ensure!(
        in_hidden_encoded.len() == expected_in,
        "stage {} macro-block hidden byte len {} != expected {expected_in}",
        stage.spec.stage_id,
        in_hidden_encoded.len()
    );

    let mut accum_hidden = if discard {
        Vec::new()
    } else if tail_reduce_final {
        Vec::with_capacity(row_bytes)
    } else {
        Vec::with_capacity(expected_in)
    };
    let mut accum_aux = Vec::new();
    let mut accum_taps = Vec::new();
    let mut saw_any_ple = false;

    for (sub_idx, &(hdr, sub_tr)) in sub_headers.iter().enumerate() {
        ensure!(!cancel.is_cancelled(), "prefill cancelled mid-chunk");
        let off = sub_idx * c_s;
        let sub_len = (block_len - off).min(c_s);
        let sub_nt = u32::try_from(sub_len).context("sub-chunk len overflow")?;
        let sub_end = hdr.position.checked_add(sub_nt).context("sub-chunk pos overflow")?;
        let sub_hidden = &in_hidden_encoded[off * row_bytes..(off + sub_len) * row_bytes];
        let sub_aux = slice_per_token_aux(&in_aux, off, sub_len, block_len)?;
        let (h_enc, aux, taps, saw_ple) = send_head_last_prefill_subchunk(
            stage,
            hdr,
            sub_nt,
            sub_end,
            row_width_u32,
            hidden_dim,
            quant,
            requested_taps,
            sub_hidden,
            &sub_aux,
            sub_tr,
        )?;
        let is_last_sub = sub_idx + 1 == sub_headers.len();
        if !discard {
            if tail_reduce_final {
                if is_last_sub {
                    accum_hidden = h_enc;
                }
            } else {
                accum_hidden.extend_from_slice(&h_enc);
            }
        }
        concat_tap_blocks(&mut accum_taps, taps)?;
        concat_aux_blocks(&mut accum_aux, aux)?;
        saw_any_ple |= saw_ple;
    }
    Ok((accum_hidden, accum_aux, accum_taps, saw_any_ple))
}

/// Sequential per-chunk `HeadOutput` prefill execution.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sequential_head_output_prefill(
    stages: &mut [ConnectedStage],
    alloc: &mut OpSeqAllocator<'_>,
    cancel: &CancellationToken,
    tokens: &[u32],
    chunks: &[&[u32]],
    start_pos: u32,
    row_width_u32: u32,
    hidden_dim: u32,
    max_window: u32,
    quant: WireDType,
    requested_taps: &[TapDescriptor],
    aux_in: &[AuxBlock],
    aux_sliceable: bool,
    final_step: Option<TailOutputFinalStep<'_>>,
) -> (anyhow::Result<TailOutputPipelineOut>, bool) {
    let n_stages = stages.len();
    debug_assert!(n_stages >= 2);
    let last_idx = n_stages - 1;
    let head_has_native_draft = (stages[0].ready.capabilities & CAP_NATIVE_DRAFT) != 0;
    let has_remote_taps = head_has_native_draft
        && stages[1..]
            .iter()
            .any(|s| !s.filter_owned_taps(requested_taps).is_empty());
    let remote_taps_arg: &[TapDescriptor] = if has_remote_taps { requested_taps } else { &[] };
    let last_no_hidden = (stages[last_idx].ready.capabilities & CAP_NO_HIDDEN_OUT) != 0;
    let default_params = LeaderSampleParams::default();

    let mut pos = start_pos;
    let mut macro_off = 0usize;
    let mut final_rsp = None;
    let mut saw_any_ple = false;
    let mut mutated = false;

    let res = (|| -> anyhow::Result<TailOutputPipelineOut> {
        for (ci, chunk) in chunks.iter().enumerate() {
            ensure!(!cancel.is_cancelled(), "prefill cancelled mid-chunk");
            let is_last_chunk = ci + 1 == chunks.len();
            let n_tok = u32::try_from(chunk.len()).context("chunk len overflow")?;
            let expected_end = pos.checked_add(n_tok).context("prefill pos overflow")?;
            let chunk_aux = if !aux_in.is_empty() && aux_sliceable {
                slice_per_token_aux(aux_in, macro_off, chunk.len(), tokens.len())?
            } else if is_last_chunk && final_step.is_some() {
                aux_in.to_vec()
            } else {
                Vec::new()
            };

            let s0_plans =
                alloc.allocate_tail_output_upstream_headers(0, pos, chunk.len(), WireDType::None)?;
            mutated = true;
            let (mut cur_hidden, mut cur_aux, _, ple0) = run_tail_upstream_stage_subchunked(
                &mut stages[0],
                &s0_plans,
                cancel,
                chunk,
                true,
                None,
                chunk_aux,
                row_width_u32,
                hidden_dim,
                quant,
                &[],
            )?;
            saw_any_ple |= ple0;

            let mut collected_taps = Vec::<TapBlock>::new();
            for (offset, stage) in stages[1..last_idx].iter_mut().enumerate() {
                let si = offset + 1;
                let plans =
                    alloc.allocate_tail_output_upstream_headers(si, pos, chunk.len(), quant)?;
                let (h_enc, aux_out, taps_out, ple) = run_tail_upstream_stage_subchunked(
                    stage,
                    &plans,
                    cancel,
                    chunk,
                    false,
                    Some(cur_hidden),
                    cur_aux,
                    row_width_u32,
                    hidden_dim,
                    quant,
                    remote_taps_arg,
                )?;
                saw_any_ple |= ple;
                collected_taps.extend(taps_out);
                cur_hidden = h_enc;
                cur_aux = aux_out;
            }

            let is_final_sample = is_last_chunk && final_step.is_some();
            let use_tail_reduce = !head_has_native_draft || has_remote_taps;
            let last_mode = if !use_tail_reduce {
                PrefillOutMode::Full
            } else if is_final_sample {
                PrefillOutMode::TailReduce {
                    no_hidden_cap: last_no_hidden,
                }
            } else {
                PrefillOutMode::Discard {
                    no_hidden_cap: last_no_hidden,
                }
            };
            let last_headers = alloc.allocate_stage_prefill_headers(
                last_idx,
                pos,
                chunk.len(),
                quant,
                last_mode,
            )?;
            let (last_hidden, last_aux, last_taps, last_ple) =
                run_head_output_last_stage_subchunked(
                    &mut stages[last_idx],
                    &last_headers,
                    last_mode,
                    cancel,
                    chunk.len(),
                    cur_hidden,
                    cur_aux,
                    row_width_u32,
                    hidden_dim,
                    quant,
                    remote_taps_arg,
                )?;
            saw_any_ple |= last_ple;
            collected_taps.extend(last_taps);
            collected_taps.sort_by_key(|t| (t.desc.tap_order, t.desc.layer_id));

            if let Some(fs) = final_step.filter(|_| is_last_chunk) {
                let flags = OP_FLAG_PREFILL_FINAL
                    | if use_tail_reduce {
                        OP_FLAG_TAIL_REDUCE
                    } else {
                        0
                    };
                let hdr = alloc.next_op_header_at(pos, quant, flags)?;
                let rsp = send_final_stage_output_step(
                    &mut stages[0],
                    hdr,
                    n_tok,
                    expected_end,
                    row_width_u32,
                    hidden_dim,
                    max_window,
                    fs,
                    chunk,
                    &collected_taps,
                    &last_hidden,
                    &last_aux,
                )?;
                saw_any_ple |= rsp.aux_out.iter().any(|b| b.kind == AuxKind::Ple);
                final_rsp = Some(rsp);
            } else if head_has_native_draft {
                let (step_dtype, step_hidden): (WireDType, &[u8]) = if has_remote_taps {
                    (WireDType::None, &[])
                } else {
                    (quant, &last_hidden)
                };
                let hdr = alloc.next_op_header_at(pos, step_dtype, OP_FLAG_NO_HIDDEN_OUT)?;
                let feed_step = TailOutputFinalStep {
                    params: &default_params,
                    max_draft_tokens: 0,
                };
                let rsp = send_final_stage_output_step(
                    &mut stages[0],
                    hdr,
                    n_tok,
                    expected_end,
                    row_width_u32,
                    hidden_dim,
                    max_window,
                    feed_step,
                    chunk,
                    &collected_taps,
                    step_hidden,
                    &last_aux,
                )?;
                saw_any_ple |= rsp.aux_out.iter().any(|b| b.kind == AuxKind::Ple);
            }

            pos = expected_end;
            macro_off += chunk.len();
        }
        Ok(TailOutputPipelineOut {
            final_rsp,
            saw_any_ple,
            final_pos: pos,
        })
    })();

    (res, mutated)
}
