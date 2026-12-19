//! Wire helpers, tap-to-aux packing, and sequential execution for `TailOutput` prefill.
//!
//! Inputs: connected stages, `OpSeqAllocator`, token chunks, tap descriptors, and final step spec.
//! Outputs: `TailOutputPipelineOut` and per-stage `PrefillChunk` / `StageOutputStep` exchanges.
//! Invariants: enforces `MAX_AUX_BLOCKS` / `MAX_AUX_TOTAL_BYTES` and strict position correlation.

use super::OpSeqAllocator;
use super::sideband::slice_per_token_aux;
use super::tail_subchunk::{
    run_tail_final_stage_subchunked, run_tail_upstream_stage_subchunked,
};
use crate::leader_client::LeaderSampleParams;
use crate::stage_client::{CancellationToken, ConnectedStage};
use crate::tail_output::effective_recent_tokens_slice;
use accord_wire::{
    ActivationRsp, AuxBlock, AuxKind, CAP_NO_HIDDEN_OUT, MAX_AUX_BLOCKS, MAX_AUX_TOTAL_BYTES,
    OpHeader, PrefillChunkReq, StageOutputStepReq, StageOutputStepRsp, TapBlock, TapDescriptor,
    WireDType, WireOp, encode_prefill_chunk_req_from_slices_into,
    encode_stage_output_step_req_from_slices_into,
};
use anyhow::{Context, bail, ensure};

/// Final-chunk `StageOutputStep` sampling parameters for `TailOutput` prefill.
/// Pass `None` when prefilling a prefix range before saving a `p_user_end` checkpoint.
#[derive(Clone, Copy)]
pub(crate) struct TailOutputFinalStep<'a> {
    pub(crate) params: &'a LeaderSampleParams,
    pub(crate) max_draft_tokens: u32,
}

/// Output of a completed multi-stage or sequential `TailOutput` prefill execution.
pub(crate) struct TailOutputPipelineOut {
    pub(crate) final_rsp: Option<StageOutputStepRsp>,
    pub(crate) saw_any_ple: bool,
    pub(crate) final_pos: u32,
}

/// Clamp `TailOutput` macro-chunk size so upstream `requested_taps` packed as optional `AuxBlock`s
/// on intermediate chunks stay within `MAX_AUX_TOTAL_BYTES`.
pub(crate) fn tail_output_max_chunk_for_taps(
    stages: &[ConnectedStage],
    requested_taps: &[TapDescriptor],
    aux_in: &[AuxBlock],
    aux_sliceable: bool,
    base_cap: usize,
) -> anyhow::Result<usize> {
    let cap = base_cap.max(1);
    if stages.len() < 2 || requested_taps.is_empty() {
        return Ok(cap);
    }
    let mut tap_bytes_per_tok = 0usize;
    let mut n_upstream_taps = 0usize;
    for stage in &stages[..stages.len() - 1] {
        for desc in stage.filter_owned_taps(requested_taps) {
            let rb = desc
                .dtype
                .encoded_matrix_bytes(1, desc.tap_width as usize)?;
            tap_bytes_per_tok = tap_bytes_per_tok
                .checked_add(rb)
                .context("TailOutput upstream tap per-token bytes overflow")?;
            n_upstream_taps += 1;
        }
    }
    if n_upstream_taps == 0 || tap_bytes_per_tok == 0 {
        return Ok(cap);
    }
    let mut aux_bytes_per_tok = 0usize;
    if aux_sliceable {
        for b in aux_in {
            if b.dtype != WireDType::None {
                let rb = b.dtype.encoded_matrix_bytes(1, b.dim1 as usize)?;
                aux_bytes_per_tok = aux_bytes_per_tok
                    .checked_add(rb)
                    .context("TailOutput per-token aux bytes overflow")?;
            }
        }
    }
    let total_per_tok = tap_bytes_per_tok
        .checked_add(aux_bytes_per_tok)
        .context("TailOutput per-token aux+tap bytes overflow")?;
    Ok(cap.min((MAX_AUX_TOTAL_BYTES / total_per_tok).max(1)))
}

/// Move upstream `collected_taps` into `tail_aux` as optional `AuxBlock`s without cloning
/// payload buffers, validating `MAX_AUX_BLOCKS` and `MAX_AUX_TOTAL_BYTES`.
pub(crate) fn pack_remote_taps_into_aux(
    tail_aux: &mut Vec<AuxBlock>,
    collected_taps: Vec<TapBlock>,
) -> anyhow::Result<()> {
    if collected_taps.is_empty() {
        return Ok(());
    }
    let existing_bytes: usize = tail_aux.iter().map(|a| a.data.len()).sum();
    let tap_bytes: usize = collected_taps.iter().map(|t| t.data.len()).sum();
    ensure!(
        tail_aux.len() + collected_taps.len() <= MAX_AUX_BLOCKS
            && existing_bytes.saturating_add(tap_bytes) <= MAX_AUX_TOTAL_BYTES,
        "intermediate TailOutput prefill chunk remote_taps ({} blocks, {} B) exceed AuxBlock limit ({} blocks / {} B); reduce max_chunk or use Q8_0/BF16",
        collected_taps.len(),
        tap_bytes,
        MAX_AUX_BLOCKS,
        MAX_AUX_TOTAL_BYTES
    );
    tail_aux.reserve(collected_taps.len());
    for tap in collected_taps {
        tail_aux.push(AuxBlock::into_remote_tap_from_block(tap)?);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn send_upstream_prefill_chunk(
    stage: &mut ConnectedStage,
    hdr: OpHeader,
    n_tokens: u32,
    expected_end: u32,
    row_width_u32: u32,
    hidden_dim: u32,
    quant: WireDType,
    requested_taps: &[TapDescriptor],
    token_ids: &[u32],
    hidden_encoded: &[u8],
    aux: &[AuxBlock],
) -> anyhow::Result<ActivationRsp> {
    let mut stage_taps = stage.filter_owned_taps(requested_taps);
    for st_tap in &mut stage_taps {
        st_tap.n_rows = n_tokens;
    }
    let req_flags =
        PrefillChunkReq::wire_flags_for(hdr.dtype, !token_ids.is_empty(), !aux.is_empty());
    stage.exchange_activation_with(
        WireOp::PrefillChunk,
        req_flags,
        quant.flag_bits(),
        &hdr,
        n_tokens,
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
                token_ids,
                hidden_encoded,
                aux,
                hidden_dim,
                buf,
            )
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn send_final_prefill_discard(
    stage: &mut ConnectedStage,
    hdr: OpHeader,
    n_tokens: u32,
    expected_end: u32,
    row_width_u32: u32,
    hidden_dim: u32,
    quant: WireDType,
    token_ids: &[u32],
    hidden_encoded: &[u8],
    mut aux: Vec<AuxBlock>,
    collected_taps: Vec<TapBlock>,
) -> anyhow::Result<bool> {
    pack_remote_taps_into_aux(&mut aux, collected_taps)?;
    let req_flags =
        PrefillChunkReq::wire_flags_for(hdr.dtype, !token_ids.is_empty(), !aux.is_empty());
    let expected_rows = if hdr.no_hidden_out() { 0 } else { 1 };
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
        &[],
        quant,
        |buf| {
            encode_prefill_chunk_req_from_slices_into(
                &hdr,
                n_tokens,
                row_width_u32,
                &[],
                token_ids,
                hidden_encoded,
                &aux,
                hidden_dim,
                buf,
            )
        },
    )?;
    Ok(rsp.aux.iter().any(|b| b.kind == AuxKind::Ple))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn send_final_stage_output_step(
    stage: &mut ConnectedStage,
    hdr: OpHeader,
    n_tokens: u32,
    expected_end: u32,
    row_width_u32: u32,
    hidden_dim: u32,
    max_window: u32,
    fs: TailOutputFinalStep<'_>,
    token_ids: &[u32],
    remote_taps: &[TapBlock],
    hidden_encoded: &[u8],
    aux: &[AuxBlock],
) -> anyhow::Result<StageOutputStepRsp> {
    let recent_tokens = effective_recent_tokens_slice(fs.params);
    let req_flags = StageOutputStepReq::wire_flags_for(hdr.dtype, 0, !aux.is_empty());
    let rsp = stage.exchange_stage_output_step_with(&hdr, req_flags, max_window, |buf| {
        encode_stage_output_step_req_from_slices_into(
            &hdr,
            0,
            n_tokens,
            row_width_u32,
            fs.max_draft_tokens,
            fs.params.temperature,
            fs.params.top_p,
            fs.params.min_p,
            fs.params.top_k,
            fs.params.repeat_penalty,
            fs.params.seed,
            fs.params.top_logprobs,
            recent_tokens,
            token_ids,
            remote_taps,
            hidden_encoded,
            aux,
            hidden_dim,
            buf,
        )
    })?;
    if rsp.hdr.position != expected_end {
        stage.channel = None;
        bail!(
            "tail StageOutputStep pos {} != expected {expected_end}",
            rsp.hdr.position
        );
    }
    Ok(rsp)
}

/// Sequential `TailOutput` prefill fallback for single-stage (`N == 1`), single-chunk
/// (`chunks.len() == 1`), or `ACCORD_PREFILL_PIPELINE=0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_sequential_tail_output_prefill(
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
    let tail_idx = n_stages - 1;
    let tail_no_hidden = (stages[tail_idx].ready.capabilities & CAP_NO_HIDDEN_OUT) != 0;
    let total_chunks = chunks.len();
    let mut pos = start_pos;
    let mut macro_off = 0usize;
    let mut final_rsp: Option<StageOutputStepRsp> = None;
    let mut saw_any_ple = false;
    let mut mutated = false;

    let res = (|| -> anyhow::Result<TailOutputPipelineOut> {
        for (ci, chunk) in chunks.iter().enumerate() {
            ensure!(!cancel.is_cancelled(), "prefill cancelled mid-chunk");
            let is_last_chunk = ci + 1 == total_chunks;
            let n_tok = u32::try_from(chunk.len()).context("chunk len overflow")?;
            let expected_end = pos.checked_add(n_tok).context("prefill pos overflow")?;
            let chunk_aux = if !aux_in.is_empty() && aux_sliceable {
                slice_per_token_aux(aux_in, macro_off, chunk.len(), tokens.len())?
            } else if is_last_chunk && final_step.is_some() {
                aux_in.to_vec()
            } else {
                Vec::new()
            };

            let mut cur_hidden: Option<Vec<u8>> = None;
            let mut collected_taps = Vec::<TapBlock>::new();
            let mut cur_aux = chunk_aux;

            for (si, stage) in stages[..tail_idx].iter_mut().enumerate() {
                let req_dtype = if si == 0 { WireDType::None } else { quant };
                let plans =
                    alloc.allocate_tail_output_upstream_headers(si, pos, chunk.len(), req_dtype)?;
                mutated = true;
                let (h_enc, aux_out, taps_out, ple) = run_tail_upstream_stage_subchunked(
                    stage,
                    &plans,
                    cancel,
                    chunk,
                    si == 0,
                    cur_hidden.take(),
                    cur_aux,
                    row_width_u32,
                    hidden_dim,
                    quant,
                    requested_taps,
                )?;
                saw_any_ple |= ple;
                collected_taps.extend(taps_out);
                cur_hidden = Some(h_enc);
                cur_aux = aux_out;
            }
            collected_taps.sort_by_key(|t| (t.desc.tap_order, t.desc.layer_id));

            let tail_in_dtype = if n_stages == 1 {
                WireDType::None
            } else {
                quant
            };
            let step_opt = if is_last_chunk { final_step } else { None };
            let tail_plans = alloc.allocate_tail_output_final_headers(
                tail_idx,
                pos,
                chunk.len(),
                tail_in_dtype,
                step_opt.is_some(),
                tail_no_hidden,
            )?;
            mutated = true;
            let (rsp_opt, ple) = run_tail_final_stage_subchunked(
                &mut stages[tail_idx],
                &tail_plans,
                cancel,
                chunk,
                cur_hidden.unwrap_or_default(),
                cur_aux,
                collected_taps,
                row_width_u32,
                hidden_dim,
                max_window,
                quant,
                step_opt,
            )?;
            saw_any_ple |= ple;
            if let Some(rsp) = rsp_opt {
                final_rsp = Some(rsp);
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
