//! Heterogeneous per-stage sub-chunk execution helpers for `TailOutput` prefill.
//!
//! Inputs: connected stages, pre-allocated `SubChunkPlan` slices, macro-chunk tokens, encoded
//! hidden states, per-token `AuxBlock`s, `TapBlock`s, and optional `TailOutputFinalStep`.
//! Outputs: coalesced upstream activations/taps/aux or final `StageOutputStepRsp` and PLE flags.
//! Invariants: preserves zero-copy single-RPC fast path when `plans.len() == 1` and slices/merges
//! hidden rows, taps, and per-token aux strictly on sub-chunk boundaries when `plans.len() > 1`.

use super::SubChunkPlan;
use super::sideband::{
    concat_aux_blocks, concat_tap_blocks, slice_per_token_aux, slice_tap_blocks,
};
use super::tail_wire::{
    TailOutputFinalStep, send_final_prefill_discard, send_final_stage_output_step,
    send_upstream_prefill_chunk,
};
use crate::stage_client::{CancellationToken, ConnectedStage};
use accord_wire::{
    AuxBlock, AuxKind, StageOutputStepRsp, TapBlock, TapDescriptor, WireDType,
};
use anyhow::{Context, ensure};

/// Execute one upstream stage (`0..tail_idx`) over a macro-chunk using pre-allocated
/// per-stage `SubChunkPlan`s, coalescing hidden rows, taps, and per-token aux when `plans.len() > 1`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_tail_upstream_stage_subchunked(
    stage: &mut ConnectedStage,
    plans: &[SubChunkPlan],
    cancel: &CancellationToken,
    chunk: &[u32],
    send_token_ids: bool,
    in_hidden_encoded: Option<Vec<u8>>,
    in_aux: Vec<AuxBlock>,
    row_width_u32: u32,
    hidden_dim: u32,
    quant: WireDType,
    requested_taps: &[TapDescriptor],
) -> anyhow::Result<(Vec<u8>, Vec<AuxBlock>, Vec<TapBlock>, bool)> {
    ensure!(!plans.is_empty(), "upstream sub-chunk plans must not be empty");
    if plans.len() == 1 {
        let p = plans[0];
        let n_tok = u32::try_from(p.len).context("chunk len overflow")?;
        let expected_end = p
            .hdr
            .position
            .checked_add(n_tok)
            .context("prefill pos overflow")?;
        let rsp = send_upstream_prefill_chunk(
            stage,
            p.hdr,
            n_tok,
            expected_end,
            row_width_u32,
            hidden_dim,
            quant,
            requested_taps,
            if send_token_ids { chunk } else { &[] },
            in_hidden_encoded.as_deref().unwrap_or(&[]),
            &in_aux,
        )?;
        let saw_ple = rsp.aux.iter().any(|b| b.kind == AuxKind::Ple);
        return Ok((rsp.hidden_encoded, rsp.aux, rsp.taps, saw_ple));
    }

    let block_len = chunk.len();
    let row_bytes = quant.encoded_matrix_bytes(1, row_width_u32 as usize)?;
    if let Some(ref bytes) = in_hidden_encoded {
        let expected_bytes = row_bytes
            .checked_mul(block_len)
            .context("macro-block hidden byte len overflow")?;
        ensure!(
            bytes.len() == expected_bytes,
            "stage {} macro-block hidden byte len {} != expected {expected_bytes}",
            stage.spec.stage_id,
            bytes.len()
        );
    }

    let mut accum_hidden = Vec::with_capacity(row_bytes.saturating_mul(block_len));
    let mut accum_aux = Vec::new();
    let mut accum_taps = Vec::new();
    let mut saw_any_ple = false;

    for plan in plans {
        ensure!(!cancel.is_cancelled(), "prefill cancelled mid-chunk");
        let sub_nt = u32::try_from(plan.len).context("sub-chunk len overflow")?;
        let sub_end = plan
            .hdr
            .position
            .checked_add(sub_nt)
            .context("sub-chunk pos overflow")?;
        let sub_tokens: &[u32] = if send_token_ids {
            &chunk[plan.off..plan.off + plan.len]
        } else {
            &[]
        };
        let sub_hidden: &[u8] = in_hidden_encoded
            .as_deref()
            .map(|bytes| &bytes[plan.off * row_bytes..(plan.off + plan.len) * row_bytes])
            .unwrap_or(&[]);
        let sub_aux = slice_per_token_aux(&in_aux, plan.off, plan.len, block_len)?;
        let rsp = send_upstream_prefill_chunk(
            stage,
            plan.hdr,
            sub_nt,
            sub_end,
            row_width_u32,
            hidden_dim,
            quant,
            requested_taps,
            sub_tokens,
            sub_hidden,
            &sub_aux,
        )?;
        saw_any_ple |= rsp.aux.iter().any(|b| b.kind == AuxKind::Ple);
        accum_hidden.extend_from_slice(&rsp.hidden_encoded);
        concat_tap_blocks(&mut accum_taps, rsp.taps)?;
        concat_aux_blocks(&mut accum_aux, rsp.aux)?;
    }
    Ok((accum_hidden, accum_aux, accum_taps, saw_any_ple))
}

/// Execute the final `TailOutput` stage over a macro-chunk using pre-allocated `SubChunkPlan`s,
/// dispatching `PrefillChunk` discard on intermediate sub-chunks and `StageOutputStep` on the
/// final sub-chunk when `final_step` is `Some`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_tail_final_stage_subchunked(
    stage: &mut ConnectedStage,
    plans: &[SubChunkPlan],
    cancel: &CancellationToken,
    chunk: &[u32],
    in_hidden_encoded: Vec<u8>,
    in_aux: Vec<AuxBlock>,
    collected_taps: Vec<TapBlock>,
    row_width_u32: u32,
    hidden_dim: u32,
    max_window: u32,
    quant: WireDType,
    final_step: Option<TailOutputFinalStep<'_>>,
) -> anyhow::Result<(Option<StageOutputStepRsp>, bool)> {
    ensure!(!plans.is_empty(), "tail sub-chunk plans must not be empty");
    if plans.len() == 1 {
        let p = plans[0];
        let n_tok = u32::try_from(p.len).context("chunk len overflow")?;
        let expected_end = p
            .hdr
            .position
            .checked_add(n_tok)
            .context("prefill pos overflow")?;
        if let Some(fs) = final_step {
            let rsp = send_final_stage_output_step(
                stage,
                p.hdr,
                n_tok,
                expected_end,
                row_width_u32,
                hidden_dim,
                max_window,
                fs,
                chunk,
                &collected_taps,
                &in_hidden_encoded,
                &in_aux,
            )?;
            let saw_ple = rsp.aux_out.iter().any(|b| b.kind == AuxKind::Ple);
            return Ok((Some(rsp), saw_ple));
        }
        let saw_ple = send_final_prefill_discard(
            stage,
            p.hdr,
            n_tok,
            expected_end,
            row_width_u32,
            hidden_dim,
            quant,
            chunk,
            &in_hidden_encoded,
            in_aux,
            collected_taps,
        )?;
        return Ok((None, saw_ple));
    }

    let block_len = chunk.len();
    let row_bytes = quant.encoded_matrix_bytes(1, row_width_u32 as usize)?;
    if !in_hidden_encoded.is_empty() {
        let expected_bytes = row_bytes
            .checked_mul(block_len)
            .context("tail macro-block hidden byte len overflow")?;
        ensure!(
            in_hidden_encoded.len() == expected_bytes,
            "stage {} macro-block hidden byte len {} != expected {expected_bytes}",
            stage.spec.stage_id,
            in_hidden_encoded.len()
        );
    }

    let mut final_rsp = None;
    let mut saw_any_ple = false;
    for (sub_idx, plan) in plans.iter().enumerate() {
        ensure!(!cancel.is_cancelled(), "prefill cancelled mid-chunk");
        let is_last_sub = sub_idx + 1 == plans.len();
        let sub_nt = u32::try_from(plan.len).context("sub-chunk len overflow")?;
        let sub_end = plan
            .hdr
            .position
            .checked_add(sub_nt)
            .context("sub-chunk pos overflow")?;
        let sub_tokens = &chunk[plan.off..plan.off + plan.len];
        let sub_hidden: &[u8] = if in_hidden_encoded.is_empty() {
            &[]
        } else {
            &in_hidden_encoded[plan.off * row_bytes..(plan.off + plan.len) * row_bytes]
        };
        let sub_aux = slice_per_token_aux(&in_aux, plan.off, plan.len, block_len)?;
        let sub_taps = slice_tap_blocks(&collected_taps, plan.off, plan.len, block_len)?;
        if is_last_sub
            && let Some(fs) = final_step
        {
            let rsp = send_final_stage_output_step(
                stage,
                plan.hdr,
                sub_nt,
                sub_end,
                row_width_u32,
                hidden_dim,
                max_window,
                fs,
                sub_tokens,
                &sub_taps,
                sub_hidden,
                &sub_aux,
            )?;
            saw_any_ple |= rsp.aux_out.iter().any(|b| b.kind == AuxKind::Ple);
            final_rsp = Some(rsp);
        } else {
            saw_any_ple |= send_final_prefill_discard(
                stage,
                plan.hdr,
                sub_nt,
                sub_end,
                row_width_u32,
                hidden_dim,
                quant,
                sub_tokens,
                sub_hidden,
                sub_aux,
                sub_taps,
            )?;
        }
    }
    Ok((final_rsp, saw_any_ple))
}
