//! Multi-stage (`N >= 2`) concurrent `TailOutput` prefill pipeline (`Stage 0 -> ... -> Tail`).
//!
//! Inputs: connected stages, `OpSeqAllocator`, macro-chunk slices, taps, aux, and final step spec.
//! Outputs: `TailOutputPipelineOut` with the final `StageOutputStepRsp` when requested.
//! Invariants: bounded `sync_channel(1)` stage links, FIFO chunk order, monotonic `op_seq`,
//! and shared atomic abort on mid-flight error or cancellation.

use super::sideband::slice_per_token_aux;
use super::tail_subchunk::{
    run_tail_final_stage_subchunked, run_tail_upstream_stage_subchunked,
};
use super::tail_wire::{TailOutputFinalStep, TailOutputPipelineOut};
use super::{OpSeqAllocator, SubChunkPlan, compute_chunks_final_pos, join_worker_handles};
use crate::stage_client::{CancellationToken, ConnectedStage};
use accord_wire::{
    AuxBlock, CAP_NO_HIDDEN_OUT, StageOutputStepRsp, TapBlock, TapDescriptor, WireDType,
};
use anyhow::{Context, bail, ensure};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

struct TailPipeMsg {
    chunk_idx: usize,
    is_last_chunk: bool,
    expected_end: u32,
    hidden_encoded: Vec<u8>,
    aux: Vec<AuxBlock>,
    taps: Vec<TapBlock>,
    saw_ple: bool,
    tail_plans: Vec<Vec<SubChunkPlan>>,
}

/// Execute `chunks` across `stages` (`stages.len() >= 2`) as an `N`-stage concurrent `TailOutput`
/// pipeline (`Stage 0 -> Stage 1 -> ... -> Stage N-1`) using bounded `mpsc::sync_channel(1)`
/// links, heterogeneous per-stage sub-chunking, and a shared `AtomicBool` abort flag.
///
/// Returns `(Result<TailOutputPipelineOut>, mutated)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_multistage_tail_output_prefill_pipeline(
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
    debug_assert!(n_stages >= 2 && !chunks.is_empty());
    let n_tail = n_stages - 1;
    let tail_no_hidden = (stages[n_stages - 1].ready.capabilities & CAP_NO_HIDDEN_OUT) != 0;
    let final_pos = match compute_chunks_final_pos(start_pos, chunks) {
        Ok(p) => p,
        Err(e) => return (Err(e), false),
    };

    let mut mutated = false;
    let abort = AtomicBool::new(false);
    let (head_slice, tail_slice) = stages.split_at_mut(1);
    let head = &mut head_slice[0];
    let (mid_stages, final_slice) = tail_slice.split_at_mut(n_tail - 1);
    let final_stage = &mut final_slice[0];
    let (tx0, rx0) = mpsc::sync_channel::<TailPipeMsg>(1);

    let scope_res = std::thread::scope(|sc| {
        let mut prev_rx = rx0;
        let mut mid_handles = Vec::with_capacity(mid_stages.len());
        let abort_ref = &abort;

        for (mid_idx, stage) in mid_stages.iter_mut().enumerate() {
            let rx = prev_rx;
            let (ntx, nrx) = mpsc::sync_channel::<TailPipeMsg>(1);
            prev_rx = nrx;
            mid_handles.push(sc.spawn(move || -> anyhow::Result<()> {
                while let Ok(mut msg) = rx.recv() {
                    if abort_ref.load(Ordering::Acquire) {
                        return Ok(());
                    }
                    if cancel.is_cancelled() {
                        abort_ref.store(true, Ordering::Release);
                        bail!("prefill cancelled mid-chunk");
                    }
                    let chunk = chunks[msg.chunk_idx];
                    let (h_enc, aux_out, taps_out, ple) = match run_tail_upstream_stage_subchunked(
                        stage,
                        &msg.tail_plans[mid_idx],
                        cancel,
                        chunk,
                        false,
                        Some(msg.hidden_encoded),
                        msg.aux,
                        row_width_u32,
                        hidden_dim,
                        quant,
                        requested_taps,
                    ) {
                        Ok(r) => r,
                        Err(e) => {
                            abort_ref.store(true, Ordering::Release);
                            return Err(e);
                        }
                    };
                    msg.saw_ple |= ple;
                    msg.hidden_encoded = h_enc;
                    msg.aux = aux_out;
                    msg.taps.extend(taps_out);
                    if abort_ref.load(Ordering::Acquire) || ntx.send(msg).is_err() {
                        return Ok(());
                    }
                }
                Ok(())
            }));
        }

        let final_rx = prev_rx;
        let final_handle = sc.spawn(move || -> anyhow::Result<(Option<StageOutputStepRsp>, bool)> {
            let mut final_rsp: Option<StageOutputStepRsp> = None;
            let mut saw_any_ple = false;
            while let Ok(mut msg) = final_rx.recv() {
                if abort_ref.load(Ordering::Acquire) {
                    return Ok((None, saw_any_ple));
                }
                if cancel.is_cancelled() {
                    abort_ref.store(true, Ordering::Release);
                    bail!("prefill cancelled mid-chunk");
                }
                saw_any_ple |= msg.saw_ple;
                msg.taps
                    .sort_by_key(|t| (t.desc.tap_order, t.desc.layer_id));
                let chunk = chunks[msg.chunk_idx];
                let step_opt = if msg.is_last_chunk { final_step } else { None };
                let (rsp_opt, ple) = match run_tail_final_stage_subchunked(
                    final_stage,
                    &msg.tail_plans[n_tail - 1],
                    cancel,
                    chunk,
                    msg.hidden_encoded,
                    msg.aux,
                    msg.taps,
                    row_width_u32,
                    hidden_dim,
                    max_window,
                    quant,
                    step_opt,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        abort_ref.store(true, Ordering::Release);
                        return Err(e);
                    }
                };
                saw_any_ple |= ple;
                if let Some(rsp) = rsp_opt {
                    final_rsp = Some(rsp);
                }
            }
            Ok((final_rsp, saw_any_ple))
        });

        let mut s0_err: Option<anyhow::Error> = None;
        let mut cur_pos = start_pos;
        let mut macro_off = 0usize;
        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            if abort_ref.load(Ordering::Acquire) {
                break;
            }
            let is_last_chunk = chunk_idx + 1 == chunks.len();
            let step = (|| -> anyhow::Result<TailPipeMsg> {
                ensure!(!cancel.is_cancelled(), "prefill cancelled mid-chunk");
                let n_tok = u32::try_from(chunk.len()).context("chunk len overflow")?;
                let expected_end = cur_pos.checked_add(n_tok).context("prefill pos overflow")?;
                let s0_plans = alloc.allocate_tail_output_upstream_headers(
                    0,
                    cur_pos,
                    chunk.len(),
                    WireDType::None,
                )?;
                let mut tail_plans = Vec::with_capacity(n_tail);
                for mid_idx in 0..(n_tail - 1) {
                    tail_plans.push(alloc.allocate_tail_output_upstream_headers(
                        mid_idx + 1,
                        cur_pos,
                        chunk.len(),
                        quant,
                    )?);
                }
                tail_plans.push(alloc.allocate_tail_output_final_headers(
                    n_stages - 1,
                    cur_pos,
                    chunk.len(),
                    quant,
                    is_last_chunk && final_step.is_some(),
                    tail_no_hidden,
                )?);

                let stage0_aux = if !aux_in.is_empty() && aux_sliceable {
                    slice_per_token_aux(aux_in, macro_off, chunk.len(), tokens.len())?
                } else if is_last_chunk && final_step.is_some() {
                    aux_in.to_vec()
                } else {
                    Vec::new()
                };
                mutated = true;
                let (h_enc, aux_out, taps_out, saw_ple) = run_tail_upstream_stage_subchunked(
                    head,
                    &s0_plans,
                    cancel,
                    chunk,
                    true,
                    None,
                    stage0_aux,
                    row_width_u32,
                    hidden_dim,
                    quant,
                    requested_taps,
                )?;
                Ok(TailPipeMsg {
                    chunk_idx,
                    is_last_chunk,
                    expected_end,
                    hidden_encoded: h_enc,
                    aux: aux_out,
                    taps: taps_out,
                    saw_ple,
                    tail_plans,
                })
            })();
            match step {
                Ok(msg) => {
                    cur_pos = msg.expected_end;
                    macro_off += chunk.len();
                    if tx0.send(msg).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    abort_ref.store(true, Ordering::Release);
                    s0_err = Some(e);
                    break;
                }
            }
        }
        drop(tx0);

        let mut first_err = join_worker_handles(mid_handles, s0_err);
        let final_out = match final_handle.join() {
            Ok(Ok(pair)) => Some(pair),
            Ok(Err(e)) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
                None
            }
            Err(_) => {
                if first_err.is_none() {
                    first_err = Some(anyhow::anyhow!("TailOutput final prefill worker panicked"));
                }
                None
            }
        };

        if let Some(e) = first_err {
            return Err(e);
        }
        let (final_rsp, saw_any_ple) =
            final_out.context("TailOutput prefill pipeline produced no result")?;
        if final_step.is_some() && final_rsp.is_none() {
            bail!("multi-stage TailOutput prefill pipeline produced no StageOutputStepRsp");
        }
        Ok(TailOutputPipelineOut {
            final_rsp,
            saw_any_ple,
            final_pos,
        })
    });

    (scope_res, mutated)
}
