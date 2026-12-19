//! Overlapped multi-stage (`N >= 2`) `HeadOutput` prefill pipeline (`!CAP_NATIVE_DRAFT` and
//! `CAP_NATIVE_DRAFT` for both remote-tap and full-hidden drafters).
//!
//! Inputs: connected stages (`Stage 0` owns `CAP_STAGE_OUTPUT_STEP`), `OpSeqAllocator`,
//! macro-chunk slices, requested remote taps, aux blocks, and optional `TailOutputFinalStep`.
//! Outputs: `TailOutputPipelineOut` with the final `StageOutputStepRsp` from `Stage 0`.
//! Invariants: bounded `sync_channel(1)` forward links, `sync_channel(n_stages + 2)` completion
//! link, `in_flight <= n_stages` (bounding Stage 0's local-tap FIFO), strictly monotonic `op_seq`
//! per stage, strict `0..chunks.len()` `StageOutputStep` ordering, and deadlock-free abort.

use super::head_output::run_head_output_last_stage_subchunked;
use super::sideband::slice_per_token_aux;
use super::tail_subchunk::run_tail_upstream_stage_subchunked;
use super::tail_wire::{
    TailOutputFinalStep, TailOutputPipelineOut, send_final_stage_output_step,
};
use super::{
    OpSeqAllocator, PrefillOutMode, SubChunkPlan, compute_chunks_final_pos, join_worker_handles,
};
use crate::leader_client::LeaderSampleParams;
use crate::stage_client::{CancellationToken, ConnectedStage};
use accord_wire::{
    AuxBlock, AuxKind, CAP_NATIVE_DRAFT, CAP_NO_HIDDEN_OUT, OP_FLAG_NO_HIDDEN_OUT,
    OP_FLAG_PREFILL_FINAL, OP_FLAG_TAIL_REDUCE, OpHeader, StageOutputStepRsp, TapBlock,
    TapDescriptor, WireDType,
};
use anyhow::{Context, bail, ensure};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

struct HeadPipeMsg {
    chunk_idx: usize,
    is_last_chunk: bool,
    pos: u32,
    hidden_encoded: Vec<u8>,
    aux: Vec<AuxBlock>,
    taps: Vec<TapBlock>,
    saw_ple: bool,
    mid_plans: Vec<Vec<SubChunkPlan>>,
    last_headers: Vec<(OpHeader, bool)>,
    last_mode: PrefillOutMode,
}

struct HeadPipeDone {
    chunk_idx: usize,
    is_last_chunk: bool,
    pos: u32,
    hidden_encoded: Vec<u8>,
    aux: Vec<AuxBlock>,
    taps: Vec<TapBlock>,
    saw_ple: bool,
}

struct HeadDoneSink<'a, 'b> {
    head: &'a mut ConnectedStage,
    alloc: &'a mut OpSeqAllocator<'b>,
    cancel: &'a CancellationToken,
    chunks: &'a [&'a [u32]],
    row_width_u32: u32,
    hidden_dim: u32,
    max_window: u32,
    quant: WireDType,
    head_has_native_draft: bool,
    has_remote_taps: bool,
    use_tail_reduce: bool,
    final_step: Option<TailOutputFinalStep<'a>>,
    default_params: LeaderSampleParams,
    next_done_idx: usize,
    saw_any_ple: bool,
    final_rsp: Option<StageOutputStepRsp>,
}

impl<'a, 'b> HeadDoneSink<'a, 'b> {
    fn process(&mut self, done: HeadPipeDone) -> anyhow::Result<()> {
        ensure!(
            done.chunk_idx == self.next_done_idx,
            "HeadOutput pipeline out-of-order completion: got chunk {}, expected {}",
            done.chunk_idx,
            self.next_done_idx
        );
        self.next_done_idx += 1;
        self.saw_any_ple |= done.saw_ple;
        let chunk = self.chunks[done.chunk_idx];
        let n_tok = u32::try_from(chunk.len()).context("chunk len overflow")?;
        let expected_end = done.pos.checked_add(n_tok).context("prefill pos overflow")?;

        if let Some(fs) = self.final_step.filter(|_| done.is_last_chunk) {
            ensure!(!self.cancel.is_cancelled(), "prefill cancelled mid-chunk");
            let flags = OP_FLAG_PREFILL_FINAL
                | if self.use_tail_reduce {
                    OP_FLAG_TAIL_REDUCE
                } else {
                    0
                };
            let hdr = self.alloc.next_op_header_at(done.pos, self.quant, flags)?;
            let rsp = send_final_stage_output_step(
                self.head,
                hdr,
                n_tok,
                expected_end,
                self.row_width_u32,
                self.hidden_dim,
                self.max_window,
                fs,
                chunk,
                &done.taps,
                &done.hidden_encoded,
                &done.aux,
            )?;
            self.saw_any_ple |= rsp.aux_out.iter().any(|b| b.kind == AuxKind::Ple);
            self.final_rsp = Some(rsp);
        } else if self.head_has_native_draft {
            ensure!(!self.cancel.is_cancelled(), "prefill cancelled mid-chunk");
            let (step_dtype, step_hidden): (WireDType, &[u8]) = if self.has_remote_taps {
                (WireDType::None, &[])
            } else {
                (self.quant, &done.hidden_encoded)
            };
            let hdr = self
                .alloc
                .next_op_header_at(done.pos, step_dtype, OP_FLAG_NO_HIDDEN_OUT)?;
            let feed_step = TailOutputFinalStep {
                params: &self.default_params,
                max_draft_tokens: 0,
            };
            let rsp = send_final_stage_output_step(
                self.head,
                hdr,
                n_tok,
                expected_end,
                self.row_width_u32,
                self.hidden_dim,
                self.max_window,
                feed_step,
                chunk,
                &done.taps,
                step_hidden,
                &done.aux,
            )?;
            self.saw_any_ple |= rsp.aux_out.iter().any(|b| b.kind == AuxKind::Ple);
        }
        Ok(())
    }
}

/// Overlapped multi-stage `HeadOutput` prefill pipeline (`n_stages >= 2`, `chunks.len() >= 2`),
/// supporting both `!CAP_NATIVE_DRAFT` and `CAP_NATIVE_DRAFT` (remote taps or full hidden feed).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_multistage_head_output_prefill_pipeline(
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
    let n_remote = n_stages - 1;
    let head_has_native_draft = (stages[0].ready.capabilities & CAP_NATIVE_DRAFT) != 0;
    let has_remote_taps = head_has_native_draft
        && stages[1..]
            .iter()
            .any(|s| !s.filter_owned_taps(requested_taps).is_empty());
    let remote_taps_arg: &[TapDescriptor] = if has_remote_taps { requested_taps } else { &[] };
    let use_tail_reduce = !head_has_native_draft || has_remote_taps;
    let last_no_hidden = (stages[n_stages - 1].ready.capabilities & CAP_NO_HIDDEN_OUT) != 0;
    let final_pos = match compute_chunks_final_pos(start_pos, chunks) {
        Ok(p) => p,
        Err(e) => return (Err(e), false),
    };

    let mut mutated = false;
    let abort = AtomicBool::new(false);
    let (head_slice, remote_slice) = stages.split_at_mut(1);
    let head = &mut head_slice[0];
    let (mid_stages, last_slice) = remote_slice.split_at_mut(n_remote - 1);
    let last_stage = &mut last_slice[0];
    let (tx0, rx0) = mpsc::sync_channel::<HeadPipeMsg>(1);
    let (done_tx, done_rx) = mpsc::sync_channel::<HeadPipeDone>(n_stages + 2);

    let res = std::thread::scope(|sc| {
        let mut prev_rx = rx0;
        let mut mid_handles = Vec::with_capacity(mid_stages.len());
        let abort_ref = &abort;

        for (mid_idx, stage) in mid_stages.iter_mut().enumerate() {
            let rx = prev_rx;
            let (ntx, nrx) = mpsc::sync_channel::<HeadPipeMsg>(1);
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
                        &msg.mid_plans[mid_idx],
                        cancel,
                        chunk,
                        false,
                        Some(msg.hidden_encoded),
                        msg.aux,
                        row_width_u32,
                        hidden_dim,
                        quant,
                        remote_taps_arg,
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

        let last_rx = prev_rx;
        let last_handle = sc.spawn(move || -> anyhow::Result<()> {
            while let Ok(mut msg) = last_rx.recv() {
                if abort_ref.load(Ordering::Acquire) {
                    return Ok(());
                }
                if cancel.is_cancelled() {
                    abort_ref.store(true, Ordering::Release);
                    bail!("prefill cancelled mid-chunk");
                }
                let chunk = chunks[msg.chunk_idx];
                let (h_enc, aux_out, last_taps, ple) = match run_head_output_last_stage_subchunked(
                    last_stage,
                    &msg.last_headers,
                    msg.last_mode,
                    cancel,
                    chunk.len(),
                    msg.hidden_encoded,
                    msg.aux,
                    row_width_u32,
                    hidden_dim,
                    quant,
                    remote_taps_arg,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        abort_ref.store(true, Ordering::Release);
                        return Err(e);
                    }
                };
                msg.taps.extend(last_taps);
                if msg.taps.len() > 1 {
                    msg.taps
                        .sort_by_key(|t| (t.desc.tap_order, t.desc.layer_id));
                }
                let done = HeadPipeDone {
                    chunk_idx: msg.chunk_idx,
                    is_last_chunk: msg.is_last_chunk,
                    pos: msg.pos,
                    hidden_encoded: h_enc,
                    aux: aux_out,
                    taps: msg.taps,
                    saw_ple: msg.saw_ple | ple,
                };
                if abort_ref.load(Ordering::Acquire) || done_tx.send(done).is_err() {
                    return Ok(());
                }
            }
            Ok(())
        });

        let mut sink = HeadDoneSink {
            head,
            alloc,
            cancel,
            chunks,
            row_width_u32,
            hidden_dim,
            max_window,
            quant,
            head_has_native_draft,
            has_remote_taps,
            use_tail_reduce,
            final_step,
            default_params: LeaderSampleParams::default(),
            next_done_idx: 0,
            saw_any_ple: false,
            final_rsp: None,
        };
        let mut s0_err: Option<anyhow::Error> = None;
        let mut cur_pos = start_pos;
        let mut macro_off = 0usize;
        let mut in_flight = 0usize;

        'send_loop: for (chunk_idx, chunk) in chunks.iter().enumerate() {
            if abort_ref.load(Ordering::Acquire) {
                break;
            }
            let is_last_chunk = chunk_idx + 1 == chunks.len();
            let step = (|| -> anyhow::Result<HeadPipeMsg> {
                ensure!(!cancel.is_cancelled(), "prefill cancelled mid-chunk");
                let n_tok = u32::try_from(chunk.len()).context("chunk len overflow")?;
                let _expected_end = cur_pos.checked_add(n_tok).context("prefill pos overflow")?;
                let s0_plans = sink.alloc.allocate_tail_output_upstream_headers(
                    0,
                    cur_pos,
                    chunk.len(),
                    WireDType::None,
                )?;
                ensure!(
                    !head_has_native_draft || s0_plans.len() == 1,
                    "HeadOutput native-draft pipeline requires chunk len {} <= Stage 0 max_chunk",
                    chunk.len()
                );
                let mut mid_plans = Vec::with_capacity(n_remote - 1);
                for mid_idx in 0..(n_remote - 1) {
                    mid_plans.push(sink.alloc.allocate_tail_output_upstream_headers(
                        mid_idx + 1,
                        cur_pos,
                        chunk.len(),
                        quant,
                    )?);
                }
                let last_mode = if !use_tail_reduce {
                    PrefillOutMode::Full
                } else if is_last_chunk && final_step.is_some() {
                    PrefillOutMode::TailReduce {
                        no_hidden_cap: last_no_hidden,
                    }
                } else {
                    PrefillOutMode::Discard {
                        no_hidden_cap: last_no_hidden,
                    }
                };
                let last_headers = sink.alloc.allocate_stage_prefill_headers(
                    n_stages - 1,
                    cur_pos,
                    chunk.len(),
                    quant,
                    last_mode,
                )?;
                let stage0_aux = if !aux_in.is_empty() && aux_sliceable {
                    slice_per_token_aux(aux_in, macro_off, chunk.len(), tokens.len())?
                } else if is_last_chunk && final_step.is_some() {
                    aux_in.to_vec()
                } else {
                    Vec::new()
                };
                mutated = true;
                let (h_enc, aux_out, _, saw_ple) = run_tail_upstream_stage_subchunked(
                    sink.head,
                    &s0_plans,
                    cancel,
                    chunk,
                    true,
                    None,
                    stage0_aux,
                    row_width_u32,
                    hidden_dim,
                    quant,
                    &[],
                )?;
                Ok(HeadPipeMsg {
                    chunk_idx,
                    is_last_chunk,
                    pos: cur_pos,
                    hidden_encoded: h_enc,
                    aux: aux_out,
                    taps: Vec::new(),
                    saw_ple,
                    mid_plans,
                    last_headers,
                    last_mode,
                })
            })();
            match step {
                Ok(msg) => {
                    cur_pos += chunk.len() as u32;
                    macro_off += chunk.len();
                    if tx0.send(msg).is_err() {
                        break;
                    }
                    in_flight += 1;
                }
                Err(e) => {
                    abort_ref.store(true, Ordering::Release);
                    s0_err = Some(e);
                    break;
                }
            }

            loop {
                if abort_ref.load(Ordering::Acquire) {
                    break 'send_loop;
                }
                match done_rx.try_recv() {
                    Ok(done) => {
                        in_flight -= 1;
                        if let Err(e) = sink.process(done) {
                            abort_ref.store(true, Ordering::Release);
                            s0_err = Some(e);
                            break 'send_loop;
                        }
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => break 'send_loop,
                }
            }

            while in_flight >= n_stages {
                if abort_ref.load(Ordering::Acquire) {
                    break 'send_loop;
                }
                match done_rx.recv() {
                    Ok(done) => {
                        in_flight -= 1;
                        if let Err(e) = sink.process(done) {
                            abort_ref.store(true, Ordering::Release);
                            s0_err = Some(e);
                            break 'send_loop;
                        }
                    }
                    Err(_) => break 'send_loop,
                }
            }
        }
        drop(tx0);

        while !abort_ref.load(Ordering::Acquire) {
            match done_rx.recv() {
                Ok(done) => {
                    in_flight = in_flight.saturating_sub(1);
                    if let Err(e) = sink.process(done) {
                        abort_ref.store(true, Ordering::Release);
                        if s0_err.is_none() {
                            s0_err = Some(e);
                        }
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        drop(done_rx);

        let mut first_err = join_worker_handles(mid_handles, s0_err);
        match last_handle.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) if first_err.is_none() => first_err = Some(e),
            Err(_) if first_err.is_none() => {
                first_err = Some(anyhow::anyhow!("HeadOutput final prefill worker panicked"));
            }
            _ => {}
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        ensure!(
            sink.next_done_idx == chunks.len(),
            "HeadOutput prefill pipeline completed {} of {} chunks",
            sink.next_done_idx,
            chunks.len()
        );
        if final_step.is_some() && sink.final_rsp.is_none() {
            bail!("HeadOutput prefill pipeline missing final StageOutputStepRsp");
        }
        Ok(TailOutputPipelineOut {
            final_rsp: sink.final_rsp,
            saw_any_ple: sink.saw_any_ple,
            final_pos,
        })
    });
    (res, mutated)
}
