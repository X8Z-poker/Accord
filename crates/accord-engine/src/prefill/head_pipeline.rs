//! Multi-stage (`N >= 2`) concurrent Head-output prefill pipeline and shared tail worker pool.
//!
//! Inputs: connected stages, `OpSeqAllocator`, macro-chunk token slices, and `Stage0Input`.
//! Outputs: `PipelinePrefillOut` containing the final chunk hidden state, taps, aux, and position.
//! Invariants: bounded `sync_channel(1)` stage links, non-`Send` Stage 0 closure, atomic abort.

use super::sideband::slice_per_token_aux;
use super::stage_exec::run_one_prefill_stage_subchunked;
use super::{OpSeqAllocator, PrefillOutMode, compute_chunks_final_pos, join_worker_handles};
use crate::coordinator::Stage0Input;
use crate::stage_client::{CancellationToken, ConnectedStage};
use accord_wire::{
    AuxBlock, CAP_NO_HIDDEN_OUT, OpHeader, TapBlock, TapDescriptor, WireDType, encode_rows,
};
use anyhow::{Context, bail, ensure};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

enum StageTx {
    Sync(mpsc::SyncSender<PipeChunkMsg>),
    Unbounded(mpsc::Sender<PipeChunkMsg>),
}

impl StageTx {
    fn send(&self, msg: PipeChunkMsg) -> bool {
        match self {
            Self::Sync(tx) => tx.send(msg).is_ok(),
            Self::Unbounded(tx) => tx.send(msg).is_ok(),
        }
    }
}

pub(super) struct PipeChunkMsg {
    pub(super) chunk_idx: usize,
    pub(super) pos: u32,
    pub(super) hidden_encoded: Vec<u8>,
    pub(super) aux: Vec<AuxBlock>,
    pub(super) rows: u32,
    pub(super) taps: Vec<TapBlock>,
    pub(super) saw_ple: bool,
    pub(super) tail_headers: Vec<Vec<(OpHeader, bool)>>,
}

/// Output of a completed multi-stage prefill pipeline execution.
pub(crate) struct PipelinePrefillOut {
    pub(crate) last_hidden_encoded: Vec<u8>,
    pub(crate) last_rows: u32,
    pub(crate) last_tap_blocks: Vec<TapBlock>,
    pub(crate) last_aux: Vec<AuxBlock>,
    pub(crate) saw_any_ple: bool,
    pub(crate) final_pos: u32,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_tail_workers<'scope, 'env>(
    sc: &'scope std::thread::Scope<'scope, 'env>,
    tail_slice: &'env mut [ConnectedStage],
    rx0: mpsc::Receiver<PipeChunkMsg>,
    done_tx: mpsc::Sender<PipeChunkMsg>,
    bounded: bool,
    cancel: &'env CancellationToken,
    abort: &'env AtomicBool,
    chunks: &'env [&'env [u32]],
    row_width_u32: u32,
    hidden_dim: u32,
    quant: WireDType,
    requested_taps: &'env [TapDescriptor],
) -> Vec<std::thread::ScopedJoinHandle<'scope, anyhow::Result<()>>> {
    let n_tail = tail_slice.len();
    let mut prev_rx = Some(rx0);
    let mut handles = Vec::with_capacity(n_tail);
    for (tail_idx, stage) in tail_slice.iter_mut().enumerate() {
        let rx = prev_rx.take().expect("pipeline receiver present");
        let is_last = tail_idx + 1 == n_tail;
        let next_tx = if is_last {
            StageTx::Unbounded(done_tx.clone())
        } else if bounded {
            let (ntx, nrx) = mpsc::sync_channel::<PipeChunkMsg>(1);
            prev_rx = Some(nrx);
            StageTx::Sync(ntx)
        } else {
            let (ntx, nrx) = mpsc::channel::<PipeChunkMsg>();
            prev_rx = Some(nrx);
            StageTx::Unbounded(ntx)
        };
        handles.push(sc.spawn(move || -> anyhow::Result<()> {
            while let Ok(mut msg) = rx.recv() {
                if abort.load(Ordering::Acquire) {
                    return Ok(());
                }
                if cancel.is_cancelled() {
                    abort.store(true, Ordering::Release);
                    bail!("prefill cancelled mid-chunk");
                }
                let chunk = chunks[msg.chunk_idx];
                let (h_enc, aux, rows, taps, saw_ple) = match run_one_prefill_stage_subchunked(
                    stage,
                    &msg.tail_headers[tail_idx],
                    cancel,
                    msg.pos,
                    chunk,
                    Some(msg.hidden_encoded),
                    msg.aux,
                    row_width_u32,
                    hidden_dim,
                    quant,
                    requested_taps,
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        abort.store(true, Ordering::Release);
                        return Err(e);
                    }
                };
                msg.hidden_encoded = h_enc;
                msg.aux = aux;
                msg.rows = rows;
                msg.taps.extend(taps);
                msg.saw_ple |= saw_ple;
                if abort.load(Ordering::Acquire) {
                    return Ok(());
                }
                if !next_tx.send(msg) && !is_last {
                    return Ok(());
                }
            }
            Ok(())
        }));
    }
    drop(done_tx);
    handles
}

/// Execute `chunks` across `stages` (`stages.len() >= 2`) as an `N`-stage concurrent pipeline
/// (`Stage 0 -> Stage 1 -> ... -> Stage N-1`) using bounded `sync_channel(1)` links so ALL
/// `N` stages overlap simultaneously while keeping memory bounded and `F` non-`Send`.
///
/// Returns `(Result<PipelinePrefillOut>, mutated)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_multistage_prefill_pipeline<F>(
    stages: &mut [ConnectedStage],
    alloc: &mut OpSeqAllocator<'_>,
    cancel: &CancellationToken,
    tokens: &[u32],
    chunks: &[&[u32]],
    start_pos: u32,
    row_width: usize,
    row_width_u32: u32,
    hidden_dim: u32,
    mut stage0_in: Stage0Input<'_, F>,
    quant: WireDType,
    requested_taps: &[TapDescriptor],
    aux_in: &[AuxBlock],
    aux_sliceable: bool,
    tail_reduce_last_chunk: bool,
) -> (anyhow::Result<PipelinePrefillOut>, bool)
where
    F: FnMut(&[u32], usize) -> Vec<f32>,
{
    let n_stages = stages.len();
    let n_tail = n_stages - 1;
    let tail_no_hidden = (stages[n_stages - 1].ready.capabilities & CAP_NO_HIDDEN_OUT) != 0;
    let mut mutated = false;

    let (head_slice, tail_slice) = stages.split_at_mut(1);
    let head = &mut head_slice[0];
    let final_pos = match compute_chunks_final_pos(start_pos, chunks) {
        Ok(p) => p,
        Err(e) => return (Err(e), false),
    };

    let abort = AtomicBool::new(false);
    let (tx0, rx0) = mpsc::sync_channel::<PipeChunkMsg>(1);
    let (done_tx, done_rx) = mpsc::channel::<PipeChunkMsg>();

    let scope_res = std::thread::scope(|sc| {
        let handles = spawn_tail_workers(
            sc,
            tail_slice,
            rx0,
            done_tx,
            true,
            cancel,
            &abort,
            chunks,
            row_width_u32,
            hidden_dim,
            quant,
            requested_taps,
        );

        // Stage 0 executes on the caller thread (allowing non-`Send` `embed_fn`).
        let mut s0_err: Option<anyhow::Error> = None;
        let mut cur_pos = start_pos;
        let mut macro_off = 0usize;
        for (chunk_idx, chunk) in chunks.iter().enumerate() {
            if abort.load(Ordering::Acquire) {
                break;
            }
            let is_last_chunk = chunk_idx + 1 == chunks.len();
            let step = (|| -> anyhow::Result<PipeChunkMsg> {
                ensure!(!cancel.is_cancelled(), "prefill cancelled mid-chunk");
                let n_tokens = u32::try_from(chunk.len()).context("chunk len overflow")?;
                let stage0_hidden = match &mut stage0_in {
                    Stage0Input::HostEmbed(embed_fn) => {
                        let h = embed_fn(chunk, row_width);
                        let mut enc = Vec::new();
                        encode_rows(quant, &h, n_tokens as usize, row_width, &mut enc)?;
                        Some(enc)
                    }
                    Stage0Input::HeadInPlace => None,
                };
                let stage0_aux = if !aux_in.is_empty() && aux_sliceable {
                    slice_per_token_aux(aux_in, macro_off, chunk.len(), tokens.len())?
                } else {
                    aux_in.to_vec()
                };
                let req_dtype = if stage0_hidden.is_none() {
                    WireDType::None
                } else {
                    quant
                };
                let head_headers = alloc.allocate_stage_prefill_headers(
                    0, cur_pos, chunk.len(), req_dtype, PrefillOutMode::Full,
                )?;
                let tail_headers = alloc.allocate_tail_prefill_headers(
                    n_tail, cur_pos, chunk.len(), quant, is_last_chunk, tail_reduce_last_chunk,
                    tail_no_hidden,
                )?;
                mutated = true;
                let (h0, aux0, rows0, taps0, saw_ple0) = run_one_prefill_stage_subchunked(
                    head,
                    &head_headers,
                    cancel,
                    cur_pos,
                    chunk,
                    stage0_hidden,
                    stage0_aux,
                    row_width_u32,
                    hidden_dim,
                    quant,
                    requested_taps,
                )?;
                Ok(PipeChunkMsg {
                    chunk_idx,
                    pos: cur_pos,
                    hidden_encoded: h0,
                    aux: aux0,
                    rows: rows0,
                    taps: taps0,
                    saw_ple: saw_ple0,
                    tail_headers,
                })
            })();
            match step {
                Ok(msg) => {
                    cur_pos += chunk.len() as u32;
                    macro_off += chunk.len();
                    if tx0.send(msg).is_err() {
                        break;
                    }
                }
                Err(e) => {
                    abort.store(true, Ordering::Release);
                    s0_err = Some(e);
                    break;
                }
            }
        }
        drop(tx0);

        let mut last_msg: Option<PipeChunkMsg> = None;
        let mut saw_any_ple = false;
        while let Ok(msg) = done_rx.recv() {
            saw_any_ple |= msg.saw_ple;
            last_msg = Some(msg);
        }

        if let Some(e) = join_worker_handles(handles, s0_err) {
            return Err(e);
        }
        let last = last_msg.context("multi-stage prefill pipeline produced no final chunk")?;
        Ok(PipelinePrefillOut {
            last_hidden_encoded: last.hidden_encoded,
            last_rows: last.rows,
            last_tap_blocks: last.taps,
            last_aux: last.aux,
            saw_any_ple,
            final_pos,
        })
    });

    (scope_res, mutated)
}
