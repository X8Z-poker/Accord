//! Per-stage prefill execution and heterogeneous sub-chunk splitting helpers.
//!
//! Inputs: connected stages, pre-allocated `OpHeader` slices, token chunks, and opaque sidebands.
//! Outputs: encoded hidden rows, `AuxBlock` / `TapBlock` responses, and `last_row_slice` extraction.
//! Invariants: preserves opaque zero-copy byte relay and strict per-stage sub-chunk coalescing.

use super::sideband::{concat_aux_blocks, concat_tap_blocks, slice_per_token_aux};
use crate::stage_client::{CancellationToken, ConnectedStage};
use accord_wire::{
    AuxBlock, AuxKind, OpHeader, PrefillChunkReq, TapBlock, TapDescriptor, WireDType, WireOp,
    encode_prefill_chunk_req_from_slices_into,
};
use anyhow::{Context, ensure};

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_one_prefill_stage(
    stage: &mut ConnectedStage,
    mut hdr: OpHeader,
    _pos: u32,
    next_pos: u32,
    chunk: &[u32],
    in_hidden_encoded: Option<Vec<u8>>,
    in_aux: Vec<AuxBlock>,
    row_width_u32: u32,
    hidden_dim: u32,
    expected_out_dtype: WireDType,
    requested_taps: &[TapDescriptor],
    tail_reduce: bool,
) -> anyhow::Result<(Vec<u8>, Vec<AuxBlock>, u32, Vec<TapBlock>, bool)> {
    let n_tokens = u32::try_from(chunk.len()).context("chunk len overflow")?;
    let expected_out_rows = if tail_reduce { 1 } else { n_tokens };
    let mut stage_taps = stage.filter_owned_taps(requested_taps);
    for st_tap in &mut stage_taps {
        st_tap.n_rows = n_tokens;
    }
    let hidden_encoded: &[u8] = match in_hidden_encoded.as_deref() {
        None => {
            hdr.dtype = WireDType::None;
            &[]
        }
        Some(bytes) => {
            hdr.dtype = expected_out_dtype;
            bytes
        }
    };
    let req_flags =
        PrefillChunkReq::wire_flags_for(hdr.dtype, !chunk.is_empty(), !in_aux.is_empty());
    let rsp = stage.exchange_activation_with(
        WireOp::PrefillChunk,
        req_flags,
        expected_out_dtype.flag_bits(),
        &hdr,
        expected_out_rows,
        n_tokens,
        row_width_u32,
        hidden_dim,
        next_pos,
        &stage_taps,
        expected_out_dtype,
        |buf| {
            encode_prefill_chunk_req_from_slices_into(
                &hdr,
                n_tokens,
                row_width_u32,
                &stage_taps,
                chunk,
                hidden_encoded,
                &in_aux,
                hidden_dim,
                buf,
            )
        },
    )?;
    let saw_ple = rsp.aux.iter().any(|b| b.kind == AuxKind::Ple);
    Ok((rsp.hidden_encoded, rsp.aux, rsp.out_rows, rsp.taps, saw_ple))
}

pub(crate) fn last_row_slice(hidden: &[f32], out_rows: u32, row_width: usize) -> Vec<f32> {
    if out_rows <= 1 || hidden.len() <= row_width {
        hidden.to_vec()
    } else {
        let start = ((out_rows as usize) - 1) * row_width;
        hidden[start..start + row_width].to_vec()
    }
}

/// Execute one stage over a macro-block `chunk` at `pos .. pos + chunk.len()`, splitting into
/// `sub_headers.len()` sub-chunks of at most `stage.ready.max_chunk` tokens whenever
/// `sub_headers.len() > 1`, and concatenating encoded hidden rows, `TapBlock`s, and per-token
/// `AuxBlock`s back to macro-block granularity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_one_prefill_stage_subchunked(
    stage: &mut ConnectedStage,
    sub_headers: &[(OpHeader, bool)],
    cancel: &CancellationToken,
    pos: u32,
    chunk: &[u32],
    in_hidden_encoded: Option<Vec<u8>>,
    in_aux: Vec<AuxBlock>,
    row_width_u32: u32,
    hidden_dim: u32,
    expected_out_dtype: WireDType,
    requested_taps: &[TapDescriptor],
) -> anyhow::Result<(Vec<u8>, Vec<AuxBlock>, u32, Vec<TapBlock>, bool)> {
    ensure!(!sub_headers.is_empty(), "sub_headers must not be empty");
    if sub_headers.len() == 1 {
        let (hdr, tail_reduce) = sub_headers[0];
        let n_tokens = u32::try_from(chunk.len()).context("chunk len overflow")?;
        let next_pos = pos.checked_add(n_tokens).context("prefill pos overflow")?;
        return run_one_prefill_stage(
            stage,
            hdr,
            pos,
            next_pos,
            chunk,
            in_hidden_encoded,
            in_aux,
            row_width_u32,
            hidden_dim,
            expected_out_dtype,
            requested_taps,
            tail_reduce,
        );
    }

    let c_s = (stage.ready.max_chunk as usize).max(1);
    let block_len = chunk.len();
    let row_bytes = expected_out_dtype.encoded_matrix_bytes(1, row_width_u32 as usize)?;
    if let Some(ref bytes) = in_hidden_encoded {
        let expected_in_bytes = row_bytes
            .checked_mul(block_len)
            .context("macro-block encoded byte len overflow")?;
        ensure!(
            bytes.len() == expected_in_bytes,
            "stage {} macro-block hidden byte len {} != expected {expected_in_bytes}",
            stage.spec.stage_id,
            bytes.len()
        );
    }

    let stage_tail_reduce = sub_headers.last().is_some_and(|&(_, tr)| tr);
    let mut accum_hidden = if stage_tail_reduce {
        Vec::with_capacity(row_bytes)
    } else {
        Vec::with_capacity(row_bytes.saturating_mul(block_len))
    };
    let mut accum_aux = Vec::new();
    let mut accum_rows = 0u32;
    let mut accum_taps = Vec::new();
    let mut saw_any_ple = false;

    for (sub_idx, &(hdr, sub_tail_reduce)) in sub_headers.iter().enumerate() {
        ensure!(!cancel.is_cancelled(), "prefill cancelled mid-chunk");
        let off = sub_idx * c_s;
        let sub_nt = (block_len - off).min(c_s);
        ensure!(sub_nt > 0, "empty sub-chunk computed for stage {}", stage.spec.stage_id);
        let sub_chunk = &chunk[off..off + sub_nt];
        let sub_pos = pos
            .checked_add(u32::try_from(off).context("sub-chunk offset overflow")?)
            .context("sub-chunk pos overflow")?;
        let sub_next_pos = sub_pos
            .checked_add(u32::try_from(sub_nt).context("sub-chunk len overflow")?)
            .context("sub-chunk next_pos overflow")?;
        let sub_hidden = in_hidden_encoded.as_ref().map(|bytes| {
            let start = off * row_bytes;
            let end = (off + sub_nt) * row_bytes;
            bytes[start..end].to_vec()
        });
        let sub_aux = slice_per_token_aux(&in_aux, off, sub_nt, block_len)?;
        let (h_enc, aux, rows, taps, saw_ple) = run_one_prefill_stage(
            stage,
            hdr,
            sub_pos,
            sub_next_pos,
            sub_chunk,
            sub_hidden,
            sub_aux,
            row_width_u32,
            hidden_dim,
            expected_out_dtype,
            requested_taps,
            sub_tail_reduce,
        )?;
        let is_last_sub = sub_idx + 1 == sub_headers.len();
        if stage_tail_reduce {
            if is_last_sub {
                accum_hidden = h_enc;
                accum_rows = rows;
            }
        } else {
            accum_hidden.extend_from_slice(&h_enc);
            accum_rows = accum_rows
                .checked_add(rows)
                .context("accumulated out_rows overflow")?;
        }
        concat_tap_blocks(&mut accum_taps, taps)?;
        concat_aux_blocks(&mut accum_aux, aux)?;
        saw_any_ple |= saw_ple;
    }

    Ok((accum_hidden, accum_aux, accum_rows, accum_taps, saw_any_ple))
}

/// Execute tail stages (`1..N`) over a macro-block, automatically splitting and coalescing across
/// heterogeneous per-stage `ready.max_chunk` limits.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_tail_prefill_stages_subchunked(
    tail_stages: &mut [ConnectedStage],
    stage_headers: &[Vec<(OpHeader, bool)>],
    cancel: &CancellationToken,
    pos: u32,
    chunk: &[u32],
    mut cur_hidden_encoded: Vec<u8>,
    mut cur_aux: Vec<AuxBlock>,
    row_width_u32: u32,
    hidden_dim: u32,
    expected_out_dtype: WireDType,
    requested_taps: &[TapDescriptor],
) -> anyhow::Result<(Vec<u8>, Vec<AuxBlock>, u32, Vec<TapBlock>, bool)> {
    ensure!(
        tail_stages.len() == stage_headers.len(),
        "tail stage header count {} != stage count {}",
        stage_headers.len(),
        tail_stages.len()
    );
    let mut taps_all = Vec::new();
    let mut saw_any_ple = false;
    let mut cur_rows = u32::try_from(chunk.len()).context("chunk len overflow")?;
    for (stage, sub_hdrs) in tail_stages.iter_mut().zip(stage_headers) {
        ensure!(!cancel.is_cancelled(), "prefill cancelled mid-chunk");
        let (h_enc, aux, rows, taps, saw_ple) = run_one_prefill_stage_subchunked(
            stage,
            sub_hdrs,
            cancel,
            pos,
            chunk,
            Some(cur_hidden_encoded),
            cur_aux,
            row_width_u32,
            hidden_dim,
            expected_out_dtype,
            requested_taps,
        )?;
        cur_hidden_encoded = h_enc;
        cur_aux = aux;
        cur_rows = rows;
        taps_all.extend(taps);
        saw_any_ple |= saw_ple;
    }
    Ok((cur_hidden_encoded, cur_aux, cur_rows, taps_all, saw_any_ple))
}
