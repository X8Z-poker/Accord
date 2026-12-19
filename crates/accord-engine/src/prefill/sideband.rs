//! Per-token `AuxBlock` and `TapBlock` slicing and concatenation helpers across heterogeneous
//! stage `max_chunk` boundaries.
//!
//! Inputs: `AuxBlock` / `TapBlock` slices and token row ranges.
//! Outputs: sub-chunked or coalesced sideband blocks.
//! Invariants: preserves exact descriptor metadata and rejects row-count or byte-length mismatches.

use accord_wire::{AuxBlock, AuxKind, TapBlock, WireDType};
use anyhow::{Context, ensure};

/// Returns `true` when `aux` is empty or every block is a numeric per-token `AuxKind::Ple`
/// matrix whose `dim0 == expected_rows`, making it safe to slice and re-concatenate across
/// heterogeneous stage `max_chunk` boundaries.
pub(crate) fn is_sliceable_per_token_aux(aux: &[AuxBlock], expected_rows: usize) -> bool {
    aux.iter().all(|b| {
        b.kind == AuxKind::Ple
            && b.dtype != WireDType::None
            && (b.dim0 as usize) == expected_rows
    })
}

/// Slice per-token `AuxBlock`s (currently numeric `AuxKind::Ple` `[total_rows, dim1]`) to the
/// half-open token range `off .. off + sub_nt`.
pub(crate) fn slice_per_token_aux(
    aux: &[AuxBlock],
    off: usize,
    sub_nt: usize,
    total_rows: usize,
) -> anyhow::Result<Vec<AuxBlock>> {
    if aux.is_empty() {
        return Ok(Vec::new());
    }
    if off == 0 && sub_nt == total_rows {
        return Ok(aux.to_vec());
    }
    let mut out = Vec::with_capacity(aux.len());
    for b in aux {
        ensure!(
            b.kind == AuxKind::Ple && b.dtype != WireDType::None && (b.dim0 as usize) == total_rows,
            "cannot slice non-per-token AuxBlock ({:?}, {:?}, dim0={}) across sub-chunks (total_rows={total_rows})",
            b.kind,
            b.dtype,
            b.dim0
        );
        let row_bytes = b.dtype.encoded_matrix_bytes(1, b.dim1 as usize)?;
        let expected_total = row_bytes
            .checked_mul(total_rows)
            .context("AuxBlock total byte len overflow")?;
        ensure!(
            b.data.len() == expected_total,
            "AuxBlock byte len {} != expected {expected_total}",
            b.data.len()
        );
        let start = off
            .checked_mul(row_bytes)
            .context("AuxBlock slice start overflow")?;
        let end = (off + sub_nt)
            .checked_mul(row_bytes)
            .context("AuxBlock slice end overflow")?;
        out.push(AuxBlock {
            kind: b.kind,
            dtype: b.dtype,
            aux_flags: b.aux_flags,
            target_layer: b.target_layer,
            dim0: u32::try_from(sub_nt).context("sub-chunk dim0 overflow")?,
            dim1: b.dim1,
            data: b.data[start..end].to_vec(),
        });
    }
    Ok(out)
}

/// Slice per-token `TapBlock`s (`[total_rows, tap_width]`) to the half-open token range
/// `off .. off + sub_nt`.
pub(crate) fn slice_tap_blocks(
    taps: &[TapBlock],
    off: usize,
    sub_nt: usize,
    total_rows: usize,
) -> anyhow::Result<Vec<TapBlock>> {
    if taps.is_empty() {
        return Ok(Vec::new());
    }
    if off == 0 && sub_nt == total_rows {
        return Ok(taps.to_vec());
    }
    let mut out = Vec::with_capacity(taps.len());
    for tb in taps {
        ensure!(
            (tb.desc.n_rows as usize) == total_rows,
            "cannot slice TapBlock layer {} with n_rows={} across sub-chunks (total_rows={total_rows})",
            tb.desc.layer_id,
            tb.desc.n_rows
        );
        let row_bytes = tb
            .desc
            .dtype
            .encoded_matrix_bytes(1, tb.desc.tap_width as usize)?;
        let expected_total = row_bytes
            .checked_mul(total_rows)
            .context("TapBlock total byte len overflow")?;
        ensure!(
            tb.data.len() == expected_total,
            "TapBlock layer {} byte len {} != expected {expected_total}",
            tb.desc.layer_id,
            tb.data.len()
        );
        let start = off
            .checked_mul(row_bytes)
            .context("TapBlock slice start overflow")?;
        let end = (off + sub_nt)
            .checked_mul(row_bytes)
            .context("TapBlock slice end overflow")?;
        let mut desc = tb.desc;
        desc.n_rows = u32::try_from(sub_nt).context("sub-chunk tap n_rows overflow")?;
        out.push(TapBlock {
            desc,
            data: tb.data[start..end].to_vec(),
        });
    }
    Ok(out)
}

/// Concatenate sub-chunk `TapBlock` rows in-place, preserving `TapDescriptor` metadata and
/// updating `desc.n_rows` to the cumulative macro-block row count.
pub(crate) fn concat_tap_blocks(
    accum: &mut Vec<TapBlock>,
    next: Vec<TapBlock>,
) -> anyhow::Result<()> {
    if next.is_empty() {
        return Ok(());
    }
    if accum.is_empty() {
        *accum = next;
        return Ok(());
    }
    ensure!(
        accum.len() == next.len(),
        "sub-chunk TapBlock count mismatch: {} vs {}",
        accum.len(),
        next.len()
    );
    for tb in next {
        let acc = accum
            .iter_mut()
            .find(|a| a.desc.layer_id == tb.desc.layer_id)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "sub-chunk returned unexpected tap layer {}",
                    tb.desc.layer_id
                )
            })?;
        ensure!(
            acc.desc.owner_stage_id == tb.desc.owner_stage_id
                && acc.desc.tap_order == tb.desc.tap_order
                && acc.desc.dtype == tb.desc.dtype
                && acc.desc.tap_width == tb.desc.tap_width,
            "sub-chunk TapDescriptor mismatch on layer {}",
            tb.desc.layer_id
        );
        acc.data.extend_from_slice(&tb.data);
        acc.desc.n_rows = acc
            .desc
            .n_rows
            .checked_add(tb.desc.n_rows)
            .context("concatenated TapBlock n_rows overflow")?;
    }
    Ok(())
}

/// Concatenate sub-chunk per-token `AuxBlock`s (`AuxKind::Ple`) into macro-block `AuxBlock`s.
pub(crate) fn concat_aux_blocks(
    accum: &mut Vec<AuxBlock>,
    next: Vec<AuxBlock>,
) -> anyhow::Result<()> {
    if next.is_empty() {
        ensure!(
            accum.is_empty(),
            "sub-chunk AuxBlock presence mismatch: accumulated {} blocks, next had 0",
            accum.len()
        );
        return Ok(());
    }
    if accum.is_empty() {
        *accum = next;
        return Ok(());
    }
    ensure!(
        accum.len() == next.len(),
        "sub-chunk AuxBlock count mismatch: {} vs {}",
        accum.len(),
        next.len()
    );
    for (acc, b) in accum.iter_mut().zip(next) {
        ensure!(
            acc.kind == AuxKind::Ple
                && b.kind == AuxKind::Ple
                && acc.dtype == b.dtype
                && acc.dtype != WireDType::None
                && acc.aux_flags == b.aux_flags
                && acc.target_layer == b.target_layer
                && acc.dim1 == b.dim1,
            "cannot concatenate non-Ple or mismatched AuxBlock ({:?} vs {:?}) across sub-chunks",
            acc.kind,
            b.kind
        );
        acc.data.extend_from_slice(&b.data);
        acc.dim0 = acc
            .dim0
            .checked_add(b.dim0)
            .context("concatenated AuxBlock dim0 overflow")?;
    }
    Ok(())
}
