//! Remote tap decoding and outgoing tap collection/validation helpers for `accord-wire-c`.
//!
//! Role: validates and decodes incoming borrowed ACRD `TapBlockRef` / `AuxBlockRef` remote taps
//! into contiguous `f32` buffers + C-ABI `AcrdTapView` descriptors, and validates engine-emitted
//! `AcrdTapOut` slices from `on_collect_taps` into borrowed `(TapDescriptor, &[f32])` entries for
//! direct quantization into the outbound frame buffer without per-tap `Vec<u8>` allocations.
//! Inputs: borrowed wire `TapBlockRef` / `AuxBlockRef` slices or C-ABI `AcrdTapOut` pointer + count,
//! request token count, owned tap list, stage id, wire dtype, and row width bounds.
//! Outputs: populated `AcrdTapView` descriptors or a stack-backed `CollectedTaps` slice.
//! Invariants: rejects `WireDType::None`, null/unaligned pointers, unowned layers, invalid
//! `tap_order`, out-of-bounds widths/rows, `> MAX_OWNED_TAPS`, and arithmetic overflows.

use crate::ffi_types::{AcrdForwardView, AcrdTapOut, AcrdTapView, OnCollectTapsFn};
use crate::session::{callback_err_msg, encode_error_code};
use accord_wire::{
    AuxBlockRef, MAX_OWNED_TAPS, Q8_0_BLOCK, TapBlockRef, TapDescriptor, WireDType, WireErrorCode,
    decode_rows,
};
use anyhow::{Context, ensure};
use std::ffi::{c_char, c_void};
use std::mem::MaybeUninit;

/// Fixed-capacity stack buffer of validated borrowed tap descriptors and `f32` slices
/// (zero heap allocations and no stack zero-fill when empty).
pub(crate) struct CollectedTaps<'a> {
    items: [MaybeUninit<(TapDescriptor, &'a [f32])>; MAX_OWNED_TAPS],
    len: usize,
}

impl<'a> CollectedTaps<'a> {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            items: [const { MaybeUninit::uninit() }; MAX_OWNED_TAPS],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, item: (TapDescriptor, &'a [f32])) {
        debug_assert!(self.len < MAX_OWNED_TAPS);
        self.items[self.len].write(item);
        self.len += 1;
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[(TapDescriptor, &'a [f32])] {
        // SAFETY: `0..self.len` entries were initialized via `push`, and `MaybeUninit<T>` is
        // `#[repr(transparent)]` with identical layout to `T`.
        unsafe {
            std::slice::from_raw_parts(
                self.items.as_ptr() as *const (TapDescriptor, &'a [f32]),
                self.len,
            )
        }
    }
}

pub(crate) fn decode_remote_taps_from_blocks(
    taps: &[TapBlockRef<'_>],
    n_tokens: u32,
    row_width_u32: u32,
    f32_buf: &mut Vec<f32>,
    views: &mut Vec<AcrdTapView>,
) -> anyhow::Result<()> {
    views.clear();
    if taps.is_empty() {
        return Ok(());
    }
    ensure!(
        taps.len() <= MAX_OWNED_TAPS,
        "remote_taps count {} exceeds MAX_OWNED_TAPS ({MAX_OWNED_TAPS})",
        taps.len()
    );
    let mut total_elems = 0usize;
    let mut spans = [(0usize, 0usize); MAX_OWNED_TAPS];
    for (idx, tap) in taps.iter().enumerate() {
        ensure!(
            tap.desc.dtype != WireDType::None,
            "remote_tap layer {} has WireDType::None",
            tap.desc.layer_id
        );
        ensure!(
            tap.desc.tap_width > 0 && tap.desc.tap_width <= row_width_u32,
            "remote_tap layer {} tap_width {} out of bounds 1..={row_width_u32}",
            tap.desc.layer_id,
            tap.desc.tap_width
        );
        ensure!(
            tap.desc.n_rows <= n_tokens,
            "remote_tap layer {} n_rows {} > request n_tokens {n_tokens}",
            tap.desc.layer_id,
            tap.desc.n_rows
        );
        let elems = (tap.desc.n_rows as usize)
            .checked_mul(tap.desc.tap_width as usize)
            .context("remote_tap f32 element count overflow")?;
        let next_total = total_elems
            .checked_add(elems)
            .context("remote_taps total f32 element count overflow")?;
        spans[idx] = (total_elems, elems);
        total_elems = next_total;
    }
    if f32_buf.len() < total_elems {
        f32_buf.resize(total_elems, 0.0);
    }
    for (tap, &(offset, elems)) in taps.iter().zip(&spans[..taps.len()]) {
        if elems > 0 {
            decode_rows(
                tap.desc.dtype,
                tap.data,
                tap.desc.n_rows as usize,
                tap.desc.tap_width as usize,
                &mut f32_buf[offset..offset + elems],
            )?;
        }
    }
    let base_ptr = f32_buf.as_ptr();
    views.reserve(taps.len());
    for (tap, &(offset, elems)) in taps.iter().zip(&spans[..taps.len()]) {
        let data_f32 = if elems == 0 {
            std::ptr::null()
        } else {
            // SAFETY: `f32_buf` was resized to `total_elems` and `offset + elems <= total_elems`
            // with `elems > 0`, so `base_ptr.add(offset)` lies within the `f32_buf` allocation.
            unsafe { base_ptr.add(offset) }
        };
        views.push(AcrdTapView {
            layer_id: tap.desc.layer_id,
            tap_order: tap.desc.tap_order,
            _pad0: 0,
            owner_stage_id: tap.desc.owner_stage_id,
            tap_width: tap.desc.tap_width,
            n_rows: tap.desc.n_rows,
            data_f32,
        });
    }
    Ok(())
}

pub(crate) fn decode_remote_taps_from_aux(
    aux: &[AuxBlockRef<'_>],
    n_tokens: u32,
    row_width_u32: u32,
    f32_buf: &mut Vec<f32>,
    views: &mut Vec<AcrdTapView>,
) -> anyhow::Result<()> {
    views.clear();
    let mut tap_indices = [0usize; MAX_OWNED_TAPS];
    let mut n_taps = 0usize;
    for (idx, block) in aux.iter().enumerate() {
        if block.is_remote_tap() {
            ensure!(
                n_taps < MAX_OWNED_TAPS,
                "aux remote_taps count exceeds MAX_OWNED_TAPS ({MAX_OWNED_TAPS})"
            );
            tap_indices[n_taps] = idx;
            n_taps += 1;
        }
    }
    if n_taps == 0 {
        return Ok(());
    }
    let mut total_elems = 0usize;
    let mut spans = [(0usize, 0usize); MAX_OWNED_TAPS];
    for (pos, &aux_idx) in tap_indices[..n_taps].iter().enumerate() {
        let block = &aux[aux_idx];
        ensure!(
            block.dtype != WireDType::None,
            "aux remote_tap layer {} has WireDType::None",
            block.target_layer
        );
        ensure!(
            block.dim1 > 0 && block.dim1 <= row_width_u32,
            "aux remote_tap layer {} tap_width {} out of bounds 1..={row_width_u32}",
            block.target_layer,
            block.dim1
        );
        ensure!(
            block.dim0 <= n_tokens,
            "aux remote_tap layer {} n_rows {} > request n_tokens {n_tokens}",
            block.target_layer,
            block.dim0
        );
        let elems = (block.dim0 as usize)
            .checked_mul(block.dim1 as usize)
            .context("aux remote_tap f32 element count overflow")?;
        let next_total = total_elems
            .checked_add(elems)
            .context("aux remote_taps total f32 element count overflow")?;
        spans[pos] = (total_elems, elems);
        total_elems = next_total;
    }
    if f32_buf.len() < total_elems {
        f32_buf.resize(total_elems, 0.0);
    }
    for (&aux_idx, &(offset, elems)) in tap_indices[..n_taps].iter().zip(&spans[..n_taps]) {
        let block = &aux[aux_idx];
        if elems > 0 {
            decode_rows(
                block.dtype,
                block.data,
                block.dim0 as usize,
                block.dim1 as usize,
                &mut f32_buf[offset..offset + elems],
            )?;
        }
    }
    let base_ptr = f32_buf.as_ptr();
    views.reserve(n_taps);
    for (idx, (&aux_idx, &(offset, elems))) in tap_indices[..n_taps]
        .iter()
        .zip(&spans[..n_taps])
        .enumerate()
    {
        let block = &aux[aux_idx];
        let data_f32 = if elems == 0 {
            std::ptr::null()
        } else {
            // SAFETY: `f32_buf` was resized to `total_elems` and `offset + elems <= total_elems`
            // with `elems > 0`, so `base_ptr.add(offset)` lies within the `f32_buf` allocation.
            unsafe { base_ptr.add(offset) }
        };
        views.push(AcrdTapView {
            layer_id: block.target_layer,
            tap_order: idx as u8,
            _pad0: 0,
            owner_stage_id: 0,
            tap_width: block.dim1,
            n_rows: block.dim0,
            data_f32,
        });
    }
    Ok(())
}

/// Validate C-ABI `AcrdTapOut` entries returned by `on_collect_taps` into borrowed
/// `(TapDescriptor, &[f32])` slices for direct wire encoding without intermediate `Vec<u8>`s.
///
/// # Safety
/// When `n_taps > 0`, caller must guarantee that if `taps_ptr` is non-null and aligned, it points
/// to `n_taps` initialized `AcrdTapOut` entries whose non-null, aligned `data_f32` pointers each
/// reference `n_rows * tap_width` readable `f32` elements for the entire lifetime `'a`.
pub(crate) unsafe fn collect_validated_taps<'a>(
    taps_ptr: *const AcrdTapOut,
    n_taps: usize,
    owned_tap_layers: &[u32],
    owner_stage_id: u16,
    out_quant: WireDType,
    expected_n_rows: u32,
    max_tap_width: u32,
) -> anyhow::Result<CollectedTaps<'a>> {
    ensure!(
        n_taps <= MAX_OWNED_TAPS,
        "on_collect_taps returned n_taps {n_taps} > MAX_OWNED_TAPS ({MAX_OWNED_TAPS})"
    );
    ensure!(
        n_taps <= owned_tap_layers.len(),
        "on_collect_taps returned n_taps {n_taps} > owned_tap_layers.len() ({})",
        owned_tap_layers.len()
    );
    let mut blocks = CollectedTaps::new();
    if n_taps == 0 {
        return Ok(blocks);
    }
    ensure!(
        !taps_ptr.is_null() && taps_ptr.is_aligned(),
        "on_collect_taps returned null or unaligned taps pointer with n_taps {n_taps}"
    );
    // SAFETY: `taps_ptr` is verified non-null and aligned for `AcrdTapOut`, and
    // `n_taps <= owned_tap_layers.len() <= MAX_OWNED_TAPS`.
    let raw_taps = unsafe { std::slice::from_raw_parts(taps_ptr, n_taps) };
    let mut seen_keys = [(0u32, 0u8); MAX_OWNED_TAPS];
    let mut seen_len = 0usize;

    for tap in raw_taps {
        ensure!(
            owned_tap_layers.contains(&tap.layer_id),
            "on_collect_taps returned unowned layer_id {} (owned: {:?})",
            tap.layer_id,
            owned_tap_layers
        );
        ensure!(
            (tap.tap_order as usize) < MAX_OWNED_TAPS,
            "on_collect_taps layer {} tap_order {} >= MAX_OWNED_TAPS ({MAX_OWNED_TAPS})",
            tap.layer_id,
            tap.tap_order
        );
        let key = (tap.layer_id, tap.tap_order);
        ensure!(
            !seen_keys[..seen_len].contains(&key),
            "on_collect_taps returned duplicate tap (layer_id={}, tap_order={})",
            tap.layer_id,
            tap.tap_order
        );
        seen_keys[seen_len] = key;
        seen_len += 1;
        ensure!(
            tap.n_rows == expected_n_rows,
            "on_collect_taps layer {} n_rows {} != request n_tokens {expected_n_rows}",
            tap.layer_id,
            tap.n_rows
        );
        ensure!(
            tap.tap_width > 0 && tap.tap_width <= max_tap_width,
            "on_collect_taps layer {} tap_width {} out of bounds 1..={max_tap_width}",
            tap.layer_id,
            tap.tap_width
        );
        if out_quant == WireDType::Q8_0 {
            ensure!(
                (tap.tap_width as usize) % Q8_0_BLOCK == 0,
                "on_collect_taps layer {} tap_width {} must be a multiple of {Q8_0_BLOCK} for Q8_0",
                tap.layer_id,
                tap.tap_width
            );
        }
        let elems = (tap.n_rows as usize)
            .checked_mul(tap.tap_width as usize)
            .context("on_collect_taps n_rows * tap_width overflow")?;
        let byte_len = elems
            .checked_mul(std::mem::size_of::<f32>())
            .context("on_collect_taps byte length overflow")?;
        ensure!(
            byte_len <= isize::MAX as usize,
            "on_collect_taps layer {} byte length {byte_len} exceeds isize::MAX",
            tap.layer_id
        );
        ensure!(
            !tap.data_f32.is_null() && tap.data_f32.is_aligned(),
            "on_collect_taps layer {} returned null or unaligned data_f32",
            tap.layer_id
        );
        // SAFETY: `tap.data_f32` is verified non-null and aligned for `f32`, `byte_len <= isize::MAX`,
        // and the C callback guarantees `elems` readable `f32` values until the next callback call.
        let rows_f32 = unsafe { std::slice::from_raw_parts(tap.data_f32, elems) };
        let desc = TapDescriptor {
            layer_id: tap.layer_id,
            tap_order: tap.tap_order,
            dtype: out_quant,
            owner_stage_id,
            tap_width: tap.tap_width,
            n_rows: tap.n_rows,
        };
        blocks.push((desc, rows_f32));
    }
    Ok(blocks)
}

/// Invoke optional `on_collect_taps` callback when `requested_taps` and `owned_tap_layers` are
/// non-empty, validating the returned taps into borrowed `(TapDescriptor, &[f32])` entries.
///
/// # Safety
/// Caller guarantees `user_ctx` and `on_collect_taps` are valid C-ABI callback pointers matching
/// `AcrdStageCallbacks`, `view` remains valid for `'a`, and no further callback on `user_ctx` is
/// invoked while the returned [`CollectedTaps`] is still alive.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn maybe_collect_forward_taps<'a>(
    on_collect_taps: OnCollectTapsFn,
    user_ctx: *mut c_void,
    view: &'a AcrdForwardView,
    requested_taps: &[TapDescriptor],
    owned_tap_layers: &[u32],
    stage_id: u16,
    out_quant: WireDType,
    n_tokens: u32,
    row_width_u32: u32,
    err_buf: &mut [u8],
) -> Result<CollectedTaps<'a>, (WireErrorCode, String)> {
    if requested_taps.is_empty() || owned_tap_layers.is_empty() {
        return Ok(CollectedTaps::new());
    }
    let Some(on_collect) = on_collect_taps else {
        return Ok(CollectedTaps::new());
    };
    let mut taps_ptr: *const AcrdTapOut = std::ptr::null();
    let mut n_taps: usize = 0;
    err_buf[0] = 0;
    // SAFETY: Caller guarantees `on_collect`, `user_ctx`, and `view` are valid for this call.
    let tap_rc = unsafe {
        on_collect(
            user_ctx,
            view,
            &mut taps_ptr,
            &mut n_taps,
            err_buf.as_mut_ptr() as *mut c_char,
            err_buf.len(),
        )
    };
    if tap_rc != 0 {
        return Err((
            WireErrorCode::InternalError,
            callback_err_msg("on_collect_taps", tap_rc, err_buf),
        ));
    }
    // SAFETY: `on_collect` succeeded and guarantees `taps_ptr` and `data_f32` remain valid until
    // the next callback on `user_ctx`, which caller ensures does not occur during `'a`.
    unsafe {
        collect_validated_taps(
            taps_ptr,
            n_taps,
            owned_tap_layers,
            stage_id,
            out_quant,
            n_tokens,
            row_width_u32,
        )
    }
    .map_err(|e| (encode_error_code(&e), format!("{e:#}")))
}
