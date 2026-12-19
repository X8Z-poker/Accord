//! AArch64 NEON (+ runtime `fp16`) block-wise `Q8_0` activation codec kernels matching scalar
//! `ggml` ties-away-from-zero quantization bit-for-bit.
//!
//! Input: `[n_rows, row_width]` `f32` matrices or `Q8_0` wire byte slices (`row_width % 32 == 0`).
//! Output: 34-byte `Q8_0` blocks in `MaybeUninit<u8>` slices or decoded finite `f32` matrices.
//! Invariants: baseline NEON kernels run on all little-endian AArch64 targets; `*_fp16`
//! entry points require `is_aarch64_feature_detected!("fp16")`. Hardware `vcvtaq_s32_f32`
//! (`FCVTAS`) provides exact IEEE-754 ties-away-from-zero rounding matching `f32::round()`.

use crate::codec::{FP16_MAX_FINITE, Q8_0_BLOCK, Q8_0_BLOCK_BYTES};
use crate::codec_simd::zero_uninit;
use anyhow::{bail, ensure};
use std::arch::aarch64::*;
use std::arch::asm;
use std::mem::MaybeUninit;

/// Maximum valid `amax` bit pattern (`65504.0 * 127.0 = 8319008.0`, exact in `f32`).
const MAX_Q8_AMAX_BITS: u32 = (FP16_MAX_FINITE * 127.0f32).to_bits();

#[cold]
fn fail_q8_encode_amax(
    amax_bits: u32,
    global_blk: usize,
    blocks_per_row: usize,
    row_offset: usize,
) -> anyhow::Result<()> {
    let row_idx = row_offset + global_blk / blocks_per_row;
    let blk_idx = global_blk % blocks_per_row;
    ensure!(
        amax_bits < 0x7F80_0000,
        "non-finite Q8_0 input at row {row_idx} block {blk_idx}"
    );
    let amax = f32::from_bits(amax_bits);
    let d = amax / 127.0f32;
    bail!(
        "Q8_0 f16 scale overflow at row {row_idx} block {blk_idx}: amax={amax}, d={d}"
    )
}

#[cold]
fn fail_q8_decode_scale(
    src: &[u8],
    blocks_per_row: usize,
    row_offset: usize,
) -> anyhow::Result<()> {
    for (global_blk, s_blk) in src.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
        let scale_bits = u16::from_le_bytes([s_blk[0], s_blk[1]]);
        if (scale_bits & 0x7C00) == 0x7C00 {
            let row_idx = row_offset + global_blk / blocks_per_row;
            let blk_idx = global_blk % blocks_per_row;
            bail!("incoming non-finite Q8_0 f16 scale at row {row_idx} block {blk_idx}");
        }
    }
    bail!("incoming non-finite Q8_0 f16 scale near row {row_offset}")
}

/// Convert a single finite `f32` to IEEE-754 `f16` bits using baseline ARMv8.0-A `fcvt` + `umov`.
#[inline(always)]
unsafe fn f32_to_f16_bits_base(d: f32) -> u16 {
    let out: u32;
    // SAFETY: `fcvt h, s` and `umov w, v.h[0]` are baseline ARMv8.0-A instructions.
    unsafe {
        asm!(
            "fcvt {tmp:h}, {inp:s}",
            "umov {out:w}, {tmp:v}.h[0]",
            inp = in(vreg) d,
            tmp = lateout(vreg) _,
            out = lateout(reg) out,
            options(pure, nomem, nostack),
        );
    }
    out as u16
}

/// Convert a single finite `f32` to IEEE-754 `f16` bits using `FEAT_FP16` `fcvt` + `fmov`.
///
/// # Safety
/// - The current CPU must support the `fp16` target feature (`FMOV Wd, Hn`).
#[inline]
#[target_feature(enable = "fp16")]
unsafe fn f32_to_f16_bits_fp16(d: f32) -> u16 {
    let out: u32;
    // SAFETY: caller verified `fp16`, so `fcvt h, s` and `fmov w, h` are valid.
    unsafe {
        asm!(
            "fcvt {tmp:h}, {inp:s}",
            "fmov {out:w}, {tmp:h}",
            inp = in(vreg) d,
            tmp = lateout(vreg) _,
            out = lateout(reg) out,
            options(pure, nomem, nostack),
        );
    }
    out as u16
}

/// Widen 2 packed IEEE-754 `f16` bit patterns in `(sb0, sb1)` into lane 0 and lane 1 of `float32x4_t`.
#[inline(always)]
unsafe fn f16x2_bits_to_f32x4(sb0: u16, sb1: u16) -> float32x4_t {
    let packed = (sb0 as u64) | ((sb1 as u64) << 16);
    let out: float32x4_t;
    // SAFETY: `vcreate_u16` and `fcvtl Vd.4S, Vn.4H` are baseline ARMv8.0-A NEON operations.
    unsafe {
        let h = vcreate_u16(packed);
        asm!(
            "fcvtl {out:v}.4s, {inp:v}.4h",
            inp = in(vreg) h,
            out = lateout(vreg) out,
            options(pure, nomem, nostack),
        );
    }
    out
}

/// Core NEON `Q8_0` encoder parameterized by `USE_FP16_FMOV` for the scalar scale conversion.
///
/// # Safety
/// - If `USE_FP16_FMOV` is true, the current CPU must support `fp16`.
/// - `row_width % Q8_0_BLOCK == 0`, `src.len() == n_rows * row_width`, and
///   `dst.len() == (n_rows * row_width / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES`.
#[inline(always)]
unsafe fn encode_q8_0_neon_impl<const USE_FP16_FMOV: bool>(
    src: &[f32],
    n_rows: usize,
    row_width: usize,
    row_offset: usize,
    dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    debug_assert_eq!(MAX_Q8_AMAX_BITS, (FP16_MAX_FINITE * 127.0f32).to_bits());
    assert_eq!(row_width % Q8_0_BLOCK, 0);
    let total_elems = n_rows
        .checked_mul(row_width)
        .expect("Q8_0 element count overflow");
    assert_eq!(src.len(), total_elems);
    let blocks_per_row = row_width / Q8_0_BLOCK;
    let total_blocks = total_elems / Q8_0_BLOCK;
    assert_eq!(
        dst.len(),
        total_blocks
            .checked_mul(Q8_0_BLOCK_BYTES)
            .expect("Q8_0 byte count overflow")
    );
    if total_blocks == 0 {
        return Ok(());
    }

    // SAFETY: `vdupq_n_u32` and `vdupq_n_s8` are baseline ARMv8.0-A NEON register splats.
    let (abs_mask, min_i8) = unsafe { (vdupq_n_u32(0x7FFF_FFFF), vdupq_n_s8(-127)) };
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    for global_blk in 0..total_blocks {
        // SAFETY: `global_blk < total_blocks` guarantees 32 readable `f32`s at `bp` and 34 writable
        // `MaybeUninit<u8>` bytes at `out_ptr`.
        let (v0, v1, v2, v3, v4, v5, v6, v7, amax_bits) = unsafe {
            let bp = src_ptr.add(global_blk * Q8_0_BLOCK);
            let v0 = vld1q_f32(bp);
            let v1 = vld1q_f32(bp.add(4));
            let v2 = vld1q_f32(bp.add(8));
            let v3 = vld1q_f32(bp.add(12));
            let v4 = vld1q_f32(bp.add(16));
            let v5 = vld1q_f32(bp.add(20));
            let v6 = vld1q_f32(bp.add(24));
            let v7 = vld1q_f32(bp.add(28));

            let a0 = vandq_u32(vreinterpretq_u32_f32(v0), abs_mask);
            let a1 = vandq_u32(vreinterpretq_u32_f32(v1), abs_mask);
            let a2 = vandq_u32(vreinterpretq_u32_f32(v2), abs_mask);
            let a3 = vandq_u32(vreinterpretq_u32_f32(v3), abs_mask);
            let a4 = vandq_u32(vreinterpretq_u32_f32(v4), abs_mask);
            let a5 = vandq_u32(vreinterpretq_u32_f32(v5), abs_mask);
            let a6 = vandq_u32(vreinterpretq_u32_f32(v6), abs_mask);
            let a7 = vandq_u32(vreinterpretq_u32_f32(v7), abs_mask);

            let m01 = vmaxq_u32(a0, a1);
            let m23 = vmaxq_u32(a2, a3);
            let m45 = vmaxq_u32(a4, a5);
            let m67 = vmaxq_u32(a6, a7);
            let m = vmaxq_u32(vmaxq_u32(m01, m23), vmaxq_u32(m45, m67));
            (v0, v1, v2, v3, v4, v5, v6, v7, vmaxvq_u32(m))
        };

        if amax_bits > MAX_Q8_AMAX_BITS {
            return fail_q8_encode_amax(amax_bits, global_blk, blocks_per_row, row_offset);
        }
        // SAFETY: `global_blk < total_blocks` and `dst.len() == total_blocks * Q8_0_BLOCK_BYTES`.
        let out_ptr = unsafe { dst_ptr.add(global_blk * Q8_0_BLOCK_BYTES) };
        if amax_bits == 0 {
            // SAFETY: `out_ptr` has `Q8_0_BLOCK_BYTES` writable `MaybeUninit<u8>` bytes.
            zero_uninit(unsafe { std::slice::from_raw_parts_mut(out_ptr, Q8_0_BLOCK_BYTES) });
            continue;
        }
        let d = f32::from_bits(amax_bits) / 127.0f32;
        let id = 1.0f32 / d;
        if !id.is_finite() {
            // SAFETY: `out_ptr` has `Q8_0_BLOCK_BYTES` writable `MaybeUninit<u8>` bytes.
            zero_uninit(unsafe { std::slice::from_raw_parts_mut(out_ptr, Q8_0_BLOCK_BYTES) });
            continue;
        }
        // SAFETY: `USE_FP16_FMOV` is only true when called from `encode_q8_0_neon_fp16`.
        let scale_bits = if USE_FP16_FMOV {
            unsafe { f32_to_f16_bits_fp16(d) }
        } else {
            unsafe { f32_to_f16_bits_base(d) }
        };
        let sb = scale_bits.to_le_bytes();

        // SAFETY: `vcvtaq_s32_f32` (`FCVTAS`) performs exact round-to-nearest ties-away-from-zero
        // matching `(v * id).round()`, `vqmovn` saturates to `[-128, 127]`, and `vmaxq_s8(..., -127)`
        // clamps to `[-127, 127]`. Writes stay within 34 bytes at `out_ptr`.
        unsafe {
            let id_v = vdupq_n_f32(id);
            let q0 = vcvtaq_s32_f32(vmulq_f32(v0, id_v));
            let q1 = vcvtaq_s32_f32(vmulq_f32(v1, id_v));
            let q2 = vcvtaq_s32_f32(vmulq_f32(v2, id_v));
            let q3 = vcvtaq_s32_f32(vmulq_f32(v3, id_v));
            let q4 = vcvtaq_s32_f32(vmulq_f32(v4, id_v));
            let q5 = vcvtaq_s32_f32(vmulq_f32(v5, id_v));
            let q6 = vcvtaq_s32_f32(vmulq_f32(v6, id_v));
            let q7 = vcvtaq_s32_f32(vmulq_f32(v7, id_v));

            let p01 = vqmovn_high_s32(vqmovn_s32(q0), q1);
            let p23 = vqmovn_high_s32(vqmovn_s32(q2), q3);
            let p45 = vqmovn_high_s32(vqmovn_s32(q4), q5);
            let p67 = vqmovn_high_s32(vqmovn_s32(q6), q7);

            let lo16 = vmaxq_s8(vqmovn_high_s16(vqmovn_s16(p01), p23), min_i8);
            let hi16 = vmaxq_s8(vqmovn_high_s16(vqmovn_s16(p45), p67), min_i8);

            let ob = out_ptr as *mut u8;
            *ob = sb[0];
            *ob.add(1) = sb[1];
            vst1q_u8(ob.add(2), vreinterpretq_u8_s8(lo16));
            vst1q_u8(ob.add(18), vreinterpretq_u8_s8(hi16));
        }
    }
    Ok(())
}

/// Core NEON `Q8_0` 2x-unrolled decoder shared by baseline and `fp16` entry points.
///
/// # Safety
/// - `row_width % Q8_0_BLOCK == 0`, `dst.len() == n_rows * row_width`, and
///   `src.len() == (n_rows * row_width / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES`.
#[inline(always)]
unsafe fn decode_q8_0_neon_impl(
    src: &[u8],
    n_rows: usize,
    row_width: usize,
    row_offset: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    assert_eq!(row_width % Q8_0_BLOCK, 0);
    let total_elems = n_rows
        .checked_mul(row_width)
        .expect("Q8_0 element count overflow");
    assert_eq!(dst.len(), total_elems);
    let blocks_per_row = row_width / Q8_0_BLOCK;
    let total_blocks = n_rows
        .checked_mul(blocks_per_row)
        .expect("Q8_0 block count overflow");
    assert_eq!(
        src.len(),
        total_blocks
            .checked_mul(Q8_0_BLOCK_BYTES)
            .expect("Q8_0 byte count overflow")
    );
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut bad_scales = 0u32;
    let mut blk = 0usize;

    while blk + 2 <= total_blocks {
        // SAFETY: `blk + 2 <= total_blocks` guarantees 68 readable bytes at `s0` and 64 writable `f32`s at `d0`.
        unsafe {
            let s0 = src_ptr.add(blk * Q8_0_BLOCK_BYTES);
            let s1 = s0.add(Q8_0_BLOCK_BYTES);
            let d0 = dst_ptr.add(blk * Q8_0_BLOCK);
            let d1 = d0.add(Q8_0_BLOCK);

            let sb0 = u16::from_le_bytes([*s0, *s0.add(1)]);
            let sb1 = u16::from_le_bytes([*s1, *s1.add(1)]);
            bad_scales |= (((sb0 & 0x7C00) == 0x7C00) as u32)
                | (((sb1 & 0x7C00) == 0x7C00) as u32);

            let scales = f16x2_bits_to_f32x4(sb0, sb1);
            let sv0 = vdupq_laneq_f32::<0>(scales);
            let sv1 = vdupq_laneq_f32::<1>(scales);

            let a_lo = vreinterpretq_s8_u8(vld1q_u8(s0.add(2)));
            let a_hi = vreinterpretq_s8_u8(vld1q_u8(s0.add(18)));
            let b_lo = vreinterpretq_s8_u8(vld1q_u8(s1.add(2)));
            let b_hi = vreinterpretq_s8_u8(vld1q_u8(s1.add(18)));

            let a0 = vmovl_s8(vget_low_s8(a_lo));
            let a1 = vmovl_high_s8(a_lo);
            let a2 = vmovl_s8(vget_low_s8(a_hi));
            let a3 = vmovl_high_s8(a_hi);

            let b0 = vmovl_s8(vget_low_s8(b_lo));
            let b1 = vmovl_high_s8(b_lo);
            let b2 = vmovl_s8(vget_low_s8(b_hi));
            let b3 = vmovl_high_s8(b_hi);

            vst1q_f32(d0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), sv0));
            vst1q_f32(d0.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a0)), sv0));
            vst1q_f32(d0.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), sv0));
            vst1q_f32(d0.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a1)), sv0));
            vst1q_f32(d0.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a2))), sv0));
            vst1q_f32(d0.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a2)), sv0));
            vst1q_f32(d0.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a3))), sv0));
            vst1q_f32(d0.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(a3)), sv0));

            vst1q_f32(d1, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b0))), sv1));
            vst1q_f32(d1.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(b0)), sv1));
            vst1q_f32(d1.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b1))), sv1));
            vst1q_f32(d1.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(b1)), sv1));
            vst1q_f32(d1.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b2))), sv1));
            vst1q_f32(d1.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(b2)), sv1));
            vst1q_f32(d1.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(b3))), sv1));
            vst1q_f32(d1.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(b3)), sv1));
        }
        blk += 2;
    }

    if blk < total_blocks {
        // SAFETY: `blk < total_blocks` guarantees 34 readable bytes at `s` and 32 writable `f32`s at `d`.
        unsafe {
            let s = src_ptr.add(blk * Q8_0_BLOCK_BYTES);
            let d = dst_ptr.add(blk * Q8_0_BLOCK);
            let sb = u16::from_le_bytes([*s, *s.add(1)]);
            bad_scales |= ((sb & 0x7C00) == 0x7C00) as u32;
            let sv = vdupq_laneq_f32::<0>(f16x2_bits_to_f32x4(sb, 0));

            let q_lo = vreinterpretq_s8_u8(vld1q_u8(s.add(2)));
            let q_hi = vreinterpretq_s8_u8(vld1q_u8(s.add(18)));
            let w0 = vmovl_s8(vget_low_s8(q_lo));
            let w1 = vmovl_high_s8(q_lo);
            let w2 = vmovl_s8(vget_low_s8(q_hi));
            let w3 = vmovl_high_s8(q_hi);

            vst1q_f32(d, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w0))), sv));
            vst1q_f32(d.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w0)), sv));
            vst1q_f32(d.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w1))), sv));
            vst1q_f32(d.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w1)), sv));
            vst1q_f32(d.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w2))), sv));
            vst1q_f32(d.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w2)), sv));
            vst1q_f32(d.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w3))), sv));
            vst1q_f32(d.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(w3)), sv));
        }
    }

    if bad_scales != 0 {
        return fail_q8_decode_scale(src, blocks_per_row, row_offset);
    }
    Ok(())
}

/// Encode `[n_rows, row_width]` `f32` activations into `Q8_0` blocks using baseline NEON.
///
/// # Safety
/// - Entry assertions enforce `row_width % 32 == 0` and exact `src`/`dst` lengths.
pub(crate) unsafe fn encode_q8_0_neon(
    src: &[f32],
    n_rows: usize,
    row_width: usize,
    row_offset: usize,
    dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    // SAFETY: baseline ARMv8.0-A NEON path does not require `fp16`.
    unsafe { encode_q8_0_neon_impl::<false>(src, n_rows, row_width, row_offset, dst) }
}

/// Encode `[n_rows, row_width]` `f32` activations into `Q8_0` blocks using NEON + `fp16`.
///
/// # Safety
/// - The current CPU must support the `fp16` target feature.
/// - Entry assertions enforce `row_width % 32 == 0` and exact `src`/`dst` lengths.
#[target_feature(enable = "fp16")]
pub(crate) unsafe fn encode_q8_0_neon_fp16(
    src: &[f32],
    n_rows: usize,
    row_width: usize,
    row_offset: usize,
    dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    // SAFETY: caller verified `fp16` at runtime.
    unsafe { encode_q8_0_neon_impl::<true>(src, n_rows, row_width, row_offset, dst) }
}

/// Decode `Q8_0` blocks from `src` into `[n_rows, row_width]` `f32` values using baseline NEON.
///
/// # Safety
/// - Entry assertions enforce `row_width % 32 == 0` and exact `src`/`dst` lengths.
pub(crate) unsafe fn decode_q8_0_neon(
    src: &[u8],
    n_rows: usize,
    row_width: usize,
    row_offset: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    // SAFETY: baseline ARMv8.0-A NEON path does not require `fp16`.
    unsafe { decode_q8_0_neon_impl(src, n_rows, row_width, row_offset, dst) }
}

/// Decode `Q8_0` blocks from `src` into `[n_rows, row_width]` `f32` values using NEON + `fp16`.
///
/// # Safety
/// - The current CPU must support the `fp16` target feature.
/// - Entry assertions enforce `row_width % 32 == 0` and exact `src`/`dst` lengths.
#[target_feature(enable = "fp16")]
pub(crate) unsafe fn decode_q8_0_neon_fp16(
    src: &[u8],
    n_rows: usize,
    row_width: usize,
    row_offset: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    // SAFETY: caller verified `fp16` at runtime.
    unsafe { decode_q8_0_neon_impl(src, n_rows, row_width, row_offset, dst) }
}
