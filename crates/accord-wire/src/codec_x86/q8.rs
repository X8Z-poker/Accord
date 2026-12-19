//! x86_64 AVX2 + F16C block-wise `Q8_0` activation codec kernels matching scalar `ggml`
//! ties-away-from-zero quantization bit-for-bit.
//!
//! Input: `[n_rows, row_width]` `f32` matrices or `Q8_0` wire byte slices (`row_width % 32 == 0`).
//! Output: 34-byte `Q8_0` blocks in `MaybeUninit<u8>` slices or decoded finite `f32` matrices.
//! Invariants: callers must verify `avx2` + `f16c` at runtime; entry assertions verify exact
//! block counts and row geometry before any raw pointer access.

use crate::codec::{FP16_MAX_FINITE, Q8_0_BLOCK, Q8_0_BLOCK_BYTES};
use crate::codec_simd::zero_uninit;
use anyhow::{bail, ensure};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Maximum valid `amax` bit pattern (`65504.0 * 127.0 = 8319008.0`, exact in `f32`).
/// Any sign-cleared `f32` with bits `> MAX_Q8_AMAX_BITS` is either non-finite (`>= 0x7F80_0000`)
/// or overflows `FP16_MAX_FINITE` when divided by `127.0`.
const MAX_Q8_AMAX_BITS: u32 = (FP16_MAX_FINITE * 127.0f32).to_bits();

/// Largest `f32` strictly less than `0.5` (`0.5 - 2^-25 = 0.49999997`).
/// Adding this to `|y|` under IEEE-754 ties-to-even produces `>= k + 1` iff `|y| >= k + 0.5`
/// for all `|y| in [0.0, 127.5]`, giving bit-exact ties-away-from-zero without `vroundps`.
const HALF_MINUS_1ULP: f32 = f32::from_bits(0x3EFF_FFFF);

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

/// Branchless AVX2 ties-away-from-zero quantization matching `(v * id).round().clamp(-127.0, 127.0) as i8`
/// bit-for-bit (including `±0.49999997`, `±0.5`, `±1.5`, `±126.5`, `±127.49`, `±127.5`).
///
/// # Safety
/// - The current CPU must support the `avx2` target feature.
/// - Performs only register-to-register SIMD arithmetic with no memory accesses.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn quantize_8_ties_away(
    v: __m256,
    id_v: __m256,
    sign_mask: __m256,
    abs_mask: __m256,
    half_m1_v: __m256,
    max_v: __m256,
) -> __m256i {
    let y = _mm256_mul_ps(v, id_v);
    let sign = _mm256_and_ps(y, sign_mask);
    let ay = _mm256_and_ps(y, abs_mask);
    let biased = _mm256_min_ps(_mm256_add_ps(ay, half_m1_v), max_v);
    let signed = _mm256_or_ps(biased, sign);
    _mm256_cvttps_epi32(signed)
}

/// Encode `[n_rows, row_width]` `f32` activations into `Q8_0` blocks in `dst` using AVX2 + F16C.
///
/// # Safety
/// - The current CPU must support the `avx2` and `f16c` target features.
/// - `row_width % Q8_0_BLOCK == 0`, `src.len() == n_rows * row_width`, and
///   `dst.len() == (n_rows * row_width / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES` (verified by entry assertions).
#[target_feature(enable = "avx2", enable = "f16c")]
pub(crate) unsafe fn encode_q8_0_avx2_f16c(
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
    let abs_mask_i = _mm256_set1_epi32(0x7FFF_FFFFu32 as i32);
    let abs_mask_f = _mm256_castsi256_ps(abs_mask_i);
    let sign_mask_f = _mm256_castsi256_ps(_mm256_set1_epi32(0x8000_0000u32 as i32));
    let half_m1_v = _mm256_set1_ps(HALF_MINUS_1ULP);
    let max_v = _mm256_set1_ps(127.0);
    let perm_idx = _mm256_setr_epi32(0, 4, 2, 6, 1, 5, 3, 7);

    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    for global_blk in 0..total_blocks {
        // SAFETY: `global_blk < total_blocks` and `src.len() == total_blocks * 32`,
        // so `src_ptr.add(global_blk * 32)` has 32 readable `f32`s.
        let bp = unsafe { src_ptr.add(global_blk * Q8_0_BLOCK) };
        // SAFETY: `bp` points to 32 readable `f32`s (+0/+8/+16/+24 are in bounds).
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm256_loadu_ps(bp),
                _mm256_loadu_ps(bp.add(8)),
                _mm256_loadu_ps(bp.add(16)),
                _mm256_loadu_ps(bp.add(24)),
            )
        };

        let a0 = _mm256_and_si256(_mm256_castps_si256(v0), abs_mask_i);
        let a1 = _mm256_and_si256(_mm256_castps_si256(v1), abs_mask_i);
        let a2 = _mm256_and_si256(_mm256_castps_si256(v2), abs_mask_i);
        let a3 = _mm256_and_si256(_mm256_castps_si256(v3), abs_mask_i);

        // Unsigned integer max on sign-cleared IEEE-754 floats simultaneously finds the exact
        // maximum magnitude and propagates any Inf/NaN bit pattern (>= 0x7F80_0000).
        let m = _mm256_max_epu32(_mm256_max_epu32(a0, a1), _mm256_max_epu32(a2, a3));
        let m4 = _mm_max_epu32(
            _mm256_castsi256_si128(m),
            _mm256_extracti128_si256::<1>(m),
        );
        let m2 = _mm_max_epu32(m4, _mm_shuffle_epi32::<0x0E>(m4));
        let m1 = _mm_max_epu32(m2, _mm_shuffle_epi32::<0x01>(m2));
        let amax_bits = _mm_cvtsi128_si32(m1) as u32;
        if amax_bits > MAX_Q8_AMAX_BITS {
            return fail_q8_encode_amax(amax_bits, global_blk, blocks_per_row, row_offset);
        }
        // SAFETY: `global_blk < total_blocks` and `dst.len() == total_blocks * Q8_0_BLOCK_BYTES`.
        let out_ptr = unsafe { dst_ptr.add(global_blk * Q8_0_BLOCK_BYTES) };
        if amax_bits == 0 {
            // SAFETY: `out_ptr` has `Q8_0_BLOCK_BYTES` writable `MaybeUninit<u8>` elements.
            zero_uninit(unsafe { std::slice::from_raw_parts_mut(out_ptr, Q8_0_BLOCK_BYTES) });
            continue;
        }
        let d = f32::from_bits(amax_bits) / 127.0f32;
        let id = 1.0f32 / d;
        if !id.is_finite() {
            // SAFETY: `out_ptr` has `Q8_0_BLOCK_BYTES` writable `MaybeUninit<u8>` elements.
            zero_uninit(unsafe { std::slice::from_raw_parts_mut(out_ptr, Q8_0_BLOCK_BYTES) });
            continue;
        }
        // Guaranteed finite because `amax_bits <= MAX_Q8_AMAX_BITS` => `d <= FP16_MAX_FINITE`.
        let scale_bits =
            _mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT)) as u16;
        let sb = scale_bits.to_le_bytes();

        let id_v = _mm256_set1_ps(id);
        // SAFETY: executing inside `#[target_feature(enable = "avx2", enable = "f16c")]`.
        let (q0, q1, q2, q3) = unsafe {
            (
                quantize_8_ties_away(v0, id_v, sign_mask_f, abs_mask_f, half_m1_v, max_v),
                quantize_8_ties_away(v1, id_v, sign_mask_f, abs_mask_f, half_m1_v, max_v),
                quantize_8_ties_away(v2, id_v, sign_mask_f, abs_mask_f, half_m1_v, max_v),
                quantize_8_ties_away(v3, id_v, sign_mask_f, abs_mask_f, half_m1_v, max_v),
            )
        };

        // Pack 4x8 i32 -> 32 sequential i8 with a single cross-lane VPERMD.
        let p02 = _mm256_packs_epi32(q0, q2);
        let p13 = _mm256_packs_epi32(q1, q3);
        let raw = _mm256_packs_epi16(p02, p13);
        let packed = _mm256_permutevar8x32_epi32(raw, perm_idx);
        // SAFETY: `out_ptr` points to 34 writable `MaybeUninit<u8>` bytes; writing 2 scale bytes
        // at +0..+2 and 32 quantized bytes at +2..+34 stays strictly in bounds.
        unsafe {
            let ob = out_ptr as *mut u8;
            *ob = sb[0];
            *ob.add(1) = sb[1];
            _mm256_storeu_si256(ob.add(2) as *mut __m256i, packed);
        }
    }
    Ok(())
}

/// Decode `Q8_0` blocks from `src` into `[n_rows, row_width]` `f32` values using AVX2 + F16C.
///
/// Processes 2 blocks (64 elements) per loop iteration with batched F16C scale conversion and
/// deferred non-finite scale checking so OoO execution hides load and conversion latency.
///
/// # Safety
/// - The current CPU must support the `avx2` and `f16c` target features.
/// - `row_width % Q8_0_BLOCK == 0`, `dst.len() == n_rows * row_width`, and
///   `src.len() == (n_rows * row_width / Q8_0_BLOCK) * Q8_0_BLOCK_BYTES` (verified by entry assertions).
#[target_feature(enable = "avx2", enable = "f16c")]
pub(crate) unsafe fn decode_q8_0_avx2_f16c(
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

            let packed_scales = (sb0 as u32) | ((sb1 as u32) << 16);
            let scales_ps = _mm_cvtph_ps(_mm_cvtsi32_si128(packed_scales as i32));
            let scale_v0 = _mm256_broadcastss_ps(scales_ps);
            let scale_v1 = _mm256_broadcastss_ps(_mm_shuffle_ps::<0x55>(scales_ps, scales_ps));

            let lo16_0 = _mm_loadu_si128(s0.add(2) as *const __m128i);
            let hi16_0 = _mm_loadu_si128(s0.add(18) as *const __m128i);
            let lo16_1 = _mm_loadu_si128(s1.add(2) as *const __m128i);
            let hi16_1 = _mm_loadu_si128(s1.add(18) as *const __m128i);

            let a0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16_0));
            let a1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo16_0)));
            let a2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16_0));
            let a3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi16_0)));

            let b0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16_1));
            let b1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo16_1)));
            let b2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16_1));
            let b3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi16_1)));

            _mm256_storeu_ps(d0, _mm256_mul_ps(a0, scale_v0));
            _mm256_storeu_ps(d0.add(8), _mm256_mul_ps(a1, scale_v0));
            _mm256_storeu_ps(d0.add(16), _mm256_mul_ps(a2, scale_v0));
            _mm256_storeu_ps(d0.add(24), _mm256_mul_ps(a3, scale_v0));

            _mm256_storeu_ps(d1, _mm256_mul_ps(b0, scale_v1));
            _mm256_storeu_ps(d1.add(8), _mm256_mul_ps(b1, scale_v1));
            _mm256_storeu_ps(d1.add(16), _mm256_mul_ps(b2, scale_v1));
            _mm256_storeu_ps(d1.add(24), _mm256_mul_ps(b3, scale_v1));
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
            let scale_v = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(sb as i32)));
            let lo16 = _mm_loadu_si128(s.add(2) as *const __m128i);
            let hi16 = _mm_loadu_si128(s.add(18) as *const __m128i);
            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo16));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo16)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi16));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi16)));
            _mm256_storeu_ps(d, _mm256_mul_ps(q0, scale_v));
            _mm256_storeu_ps(d.add(8), _mm256_mul_ps(q1, scale_v));
            _mm256_storeu_ps(d.add(16), _mm256_mul_ps(q2, scale_v));
            _mm256_storeu_ps(d.add(24), _mm256_mul_ps(q3, scale_v));
        }
    }

    if bad_scales != 0 {
        return fail_q8_decode_scale(src, blocks_per_row, row_offset);
    }
    Ok(())
}
