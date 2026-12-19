//! x86_64 AVX2 + F16C floating-point (`F32`, `BF16`, `F16`) wire codec kernels.
//!
//! Input: finite `f32` slices or little-endian wire byte slices with exact length invariants.
//! Output: wire-encoded bytes in `MaybeUninit<u8>` slices or decoded finite `f32` slices.
//! Invariants: callers must verify `avx2` (and `f16c` for `F16`) at runtime; each kernel
//! asserts exact slice lengths before raw pointer loads/stores and batches non-finite
//! detection via bitwise OR accumulation + a single `_mm256_testz_si256`, scanning for the
//! exact offending element only on the cold error path.

use crate::codec::WireDType;
use crate::codec_simd::{fail_bad_float_in, fail_bad_float_wire, write_bytes_uninit};
use anyhow::ensure;
use half::{bf16, f16};
use std::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Encode `src` `f32` elements as little-endian wire `F32` bytes into `dst` using AVX2.
///
/// # Safety
/// - The current CPU must support the `avx2` target feature.
/// - `dst.len()` must equal `src.len() * 4` (verified by an entry assertion).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_f32_avx2(
    src: &[f32],
    elem_offset: usize,
    dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    let n = src.len();
    assert_eq!(dst.len(), n * 4);
    let exp_mask = _mm256_set1_epi32(0x7F80_0000u32 as i32);
    let mut bad = _mm256_setzero_si256();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr() as *mut u8;
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n = src.len()` guarantees 32 readable `f32`s (128 bytes) at `src_ptr.add(i)`.
        let (v0, v1, v2, v3) = unsafe {
            (
                _mm256_loadu_si256(src_ptr.add(i) as *const __m256i),
                _mm256_loadu_si256(src_ptr.add(i + 8) as *const __m256i),
                _mm256_loadu_si256(src_ptr.add(i + 16) as *const __m256i),
                _mm256_loadu_si256(src_ptr.add(i + 24) as *const __m256i),
            )
        };
        let nf0 = _mm256_cmpeq_epi32(_mm256_and_si256(v0, exp_mask), exp_mask);
        let nf1 = _mm256_cmpeq_epi32(_mm256_and_si256(v1, exp_mask), exp_mask);
        let nf2 = _mm256_cmpeq_epi32(_mm256_and_si256(v2, exp_mask), exp_mask);
        let nf3 = _mm256_cmpeq_epi32(_mm256_and_si256(v3, exp_mask), exp_mask);
        bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_or_si256(nf0, nf1), _mm256_or_si256(nf2, nf3)));
        // SAFETY: `dst.len() == n * 4` and `i + 32 <= n` guarantee 128 writable bytes at `dst_ptr.add(i * 4)`.
        unsafe {
            let dp = dst_ptr.add(i * 4);
            _mm256_storeu_si256(dp as *mut __m256i, v0);
            _mm256_storeu_si256(dp.add(32) as *mut __m256i, v1);
            _mm256_storeu_si256(dp.add(64) as *mut __m256i, v2);
            _mm256_storeu_si256(dp.add(96) as *mut __m256i, v3);
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n = src.len()` guarantees 8 readable `f32`s (32 bytes) at `src_ptr.add(i)`.
        let v = unsafe { _mm256_loadu_si256(src_ptr.add(i) as *const __m256i) };
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(v, exp_mask), exp_mask));
        // SAFETY: `dst.len() == n * 4` and `i + 8 <= n` guarantee 32 writable bytes at `dst_ptr.add(i * 4)`.
        unsafe { _mm256_storeu_si256(dst_ptr.add(i * 4) as *mut __m256i, v) };
        i += 8;
    }
    if _mm256_testz_si256(bad, bad) == 0 {
        return fail_bad_float_in(WireDType::F32, &src[..i], elem_offset);
    }
    while i < n {
        let v = src[i];
        ensure!(v.is_finite(), "non-finite F32 input at element {}: {v}", elem_offset + i);
        write_bytes_uninit(&mut dst[i * 4..i * 4 + 4], &v.to_le_bytes());
        i += 1;
    }
    Ok(())
}

/// Decode little-endian wire `F32` bytes from `src` into `dst` using AVX2.
///
/// # Safety
/// - The current CPU must support the `avx2` target feature.
/// - `src.len()` must equal `dst.len() * 4` (verified by an entry assertion).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode_f32_avx2(
    src: &[u8],
    elem_offset: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    let n = dst.len();
    assert_eq!(src.len(), n * 4);
    let exp_mask = _mm256_set1_epi32(0x7F80_0000u32 as i32);
    let mut bad = _mm256_setzero_si256();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        // SAFETY: `src.len() == n * 4` and `i + 32 <= n` guarantee 128 readable bytes at `src_ptr.add(i * 4)`.
        let (v0, v1, v2, v3) = unsafe {
            let sp = src_ptr.add(i * 4);
            (
                _mm256_loadu_si256(sp as *const __m256i),
                _mm256_loadu_si256(sp.add(32) as *const __m256i),
                _mm256_loadu_si256(sp.add(64) as *const __m256i),
                _mm256_loadu_si256(sp.add(96) as *const __m256i),
            )
        };
        let nf0 = _mm256_cmpeq_epi32(_mm256_and_si256(v0, exp_mask), exp_mask);
        let nf1 = _mm256_cmpeq_epi32(_mm256_and_si256(v1, exp_mask), exp_mask);
        let nf2 = _mm256_cmpeq_epi32(_mm256_and_si256(v2, exp_mask), exp_mask);
        let nf3 = _mm256_cmpeq_epi32(_mm256_and_si256(v3, exp_mask), exp_mask);
        bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_or_si256(nf0, nf1), _mm256_or_si256(nf2, nf3)));
        // SAFETY: `i + 32 <= n = dst.len()` guarantees 32 writable `f32`s (128 bytes) at `dst_ptr.add(i)`.
        unsafe {
            let dp = dst_ptr.add(i);
            _mm256_storeu_si256(dp as *mut __m256i, v0);
            _mm256_storeu_si256(dp.add(8) as *mut __m256i, v1);
            _mm256_storeu_si256(dp.add(16) as *mut __m256i, v2);
            _mm256_storeu_si256(dp.add(24) as *mut __m256i, v3);
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `src.len() == n * 4` and `i + 8 <= n` guarantee 32 readable bytes at `src_ptr.add(i * 4)`.
        let v = unsafe { _mm256_loadu_si256(src_ptr.add(i * 4) as *const __m256i) };
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi32(_mm256_and_si256(v, exp_mask), exp_mask));
        // SAFETY: `i + 8 <= n = dst.len()` guarantees 8 writable `f32`s (32 bytes) at `dst_ptr.add(i)`.
        unsafe { _mm256_storeu_si256(dst_ptr.add(i) as *mut __m256i, v) };
        i += 8;
    }
    if _mm256_testz_si256(bad, bad) == 0 {
        return fail_bad_float_wire(WireDType::F32, &src[..i * 4], elem_offset);
    }
    while i < n {
        let off = i * 4;
        let v = f32::from_le_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]);
        ensure!(v.is_finite(), "incoming non-finite F32 at element {}", elem_offset + i);
        dst[i] = v;
        i += 1;
    }
    Ok(())
}

/// Encode `src` `f32` elements as little-endian wire `BF16` bytes into `dst` using AVX2.
///
/// # Safety
/// - The current CPU must support the `avx2` target feature.
/// - `dst.len()` must equal `src.len() * 2` (verified by an entry assertion).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn encode_bf16_avx2(
    src: &[f32],
    elem_offset: usize,
    dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    let n = src.len();
    assert_eq!(dst.len(), n * 2);
    let f32_exp_mask = _mm256_set1_epi32(0x7F80_0000u32 as i32);
    let bf_exp_mask = _mm256_set1_epi16(0x7F80u16 as i16);
    let round_base = _mm256_set1_epi32(0x0000_7FFF);
    let one_i32 = _mm256_set1_epi32(1);
    let mut bad = _mm256_setzero_si256();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr() as *mut u8;
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n = src.len()` guarantees 16 readable `f32`s (64 bytes) at `src_ptr.add(i)`.
        let (v0, v1) = unsafe {
            (
                _mm256_loadu_si256(src_ptr.add(i) as *const __m256i),
                _mm256_loadu_si256(src_ptr.add(i + 8) as *const __m256i),
            )
        };
        let nf0 = _mm256_cmpeq_epi32(_mm256_and_si256(v0, f32_exp_mask), f32_exp_mask);
        let nf1 = _mm256_cmpeq_epi32(_mm256_and_si256(v1, f32_exp_mask), f32_exp_mask);
        let lsb0 = _mm256_and_si256(_mm256_srli_epi32(v0, 16), one_i32);
        let lsb1 = _mm256_and_si256(_mm256_srli_epi32(v1, 16), one_i32);
        let r0 = _mm256_srli_epi32(_mm256_add_epi32(v0, _mm256_add_epi32(round_base, lsb0)), 16);
        let r1 = _mm256_srli_epi32(_mm256_add_epi32(v1, _mm256_add_epi32(round_base, lsb1)), 16);
        let packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(r0, r1), 0xD8);
        let bnf = _mm256_cmpeq_epi16(_mm256_and_si256(packed, bf_exp_mask), bf_exp_mask);
        bad = _mm256_or_si256(bad, _mm256_or_si256(_mm256_or_si256(nf0, nf1), bnf));
        // SAFETY: `dst.len() == n * 2` and `i + 16 <= n` guarantee 32 writable bytes at `dst_ptr.add(i * 2)`.
        unsafe { _mm256_storeu_si256(dst_ptr.add(i * 2) as *mut __m256i, packed) };
        i += 16;
    }
    if _mm256_testz_si256(bad, bad) == 0 {
        return fail_bad_float_in(WireDType::Bf16, &src[..i], elem_offset);
    }
    while i < n {
        let v = src[i];
        ensure!(v.is_finite(), "non-finite BF16 input at element {}: {v}", elem_offset + i);
        let b = bf16::from_f32(v);
        ensure!(b.is_finite(), "BF16 conversion overflowed to non-finite at element {}: {v}", elem_offset + i);
        write_bytes_uninit(&mut dst[i * 2..i * 2 + 2], &b.to_le_bytes());
        i += 1;
    }
    Ok(())
}

/// Decode little-endian wire `BF16` bytes from `src` into `dst` using AVX2.
///
/// # Safety
/// - The current CPU must support the `avx2` target feature.
/// - `src.len()` must equal `dst.len() * 2` (verified by an entry assertion).
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn decode_bf16_avx2(
    src: &[u8],
    elem_offset: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    let n = dst.len();
    assert_eq!(src.len(), n * 2);
    let bf_exp_mask = _mm256_set1_epi16(0x7F80u16 as i16);
    let mut bad = _mm256_setzero_si256();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `src.len() == n * 2` and `i + 16 <= n` guarantee 32 readable bytes at `src_ptr.add(i * 2)`.
        let h256 = unsafe { _mm256_loadu_si256(src_ptr.add(i * 2) as *const __m256i) };
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi16(_mm256_and_si256(h256, bf_exp_mask), bf_exp_mask));
        let f0 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(h256)), 16);
        let f1 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256::<1>(h256)), 16);
        // SAFETY: `i + 16 <= n = dst.len()` guarantees 16 writable `f32`s (64 bytes) at `dst_ptr.add(i)`.
        unsafe {
            _mm256_storeu_si256(dst_ptr.add(i) as *mut __m256i, f0);
            _mm256_storeu_si256(dst_ptr.add(i + 8) as *mut __m256i, f1);
        }
        i += 16;
    }
    if i + 8 <= n {
        // SAFETY: `src.len() == n * 2` and `i + 8 <= n` guarantee 16 readable bytes at `src_ptr.add(i * 2)`.
        let h = unsafe { _mm_loadu_si128(src_ptr.add(i * 2) as *const __m128i) };
        let mask128 = _mm256_castsi256_si128(bf_exp_mask);
        let nf128 = _mm_cmpeq_epi16(_mm_and_si128(h, mask128), mask128);
        bad = _mm256_or_si256(bad, _mm256_zextsi128_si256(nf128));
        let f = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
        // SAFETY: `i + 8 <= n = dst.len()` guarantees 8 writable `f32`s (32 bytes) at `dst_ptr.add(i)`.
        unsafe { _mm256_storeu_si256(dst_ptr.add(i) as *mut __m256i, f) };
        i += 8;
    }
    if _mm256_testz_si256(bad, bad) == 0 {
        return fail_bad_float_wire(WireDType::Bf16, &src[..i * 2], elem_offset);
    }
    while i < n {
        let off = i * 2;
        let h = bf16::from_le_bytes([src[off], src[off + 1]]);
        ensure!(h.is_finite(), "incoming non-finite BF16 at element {}", elem_offset + i);
        dst[i] = h.to_f32();
        i += 1;
    }
    Ok(())
}

/// Encode `src` `f32` elements as little-endian wire `F16` bytes into `dst` using AVX2 + F16C.
///
/// # Safety
/// - The current CPU must support the `avx2` and `f16c` target features.
/// - `dst.len()` must equal `src.len() * 2` (verified by an entry assertion).
#[target_feature(enable = "avx2", enable = "f16c")]
pub(crate) unsafe fn encode_f16_avx2_f16c(
    src: &[f32],
    elem_offset: usize,
    dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    let n = src.len();
    assert_eq!(dst.len(), n * 2);
    let f16_exp_mask = _mm256_set1_epi16(0x7C00u16 as i16);
    let mut bad = _mm256_setzero_si256();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr() as *mut u8;
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n = src.len()` guarantees 16 readable `f32`s (64 bytes) at `src_ptr.add(i)`.
        let (vf0, vf1) = unsafe { (_mm256_loadu_ps(src_ptr.add(i)), _mm256_loadu_ps(src_ptr.add(i + 8))) };
        let h0 = _mm256_cvtps_ph(vf0, _MM_FROUND_TO_NEAREST_INT);
        let h1 = _mm256_cvtps_ph(vf1, _MM_FROUND_TO_NEAREST_INT);
        let h256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(h0), h1);
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi16(_mm256_and_si256(h256, f16_exp_mask), f16_exp_mask));
        // SAFETY: `dst.len() == n * 2` and `i + 16 <= n` guarantee 32 writable bytes at `dst_ptr.add(i * 2)`.
        unsafe { _mm256_storeu_si256(dst_ptr.add(i * 2) as *mut __m256i, h256) };
        i += 16;
    }
    if i + 8 <= n {
        // SAFETY: `i + 8 <= n = src.len()` guarantees 8 readable `f32`s (32 bytes) at `src_ptr.add(i)`.
        let vf = unsafe { _mm256_loadu_ps(src_ptr.add(i)) };
        let h = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
        let mask128 = _mm256_castsi256_si128(f16_exp_mask);
        let hnf128 = _mm_cmpeq_epi16(_mm_and_si128(h, mask128), mask128);
        bad = _mm256_or_si256(bad, _mm256_zextsi128_si256(hnf128));
        // SAFETY: `dst.len() == n * 2` and `i + 8 <= n` guarantee 16 writable bytes at `dst_ptr.add(i * 2)`.
        unsafe { _mm_storeu_si128(dst_ptr.add(i * 2) as *mut __m128i, h) };
        i += 8;
    }
    if _mm256_testz_si256(bad, bad) == 0 {
        return fail_bad_float_in(WireDType::F16, &src[..i], elem_offset);
    }
    while i < n {
        let v = src[i];
        ensure!(v.is_finite(), "non-finite F16 input at element {}: {v}", elem_offset + i);
        let h = f16::from_f32(v);
        ensure!(h.is_finite(), "F16 conversion overflowed to non-finite at element {}: {v}", elem_offset + i);
        write_bytes_uninit(&mut dst[i * 2..i * 2 + 2], &h.to_le_bytes());
        i += 1;
    }
    Ok(())
}

/// Decode little-endian wire `F16` bytes from `src` into `dst` using AVX2 + F16C.
///
/// # Safety
/// - The current CPU must support the `avx2` and `f16c` target features.
/// - `src.len()` must equal `dst.len() * 2` (verified by an entry assertion).
#[target_feature(enable = "avx2", enable = "f16c")]
pub(crate) unsafe fn decode_f16_avx2_f16c(
    src: &[u8],
    elem_offset: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    let n = dst.len();
    assert_eq!(src.len(), n * 2);
    let f16_exp_mask = _mm256_set1_epi16(0x7C00u16 as i16);
    let mut bad = _mm256_setzero_si256();
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `src.len() == n * 2` and `i + 16 <= n` guarantee 32 readable bytes at `src_ptr.add(i * 2)`.
        let h256 = unsafe { _mm256_loadu_si256(src_ptr.add(i * 2) as *const __m256i) };
        bad = _mm256_or_si256(bad, _mm256_cmpeq_epi16(_mm256_and_si256(h256, f16_exp_mask), f16_exp_mask));
        let f0 = _mm256_cvtph_ps(_mm256_castsi256_si128(h256));
        let f1 = _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(h256));
        // SAFETY: `i + 16 <= n = dst.len()` guarantees 16 writable `f32`s (64 bytes) at `dst_ptr.add(i)`.
        unsafe {
            _mm256_storeu_ps(dst_ptr.add(i), f0);
            _mm256_storeu_ps(dst_ptr.add(i + 8), f1);
        }
        i += 16;
    }
    if i + 8 <= n {
        // SAFETY: `src.len() == n * 2` and `i + 8 <= n` guarantee 16 readable bytes at `src_ptr.add(i * 2)`.
        let h = unsafe { _mm_loadu_si128(src_ptr.add(i * 2) as *const __m128i) };
        let mask128 = _mm256_castsi256_si128(f16_exp_mask);
        let hnf128 = _mm_cmpeq_epi16(_mm_and_si128(h, mask128), mask128);
        bad = _mm256_or_si256(bad, _mm256_zextsi128_si256(hnf128));
        let f = _mm256_cvtph_ps(h);
        // SAFETY: `i + 8 <= n = dst.len()` guarantees 8 writable `f32`s (32 bytes) at `dst_ptr.add(i)`.
        unsafe { _mm256_storeu_ps(dst_ptr.add(i), f) };
        i += 8;
    }
    if _mm256_testz_si256(bad, bad) == 0 {
        return fail_bad_float_wire(WireDType::F16, &src[..i * 2], elem_offset);
    }
    while i < n {
        let off = i * 2;
        let h = f16::from_le_bytes([src[off], src[off + 1]]);
        ensure!(h.is_finite(), "incoming non-finite F16 at element {}", elem_offset + i);
        dst[i] = h.to_f32();
        i += 1;
    }
    Ok(())
}
