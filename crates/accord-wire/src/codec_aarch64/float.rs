//! AArch64 NEON (+ runtime `fp16`) floating-point (`F32`, `BF16`, `F16`) wire codec kernels.
//!
//! Input: finite `f32` slices or little-endian wire byte slices with exact length invariants.
//! Output: wire-encoded bytes in `MaybeUninit<u8>` slices or decoded finite `f32` slices.
//! Invariants: asserts exact slice lengths before raw pointer loads/stores, accumulates
//! non-finite flags branchlessly across the SIMD loop via `vorrq` + a single `vmaxvq`,
//! and scans for the exact offending element only on the cold error path.

use crate::codec::WireDType;
use crate::codec_simd::{fail_bad_float_in, fail_bad_float_wire, write_bytes_uninit};
use anyhow::ensure;
use half::{bf16, f16};
use std::arch::aarch64::*;
use std::arch::asm;
use std::mem::MaybeUninit;

/// Convert 8 `f32` lanes into 8 IEEE-754 `f16` bit patterns using baseline ARMv8.0-A `fcvtn`/`fcvtn2`.
#[inline(always)]
unsafe fn f32x8_to_f16x8_bits(v0: float32x4_t, v1: float32x4_t) -> uint16x8_t {
    let out: uint16x8_t;
    // SAFETY: `fcvtn`/`fcvtn2` are mandatory ARMv8.0-A NEON instructions; early-clobber `out(vreg)`
    // ensures `out` does not alias `v0` or `v1` across the two instructions, and standard ABI
    // guarantees FPCR.RMode=0, FPCR.AHP=0.
    unsafe {
        asm!(
            "fcvtn {out:v}.4h, {v0:v}.4s",
            "fcvtn2 {out:v}.8h, {v1:v}.4s",
            v0 = in(vreg) v0,
            v1 = in(vreg) v1,
            out = out(vreg) out,
            options(pure, nomem, nostack),
        );
    }
    out
}

/// Convert 8 IEEE-754 `f16` bit patterns into 8 `f32` lanes using baseline ARMv8.0-A `fcvtl`/`fcvtl2`.
#[inline(always)]
unsafe fn f16x8_bits_to_f32x8(h: uint16x8_t) -> (float32x4_t, float32x4_t) {
    let (lo, hi): (float32x4_t, float32x4_t);
    // SAFETY: `fcvtl`/`fcvtl2` are mandatory ARMv8.0-A NEON instructions; early-clobber `out(vreg)`
    // on `lo` prevents aliasing `h` before `fcvtl2` reads it (`hi` is written last via `lateout`).
    unsafe {
        asm!(
            "fcvtl {lo:v}.4s, {h:v}.4h",
            "fcvtl2 {hi:v}.4s, {h:v}.8h",
            h = in(vreg) h,
            lo = out(vreg) lo,
            hi = lateout(vreg) hi,
            options(pure, nomem, nostack),
        );
    }
    (lo, hi)
}

/// Encode `src` `f32` elements as little-endian wire `F32` bytes into `dst` using NEON.
///
/// # Safety
/// - `dst.len()` must equal `src.len() * 4` (verified by an entry assertion).
pub(crate) unsafe fn encode_f32_neon(
    src: &[f32],
    elem_offset: usize,
    dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    let n = src.len();
    assert_eq!(dst.len(), n * 4);
    let src_ptr = src.as_ptr() as *const u32;
    let dst_ptr = dst.as_mut_ptr() as *mut u8;
    let mut i = 0usize;
    // SAFETY: baseline ARMv8.0-A NEON intrinsics; loop guards enforce pointer bounds.
    let has_bad = unsafe {
        let exp_mask = vdupq_n_u32(0x7F80_0000);
        let mut bad = vdupq_n_u32(0);
        while i + 16 <= n {
            let sp = src_ptr.add(i);
            let (v0, v1, v2, v3) = (vld1q_u32(sp), vld1q_u32(sp.add(4)), vld1q_u32(sp.add(8)), vld1q_u32(sp.add(12)));
            let nf0 = vceqq_u32(vandq_u32(v0, exp_mask), exp_mask);
            let nf1 = vceqq_u32(vandq_u32(v1, exp_mask), exp_mask);
            let nf2 = vceqq_u32(vandq_u32(v2, exp_mask), exp_mask);
            let nf3 = vceqq_u32(vandq_u32(v3, exp_mask), exp_mask);
            bad = vorrq_u32(bad, vorrq_u32(vorrq_u32(nf0, nf1), vorrq_u32(nf2, nf3)));
            let dp = dst_ptr.add(i * 4);
            vst1q_u8(dp, vreinterpretq_u8_u32(v0));
            vst1q_u8(dp.add(16), vreinterpretq_u8_u32(v1));
            vst1q_u8(dp.add(32), vreinterpretq_u8_u32(v2));
            vst1q_u8(dp.add(48), vreinterpretq_u8_u32(v3));
            i += 16;
        }
        while i + 4 <= n {
            let v = vld1q_u32(src_ptr.add(i));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(v, exp_mask), exp_mask));
            vst1q_u8(dst_ptr.add(i * 4), vreinterpretq_u8_u32(v));
            i += 4;
        }
        vmaxvq_u32(bad) != 0
    };
    if has_bad {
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

/// Decode little-endian wire `F32` bytes from `src` into `dst` using NEON.
///
/// # Safety
/// - `src.len()` must equal `dst.len() * 4` (verified by an entry assertion).
pub(crate) unsafe fn decode_f32_neon(
    src: &[u8],
    elem_offset: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    let n = dst.len();
    assert_eq!(src.len(), n * 4);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr() as *mut u32;
    let mut i = 0usize;
    // SAFETY: baseline ARMv8.0-A NEON; `vld1q_u8` handles unaligned wire bytes.
    let has_bad = unsafe {
        let exp_mask = vdupq_n_u32(0x7F80_0000);
        let mut bad = vdupq_n_u32(0);
        while i + 16 <= n {
            let sp = src_ptr.add(i * 4);
            let v0 = vreinterpretq_u32_u8(vld1q_u8(sp));
            let v1 = vreinterpretq_u32_u8(vld1q_u8(sp.add(16)));
            let v2 = vreinterpretq_u32_u8(vld1q_u8(sp.add(32)));
            let v3 = vreinterpretq_u32_u8(vld1q_u8(sp.add(48)));
            let nf0 = vceqq_u32(vandq_u32(v0, exp_mask), exp_mask);
            let nf1 = vceqq_u32(vandq_u32(v1, exp_mask), exp_mask);
            let nf2 = vceqq_u32(vandq_u32(v2, exp_mask), exp_mask);
            let nf3 = vceqq_u32(vandq_u32(v3, exp_mask), exp_mask);
            bad = vorrq_u32(bad, vorrq_u32(vorrq_u32(nf0, nf1), vorrq_u32(nf2, nf3)));
            let dp = dst_ptr.add(i);
            vst1q_u32(dp, v0);
            vst1q_u32(dp.add(4), v1);
            vst1q_u32(dp.add(8), v2);
            vst1q_u32(dp.add(12), v3);
            i += 16;
        }
        while i + 4 <= n {
            let v = vreinterpretq_u32_u8(vld1q_u8(src_ptr.add(i * 4)));
            bad = vorrq_u32(bad, vceqq_u32(vandq_u32(v, exp_mask), exp_mask));
            vst1q_u32(dst_ptr.add(i), v);
            i += 4;
        }
        vmaxvq_u32(bad) != 0
    };
    if has_bad {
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

/// Encode `src` `f32` elements as little-endian wire `BF16` bytes into `dst` using NEON.
///
/// # Safety
/// - `dst.len()` must equal `src.len() * 2` (verified by an entry assertion).
pub(crate) unsafe fn encode_bf16_neon(
    src: &[f32],
    elem_offset: usize,
    dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    let n = src.len();
    assert_eq!(dst.len(), n * 2);
    let src_ptr = src.as_ptr() as *const u32;
    let dst_ptr = dst.as_mut_ptr() as *mut u8;
    let mut i = 0usize;
    // SAFETY: baseline ARMv8.0-A NEON intrinsics; loop bounds enforce validity.
    let has_bad = unsafe {
        let f32_exp_mask = vdupq_n_u32(0x7F80_0000);
        let bf_exp_mask = vdupq_n_u16(0x7F80);
        let round_base = vdupq_n_u32(0x0000_7FFF);
        let one_u32 = vdupq_n_u32(1);
        let mut bad_in = vdupq_n_u32(0);
        let mut bad_out = vdupq_n_u16(0);
        while i + 8 <= n {
            let v0 = vld1q_u32(src_ptr.add(i));
            let v1 = vld1q_u32(src_ptr.add(i + 4));
            let nf0 = vceqq_u32(vandq_u32(v0, f32_exp_mask), f32_exp_mask);
            let nf1 = vceqq_u32(vandq_u32(v1, f32_exp_mask), f32_exp_mask);
            bad_in = vorrq_u32(bad_in, vorrq_u32(nf0, nf1));

            let lsb0 = vandq_u32(vshrq_n_u32::<16>(v0), one_u32);
            let lsb1 = vandq_u32(vshrq_n_u32::<16>(v1), one_u32);
            let r0 = vaddq_u32(v0, vaddq_u32(round_base, lsb0));
            let r1 = vaddq_u32(v1, vaddq_u32(round_base, lsb1));
            let packed = vcombine_u16(vshrn_n_u32::<16>(r0), vshrn_n_u32::<16>(r1));

            bad_out = vorrq_u16(bad_out, vceqq_u16(vandq_u16(packed, bf_exp_mask), bf_exp_mask));
            vst1q_u8(dst_ptr.add(i * 2), vreinterpretq_u8_u16(packed));
            i += 8;
        }
        vmaxvq_u32(bad_in) != 0 || vmaxvq_u16(bad_out) != 0
    };
    if has_bad {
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

/// Decode little-endian wire `BF16` bytes from `src` into `dst` using NEON.
///
/// # Safety
/// - `src.len()` must equal `dst.len() * 2` (verified by an entry assertion).
pub(crate) unsafe fn decode_bf16_neon(
    src: &[u8],
    elem_offset: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    let n = dst.len();
    assert_eq!(src.len(), n * 2);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr() as *mut u32;
    let mut i = 0usize;
    // SAFETY: baseline ARMv8.0-A NEON intrinsics; `vld1q_u8` handles unaligned wire bytes.
    let has_bad = unsafe {
        let bf_exp_mask = vdupq_n_u16(0x7F80);
        let zero = vdupq_n_u16(0);
        let mut bad = vdupq_n_u16(0);
        while i + 16 <= n {
            let sp = src_ptr.add(i * 2);
            let h0 = vreinterpretq_u16_u8(vld1q_u8(sp));
            let h1 = vreinterpretq_u16_u8(vld1q_u8(sp.add(16)));
            let nf0 = vceqq_u16(vandq_u16(h0, bf_exp_mask), bf_exp_mask);
            let nf1 = vceqq_u16(vandq_u16(h1, bf_exp_mask), bf_exp_mask);
            bad = vorrq_u16(bad, vorrq_u16(nf0, nf1));
            let dp = dst_ptr.add(i);
            vst1q_u32(dp, vreinterpretq_u32_u16(vzip1q_u16(zero, h0)));
            vst1q_u32(dp.add(4), vreinterpretq_u32_u16(vzip2q_u16(zero, h0)));
            vst1q_u32(dp.add(8), vreinterpretq_u32_u16(vzip1q_u16(zero, h1)));
            vst1q_u32(dp.add(12), vreinterpretq_u32_u16(vzip2q_u16(zero, h1)));
            i += 16;
        }
        if i + 8 <= n {
            let h = vreinterpretq_u16_u8(vld1q_u8(src_ptr.add(i * 2)));
            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(h, bf_exp_mask), bf_exp_mask));
            let dp = dst_ptr.add(i);
            vst1q_u32(dp, vreinterpretq_u32_u16(vzip1q_u16(zero, h)));
            vst1q_u32(dp.add(4), vreinterpretq_u32_u16(vzip2q_u16(zero, h)));
            i += 8;
        }
        vmaxvq_u16(bad) != 0
    };
    if has_bad {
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

#[inline(always)]
unsafe fn encode_f16_neon_impl(
    src: &[f32],
    elem_offset: usize,
    dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    let n = src.len();
    assert_eq!(dst.len(), n * 2);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr() as *mut u8;
    let mut i = 0usize;
    // SAFETY: `fcvtn`/`fcvtn2` and NEON loads/stores are baseline ARMv8.0-A; loop bounds guarantee validity.
    let has_bad = unsafe {
        let f16_exp_mask = vdupq_n_u16(0x7C00);
        let mut bad = vdupq_n_u16(0);
        while i + 16 <= n {
            let sp = src_ptr.add(i);
            let h0 = f32x8_to_f16x8_bits(vld1q_f32(sp), vld1q_f32(sp.add(4)));
            let h1 = f32x8_to_f16x8_bits(vld1q_f32(sp.add(8)), vld1q_f32(sp.add(12)));
            let nf0 = vceqq_u16(vandq_u16(h0, f16_exp_mask), f16_exp_mask);
            let nf1 = vceqq_u16(vandq_u16(h1, f16_exp_mask), f16_exp_mask);
            bad = vorrq_u16(bad, vorrq_u16(nf0, nf1));
            let dp = dst_ptr.add(i * 2);
            vst1q_u8(dp, vreinterpretq_u8_u16(h0));
            vst1q_u8(dp.add(16), vreinterpretq_u8_u16(h1));
            i += 16;
        }
        if i + 8 <= n {
            let sp = src_ptr.add(i);
            let h = f32x8_to_f16x8_bits(vld1q_f32(sp), vld1q_f32(sp.add(4)));
            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(h, f16_exp_mask), f16_exp_mask));
            vst1q_u8(dst_ptr.add(i * 2), vreinterpretq_u8_u16(h));
            i += 8;
        }
        vmaxvq_u16(bad) != 0
    };
    if has_bad {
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

#[inline(always)]
unsafe fn decode_f16_neon_impl(
    src: &[u8],
    elem_offset: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    let n = dst.len();
    assert_eq!(src.len(), n * 2);
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    // SAFETY: `fcvtl`/`fcvtl2` and NEON loads/stores are baseline ARMv8.0-A; loop bounds guarantee validity.
    let has_bad = unsafe {
        let f16_exp_mask = vdupq_n_u16(0x7C00);
        let mut bad = vdupq_n_u16(0);
        while i + 16 <= n {
            let sp = src_ptr.add(i * 2);
            let h0 = vreinterpretq_u16_u8(vld1q_u8(sp));
            let h1 = vreinterpretq_u16_u8(vld1q_u8(sp.add(16)));
            let nf0 = vceqq_u16(vandq_u16(h0, f16_exp_mask), f16_exp_mask);
            let nf1 = vceqq_u16(vandq_u16(h1, f16_exp_mask), f16_exp_mask);
            bad = vorrq_u16(bad, vorrq_u16(nf0, nf1));
            let (f0, f1) = f16x8_bits_to_f32x8(h0);
            let (f2, f3) = f16x8_bits_to_f32x8(h1);
            let dp = dst_ptr.add(i);
            vst1q_f32(dp, f0);
            vst1q_f32(dp.add(4), f1);
            vst1q_f32(dp.add(8), f2);
            vst1q_f32(dp.add(12), f3);
            i += 16;
        }
        if i + 8 <= n {
            let h = vreinterpretq_u16_u8(vld1q_u8(src_ptr.add(i * 2)));
            bad = vorrq_u16(bad, vceqq_u16(vandq_u16(h, f16_exp_mask), f16_exp_mask));
            let (f0, f1) = f16x8_bits_to_f32x8(h);
            let dp = dst_ptr.add(i);
            vst1q_f32(dp, f0);
            vst1q_f32(dp.add(4), f1);
            i += 8;
        }
        vmaxvq_u16(bad) != 0
    };
    if has_bad {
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

/// Encode `src` `f32` elements as little-endian wire `F16` bytes using baseline NEON.
///
/// # Safety
/// - `dst.len()` must equal `src.len() * 2` (verified by an entry assertion).
pub(crate) unsafe fn encode_f16_neon(
    src: &[f32],
    elem_offset: usize,
    dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    // SAFETY: caller satisfies `encode_f16_neon_impl` preconditions.
    unsafe { encode_f16_neon_impl(src, elem_offset, dst) }
}

/// Encode `src` `f32` elements as little-endian wire `F16` bytes using NEON + `fp16`.
///
/// # Safety
/// - The current CPU must support the `fp16` target feature.
/// - `dst.len()` must equal `src.len() * 2` (verified by an entry assertion).
#[target_feature(enable = "fp16")]
pub(crate) unsafe fn encode_f16_neon_fp16(
    src: &[f32],
    elem_offset: usize,
    dst: &mut [MaybeUninit<u8>],
) -> anyhow::Result<()> {
    // SAFETY: caller verified `fp16` and length invariants.
    unsafe { encode_f16_neon_impl(src, elem_offset, dst) }
}

/// Decode little-endian wire `F16` bytes from `src` into `dst` using baseline NEON.
///
/// # Safety
/// - `src.len()` must equal `dst.len() * 2` (verified by an entry assertion).
pub(crate) unsafe fn decode_f16_neon(
    src: &[u8],
    elem_offset: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    // SAFETY: caller satisfies `decode_f16_neon_impl` preconditions.
    unsafe { decode_f16_neon_impl(src, elem_offset, dst) }
}

/// Decode little-endian wire `F16` bytes from `src` into `dst` using NEON + `fp16`.
///
/// # Safety
/// - The current CPU must support the `fp16` target feature.
/// - `src.len()` must equal `dst.len() * 2` (verified by an entry assertion).
#[target_feature(enable = "fp16")]
pub(crate) unsafe fn decode_f16_neon_fp16(
    src: &[u8],
    elem_offset: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    // SAFETY: caller verified `fp16` and length invariants.
    unsafe { decode_f16_neon_impl(src, elem_offset, dst) }
}
