//! x86_64 AVX2 + F16C activation codec kernels matching scalar `ggml` rounding and
//! strict non-finite rejection bit-for-bit.
//!
//! Input: row-aligned `f32` or wire byte slices validated to exact element/byte lengths.
//! Output: wire-encoded bytes in `MaybeUninit<u8>` slices or decoded finite `f32` slices.
//! Invariants: callers must gate every kernel behind runtime CPU feature detection (`avx2` /
//! `f16c`), and each kernel asserts exact slice length invariants before raw pointer accesses.

mod float;
mod q8;

pub(crate) use float::{
    decode_bf16_avx2, decode_f16_avx2_f16c, decode_f32_avx2, encode_bf16_avx2,
    encode_f16_avx2_f16c, encode_f32_avx2,
};
pub(crate) use q8::{decode_q8_0_avx2_f16c, encode_q8_0_avx2_f16c};
