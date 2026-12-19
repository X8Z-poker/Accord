//! AArch64 NEON (+ runtime `fp16`) activation codec kernels matching scalar `ggml` rounding
//! and strict non-finite rejection bit-for-bit.
//!
//! Input: row-aligned `f32` or little-endian wire byte slices validated to exact lengths.
//! Output: wire-encoded bytes in `MaybeUninit<u8>` slices or decoded finite `f32` slices.
//! Invariants: baseline NEON kernels run on all little-endian AArch64 targets; `*_fp16`
//! entry points require callers to check `std::arch::is_aarch64_feature_detected!("fp16")`.

mod float;
mod q8;

pub(crate) use float::{
    decode_bf16_neon, decode_f16_neon, decode_f16_neon_fp16, decode_f32_neon, encode_bf16_neon,
    encode_f16_neon, encode_f16_neon_fp16, encode_f32_neon,
};
pub(crate) use q8::{
    decode_q8_0_neon, decode_q8_0_neon_fp16, encode_q8_0_neon, encode_q8_0_neon_fp16,
};
