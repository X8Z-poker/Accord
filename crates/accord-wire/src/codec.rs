//! Unified `WireDType` (`None`, `F32`, `BF16`, `F16`, `Q8_0`), 64-byte alignment helpers,
//! and row-aligned activation codecs matching `ggml` rounding with strict non-finite rejection.

use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};

pub const Q8_0_BLOCK: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 2 + Q8_0_BLOCK;
pub const FP16_MAX_FINITE: f32 = 65504.0;

/// Lower 4-bit `WireDType` field mask inside `FrameHeader::flags` (`0=None, 1=F32, 2=Bf16, 3=F16, 4=Q8_0`).
pub const DTYPE_FLAG_MASK: u32 = 0x0F;
pub const FLAG_HAS_ROLLBACK: u32 = 0x10;
pub const FLAG_HAS_TOKEN_IDS: u32 = 0x20;
pub const FLAG_HAS_AUX: u32 = 0x40;
/// Reserved `0` in `ACRD v1.0` (`SecurityProfile::TrustedBus = 0`); reserved for a future opt-in
/// encrypted transport profile (`SecurityProfile >= 1`).
pub const FLAG_RESERVED_SECURE: u32 = 0x80;
pub const ALLOWED_WIRE_FLAGS: u32 = 0x0000_007F;

/// Canonical `ACRD v1` wire tensor element encoding.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum WireDType {
    None = 0,
    F32 = 1,
    Bf16 = 2,
    F16 = 3,
    Q8_0 = 4,
}

/// Backward-compatible type alias for planner/config/stage activation quantization.
pub type ActivationQuant = WireDType;

impl WireDType {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "f32" | "fp32" => Ok(Self::F32),
            "bf16" | "bfloat16" => Ok(Self::Bf16),
            "f16" | "fp16" => Ok(Self::F16),
            "q8_0" | "q8" => Ok(Self::Q8_0),
            other => bail!(
                "unknown wire dtype {other:?} (expected none, f32, bf16, f16, or q8_0)"
            ),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::F32 => "f32",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
        }
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> anyhow::Result<Self> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::F32),
            2 => Ok(Self::Bf16),
            3 => Ok(Self::F16),
            4 => Ok(Self::Q8_0),
            other => bail!("invalid WireDType tag {other} (expected 0..=4)"),
        }
    }

    pub const fn flag_bits(self) -> u32 {
        self as u32
    }

    /// Extract `WireDType` from `flags & 0x0F` after verifying `(flags & !ALLOWED_WIRE_FLAGS) == 0`.
    pub fn from_flags(flags: u32) -> anyhow::Result<Self> {
        ensure!(
            (flags & !ALLOWED_WIRE_FLAGS) == 0,
            "unknown reserved wire flag bits in 0x{flags:08x}"
        );
        Self::from_u8((flags & DTYPE_FLAG_MASK) as u8)
    }

    /// Extract `WireDType` from `flags` and reject `WireDType::None`.
    pub fn from_flags_non_none(flags: u32) -> anyhow::Result<Self> {
        let dt = Self::from_flags(flags)?;
        ensure!(
            dt != Self::None,
            "activation frame requires non-None WireDType, got None (flags=0x{flags:08x})"
        );
        Ok(dt)
    }

    /// Checked byte length for a row-aligned matrix `[n_rows, row_width]`.
    /// For `WireDType::None`, returns `Ok(0)`.
    pub fn encoded_matrix_bytes(self, n_rows: usize, row_width: usize) -> anyhow::Result<usize> {
        if self == Self::None {
            return Ok(0);
        }
        ensure!(row_width > 0, "row_width must be > 0");
        match self {
            Self::None => unreachable!(),
            Self::F32 => n_rows
                .checked_mul(row_width)
                .and_then(|v| v.checked_mul(4))
                .context("F32 matrix byte size overflow"),
            Self::Bf16 | Self::F16 => n_rows
                .checked_mul(row_width)
                .and_then(|v| v.checked_mul(2))
                .context("16-bit float matrix byte size overflow"),
            Self::Q8_0 => {
                ensure!(
                    row_width % Q8_0_BLOCK == 0,
                    "Q8_0 requires row_width % 32 == 0, got {row_width}"
                );
                let blocks_per_row = row_width / Q8_0_BLOCK;
                n_rows
                    .checked_mul(blocks_per_row)
                    .and_then(|v| v.checked_mul(Q8_0_BLOCK_BYTES))
                    .context("Q8_0 matrix byte size overflow")
            }
        }
    }
}

/// Round `off` up to the next 64-byte boundary.
#[inline]
pub const fn align_up_64(off: usize) -> usize {
    (off + 63) & !63
}

/// Zero-pad `out` so `out.len() % 64 == 0`.
pub fn pad_to_64(out: &mut Vec<u8>) {
    pad_payload_to_64(out, 0);
}

/// Zero-pad `out` so `(out.len() - payload_start) % 64 == 0`, preserving 64-byte payload-relative
/// alignment even when `out` carries a frame header prefix (e.g. inside `send_frame_with`).
#[inline]
pub fn pad_payload_to_64(out: &mut Vec<u8>, payload_start: usize) {
    let rel = out.len() - payload_start;
    let aligned = align_up_64(rel);
    if aligned > rel {
        out.resize(payload_start + aligned, 0u8);
    }
}

/// Verify that all alignment padding bytes in `buf[*off..align_up_64(*off)]` are `0x00`
/// and advance `*off` to the 64-byte boundary.
pub fn verify_zero_pad_64(buf: &[u8], off: &mut usize) -> anyhow::Result<()> {
    let aligned = (*off).checked_add(63).context("64-byte alignment overflow")? & !63;
    ensure!(
        buf.len() >= aligned,
        "truncated 64-byte alignment padding (need {aligned}, buf len {})",
        buf.len()
    );
    ensure!(
        buf[*off..aligned].iter().all(|&b| b == 0),
        "non-zero byte in 64-byte alignment padding at {}..{aligned}",
        *off
    );
    *off = aligned;
    Ok(())
}

/// Compute `row_width = hc_n.max(1) * hidden_dim` with overflow checking.
pub fn compute_row_width(hidden_dim: u32, hc_n: u32) -> anyhow::Result<usize> {
    ensure!(hidden_dim > 0, "hidden_dim must be > 0");
    let mult = usize::try_from(hc_n.max(1)).context("hc_n overflow")?;
    let h = usize::try_from(hidden_dim).context("hidden_dim overflow")?;
    mult.checked_mul(h).context("row_width overflow")
}

/// Encode `[n_rows, row_width]` activations into `dst`.
///
/// Explicitly rejects `NaN`/`Inf` across all formats, rejects FP16 overflow on `F16` and `Q8_0`,
/// enforces `row_width % 32 == 0` for `Q8_0`, and rejects `WireDType::None` if `n_rows * row_width > 0`.
pub fn encode_rows(
    quant: WireDType,
    src: &[f32],
    n_rows: usize,
    row_width: usize,
    dst: &mut Vec<u8>,
) -> anyhow::Result<()> {
    dst.clear();
    encode_rows_append(quant, src, n_rows, row_width, dst)
}

/// Encode `[n_rows, row_width]` activations and append directly to `dst` without clearing its
/// existing prefix (rolls back to the original length on error).
pub fn encode_rows_append(
    quant: WireDType,
    src: &[f32],
    n_rows: usize,
    row_width: usize,
    dst: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let expected_elems = n_rows
        .checked_mul(row_width)
        .context("matrix element count overflow")?;
    ensure!(
        src.len() == expected_elems,
        "src len {} != expected {} ({n_rows}x{row_width})",
        src.len(),
        expected_elems
    );
    if quant == WireDType::None {
        ensure!(
            expected_elems == 0,
            "WireDType::None cannot encode non-empty matrix ({n_rows}x{row_width})"
        );
        return Ok(());
    }
    let expected_bytes = quant.encoded_matrix_bytes(n_rows, row_width)?;
    let base_len = dst.len();
    let new_len = base_len
        .checked_add(expected_bytes)
        .context("encoded output length overflow")?;
    dst.reserve(expected_bytes);

    let out_uninit = &mut dst.spare_capacity_mut()[..expected_bytes];
    crate::codec_simd::encode_matrix_uninit(quant, src, n_rows, row_width, out_uninit)?;
    // SAFETY: `encode_matrix_uninit` guarantees all `expected_bytes` in `out_uninit` are
    // initialized on `Ok(())`, and `dst` has spare capacity >= `expected_bytes`.
    unsafe {
        dst.set_len(new_len);
    }
    debug_assert_eq!(dst.len(), new_len);
    Ok(())
}

/// Decode `[n_rows, row_width]` activations from `src` into `dst`.
///
/// Explicitly rejects byte length mismatches, `WireDType::None` for non-empty matrices,
/// and any non-finite decoded value or `Q8_0` `f16` scale.
pub fn decode_rows(
    quant: WireDType,
    src: &[u8],
    n_rows: usize,
    row_width: usize,
    dst: &mut [f32],
) -> anyhow::Result<()> {
    let expected_elems = n_rows
        .checked_mul(row_width)
        .context("matrix element count overflow")?;
    ensure!(
        dst.len() == expected_elems,
        "dst len {} != expected {}",
        dst.len(),
        expected_elems
    );
    if quant == WireDType::None {
        ensure!(
            expected_elems == 0,
            "WireDType::None cannot decode non-empty matrix ({n_rows}x{row_width})"
        );
        ensure!(
            src.is_empty(),
            "expected 0 encoded bytes for WireDType::None, got {}",
            src.len()
        );
        return Ok(());
    }
    let expected_bytes = quant.encoded_matrix_bytes(n_rows, row_width)?;
    ensure!(
        src.len() == expected_bytes,
        "encoded byte count {} != expected {expected_bytes}",
        src.len()
    );

    crate::codec_simd::decode_matrix(quant, src, n_rows, row_width, dst)
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::{bf16, f16};

    #[test]
    fn wire_dtype_flags_parse_and_64b_alignment_helpers() {
        for (raw, exp, tag) in [
            ("none", WireDType::None, 0u8),
            ("f32", WireDType::F32, 1),
            ("fp32", WireDType::F32, 1),
            ("bf16", WireDType::Bf16, 2),
            ("bfloat16", WireDType::Bf16, 2),
            ("f16", WireDType::F16, 3),
            ("fp16", WireDType::F16, 3),
            ("q8_0", WireDType::Q8_0, 4),
            ("q8", WireDType::Q8_0, 4),
        ] {
            let dt = WireDType::parse(raw).unwrap();
            assert_eq!(dt, exp);
            assert_eq!(dt.as_u8(), tag);
            assert_eq!(WireDType::from_u8(tag).unwrap(), exp);
            assert_eq!(WireDType::from_flags(dt.flag_bits()).unwrap(), exp);
            assert!(WireDType::from_flags(dt.flag_bits() | FLAG_RESERVED_SECURE).is_err());
        }
        assert!(WireDType::from_flags_non_none(0).is_err());
        assert_eq!(
            WireDType::from_flags_non_none(
                WireDType::Q8_0.flag_bits() | FLAG_HAS_ROLLBACK | FLAG_HAS_AUX
            )
            .unwrap(),
            WireDType::Q8_0
        );
        // Invalid dtype tags 5..=15 and unknown upper flag bits rejected.
        for bad_dt in 5u32..=15 {
            assert!(WireDType::from_flags(bad_dt).is_err());
        }
        assert!(WireDType::from_flags(0x0100).is_err());

        // WireDType::None encoded_matrix_bytes == 0; non-empty encode/decode rejected.
        assert_eq!(WireDType::None.encoded_matrix_bytes(4, 64).unwrap(), 0);
        let mut enc = Vec::new();
        encode_rows(WireDType::None, &[], 0, 64, &mut enc).unwrap();
        assert!(enc.is_empty());
        assert!(encode_rows(WireDType::None, &[1.0; 32], 1, 32, &mut enc).is_err());
        let mut dec = [0.0f32; 32];
        assert!(decode_rows(WireDType::None, &[], 1, 32, &mut dec).is_err());

        // 64-byte alignment helpers.
        assert_eq!(align_up_64(0), 0);
        assert_eq!(align_up_64(1), 64);
        assert_eq!(align_up_64(48), 64);
        assert_eq!(align_up_64(64), 64);
        assert_eq!(align_up_64(65), 128);
        let mut buf = vec![0xAAu8; 48];
        pad_to_64(&mut buf);
        assert_eq!(buf.len(), 64);
        let mut off = 48usize;
        verify_zero_pad_64(&buf, &mut off).unwrap();
        assert_eq!(off, 64);
        buf[55] = 1;
        let mut bad_off = 48usize;
        assert!(verify_zero_pad_64(&buf, &mut bad_off).is_err());
    }

    #[test]
    fn roundtrip_q8_f16_bf16_f32_and_zero_row() {
        let n_rows = 3;
        let row_width = 64;
        let mut src = vec![0.0f32; n_rows * row_width];
        for i in 0..row_width {
            src[row_width + i] = (i as f32 - 31.5) * 0.25;
            src[2 * row_width + i] = ((i as f32) * 0.13).sin() * 10.0;
        }
        let mut enc = Vec::new();
        let mut dec = vec![0.0f32; src.len()];

        for (quant, tol) in [
            (WireDType::F32, 0.0f32),
            (WireDType::F16, 0.01f32),
            (WireDType::Bf16, 0.06f32),
            (WireDType::Q8_0, 0.10f32),
        ] {
            encode_rows(quant, &src, n_rows, row_width, &mut enc).unwrap();
            assert_eq!(enc.len(), quant.encoded_matrix_bytes(n_rows, row_width).unwrap());
            decode_rows(quant, &enc, n_rows, row_width, &mut dec).unwrap();
            assert!(dec[..row_width].iter().all(|&v| v == 0.0));
            for (&a, &b) in src.iter().zip(&dec) {
                assert!((a - b).abs() <= tol, "{quant:?}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn rejects_non_finite_unaligned_and_scale_overflow_including_f16() {
        let mut enc = Vec::new();
        let unaligned = vec![1.0f32; 40];
        assert!(encode_rows(WireDType::Q8_0, &unaligned, 1, 40, &mut enc).is_err());

        // NaN and Inf rejected across all 4 numeric formats on encode.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut v = vec![0.0f32; 32];
            v[7] = bad;
            for q in [WireDType::F32, WireDType::Bf16, WireDType::F16, WireDType::Q8_0] {
                assert!(encode_rows(q, &v, 1, 32, &mut enc).is_err());
            }
        }

        // F16 finite overflow (|v| >= 65520 rounds to f16::INFINITY) rejected on encode!
        let mut f16_over = vec![0.0f32; 32];
        f16_over[3] = 70_000.0;
        assert!(encode_rows(WireDType::F16, &f16_over, 1, 32, &mut enc).is_err());

        // Q8_0 scale overflow (amax / 127.0 > 65504.0).
        let mut overflow = vec![0.0f32; 32];
        overflow[0] = 65505.0 * 127.0;
        assert!(encode_rows(WireDType::Q8_0, &overflow, 1, 32, &mut enc).is_err());

        // Incoming NaN/Inf rejected across Q8_0, F32, BF16, and F16 on decode.
        let mut bad_q8 = vec![0u8; 34];
        bad_q8[0..2].copy_from_slice(&f16::NAN.to_le_bytes());
        let mut dec = vec![0.0f32; 32];
        assert!(decode_rows(WireDType::Q8_0, &bad_q8, 1, 32, &mut dec).is_err());
        bad_q8[0..2].copy_from_slice(&f16::INFINITY.to_le_bytes());
        assert!(decode_rows(WireDType::Q8_0, &bad_q8, 1, 32, &mut dec).is_err());

        let bad_f32: Vec<u8> = f32::NAN.to_le_bytes().repeat(32);
        assert!(decode_rows(WireDType::F32, &bad_f32, 1, 32, &mut dec).is_err());
        let bad_bf16: Vec<u8> = bf16::INFINITY.to_le_bytes().repeat(32);
        assert!(decode_rows(WireDType::Bf16, &bad_bf16, 1, 32, &mut dec).is_err());
        let bad_f16_nan: Vec<u8> = f16::NAN.to_le_bytes().repeat(32);
        assert!(decode_rows(WireDType::F16, &bad_f16_nan, 1, 32, &mut dec).is_err());
        let bad_f16_inf: Vec<u8> = f16::NEG_INFINITY.to_le_bytes().repeat(32);
        assert!(decode_rows(WireDType::F16, &bad_f16_inf, 1, 32, &mut dec).is_err());
    }

    fn bytes_to_hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn ggml_q8_0_byte_exact_test_vectors() {
        let mut enc = Vec::new();
        let mut dec = vec![0.0f32; 32];

        // V1: zero / -0.0 row
        let mut v1 = [0.0f32; 32];
        for slot in &mut v1[16..] {
            *slot = -0.0;
        }
        encode_rows(ActivationQuant::Q8_0, &v1, 1, 32, &mut enc).unwrap();
        assert_eq!(
            bytes_to_hex(&enc),
            "00000000000000000000000000000000000000000000000000000000000000000000"
        );
        decode_rows(ActivationQuant::Q8_0, &enc, 1, 32, &mut dec).unwrap();
        assert_eq!(dec, vec![0.0f32; 32]);

        // V2: mixed +/- with exact halfway ties away from zero (d = 0.25 -> 0034)
        let v2: [f32; 32] = [
            31.75, -31.75, 0.125, -0.125, 0.375, -0.375, 0.625, -0.625, 0.875, -0.875, 0.25, -0.25,
            0.0, -0.0, 1.0, -1.0, 2.5, -2.5, 10.0, -10.0, 15.875, -15.875, 31.5, -31.5, 0.5, -0.5,
            3.125, -3.125, 7.375, -7.375, 12.625, -12.625,
        ];
        encode_rows(ActivationQuant::Q8_0, &v2, 1, 32, &mut enc).unwrap();
        assert_eq!(
            bytes_to_hex(&enc),
            "00347f8101ff02fe03fd04fc01ff000004fc0af628d840c07e8202fe0df31ee233cd"
        );

        // V3: max finite f16 edge (amax = 8319008.0, d = 65504.0 -> ff7b)
        let mut v3 = [0.0f32; 32];
        v3[..8].copy_from_slice(&[
            8319008.0, -8319008.0, 65504.0, -65504.0, 32752.0, -32752.0, 98256.0, -98256.0,
        ]);
        encode_rows(ActivationQuant::Q8_0, &v3, 1, 32, &mut enc).unwrap();
        assert_eq!(
            bytes_to_hex(&enc),
            "ff7b7f8101ff01ff02fe000000000000000000000000000000000000000000000000"
        );

        let mut v3_over = [0.0f32; 32];
        v3_over[0] = f32::from_bits(8319008.0f32.to_bits() + 1);
        assert!(encode_rows(ActivationQuant::Q8_0, &v3_over, 1, 32, &mut enc).is_err());

        // V4: FP16 scale underflow boundary (amax = 127 * 2^-26 -> d_f32 = 2^-26, d_f16 = 0x0000).
        let d_under = 2.0f32.powi(-26);
        let mut v4 = [0.0f32; 32];
        v4[0] = 127.0 * d_under;
        v4[1] = -127.0 * d_under;
        v4[2] = d_under;
        encode_rows(ActivationQuant::Q8_0, &v4, 1, 32, &mut enc).unwrap();
        assert_eq!(&enc[0..2], &[0x00, 0x00]);
        assert_eq!(enc[2] as i8, 127);
        assert_eq!(enc[3] as i8, -127);
        assert_eq!(enc[4] as i8, 1);
        decode_rows(ActivationQuant::Q8_0, &enc, 1, 32, &mut dec).unwrap();
        assert_eq!(dec, vec![0.0f32; 32]);

        let mut v_sub = [0.0f32; 32];
        v_sub[0] = f32::from_bits(1);
        encode_rows(ActivationQuant::Q8_0, &v_sub, 1, 32, &mut enc).unwrap();
        assert_eq!(enc, vec![0u8; 34]);
    }

    #[test]
    fn unrolled_q8_0_rejects_non_finite_in_every_lane_and_matches_scalar_parity() {
        let mut enc = Vec::new();
        for lane in 0..4 {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut v = vec![0.25f32; 32];
                v[12 + lane] = bad;
                assert!(
                    encode_rows(ActivationQuant::Q8_0, &v, 1, 32, &mut enc).is_err(),
                    "lane {lane} must reject {bad}"
                );
            }
        }

        let n_rows = 4;
        let row_width = 96;
        let mut src = vec![0.0f32; n_rows * row_width];
        for (i, slot) in src.iter_mut().enumerate() {
            *slot = if i % 64 < 32 {
                ((i as f32) * 0.37).cos() * 19.25
            } else {
                0.0
            };
        }
        encode_rows(ActivationQuant::Q8_0, &src, n_rows, row_width, &mut enc).unwrap();
        let mut dec = vec![0.0f32; src.len()];
        decode_rows(ActivationQuant::Q8_0, &enc, n_rows, row_width, &mut dec).unwrap();

        for (blk_idx, (s_blk, e_blk)) in src
            .chunks_exact(Q8_0_BLOCK)
            .zip(enc.chunks_exact(Q8_0_BLOCK_BYTES))
            .enumerate()
        {
            let amax = s_blk.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
            if amax == 0.0 {
                assert_eq!(e_blk, &[0u8; Q8_0_BLOCK_BYTES]);
                continue;
            }
            let d = amax / 127.0;
            let scale_h = f16::from_f32(d);
            assert_eq!(&e_blk[0..2], &scale_h.to_le_bytes());
            let id = 1.0 / d;
            for k in 0..Q8_0_BLOCK {
                let exp_q = (s_blk[k] * id).round().clamp(-127.0, 127.0) as i8 as u8;
                assert_eq!(e_blk[2 + k], exp_q);
                let exp_v = (exp_q as i8 as f32) * scale_h.to_f32();
                assert_eq!(dec[blk_idx * Q8_0_BLOCK + k].to_bits(), exp_v.to_bits());
            }
        }
    }

    #[test]
    fn exhaustive_lane_rejection_and_non_multiple_row_counts_parity() {
        // Every lane 0..32 of a Q8_0 block must reject NaN, +Inf, and -Inf cleanly.
        for lane in 0..Q8_0_BLOCK {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut v = vec![0.5f32; Q8_0_BLOCK];
                v[lane] = bad;
                let mut enc = vec![0xEEu8; 8];
                assert!(
                    encode_rows(WireDType::Q8_0, &v, 1, Q8_0_BLOCK, &mut enc).is_err(),
                    "Q8_0 lane {lane} must reject {bad}"
                );
                assert!(enc.is_empty(), "dst must stay empty on encode error");
            }
        }

        // Non-multiple row counts across scalar, SIMD-only, and parallel thresholds.
        for &(n_rows, row_width) in &[(1usize, 32usize), (3, 64), (7, 96), (17, 128), (65, 256), (257, 1024)] {
            let n = n_rows * row_width;
            let mut src = Vec::with_capacity(n);
            for i in 0..n {
                let v = match i % 32 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => 0.5,
                    3 => -0.5,
                    4 => f32::from_bits(0.5f32.to_bits() - 1),
                    5 => -f32::from_bits(0.5f32.to_bits() - 1),
                    6 => 1.5,
                    7 => -1.5,
                    8 => 126.5,
                    9 => -126.5,
                    10 => f32::from_bits(1),
                    11 => 2.0f32.powi(-25),
                    _ => ((i as f32) * 0.19).sin() * 127.0,
                };
                src.push(v);
            }
            for q in [WireDType::Q8_0, WireDType::Bf16, WireDType::F16, WireDType::F32] {
                let mut enc = Vec::new();
                encode_rows(q, &src, n_rows, row_width, &mut enc).unwrap();

                let exp_bytes = q.encoded_matrix_bytes(n_rows, row_width).unwrap();
                let mut ref_enc = Vec::with_capacity(exp_bytes);
                crate::codec_simd::encode_chunk_scalar(
                    q,
                    &src,
                    n_rows,
                    row_width,
                    0,
                    &mut ref_enc.spare_capacity_mut()[..exp_bytes],
                )
                .unwrap();
                // SAFETY: `encode_chunk_scalar` initialized all `exp_bytes` on `Ok(())`.
                unsafe { ref_enc.set_len(exp_bytes) };
                assert_eq!(
                    enc, ref_enc,
                    "{q:?} encode mismatch for {n_rows}x{row_width}"
                );

                let mut dec = vec![0.0f32; n];
                decode_rows(q, &enc, n_rows, row_width, &mut dec).unwrap();
                let mut ref_dec = vec![0.0f32; n];
                crate::codec_simd::decode_chunk_scalar(q, &ref_enc, n_rows, row_width, 0, &mut ref_dec)
                    .unwrap();
                for (i, (&a, &b)) in dec.iter().zip(&ref_dec).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "{q:?} decode mismatch for {n_rows}x{row_width} at {i}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_1024x8192_q8_0_and_bf16_timing() {
        use std::time::Instant;
        let n_rows = 1024usize;
        let row_width = 8192usize;
        let n = n_rows * row_width;
        let mut src = Vec::with_capacity(n);
        for i in 0..n {
            src.push((((i as u32).wrapping_mul(2654435761) >> 8) as f32) * (1.0 / 16_777_216.0) * 64.0 - 32.0);
        }

        for q in [WireDType::Q8_0, WireDType::Bf16, WireDType::F16] {
            let exp_bytes = q.encoded_matrix_bytes(n_rows, row_width).unwrap();
            let mut enc_fast = Vec::with_capacity(exp_bytes);
            let mut dec_fast = vec![0.0f32; n];
            let mut enc_ref = Vec::with_capacity(exp_bytes);
            let mut dec_ref = vec![0.0f32; n];

            // Warmup
            encode_rows(q, &src, n_rows, row_width, &mut enc_fast).unwrap();
            decode_rows(q, &enc_fast, n_rows, row_width, &mut dec_fast).unwrap();

            // Scalar reference timing (single iteration for speed)
            let t0 = Instant::now();
            crate::codec_simd::encode_chunk_scalar(
                q,
                &src,
                n_rows,
                row_width,
                0,
                &mut enc_ref.spare_capacity_mut()[..exp_bytes],
            )
            .unwrap();
            unsafe { enc_ref.set_len(exp_bytes) };
            let scalar_enc_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = Instant::now();
            crate::codec_simd::decode_chunk_scalar(q, &enc_ref, n_rows, row_width, 0, &mut dec_ref)
                .unwrap();
            let scalar_dec_ms = t1.elapsed().as_secs_f64() * 1e3;

            assert_eq!(enc_fast, enc_ref, "{q:?} 1024x8192 encode parity failed");
            assert!(
                dec_fast
                    .iter()
                    .zip(&dec_ref)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{q:?} 1024x8192 decode parity failed"
            );

            let iters = 5usize;
            let mut best_enc_ms = f64::INFINITY;
            let mut best_dec_ms = f64::INFINITY;
            for _ in 0..iters {
                let te = Instant::now();
                encode_rows(q, &src, n_rows, row_width, &mut enc_fast).unwrap();
                best_enc_ms = best_enc_ms.min(te.elapsed().as_secs_f64() * 1e3);

                let td = Instant::now();
                decode_rows(q, &enc_fast, n_rows, row_width, &mut dec_fast).unwrap();
                best_dec_ms = best_dec_ms.min(td.elapsed().as_secs_f64() * 1e3);
            }
            eprintln!(
                "[accord-wire 1024x8192 {q:?}] encode: scalar={scalar_enc_ms:.2}ms fast={best_enc_ms:.2}ms ({:.1}x) | decode: scalar={scalar_dec_ms:.2}ms fast={best_dec_ms:.2}ms ({:.1}x)",
                scalar_enc_ms / best_enc_ms,
                scalar_dec_ms / best_dec_ms
            );
        }
    }
}
