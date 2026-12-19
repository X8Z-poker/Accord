//! GGUF v2/v3 header types, grammar validators, GGML tensor layout sizing, and parser exports.
//!
//! - **Inputs**: Raw GGUF alignment values, metadata keys, tensor names, dimensions, and GGML
//!   type IDs.
//! - **Outputs**: [`MetadataValue`], [`TensorEntry`], [`ParsedShard`], checked byte-size
//!   calculations, and re-exported streaming header parsing from `parse`.
//! - **Invariants**: All integer arithmetic uses checked operations, keys and tensor names obey
//!   strict UTF-8/NUL/length rules, and public exports stay compatible with `accord-gguf` callers.

mod parse;

pub use crate::model::{
    LayerFootprint, ModelSummary, discover_shards, inspect_model, inspect_model_verified,
    is_routed_expert_tensor, parse_block_index,
};
pub use parse::parse_shard_header;
#[cfg(test)]
pub(crate) use parse::parse_shard_header_with_budget_stats;
pub(crate) use parse::{parse_shard_header_from_file_with_budget, simulate_reader_header_peak_bytes};

use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::path::PathBuf;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const DEFAULT_ALIGNMENT: u64 = 32;
pub const MAX_ALIGNMENT: u64 = 1024 * 1024;
pub const MAX_HEADER_BYTES: u64 = 128 * 1024 * 1024;
pub const MAX_KEY_BYTES: usize = 65_535;
pub const MAX_TENSOR_NAME_BYTES: usize = 63; // ggml GGML_MAX_NAME (64) minus NUL terminator
pub const MAX_TENSOR_DIMS: usize = 4;
pub const MAX_KV_COUNT: u64 = 1_000_000;
pub const MAX_TENSOR_COUNT: u64 = 1_000_000;
pub const MAX_ARRAY_LEN: u64 = 16_000_000;

#[derive(Clone, Debug, PartialEq)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array { elem_type: u32, raw_bytes: Vec<u8>, len: u64 },
}

impl MetadataValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    /// Bit-exact equality comparing scalar floats via `to_bits()` (treats identical NaN bit
    /// patterns as equal and distinguishes `+0.0` from `-0.0`).
    pub fn eq_exact(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::U8(a), Self::U8(b)) => a == b,
            (Self::I8(a), Self::I8(b)) => a == b,
            (Self::U16(a), Self::U16(b)) => a == b,
            (Self::I16(a), Self::I16(b)) => a == b,
            (Self::U32(a), Self::U32(b)) => a == b,
            (Self::I32(a), Self::I32(b)) => a == b,
            (Self::F32(a), Self::F32(b)) => a.to_bits() == b.to_bits(),
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::F64(a), Self::F64(b)) => a.to_bits() == b.to_bits(),
            (
                Self::Array {
                    elem_type: ea,
                    raw_bytes: ra,
                    len: la,
                },
                Self::Array {
                    elem_type: eb,
                    raw_bytes: rb,
                    len: lb,
                },
            ) => ea == eb && la == lb && ra == rb,
            _ => false,
        }
    }

    pub(crate) fn serialized_byte_len(&self) -> Result<u64> {
        let payload: u64 = match self {
            Self::U8(_) | Self::I8(_) | Self::Bool(_) => 1,
            Self::U16(_) | Self::I16(_) => 2,
            Self::U32(_) | Self::I32(_) | Self::F32(_) => 4,
            Self::U64(_) | Self::I64(_) | Self::F64(_) => 8,
            Self::Str(s) => 8u64
                .checked_add(u64::try_from(s.len()).context("string len exceeds u64")?)
                .context("string serialized len overflow")?,
            Self::Array { raw_bytes, .. } => 12u64
                .checked_add(u64::try_from(raw_bytes.len()).context("array len exceeds u64")?)
                .context("array serialized len overflow")?,
        };
        4u64.checked_add(payload)
            .context("metadata value serialized len overflow")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorEntry {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset_in_data: u64,
    pub byte_len: u64,
    pub shard_path: PathBuf,
    pub file_data_base: u64,
}

#[derive(Clone, Debug)]
pub struct ParsedShard {
    pub path: PathBuf,
    pub version: u32,
    pub alignment: u64,
    pub data_base: u64,
    pub file_len: u64,
    pub kv: BTreeMap<String, MetadataValue>,
    pub tensors: Vec<TensorEntry>,
}

/// Validates that `align` is a non-zero power of two not exceeding [`MAX_ALIGNMENT`] (1 MiB).
pub fn validate_alignment(align: u64) -> Result<u64> {
    ensure!(
        align >= 1 && align.is_power_of_two() && align <= MAX_ALIGNMENT,
        "invalid GGUF alignment {align}: must be a power of two in 1..={MAX_ALIGNMENT}"
    );
    Ok(align)
}

/// Checked upward alignment to a validated power-of-two boundary `align`.
pub fn align_up(pos: u64, align: u64) -> Result<u64> {
    let align = validate_alignment(align)?;
    let rem = pos % align;
    if rem == 0 {
        Ok(pos)
    } else {
        pos.checked_add(align - rem)
            .with_context(|| format!("alignment overflow aligning {pos} to {align}"))
    }
}

/// Enforces the GGUF metadata key grammar: 1..=65,535 bytes, ASCII lower_snake_case /
/// kebab-case segments (`[a-z0-9_-]+`, no leading/trailing `-`) separated by `.`, no empty
/// segments, no embedded NULs.
pub fn validate_gguf_key(key: &str) -> Result<()> {
    let bytes = key.as_bytes();
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_KEY_BYTES,
        "GGUF metadata key length {} outside 1..={MAX_KEY_BYTES}",
        bytes.len()
    );
    ensure!(
        !bytes.contains(&0),
        "GGUF metadata key contains embedded NUL byte"
    );
    for seg in key.split('.') {
        ensure!(
            !seg.is_empty(),
            "GGUF metadata key {key:?} contains empty dot-separated segment"
        );
        ensure!(
            !seg.starts_with('-') && !seg.ends_with('-'),
            "GGUF metadata key {key:?} segment {seg:?} cannot start or end with '-'"
        );
        ensure!(
            seg.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-'
            }),
            "GGUF metadata key {key:?} violates ASCII lower_snake_case dot-segment grammar"
        );
    }
    Ok(())
}

/// Enforces the `ggml` tensor-name contract: 1..=63 UTF-8 bytes (fits `GGML_MAX_NAME = 64`
/// with NUL terminator) and zero embedded NUL bytes.
pub fn validate_tensor_name(name: &str) -> Result<()> {
    let bytes = name.as_bytes();
    ensure!(
        !bytes.is_empty() && bytes.len() <= MAX_TENSOR_NAME_BYTES,
        "GGUF tensor name length {} outside 1..={MAX_TENSOR_NAME_BYTES}",
        bytes.len()
    );
    ensure!(
        !bytes.contains(&0),
        "GGUF tensor name {name:?} contains embedded NUL byte"
    );
    Ok(())
}

/// Returns `(block_elements, block_bytes)` for standard GGML quantization type IDs.
pub fn ggml_type_layout(type_id: u32) -> Result<(u64, u64)> {
    Ok(match type_id {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        9 => (32, 36),    // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        28 => (1, 8),     // F64
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        34 => (256, 54),  // TQ1_0
        35 => (256, 66),  // TQ2_0
        39 => (32, 17),   // MXFP4
        40 => (64, 36),   // NVFP4
        42 => (64, 18),   // Q2_0
        43 => (1, 1),     // F8_E4M3
        143 => (128, 28), // PTQ1_0
        144 => (128, 34), // TQ2_T
        145 => (128, 26), // TQK6
        146 => (128, 30), // TQK7
        other => bail!("unsupported GGML tensor type id {other}"),
    })
}

/// Computes the exact byte length of a tensor using checked `u64` arithmetic and enforcing
/// `dims[0] % block_elems == 0` along the innermost quantized dimension.
pub fn tensor_byte_size(dims: &[u64], ggml_type: u32) -> Result<u64> {
    ensure!(
        !dims.is_empty() && dims.len() <= MAX_TENSOR_DIMS,
        "invalid tensor rank {} (expected 1..={MAX_TENSOR_DIMS})",
        dims.len()
    );
    for (idx, &d) in dims.iter().enumerate() {
        ensure!(d > 0, "tensor dimension dims[{idx}] must be > 0");
    }
    let (blk_elems, blk_bytes) = ggml_type_layout(ggml_type)?;
    ensure!(
        dims[0] % blk_elems == 0,
        "innermost tensor dim dims[0]={} is not divisible by block_elems={blk_elems} (type {ggml_type})",
        dims[0]
    );

    dims.iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .context("tensor element count overflow")?;

    let row_bytes = (dims[0] / blk_elems)
        .checked_mul(blk_bytes)
        .context("tensor row byte length overflow")?;
    dims[1..]
        .iter()
        .try_fold(row_bytes, |acc, &d| acc.checked_mul(d))
        .context("tensor byte size overflow")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_gguf_key_allows_internal_hyphens_and_rejects_malformed() {
        validate_gguf_key("general.architecture").unwrap();
        validate_gguf_key("glm5-next.block_count").unwrap();
        validate_gguf_key("glm5-next.attention.head_count_kv").unwrap();
        validate_gguf_key("a-1.b-2.c_3").unwrap();

        for bad in [
            "",
            ".",
            "a..b",
            "-glm5.block_count",
            "glm5-.block_count",
            "glm5-next.-bad",
            "glm5-next.bad-",
            "-",
            "GLM5-next.block_count",
            "glm5 next.block_count",
            "glm5-next.block\0count",
        ] {
            assert!(
                validate_gguf_key(bad).is_err(),
                "expected validate_gguf_key({bad:?}) to fail"
            );
        }
    }

    #[test]
    fn ggml_type_layout_supports_f8_e4m3_and_trellis_quants() {
        assert_eq!(ggml_type_layout(43).unwrap(), (1, 1));
        assert_eq!(ggml_type_layout(143).unwrap(), (128, 28));
        assert_eq!(ggml_type_layout(144).unwrap(), (128, 34));
        assert_eq!(ggml_type_layout(145).unwrap(), (128, 26));
        assert_eq!(ggml_type_layout(146).unwrap(), (128, 30));

        assert_eq!(tensor_byte_size(&[64, 16], 43).unwrap(), 1024);
        assert_eq!(tensor_byte_size(&[256, 4], 143).unwrap(), 224);
        assert_eq!(tensor_byte_size(&[256, 4], 144).unwrap(), 272);
        assert_eq!(tensor_byte_size(&[256, 4], 145).unwrap(), 208);
        assert_eq!(tensor_byte_size(&[256, 4], 146).unwrap(), 240);

        for ty in [143u32, 144, 145, 146] {
            assert!(
                tensor_byte_size(&[64, 4], ty).is_err(),
                "type {ty} must reject dims[0]=64 not divisible by 128"
            );
        }
    }
}
