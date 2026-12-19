//! Generalized `AuxBlock` and zero-copy borrowed `AuxBlockRef` sidebands (`Ple`, `Engram`,
//! `PositionNd`, `VisualDeepstack`, `DraftTreeParents`, and `AUX_FLAG_OPTIONAL` extensions).
//!
//! Input: sideband tensor/table metadata and byte slices, or encoded wire aux sections.
//! Output: validated `AuxBlock` / `AuxBlockRef` values and bounded wire encodings.
//! Invariants: enforces `<= MAX_AUX_BLOCKS`, `<= MAX_AUX_TOTAL_BYTES` aggregate payload,
//! strict numeric `[dim0, dim1]` sizing, and rejection of unknown critical tags.

use super::TapBlock;
use crate::codec::{WireDType, decode_rows, encode_rows};
use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};

pub const MAX_AUX_BLOCKS: usize = 32;
pub const MAX_AUX_TOTAL_BYTES: usize = 16 * 1024 * 1024;
pub const AUX_BLOCK_HEADER_BYTES: usize = 20;
pub const MAX_AUX_SECTION_BYTES: usize =
    4 + MAX_AUX_BLOCKS * AUX_BLOCK_HEADER_BYTES + MAX_AUX_TOTAL_BYTES;

/// Optional hint flag in `AuxBlock::aux_flags` (`bit 0 = 0x0001`).
///
/// - When `(aux_flags & AUX_FLAG_OPTIONAL) == 0` (critical, default), an unrecognized `AuxKind`
///   tag MUST be rejected by decoders (`ProtocolViolation`).
/// - When `(aux_flags & AUX_FLAG_OPTIONAL) != 0` (optional hint), an unrecognized `AuxKind` tag
///   (`6..=255`) is preserved as `AuxKind::UnknownOptional(tag)` for opaque pass-through and may
///   be safely ignored by terminal stage workers that do not implement it.
pub const AUX_FLAG_OPTIONAL: u16 = 0x0001;
pub const ALLOWED_AUX_FLAGS: u16 = AUX_FLAG_OPTIONAL;

/// Optional `AuxKind` tag (`6`) carrying a remote `TapBlock` payload on `PrefillChunkReq`
/// frames (e.g. intermediate multi-chunk prefill chunks in `TailOutput` mode so the final
/// stage's native drafter receives upstream tap activations for all prompt chunks, not only
/// the final `StageOutputStep` chunk).
///
/// Always encoded with `AUX_FLAG_OPTIONAL` so older workers decode and safely ignore it with
/// 100% wire compatibility.
pub const AUX_KIND_REMOTE_TAP_TAG: u8 = 6;

/// Sideband capability discriminator for `AuxBlock`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AuxKind {
    Ple,
    Engram,
    PositionNd,
    VisualDeepstack,
    DraftTreeParents,
    /// Unrecognized future `AuxKind` (`6..=255`) marked with `AUX_FLAG_OPTIONAL`.
    UnknownOptional(u8),
}

impl AuxKind {
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::Ple => 1,
            Self::Engram => 2,
            Self::PositionNd => 3,
            Self::VisualDeepstack => 4,
            Self::DraftTreeParents => 5,
            Self::UnknownOptional(tag) => tag,
        }
    }

    pub fn from_u8_with_flags(v: u8, aux_flags: u16) -> anyhow::Result<Self> {
        match v {
            1 => Ok(Self::Ple),
            2 => Ok(Self::Engram),
            3 => Ok(Self::PositionNd),
            4 => Ok(Self::VisualDeepstack),
            5 => Ok(Self::DraftTreeParents),
            0 => bail!("invalid AuxKind tag 0"),
            other => {
                if (aux_flags & AUX_FLAG_OPTIONAL) != 0 {
                    Ok(Self::UnknownOptional(other))
                } else {
                    bail!(
                        "unknown critical AuxKind tag {other} (AUX_FLAG_OPTIONAL not set)"
                    )
                }
            }
        }
    }
}

/// Borrowed zero-copy view of a generalized sideband tensor/table block (`20B` header + `data`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuxBlockRef<'a> {
    pub kind: AuxKind,
    pub dtype: WireDType,
    pub aux_flags: u16,
    pub target_layer: u32,
    pub dim0: u32,
    pub dim1: u32,
    pub data: &'a [u8],
}

impl<'a> AuxBlockRef<'a> {
    pub const fn is_optional(&self) -> bool {
        (self.aux_flags & AUX_FLAG_OPTIONAL) != 0
    }

    pub const fn is_remote_tap(&self) -> bool {
        matches!(self.kind, AuxKind::UnknownOptional(AUX_KIND_REMOTE_TAP_TAG))
    }

    #[inline]
    pub fn wire_bytes(&self) -> anyhow::Result<usize> {
        AUX_BLOCK_HEADER_BYTES
            .checked_add(self.data.len())
            .context("AuxBlock wire byte len overflow")
    }

    pub fn decode_f32(&self) -> anyhow::Result<Vec<f32>> {
        ensure!(
            self.dtype != WireDType::None,
            "AuxBlock with WireDType::None is a raw integer table, not numeric rows"
        );
        let elems = (self.dim0 as usize)
            .checked_mul(self.dim1 as usize)
            .context("AuxBlock f32 element count overflow")?;
        let mut out = vec![0.0f32; elems];
        decode_rows(
            self.dtype,
            self.data,
            self.dim0 as usize,
            self.dim1 as usize,
            &mut out,
        )?;
        Ok(out)
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            (self.aux_flags & !ALLOWED_AUX_FLAGS) == 0,
            "AuxBlock unknown aux_flags bits 0x{:04x}",
            self.aux_flags
        );
        if let AuxKind::UnknownOptional(tag) = self.kind {
            ensure!(
                tag >= 6,
                "AuxKind::UnknownOptional tag {tag} overlaps standard tags 0..=5"
            );
            ensure!(
                self.is_optional(),
                "AuxKind::UnknownOptional({tag}) requires AUX_FLAG_OPTIONAL"
            );
        }
        ensure!(
            self.data.len() <= MAX_AUX_TOTAL_BYTES,
            "AuxBlock data len {} exceeds limit {MAX_AUX_TOTAL_BYTES}",
            self.data.len()
        );
        if self.dtype != WireDType::None {
            let exp = self
                .dtype
                .encoded_matrix_bytes(self.dim0 as usize, self.dim1 as usize)?;
            ensure!(
                self.data.len() == exp,
                "AuxBlock ({:?}, {:?}) data len {} != expected {exp} ({}x{})",
                self.kind,
                self.dtype,
                self.data.len(),
                self.dim0,
                self.dim1
            );
        }
        Ok(())
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> anyhow::Result<()> {
        self.validate()?;
        let data_len = u32::try_from(self.data.len()).context("AuxBlock len overflow")?;
        out.push(self.kind.as_u8());
        out.push(self.dtype.as_u8());
        out.extend_from_slice(&self.aux_flags.to_le_bytes());
        out.extend_from_slice(&self.target_layer.to_le_bytes());
        out.extend_from_slice(&self.dim0.to_le_bytes());
        out.extend_from_slice(&self.dim1.to_le_bytes());
        out.extend_from_slice(&data_len.to_le_bytes());
        out.extend_from_slice(self.data);
        Ok(())
    }

    pub fn decode_from(buf: &'a [u8], off: &mut usize) -> anyhow::Result<Self> {
        ensure!(
            buf.len().saturating_sub(*off) >= AUX_BLOCK_HEADER_BYTES,
            "truncated AuxBlock header"
        );
        let hdr = &buf[*off..*off + AUX_BLOCK_HEADER_BYTES];
        let aux_flags = u16::from_le_bytes([hdr[2], hdr[3]]);
        ensure!(
            (aux_flags & !ALLOWED_AUX_FLAGS) == 0,
            "AuxBlock unknown aux_flags bits 0x{aux_flags:04x}"
        );
        let kind = AuxKind::from_u8_with_flags(hdr[0], aux_flags)?;
        let dtype = WireDType::from_u8(hdr[1])?;
        let target_layer = u32::from_le_bytes([hdr[4], hdr[5], hdr[6], hdr[7]]);
        let dim0 = u32::from_le_bytes([hdr[8], hdr[9], hdr[10], hdr[11]]);
        let dim1 = u32::from_le_bytes([hdr[12], hdr[13], hdr[14], hdr[15]]);
        let data_len = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]) as usize;
        *off += AUX_BLOCK_HEADER_BYTES;

        ensure!(
            data_len <= MAX_AUX_TOTAL_BYTES,
            "AuxBlock data_len {data_len} exceeds {MAX_AUX_TOTAL_BYTES}"
        );
        if dtype != WireDType::None {
            let exp = dtype.encoded_matrix_bytes(dim0 as usize, dim1 as usize)?;
            ensure!(
                data_len == exp,
                "AuxBlock ({kind:?}, {dtype:?}) data_len {data_len} != expected {exp}"
            );
        }
        ensure!(buf.len().saturating_sub(*off) >= data_len, "truncated AuxBlock data");
        let data = &buf[*off..*off + data_len];
        *off += data_len;
        Ok(Self {
            kind,
            dtype,
            aux_flags,
            target_layer,
            dim0,
            dim1,
            data,
        })
    }

    pub fn to_owned_block(&self) -> AuxBlock {
        AuxBlock {
            kind: self.kind,
            dtype: self.dtype,
            aux_flags: self.aux_flags,
            target_layer: self.target_layer,
            dim0: self.dim0,
            dim1: self.dim1,
            data: self.data.to_vec(),
        }
    }
}

/// Generalized sideband tensor/table block (`20B` header + `data`).
///
/// `WireDType::None` is permitted for raw integer tables (`PositionNd` `u32`s,
/// `DraftTreeParents` `i16`s); numeric `WireDType`s enforce exact `[dim0, dim1]` byte counts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuxBlock {
    pub kind: AuxKind,
    pub dtype: WireDType,
    #[serde(default)]
    pub aux_flags: u16,
    pub target_layer: u32,
    pub dim0: u32,
    pub dim1: u32,
    pub data: Vec<u8>,
}

impl AuxBlock {
    #[inline]
    pub fn as_ref(&self) -> AuxBlockRef<'_> {
        AuxBlockRef {
            kind: self.kind,
            dtype: self.dtype,
            aux_flags: self.aux_flags,
            target_layer: self.target_layer,
            dim0: self.dim0,
            dim1: self.dim1,
            data: &self.data,
        }
    }

    pub fn from_f32(
        kind: AuxKind,
        dtype: WireDType,
        target_layer: u32,
        dim0: u32,
        dim1: u32,
        rows: &[f32],
    ) -> anyhow::Result<Self> {
        ensure!(
            dtype != WireDType::None,
            "AuxBlock::from_f32 requires numeric WireDType"
        );
        let aux_flags = if matches!(kind, AuxKind::UnknownOptional(_)) {
            AUX_FLAG_OPTIONAL
        } else {
            0
        };
        let mut data = Vec::new();
        encode_rows(dtype, rows, dim0 as usize, dim1 as usize, &mut data)?;
        Ok(Self {
            kind,
            dtype,
            aux_flags,
            target_layer,
            dim0,
            dim1,
            data,
        })
    }

    pub const fn is_optional(&self) -> bool {
        (self.aux_flags & AUX_FLAG_OPTIONAL) != 0
    }

    /// Move a `TapBlock` into an optional `AuxBlock` (`AUX_KIND_REMOTE_TAP_TAG`,
    /// `AUX_FLAG_OPTIONAL`) without cloning its payload buffer.
    pub fn into_remote_tap_from_block(block: TapBlock) -> anyhow::Result<Self> {
        let aux = Self {
            kind: AuxKind::UnknownOptional(AUX_KIND_REMOTE_TAP_TAG),
            dtype: block.desc.dtype,
            aux_flags: AUX_FLAG_OPTIONAL,
            target_layer: block.desc.layer_id,
            dim0: block.desc.n_rows,
            dim1: block.desc.tap_width,
            data: block.data,
        };
        aux.validate()?;
        Ok(aux)
    }

    /// Wrap a `TapBlock` into an optional `AuxBlock` (`AUX_KIND_REMOTE_TAP_TAG`,
    /// `AUX_FLAG_OPTIONAL`) for wire-compatible attachment to `PrefillChunkReq::aux`.
    pub fn remote_tap_from_block(tap: &TapBlock) -> anyhow::Result<Self> {
        Self::into_remote_tap_from_block(tap.clone())
    }

    /// True when this `AuxBlock` carries a remote `TapBlock` payload (`AUX_KIND_REMOTE_TAP_TAG`).
    pub const fn is_remote_tap(&self) -> bool {
        matches!(self.kind, AuxKind::UnknownOptional(AUX_KIND_REMOTE_TAP_TAG))
    }

    pub fn decode_f32(&self) -> anyhow::Result<Vec<f32>> {
        self.as_ref().decode_f32()
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        self.as_ref().validate()
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> anyhow::Result<()> {
        self.as_ref().encode_into(out)
    }

    pub fn decode_from(buf: &[u8], off: &mut usize) -> anyhow::Result<Self> {
        Ok(AuxBlockRef::decode_from(buf, off)?.to_owned_block())
    }
}

/// Compute exact encoded byte length of an optional `AuxBlock` section (`0` when empty).
pub fn aux_blocks_encoded_bytes(blocks: &[AuxBlock]) -> anyhow::Result<usize> {
    if blocks.is_empty() {
        return Ok(0);
    }
    let mut total = 4usize;
    for b in blocks {
        total = total
            .checked_add(b.as_ref().wire_bytes()?)
            .context("AuxBlock section byte len overflow")?;
    }
    Ok(total)
}

/// Encode a `u32`-prefixed list of `AuxBlock`s enforcing `<= MAX_AUX_BLOCKS` and
/// `<= MAX_AUX_TOTAL_BYTES` total payload across all blocks in the frame.
pub fn encode_aux_blocks(blocks: &[AuxBlock], out: &mut Vec<u8>) -> anyhow::Result<()> {
    ensure!(
        blocks.len() <= MAX_AUX_BLOCKS,
        "AuxBlock count {} exceeds MAX_AUX_BLOCKS ({MAX_AUX_BLOCKS})",
        blocks.len()
    );
    let mut total_bytes = 0usize;
    for b in blocks {
        b.validate()?;
        total_bytes = total_bytes
            .checked_add(b.data.len())
            .context("total AuxBlock byte count overflow")?;
    }
    ensure!(
        total_bytes <= MAX_AUX_TOTAL_BYTES,
        "total AuxBlock data {total_bytes} exceeds 16 MiB limit ({MAX_AUX_TOTAL_BYTES})"
    );
    out.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
    for b in blocks {
        b.encode_into(out)?;
    }
    Ok(())
}

/// Decode a `u32`-prefixed list of borrowed `AuxBlockRef`s enforcing `<= MAX_AUX_BLOCKS` and
/// `<= MAX_AUX_TOTAL_BYTES` total payload across all blocks in the frame, with zero payload copies.
pub fn decode_aux_blocks_ref<'a>(
    buf: &'a [u8],
    off: &mut usize,
) -> anyhow::Result<Vec<AuxBlockRef<'a>>> {
    ensure!(buf.len().saturating_sub(*off) >= 4, "truncated AuxBlock count");
    let count = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap()) as usize;
    *off += 4;
    ensure!(
        count <= MAX_AUX_BLOCKS,
        "AuxBlock count {count} exceeds MAX_AUX_BLOCKS ({MAX_AUX_BLOCKS})"
    );
    let mut total_bytes = 0usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let block = AuxBlockRef::decode_from(buf, off)?;
        total_bytes = total_bytes
            .checked_add(block.data.len())
            .context("total AuxBlock byte count overflow")?;
        ensure!(
            total_bytes <= MAX_AUX_TOTAL_BYTES,
            "total AuxBlock data {total_bytes} exceeds 16 MiB limit ({MAX_AUX_TOTAL_BYTES})"
        );
        out.push(block);
    }
    Ok(out)
}

/// Decode a `u32`-prefixed list of owned `AuxBlock`s enforcing `<= MAX_AUX_BLOCKS` and
/// `<= MAX_AUX_TOTAL_BYTES` total payload across all blocks in the frame.
pub fn decode_aux_blocks(buf: &[u8], off: &mut usize) -> anyhow::Result<Vec<AuxBlock>> {
    let refs = decode_aux_blocks_ref(buf, off)?;
    Ok(refs.into_iter().map(|r| r.to_owned_block()).collect())
}
