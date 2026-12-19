//! Unified 16-byte `TapDescriptor` (`owner_stage_id: u16`), owned/borrowed `TapBlock` /
//! `TapBlockRef`, and re-exported `AuxBlock` / `AuxBlockRef` sidebands.
//!
//! Input: tap/aux descriptors, raw encoded tensor byte slices, or `f32` activation rows.
//! Output: bounded wire encodings and validated owned or zero-copy borrowed block views.
//! Invariants: rejects `WireDType::None` for taps, enforces exact `[n_rows, tap_width]` sizes,
//! and bounds tap/aux counts and aggregate byte lengths prior to allocation.

mod aux_block;

use crate::codec::{WireDType, decode_rows, encode_rows, encode_rows_append};
use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};

pub use aux_block::{
    ALLOWED_AUX_FLAGS, AUX_BLOCK_HEADER_BYTES, AUX_FLAG_OPTIONAL, AUX_KIND_REMOTE_TAP_TAG,
    AuxBlock, AuxBlockRef, AuxKind, MAX_AUX_BLOCKS, MAX_AUX_SECTION_BYTES, MAX_AUX_TOTAL_BYTES,
    aux_blocks_encoded_bytes, decode_aux_blocks, decode_aux_blocks_ref, encode_aux_blocks,
};

pub const TAP_DESC_BYTES: usize = 16;
pub const MAX_OWNED_TAPS: usize = 64;

/// Independent 16-byte tap tensor descriptor preserving `layer_id`, `tap_order: u8` (`0..64`),
/// `dtype: WireDType`, `owner_stage_id: u16` (matching `ReadyAck::stage_id`), `tap_width`, and `n_rows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TapDescriptor {
    pub layer_id: u32,
    pub tap_order: u8,
    pub dtype: WireDType,
    pub owner_stage_id: u16,
    pub tap_width: u32,
    pub n_rows: u32,
}

impl TapDescriptor {
    pub fn encode(&self) -> anyhow::Result<[u8; TAP_DESC_BYTES]> {
        ensure!(
            self.dtype != WireDType::None,
            "TapDescriptor dtype cannot be WireDType::None"
        );
        ensure!(
            (self.tap_order as usize) < MAX_OWNED_TAPS,
            "TapDescriptor tap_order {} >= MAX_OWNED_TAPS ({MAX_OWNED_TAPS})",
            self.tap_order
        );
        ensure!(self.tap_width > 0, "TapDescriptor tap_width must be > 0");
        let mut b = [0u8; TAP_DESC_BYTES];
        b[0..4].copy_from_slice(&self.layer_id.to_le_bytes());
        b[4] = self.tap_order;
        b[5] = self.dtype.as_u8();
        b[6..8].copy_from_slice(&self.owner_stage_id.to_le_bytes());
        b[8..12].copy_from_slice(&self.tap_width.to_le_bytes());
        b[12..16].copy_from_slice(&self.n_rows.to_le_bytes());
        Ok(b)
    }

    pub fn decode(b: &[u8]) -> anyhow::Result<Self> {
        ensure!(b.len() >= TAP_DESC_BYTES, "truncated TapDescriptor");
        let layer_id = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
        let tap_order = b[4];
        ensure!(
            (tap_order as usize) < MAX_OWNED_TAPS,
            "TapDescriptor tap_order {tap_order} >= MAX_OWNED_TAPS ({MAX_OWNED_TAPS})"
        );
        let dtype = WireDType::from_u8(b[5])?;
        ensure!(
            dtype != WireDType::None,
            "TapDescriptor dtype cannot be WireDType::None"
        );
        let owner_stage_id = u16::from_le_bytes([b[6], b[7]]);
        let tap_width = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        let n_rows = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
        ensure!(tap_width > 0, "TapDescriptor tap_width must be > 0");
        Ok(Self {
            layer_id,
            tap_order,
            dtype,
            owner_stage_id,
            tap_width,
            n_rows,
        })
    }

    pub fn expected_bytes(&self) -> anyhow::Result<usize> {
        ensure!(
            self.dtype != WireDType::None,
            "TapDescriptor dtype cannot be WireDType::None"
        );
        self.dtype
            .encoded_matrix_bytes(self.n_rows as usize, self.tap_width as usize)
    }
}

/// Borrowed zero-copy view of a wire `TapBlock` (`16B TapDescriptor || u32 len || data`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TapBlockRef<'a> {
    pub desc: TapDescriptor,
    pub data: &'a [u8],
}

impl<'a> TapBlockRef<'a> {
    #[inline]
    pub fn wire_bytes(&self) -> anyhow::Result<usize> {
        (TAP_DESC_BYTES + 4)
            .checked_add(self.data.len())
            .context("TapBlock wire byte len overflow")
    }

    pub fn decode_f32(&self) -> anyhow::Result<Vec<f32>> {
        ensure!(
            self.desc.dtype != WireDType::None,
            "TapBlock dtype cannot be WireDType::None"
        );
        let elems = (self.desc.n_rows as usize)
            .checked_mul(self.desc.tap_width as usize)
            .context("TapBlock f32 element count overflow")?;
        let mut out = vec![0.0f32; elems];
        decode_rows(
            self.desc.dtype,
            self.data,
            self.desc.n_rows as usize,
            self.desc.tap_width as usize,
            &mut out,
        )?;
        Ok(out)
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> anyhow::Result<()> {
        let desc_bytes = self.desc.encode()?;
        let exp = self.desc.expected_bytes()?;
        ensure!(
            self.data.len() == exp,
            "TapBlock data len {} != expected {exp}",
            self.data.len()
        );
        let len_u32 = u32::try_from(self.data.len()).context("TapBlock byte len overflow")?;
        out.extend_from_slice(&desc_bytes);
        out.extend_from_slice(&len_u32.to_le_bytes());
        out.extend_from_slice(self.data);
        Ok(())
    }

    pub fn decode_from(buf: &'a [u8], off: &mut usize) -> anyhow::Result<Self> {
        ensure!(
            buf.len().saturating_sub(*off) >= TAP_DESC_BYTES + 4,
            "truncated TapBlock header"
        );
        let desc = TapDescriptor::decode(&buf[*off..*off + TAP_DESC_BYTES])?;
        *off += TAP_DESC_BYTES;
        let len = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap()) as usize;
        *off += 4;
        let exp = desc.expected_bytes()?;
        ensure!(
            len == exp,
            "TapBlock byte len {len} != expected {exp} for ({}x{}, {:?})",
            desc.n_rows,
            desc.tap_width,
            desc.dtype
        );
        ensure!(buf.len().saturating_sub(*off) >= len, "truncated TapBlock data");
        let data = &buf[*off..*off + len];
        *off += len;
        Ok(Self { desc, data })
    }

    pub fn to_owned_block(&self) -> TapBlock {
        TapBlock {
            desc: self.desc,
            data: self.data.to_vec(),
        }
    }
}

/// Unified tap tensor payload (`16B TapDescriptor || u32 len || data`) shared across
/// `ActivationRsp` and `StageOutputStepReq`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TapBlock {
    pub desc: TapDescriptor,
    pub data: Vec<u8>,
}

impl TapBlock {
    #[inline]
    pub fn as_ref(&self) -> TapBlockRef<'_> {
        TapBlockRef {
            desc: self.desc,
            data: &self.data,
        }
    }

    #[inline]
    pub fn wire_bytes(&self) -> anyhow::Result<usize> {
        self.as_ref().wire_bytes()
    }

    pub fn from_f32(desc: TapDescriptor, rows: &[f32]) -> anyhow::Result<Self> {
        ensure!(
            desc.dtype != WireDType::None,
            "TapBlock dtype cannot be WireDType::None"
        );
        let mut data = Vec::new();
        encode_rows(
            desc.dtype,
            rows,
            desc.n_rows as usize,
            desc.tap_width as usize,
            &mut data,
        )?;
        Ok(Self { desc, data })
    }

    pub fn decode_f32(&self) -> anyhow::Result<Vec<f32>> {
        self.as_ref().decode_f32()
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> anyhow::Result<()> {
        self.as_ref().encode_into(out)
    }

    pub fn decode_from(buf: &[u8], off: &mut usize) -> anyhow::Result<Self> {
        Ok(TapBlockRef::decode_from(buf, off)?.to_owned_block())
    }
}

/// Encode a single `TapBlock` (`16B TapDescriptor || u32 len || encoded_data`) directly from
/// `f32` rows into `out` without an intermediate `Vec<u8>` allocation. Rolls back `out` on error.
pub fn encode_tap_block_f32_append(
    desc: TapDescriptor,
    rows: &[f32],
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let desc_bytes = desc.encode()?;
    let exp = desc.expected_bytes()?;
    let len_u32 = u32::try_from(exp).context("TapBlock byte len overflow")?;
    let start = out.len();
    out.extend_from_slice(&desc_bytes);
    out.extend_from_slice(&len_u32.to_le_bytes());
    if let Err(err) = encode_rows_append(
        desc.dtype,
        rows,
        desc.n_rows as usize,
        desc.tap_width as usize,
        out,
    ) {
        out.truncate(start);
        return Err(err);
    }
    debug_assert_eq!(out.len() - start, TAP_DESC_BYTES + 4 + exp);
    Ok(())
}

/// Compute exact encoded byte length of a `u32`-prefixed `TapBlock` section.
pub fn tap_blocks_encoded_bytes(taps: &[TapBlock]) -> anyhow::Result<usize> {
    let mut total = 4usize;
    for tap in taps {
        total = total
            .checked_add(tap.wire_bytes()?)
            .context("tap blocks section byte len overflow")?;
    }
    Ok(total)
}

/// Encode a `u32`-prefixed list of `TapBlock`s (`<= max_taps`).
pub fn encode_tap_blocks(
    taps: &[TapBlock],
    max_taps: usize,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    ensure!(
        taps.len() <= max_taps,
        "tap block count {} exceeds limit {max_taps}",
        taps.len()
    );
    out.extend_from_slice(&(taps.len() as u32).to_le_bytes());
    for tap in taps {
        tap.encode_into(out)?;
    }
    Ok(())
}

/// Decode a `u32`-prefixed list of borrowed `TapBlockRef`s (`<= max_taps`) with zero payload copies.
pub fn decode_tap_blocks_ref<'a>(
    buf: &'a [u8],
    off: &mut usize,
    max_taps: usize,
) -> anyhow::Result<Vec<TapBlockRef<'a>>> {
    ensure!(buf.len().saturating_sub(*off) >= 4, "truncated tap block count");
    let count = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap()) as usize;
    *off += 4;
    ensure!(
        count <= max_taps,
        "tap block count {count} exceeds limit {max_taps}"
    );
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(TapBlockRef::decode_from(buf, off)?);
    }
    Ok(out)
}

/// Decode a `u32`-prefixed list of owned `TapBlock`s (`<= max_taps`).
pub fn decode_tap_blocks(
    buf: &[u8],
    off: &mut usize,
    max_taps: usize,
) -> anyhow::Result<Vec<TapBlock>> {
    let refs = decode_tap_blocks_ref(buf, off, max_taps)?;
    Ok(refs.into_iter().map(|r| r.to_owned_block()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tap_block_u16_stage_id_and_aux_block_optional_vs_critical_roundtrip() {
        let desc = TapDescriptor {
            layer_id: 14,
            tap_order: 1,
            dtype: WireDType::F16,
            owner_stage_id: 512,
            tap_width: 32,
            n_rows: 3,
        };
        let rows: Vec<f32> = (0..96).map(|i| (i as f32 - 48.0) * 0.125).collect();
        let tap = TapBlock::from_f32(desc, &rows).unwrap();
        let mut direct_tap = Vec::new();
        tap.encode_into(&mut direct_tap).unwrap();
        let mut appended_tap = vec![0xEEu8; 3];
        encode_tap_block_f32_append(desc, &rows, &mut appended_tap).unwrap();
        assert_eq!(&appended_tap[3..], direct_tap.as_slice());
        let mut bad_rows = rows.clone();
        bad_rows[0] = f32::NAN;
        let saved_len = appended_tap.len();
        assert!(encode_tap_block_f32_append(desc, &bad_rows, &mut appended_tap).is_err());
        assert_eq!(appended_tap.len(), saved_len);
        let mut buf = Vec::new();
        encode_tap_blocks(std::slice::from_ref(&tap), MAX_OWNED_TAPS, &mut buf).unwrap();
        assert_eq!(buf.len(), tap_blocks_encoded_bytes(std::slice::from_ref(&tap)).unwrap());
        let mut off = 0usize;
        let dec_taps = decode_tap_blocks(&buf, &mut off, MAX_OWNED_TAPS).unwrap();
        assert_eq!(off, buf.len());
        assert_eq!(dec_taps[0].desc.owner_stage_id, 512);
        assert_eq!(dec_taps[0].decode_f32().unwrap(), rows);

        let mut off_ref = 0usize;
        let dec_taps_ref = decode_tap_blocks_ref(&buf, &mut off_ref, MAX_OWNED_TAPS).unwrap();
        assert_eq!(off_ref, buf.len());
        assert_eq!(dec_taps_ref.len(), 1);
        assert_eq!(dec_taps_ref[0], tap.as_ref());
        assert_eq!(dec_taps_ref[0].to_owned_block(), tap);

        let moved_aux = AuxBlock::into_remote_tap_from_block(tap.clone()).unwrap();
        let cloned_aux = AuxBlock::remote_tap_from_block(&tap).unwrap();
        assert_eq!(moved_aux, cloned_aux);
        assert!(moved_aux.is_remote_tap());
        assert!(moved_aux.as_ref().is_remote_tap());

        let ple =
            AuxBlock::from_f32(AuxKind::Ple, WireDType::Q8_0, u32::MAX, 2, 32, &[0.5f32; 64])
                .unwrap();
        let pos_nd = AuxBlock {
            kind: AuxKind::PositionNd,
            dtype: WireDType::None,
            aux_flags: 0,
            target_layer: u32::MAX,
            dim0: 3,
            dim1: 2,
            data: vec![0u8; 24],
        };
        let opt_ext = AuxBlock {
            kind: AuxKind::UnknownOptional(42),
            dtype: WireDType::None,
            aux_flags: AUX_FLAG_OPTIONAL,
            target_layer: 7,
            dim0: 1,
            dim1: 4,
            data: vec![1, 2, 3, 4],
        };
        let blocks = vec![ple, pos_nd, opt_ext];
        let mut aux_buf = Vec::new();
        encode_aux_blocks(&blocks, &mut aux_buf).unwrap();
        assert_eq!(aux_buf.len(), aux_blocks_encoded_bytes(&blocks).unwrap());
        let mut aux_off = 0usize;
        let dec_aux = decode_aux_blocks(&aux_buf, &mut aux_off).unwrap();
        assert_eq!(aux_off, aux_buf.len());
        assert_eq!(dec_aux, blocks);

        let mut aux_off_ref = 0usize;
        let dec_aux_ref = decode_aux_blocks_ref(&aux_buf, &mut aux_off_ref).unwrap();
        assert_eq!(aux_off_ref, aux_buf.len());
        assert_eq!(
            dec_aux_ref.iter().map(AuxBlockRef::to_owned_block).collect::<Vec<_>>(),
            blocks
        );

        // Unknown CRITICAL AuxKind (`aux_flags == 0`, tag = 42) MUST be rejected!
        let mut bad_crit = Vec::new();
        bad_crit.extend_from_slice(&1u32.to_le_bytes());
        bad_crit.push(42u8); // unknown tag
        bad_crit.push(0u8); // WireDType::None
        bad_crit.extend_from_slice(&0u16.to_le_bytes()); // critical!
        bad_crit.extend_from_slice(&0u32.to_le_bytes());
        bad_crit.extend_from_slice(&1u32.to_le_bytes());
        bad_crit.extend_from_slice(&1u32.to_le_bytes());
        bad_crit.extend_from_slice(&2u32.to_le_bytes());
        bad_crit.extend_from_slice(&[0xAA, 0xBB]);
        let mut bad_off = 0usize;
        assert!(decode_aux_blocks(&bad_crit, &mut bad_off).is_err());

        // > MAX_AUX_BLOCKS rejected.
        let too_many: Vec<AuxBlock> = (0..=MAX_AUX_BLOCKS)
            .map(|_| AuxBlock {
                kind: AuxKind::DraftTreeParents,
                dtype: WireDType::None,
                aux_flags: 0,
                target_layer: 0,
                dim0: 1,
                dim1: 1,
                data: vec![0, 0],
            })
            .collect();
        let mut tmp = Vec::new();
        assert!(encode_aux_blocks(&too_many, &mut tmp).is_err());

        // Aggregate > 16 MiB across two blocks rejected!
        let big_half = AuxBlock {
            kind: AuxKind::PositionNd,
            dtype: WireDType::None,
            aux_flags: 0,
            target_layer: u32::MAX,
            dim0: 1,
            dim1: 1,
            data: vec![0u8; 9 * 1024 * 1024],
        };
        assert!(encode_aux_blocks(&[big_half.clone(), big_half], &mut tmp).is_err());
    }
}
