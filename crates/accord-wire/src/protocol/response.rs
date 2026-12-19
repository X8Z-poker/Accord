//! `ACRD v1` shared activation response envelope (`ActivationRsp` and zero-copy
//! `ActivationRspRef`) for `PrefillChunk` and `ForwardWindow` stage execution.
//!
//! Input: response headers, encoded hidden activations, `TapBlock`s, `AuxBlock`s, or wire bytes.
//! Output: validated owned/borrowed activation responses and 64-byte-aligned wire payloads.
//! Invariants: `hidden_encoded` always starts at payload-relative byte offset 64, exact byte
//! totals are reserved before encoding, and `OP_FLAG_NO_HIDDEN_OUT` / `OP_FLAG_TAIL_REDUCE`
//! contracts match the originating request.

use super::{
    AuxBlock, AuxBlockRef, MAX_OWNED_TAPS, OP_HEADER_BYTES, OpHeader, TAP_DESC_BYTES, TapBlock,
    TapBlockRef, TapDescriptor, aux_blocks_encoded_bytes, decode_aux_blocks_ref, encode_aux_blocks,
    encode_tap_block_f32_append,
};
use crate::codec::{
    FLAG_HAS_AUX, WireDType, encode_rows_append, pad_payload_to_64, verify_zero_pad_64,
};
use crate::cursor::{read_bytes, read_u32_le};
use crate::frame::MAC_BYTES;
use anyhow::{Context, ensure};

fn validate_activation_rsp_against_req_common(
    rsp_hdr: &OpHeader,
    out_rows: u32,
    hidden_empty: bool,
    req_hdr: &OpHeader,
    req_n_tokens: u32,
) -> anyhow::Result<()> {
    if req_hdr.no_hidden_out() {
        ensure!(
            rsp_hdr.no_hidden_out()
                && !rsp_hdr.tail_reduce()
                && out_rows == 0
                && rsp_hdr.dtype == WireDType::None
                && hidden_empty,
            "ActivationRsp for OP_FLAG_NO_HIDDEN_OUT must return no_hidden_out with out_rows == 0 and WireDType::None"
        );
        return Ok(());
    }
    ensure!(
        !rsp_hdr.no_hidden_out(),
        "ActivationRsp set OP_FLAG_NO_HIDDEN_OUT when request did not ask for it"
    );
    if !req_hdr.tail_reduce() {
        ensure!(
            !rsp_hdr.tail_reduce(),
            "ActivationRsp set OP_FLAG_TAIL_REDUCE when request did not request tail reduction"
        );
        ensure!(
            out_rows == req_n_tokens,
            "ActivationRsp out_rows {out_rows} != req n_tokens {req_n_tokens} without OP_FLAG_TAIL_REDUCE"
        );
    } else {
        ensure!(
            rsp_hdr.tail_reduce() && out_rows == 1,
            "ActivationRsp for OP_FLAG_TAIL_REDUCE must set OP_FLAG_TAIL_REDUCE with out_rows == 1, got rows={out_rows}"
        );
    }
    Ok(())
}

/// Borrowed zero-copy view of `ActivationRsp` for `PrefillChunk` and `ForwardWindow`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActivationRspRef<'a> {
    pub hdr: OpHeader,
    pub out_rows: u32,
    pub row_width: u32,
    pub hidden_encoded: &'a [u8],
    pub taps: Vec<TapBlockRef<'a>>,
    pub aux: Vec<AuxBlockRef<'a>>,
}

impl<'a> ActivationRspRef<'a> {
    pub fn wire_flags(&self) -> u32 {
        ActivationRsp::wire_flags_for(self.hdr.dtype, !self.aux.is_empty())
    }

    pub fn validate_against_req(
        &self,
        req_hdr: &OpHeader,
        req_n_tokens: u32,
    ) -> anyhow::Result<()> {
        validate_activation_rsp_against_req_common(
            &self.hdr,
            self.out_rows,
            self.hidden_encoded.is_empty(),
            req_hdr,
            req_n_tokens,
        )
    }

    pub fn decode(buf: &'a [u8], flags: u32, hidden_dim: u32) -> anyhow::Result<Self> {
        let flag_dtype = WireDType::from_flags(flags)?;
        ensure!(buf.len() >= ActivationRsp::HIDDEN_OFFSET, "ActivationRsp too short");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        ensure!(
            hdr.dtype == flag_dtype,
            "ActivationRsp OpHeader.dtype {:?} != frame flags dtype {:?}",
            hdr.dtype,
            flag_dtype
        );
        ensure!(
            !(hdr.no_hidden_out() && hdr.tail_reduce()),
            "ActivationRsp cannot combine OP_FLAG_NO_HIDDEN_OUT and OP_FLAG_TAIL_REDUCE"
        );
        let mut off = OP_HEADER_BYTES;
        let out_rows = read_u32_le(buf, &mut off)?;
        let row_width = read_u32_le(buf, &mut off)?;
        let hidden_len = read_u32_le(buf, &mut off)? as usize;
        let n_taps = read_u32_le(buf, &mut off)? as usize;
        ensure!(n_taps <= MAX_OWNED_TAPS, "invalid ActivationRsp n_taps");
        ensure!(
            hidden_dim > 0 && row_width > 0 && row_width.is_multiple_of(hidden_dim),
            "ActivationRsp row_width {row_width} not a positive multiple of hidden_dim {hidden_dim}"
        );
        if hdr.no_hidden_out() {
            ensure!(
                hdr.dtype == WireDType::None && out_rows == 0 && hidden_len == 0,
                "ActivationRsp with OP_FLAG_NO_HIDDEN_OUT requires WireDType::None, out_rows=0, hidden_len=0"
            );
        } else {
            ensure!(
                hdr.dtype != WireDType::None && out_rows > 0,
                "invalid ActivationRsp dims or WireDType::None without OP_FLAG_NO_HIDDEN_OUT"
            );
            if hdr.tail_reduce() {
                ensure!(
                    out_rows == 1,
                    "ActivationRsp setting OP_FLAG_TAIL_REDUCE must have out_rows == 1, got {out_rows}"
                );
            }
            let expected = hdr
                .dtype
                .encoded_matrix_bytes(out_rows as usize, row_width as usize)?;
            ensure!(hidden_len == expected, "ActivationRsp hidden_len mismatch");
        }
        verify_zero_pad_64(buf, &mut off)?;
        debug_assert_eq!(off, ActivationRsp::HIDDEN_OFFSET);
        let hidden_encoded = read_bytes(buf, &mut off, hidden_len, "ActivationRsp hidden")?;

        let mut taps = Vec::with_capacity(n_taps);
        for _ in 0..n_taps {
            taps.push(TapBlockRef::decode_from(buf, &mut off)?);
        }
        let aux = if (flags & FLAG_HAS_AUX) != 0 {
            let blocks = decode_aux_blocks_ref(buf, &mut off)?;
            ensure!(!blocks.is_empty(), "ActivationRsp set FLAG_HAS_AUX with 0 AuxBlocks");
            blocks
        } else {
            Vec::new()
        };
        ensure!(off == buf.len(), "ActivationRsp has unexpected trailing bytes");
        Ok(Self {
            hdr,
            out_rows,
            row_width,
            hidden_encoded,
            taps,
            aux,
        })
    }

    pub fn into_owned(self) -> ActivationRsp {
        ActivationRsp {
            hdr: self.hdr,
            out_rows: self.out_rows,
            row_width: self.row_width,
            hidden_encoded: self.hidden_encoded.to_vec(),
            taps: self.taps.into_iter().map(|t| t.to_owned_block()).collect(),
            aux: self.aux.into_iter().map(|a| a.to_owned_block()).collect(),
        }
    }
}

fn validate_activation_rsp_header(
    hdr: &OpHeader,
    out_rows: u32,
    row_width: u32,
    n_taps: usize,
    hidden_dim: u32,
) -> anyhow::Result<usize> {
    ensure!(
        !(hdr.no_hidden_out() && hdr.tail_reduce()),
        "ActivationRsp cannot combine OP_FLAG_NO_HIDDEN_OUT and OP_FLAG_TAIL_REDUCE"
    );
    ensure!(n_taps <= MAX_OWNED_TAPS, "ActivationRsp too many taps");
    ensure!(
        hidden_dim > 0 && row_width > 0 && row_width.is_multiple_of(hidden_dim),
        "ActivationRsp row_width {row_width} not a positive multiple of hidden_dim {hidden_dim}"
    );
    if hdr.no_hidden_out() {
        ensure!(
            hdr.dtype == WireDType::None && out_rows == 0,
            "ActivationRsp with OP_FLAG_NO_HIDDEN_OUT requires WireDType::None, out_rows=0"
        );
        return Ok(0);
    }
    ensure!(
        hdr.dtype != WireDType::None,
        "ActivationRsp requires non-None WireDType unless OP_FLAG_NO_HIDDEN_OUT is set"
    );
    ensure!(out_rows > 0, "ActivationRsp out_rows must be > 0");
    if hdr.tail_reduce() {
        ensure!(
            out_rows == 1,
            "ActivationRsp setting OP_FLAG_TAIL_REDUCE must have out_rows == 1, got {out_rows}"
        );
    }
    hdr.dtype
        .encoded_matrix_bytes(out_rows as usize, row_width as usize)
}

fn reserve_and_write_activation_rsp_header(
    hdr: &OpHeader,
    out_rows: u32,
    row_width: u32,
    hidden_len: usize,
    n_taps: usize,
    tail_bytes: usize,
    out: &mut Vec<u8>,
) -> anyhow::Result<(usize, usize)> {
    let hidden_len_u32 = u32::try_from(hidden_len).context("hidden_len overflow")?;
    let n_taps_u32 = u32::try_from(n_taps).context("n_taps overflow")?;
    let total_bytes = ActivationRsp::HIDDEN_OFFSET
        .checked_add(hidden_len)
        .and_then(|v| v.checked_add(tail_bytes))
        .context("ActivationRsp total byte len overflow")?;
    let payload_start = out.len();
    let reserve_len = if payload_start > 0 {
        total_bytes
            .checked_add(MAC_BYTES)
            .context("frame buffer reserve overflow")?
    } else {
        total_bytes
    };
    let hdr_bytes = hdr.encode()?;
    out.reserve(reserve_len);
    out.extend_from_slice(&hdr_bytes);
    out.extend_from_slice(&out_rows.to_le_bytes());
    out.extend_from_slice(&row_width.to_le_bytes());
    out.extend_from_slice(&hidden_len_u32.to_le_bytes());
    out.extend_from_slice(&n_taps_u32.to_le_bytes());
    pad_payload_to_64(out, payload_start);
    debug_assert_eq!(out.len() - payload_start, ActivationRsp::HIDDEN_OFFSET);
    Ok((payload_start, total_bytes))
}

/// Encode an `ActivationRsp` directly from borrowed slices into `out` (supports prefixed buffers
/// such as `AuthenticatedChannel::send_frame_with`).
#[allow(clippy::too_many_arguments)]
pub fn encode_activation_rsp_from_slices_into(
    hdr: &OpHeader,
    out_rows: u32,
    row_width: u32,
    hidden_encoded: &[u8],
    taps: &[TapBlock],
    aux: &[AuxBlock],
    hidden_dim: u32,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let expected = validate_activation_rsp_header(hdr, out_rows, row_width, taps.len(), hidden_dim)?;
    ensure!(
        hidden_encoded.len() == expected,
        "ActivationRsp hidden bytes {} != expected {expected}",
        hidden_encoded.len()
    );
    let mut taps_bytes = 0usize;
    for tap in taps {
        taps_bytes = taps_bytes
            .checked_add(tap.wire_bytes()?)
            .context("ActivationRsp taps byte len overflow")?;
    }
    let tail_bytes = taps_bytes
        .checked_add(aux_blocks_encoded_bytes(aux)?)
        .context("ActivationRsp tail byte len overflow")?;
    let (payload_start, total_bytes) = reserve_and_write_activation_rsp_header(
        hdr, out_rows, row_width, hidden_encoded.len(), taps.len(), tail_bytes, out,
    )?;
    let write_res = (|| -> anyhow::Result<()> {
        out.extend_from_slice(hidden_encoded);
        for tap in taps {
            tap.encode_into(out)?;
        }
        if !aux.is_empty() {
            encode_aux_blocks(aux, out)?;
        }
        debug_assert_eq!(out.len() - payload_start, total_bytes);
        Ok(())
    })();
    if write_res.is_err() {
        out.truncate(payload_start);
    }
    write_res
}

/// Append an `ActivationRsp` directly onto `out` (suitable for `AuthenticatedChannel::send_frame_with`),
/// quantizing `hidden_f32` and tap `f32` slices in place with no intermediate encoded buffers.
/// Rolls back `out` to its original length on error (for example on non-finite `f32` values).
#[allow(clippy::too_many_arguments)]
pub fn encode_activation_rsp_f32_append(
    hdr: &OpHeader,
    out_rows: u32,
    row_width: u32,
    hidden_f32: &[f32],
    taps: &[(TapDescriptor, &[f32])],
    aux: &[AuxBlock],
    hidden_dim: u32,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let expected_hidden =
        validate_activation_rsp_header(hdr, out_rows, row_width, taps.len(), hidden_dim)?;
    let expected_elems = if hdr.no_hidden_out() {
        0usize
    } else {
        (out_rows as usize)
            .checked_mul(row_width as usize)
            .context("ActivationRsp f32 element count overflow")?
    };
    ensure!(
        hidden_f32.len() == expected_elems,
        "ActivationRsp hidden_f32 len {} != expected {expected_elems}",
        hidden_f32.len()
    );
    let mut taps_bytes = 0usize;
    for &(desc, _) in taps {
        let tap_wire = (TAP_DESC_BYTES + 4)
            .checked_add(desc.expected_bytes()?)
            .context("ActivationRsp tap wire byte len overflow")?;
        taps_bytes = taps_bytes
            .checked_add(tap_wire)
            .context("ActivationRsp taps byte len overflow")?;
    }
    let tail_bytes = taps_bytes
        .checked_add(aux_blocks_encoded_bytes(aux)?)
        .context("ActivationRsp tail byte len overflow")?;
    let (payload_start, total_bytes) = reserve_and_write_activation_rsp_header(
        hdr, out_rows, row_width, expected_hidden, taps.len(), tail_bytes, out,
    )?;
    let write_res = (|| -> anyhow::Result<()> {
        if !hdr.no_hidden_out() {
            encode_rows_append(hdr.dtype, hidden_f32, out_rows as usize, row_width as usize, out)?;
        }
        for &(desc, rows) in taps {
            encode_tap_block_f32_append(desc, rows, out)?;
        }
        if !aux.is_empty() {
            encode_aux_blocks(aux, out)?;
        }
        debug_assert_eq!(out.len() - payload_start, total_bytes);
        Ok(())
    })();
    if write_res.is_err() {
        out.truncate(payload_start);
    }
    write_res
}

/// Shared response envelope for `PrefillChunk` and `ForwardWindow`.
///
/// `32B OpHeader + 16B fixed + 16B zero_pad = 64B`, so `hidden_encoded` ALWAYS starts at
/// exact byte offset `64`!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActivationRsp {
    pub hdr: OpHeader,
    pub out_rows: u32,
    pub row_width: u32,
    pub hidden_encoded: Vec<u8>,
    pub taps: Vec<TapBlock>,
    pub aux: Vec<AuxBlock>,
}

impl ActivationRsp {
    pub const FIXED_BYTES: usize = OP_HEADER_BYTES + 16;
    pub const HIDDEN_OFFSET: usize = 64;

    pub const fn wire_flags_for(dtype: WireDType, has_aux: bool) -> u32 {
        dtype.flag_bits() | if has_aux { FLAG_HAS_AUX } else { 0 }
    }

    pub fn wire_flags(&self) -> u32 {
        Self::wire_flags_for(self.hdr.dtype, !self.aux.is_empty())
    }

    /// Enforce exact `out_rows` contract relative to `req_hdr` (`OP_FLAG_NO_HIDDEN_OUT` /
    /// `OP_FLAG_TAIL_REDUCE`) and `req_n_tokens`:
    /// - When `req_hdr.no_hidden_out()`: `self.hdr.no_hidden_out()`, `out_rows == 0`, `dtype == None`.
    /// - When `req_hdr.tail_reduce()`: `self.hdr.tail_reduce()` and `out_rows == 1`.
    /// - Otherwise: `out_rows == req_n_tokens` and neither flag set.
    pub fn validate_against_req(
        &self,
        req_hdr: &OpHeader,
        req_n_tokens: u32,
    ) -> anyhow::Result<()> {
        validate_activation_rsp_against_req_common(
            &self.hdr,
            self.out_rows,
            self.hidden_encoded.is_empty(),
            req_hdr,
            req_n_tokens,
        )
    }

    pub fn encode_into(&self, hidden_dim: u32, out: &mut Vec<u8>) -> anyhow::Result<()> {
        encode_activation_rsp_from_slices_into(
            &self.hdr,
            self.out_rows,
            self.row_width,
            &self.hidden_encoded,
            &self.taps,
            &self.aux,
            hidden_dim,
            out,
        )
    }

    pub fn encode(&self, hidden_dim: u32) -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into(hidden_dim, &mut out)?;
        Ok(out)
    }

    pub fn decode(buf: &[u8], flags: u32, hidden_dim: u32) -> anyhow::Result<Self> {
        Ok(ActivationRspRef::decode(buf, flags, hidden_dim)?.into_owned())
    }
}
