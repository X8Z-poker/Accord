//! Shared validation, exact-capacity zero-copy encoding, and borrowed decoding helpers for
//! `PrefillChunkReq` (`op = 5`) and `ForwardWindowReq` (`op = 6`).
//!
//! Input: request headers, tap descriptors, token IDs, encoded hidden slices, and aux blocks.
//! Output: 64-byte-aligned wire payloads appended to a caller buffer or borrowed request views.
//! Invariants: `hidden_encoded` starts at exact payload-relative `offset % 64 == 0` with zeroed
//! padding, exact byte totals are reserved before writing, and owned/borrowed decoders share
//! identical validation logic.

use super::{
    AuxBlock, AuxBlockRef, ForwardWindowReq, MAX_OWNED_TAPS, NO_PENDING_TOKEN, OP_HEADER_BYTES,
    OpHeader, PrefillChunkReq, TAP_DESC_BYTES, TapDescriptor, aux_blocks_encoded_bytes,
    decode_aux_blocks_ref, encode_aux_blocks,
};
use crate::codec::{
    FLAG_HAS_AUX, FLAG_HAS_ROLLBACK, FLAG_HAS_TOKEN_IDS, WireDType, pad_payload_to_64,
    verify_zero_pad_64,
};
use crate::cursor::{read_bytes, read_u32_le};
use crate::frame::MAC_BYTES;
use anyhow::{Context, ensure};

/// Borrowed zero-copy view of `WireOp::PrefillChunk` (`op = 5`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillChunkReqRef<'a> {
    pub hdr: OpHeader,
    pub n_tokens: u32,
    pub row_width: u32,
    pub requested_taps: Vec<TapDescriptor>,
    pub token_ids: Vec<u32>,
    pub hidden_encoded: &'a [u8],
    pub aux: Vec<AuxBlockRef<'a>>,
}

impl<'a> PrefillChunkReqRef<'a> {
    pub fn wire_flags(&self) -> u32 {
        PrefillChunkReq::wire_flags_for(
            self.hdr.dtype,
            !self.token_ids.is_empty(),
            !self.aux.is_empty(),
        )
    }

    pub fn decode(buf: &'a [u8], flags: u32, hidden_dim: u32) -> anyhow::Result<Self> {
        let (hdr, _, n_tokens, row_width, requested_taps, token_ids, hidden_encoded, aux) =
            decode_activation_req_ref_common(buf, flags, hidden_dim, false, "PrefillChunkReq")?;
        Ok(Self {
            hdr,
            n_tokens,
            row_width,
            requested_taps,
            token_ids,
            hidden_encoded,
            aux,
        })
    }

    pub fn into_owned(self) -> PrefillChunkReq {
        PrefillChunkReq {
            hdr: self.hdr,
            n_tokens: self.n_tokens,
            row_width: self.row_width,
            requested_taps: self.requested_taps,
            token_ids: self.token_ids,
            hidden_encoded: self.hidden_encoded.to_vec(),
            aux: self.aux.into_iter().map(|b| b.to_owned_block()).collect(),
        }
    }
}

/// Borrowed zero-copy view of `WireOp::ForwardWindow` (`op = 6`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForwardWindowReqRef<'a> {
    pub hdr: OpHeader,
    pub rollback_tokens: u32,
    pub n_tokens: u32,
    pub row_width: u32,
    pub requested_taps: Vec<TapDescriptor>,
    pub token_ids: Vec<u32>,
    pub hidden_encoded: &'a [u8],
    pub aux: Vec<AuxBlockRef<'a>>,
}

impl<'a> ForwardWindowReqRef<'a> {
    pub fn wire_flags(&self) -> u32 {
        ForwardWindowReq::wire_flags_for(
            self.hdr.dtype,
            self.rollback_tokens,
            !self.token_ids.is_empty(),
            !self.aux.is_empty(),
        )
    }

    pub fn decode(buf: &'a [u8], flags: u32, hidden_dim: u32) -> anyhow::Result<Self> {
        let (hdr, rollback_tokens, n_tokens, row_width, requested_taps, token_ids, hidden_encoded, aux) =
            decode_activation_req_ref_common(buf, flags, hidden_dim, true, "ForwardWindowReq")?;
        Ok(Self {
            hdr,
            rollback_tokens,
            n_tokens,
            row_width,
            requested_taps,
            token_ids,
            hidden_encoded,
            aux,
        })
    }

    pub fn into_owned(self) -> ForwardWindowReq {
        ForwardWindowReq {
            hdr: self.hdr,
            rollback_tokens: self.rollback_tokens,
            n_tokens: self.n_tokens,
            row_width: self.row_width,
            requested_taps: self.requested_taps,
            token_ids: self.token_ids,
            hidden_encoded: self.hidden_encoded.to_vec(),
            aux: self.aux.into_iter().map(|b| b.to_owned_block()).collect(),
        }
    }
}

/// Encode a `PrefillChunkReq` directly from slices into `out` (supports prefixed buffers such as
/// `AuthenticatedChannel::send_frame_with`).
#[allow(clippy::too_many_arguments)]
pub fn encode_prefill_chunk_req_from_slices_into(
    hdr: &OpHeader,
    n_tokens: u32,
    row_width: u32,
    requested_taps: &[TapDescriptor],
    token_ids: &[u32],
    hidden_encoded: &[u8],
    aux: &[AuxBlock],
    hidden_dim: u32,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    encode_activation_req_common_into(
        hdr,
        None,
        n_tokens,
        row_width,
        requested_taps,
        token_ids,
        hidden_encoded,
        aux,
        hidden_dim,
        "PrefillChunkReq",
        out,
    )
}

/// Encode a `ForwardWindowReq` directly from slices into `out` (supports prefixed buffers such as
/// `AuthenticatedChannel::send_frame_with`).
#[allow(clippy::too_many_arguments)]
pub fn encode_forward_window_req_from_slices_into(
    hdr: &OpHeader,
    rollback_tokens: u32,
    n_tokens: u32,
    row_width: u32,
    requested_taps: &[TapDescriptor],
    token_ids: &[u32],
    hidden_encoded: &[u8],
    aux: &[AuxBlock],
    hidden_dim: u32,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    encode_activation_req_common_into(
        hdr,
        Some(rollback_tokens),
        n_tokens,
        row_width,
        requested_taps,
        token_ids,
        hidden_encoded,
        aux,
        hidden_dim,
        "ForwardWindowReq",
        out,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_activation_req_common_into(
    hdr: &OpHeader,
    rollback_opt: Option<u32>,
    n_tokens: u32,
    row_width: u32,
    requested_taps: &[TapDescriptor],
    token_ids: &[u32],
    hidden_encoded: &[u8],
    aux: &[AuxBlock],
    hidden_dim: u32,
    label: &str,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    ensure!(n_tokens > 0, "{label} n_tokens must be > 0");
    ensure!(requested_taps.len() <= MAX_OWNED_TAPS, "{label} too many taps");
    ensure!(
        hidden_dim > 0 && row_width > 0 && row_width % hidden_dim == 0,
        "{label} row_width {row_width} not a positive multiple of hidden_dim {hidden_dim}"
    );
    if !token_ids.is_empty() {
        ensure!(
            token_ids.len() == n_tokens as usize,
            "{label} token_ids len {} != n_tokens {n_tokens}",
            token_ids.len()
        );
        ensure!(
            token_ids.iter().all(|&t| t != NO_PENDING_TOKEN),
            "{label} token_ids contains reserved NO_PENDING_TOKEN"
        );
    }
    if hdr.dtype == WireDType::None {
        ensure!(
            !token_ids.is_empty(),
            "{label} with WireDType::None requires non-empty token_ids"
        );
        ensure!(
            hidden_encoded.is_empty(),
            "{label} with WireDType::None must have empty hidden_encoded"
        );
    } else {
        let exp = hdr
            .dtype
            .encoded_matrix_bytes(n_tokens as usize, row_width as usize)?;
        ensure!(
            hidden_encoded.len() == exp,
            "{label} hidden bytes {} != expected {exp}",
            hidden_encoded.len()
        );
    }

    let fixed_bytes = if rollback_opt.is_some() {
        ForwardWindowReq::FIXED_BYTES
    } else {
        PrefillChunkReq::FIXED_BYTES
    };
    let taps_bytes = requested_taps
        .len()
        .checked_mul(TAP_DESC_BYTES)
        .context("requested_taps byte len overflow")?;
    let tok_bytes = token_ids
        .len()
        .checked_mul(4)
        .context("token_ids byte len overflow")?;
    let pre_hidden = fixed_bytes
        .checked_add(taps_bytes)
        .and_then(|v| v.checked_add(tok_bytes))
        .context("activation request prefix byte len overflow")?;
    let after_hidden = if hdr.dtype != WireDType::None {
        let before_pad = pre_hidden
            .checked_add(4)
            .context("hidden_len prefix overflow")?;
        let aligned = before_pad
            .checked_add(63)
            .context("64-byte alignment overflow")?
            & !63;
        aligned
            .checked_add(hidden_encoded.len())
            .context("hidden payload byte len overflow")?
    } else {
        pre_hidden
    };
    let aux_bytes = aux_blocks_encoded_bytes(aux)?;
    let total_bytes = after_hidden
        .checked_add(aux_bytes)
        .context("activation request total byte len overflow")?;

    let payload_start = out.len();
    let reserve_len = if payload_start > 0 {
        total_bytes
            .checked_add(MAC_BYTES)
            .context("frame buffer reserve overflow")?
    } else {
        total_bytes
    };
    out.reserve(reserve_len);

    let write_res = (|| -> anyhow::Result<()> {
        out.extend_from_slice(&hdr.encode()?);
        if let Some(rb) = rollback_opt {
            out.extend_from_slice(&rb.to_le_bytes());
        }
        out.extend_from_slice(&n_tokens.to_le_bytes());
        out.extend_from_slice(&row_width.to_le_bytes());
        out.extend_from_slice(&(requested_taps.len() as u32).to_le_bytes());
        for tap in requested_taps {
            out.extend_from_slice(&tap.encode()?);
        }
        for &tok in token_ids {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        if hdr.dtype != WireDType::None {
            let hidden_len =
                u32::try_from(hidden_encoded.len()).context("hidden_len overflow")?;
            out.extend_from_slice(&hidden_len.to_le_bytes());
            pad_payload_to_64(out, payload_start);
            debug_assert_eq!((out.len() - payload_start) % 64, 0);
            out.extend_from_slice(hidden_encoded);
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

#[allow(clippy::type_complexity)]
pub(super) fn decode_activation_req_ref_common<'a>(
    buf: &'a [u8],
    flags: u32,
    hidden_dim: u32,
    has_rollback_field: bool,
    label: &str,
) -> anyhow::Result<(
    OpHeader,
    u32,
    u32,
    u32,
    Vec<TapDescriptor>,
    Vec<u32>,
    &'a [u8],
    Vec<AuxBlockRef<'a>>,
)> {
    let flag_dtype = WireDType::from_flags(flags)?;
    let min_fixed = if has_rollback_field {
        ForwardWindowReq::FIXED_BYTES
    } else {
        PrefillChunkReq::FIXED_BYTES
    };
    ensure!(buf.len() >= min_fixed, "{label} too short");
    let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
    ensure!(
        hdr.dtype == flag_dtype,
        "{label} OpHeader.dtype {:?} != frame flags dtype {:?}",
        hdr.dtype,
        flag_dtype
    );

    let mut off = OP_HEADER_BYTES;
    let rollback_tokens = if has_rollback_field {
        let rb = read_u32_le(buf, &mut off)?;
        let flag_rb = (flags & FLAG_HAS_ROLLBACK) != 0;
        ensure!(
            flag_rb == (rb > 0),
            "{label} FLAG_HAS_ROLLBACK ({flag_rb}) inconsistent with rollback_tokens={rb}"
        );
        rb
    } else {
        ensure!(
            (flags & FLAG_HAS_ROLLBACK) == 0,
            "{label} forbids FLAG_HAS_ROLLBACK"
        );
        0
    };
    let n_tokens = read_u32_le(buf, &mut off)?;
    let row_width = read_u32_le(buf, &mut off)?;
    let n_taps = read_u32_le(buf, &mut off)? as usize;
    ensure!(n_tokens > 0 && n_taps <= MAX_OWNED_TAPS, "invalid {label} dims");
    ensure!(
        hidden_dim > 0 && row_width > 0 && row_width % hidden_dim == 0,
        "{label} row_width {row_width} not a positive multiple of hidden_dim {hidden_dim}"
    );

    let taps_bytes = n_taps.checked_mul(TAP_DESC_BYTES).context("taps overflow")?;
    ensure!(buf.len().saturating_sub(off) >= taps_bytes, "truncated {label} taps");
    let mut requested_taps = Vec::with_capacity(n_taps);
    for _ in 0..n_taps {
        requested_taps.push(TapDescriptor::decode(&buf[off..off + TAP_DESC_BYTES])?);
        off += TAP_DESC_BYTES;
    }

    let token_ids = if (flags & FLAG_HAS_TOKEN_IDS) != 0 {
        let tok_bytes = (n_tokens as usize)
            .checked_mul(4)
            .context("token_ids overflow")?;
        ensure!(buf.len().saturating_sub(off) >= tok_bytes, "truncated {label} token_ids");
        let mut ids = Vec::with_capacity(n_tokens as usize);
        for _ in 0..n_tokens {
            let tok = read_u32_le(buf, &mut off)?;
            ensure!(tok != NO_PENDING_TOKEN, "{label} token_ids contains NO_PENDING_TOKEN");
            ids.push(tok);
        }
        ids
    } else {
        Vec::new()
    };

    let hidden_encoded = if hdr.dtype == WireDType::None {
        ensure!(
            !token_ids.is_empty(),
            "{label} with WireDType::None requires FLAG_HAS_TOKEN_IDS"
        );
        &[][..]
    } else {
        let hidden_len = read_u32_le(buf, &mut off)? as usize;
        let expected = hdr
            .dtype
            .encoded_matrix_bytes(n_tokens as usize, row_width as usize)?;
        ensure!(
            hidden_len == expected,
            "{label} hidden_len {hidden_len} != expected {expected}"
        );
        verify_zero_pad_64(buf, &mut off)?;
        debug_assert_eq!(off % 64, 0);
        read_bytes(buf, &mut off, hidden_len, &format!("{label} hidden"))?
    };

    let aux = if (flags & FLAG_HAS_AUX) != 0 {
        let blocks = decode_aux_blocks_ref(buf, &mut off)?;
        ensure!(!blocks.is_empty(), "{label} set FLAG_HAS_AUX with 0 AuxBlocks");
        blocks
    } else {
        Vec::new()
    };
    ensure!(
        off == buf.len(),
        "{label} trailing bytes ({} remaining)",
        buf.len() - off
    );
    Ok((
        hdr,
        rollback_tokens,
        n_tokens,
        row_width,
        requested_taps,
        token_ids,
        hidden_encoded,
        aux,
    ))
}
