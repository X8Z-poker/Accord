//! Response envelope (`StageOutputStepRsp`, `LeaderDraftTokenOut`, and zero-copy slice encoder)
//! for `WireOp::StageOutputStep` (`op = 23`).
//!
//! Input: verified emitted tokens, next speculative window tokens, optional `AuxBlock`s, or wire bytes.
//! Output: exact-capacity wire payloads appended to a caller buffer and validated response structs.
//! Invariants: `hdr.dtype == WireDType::None`, `emitted.len() == accepted_count + 1`, no reserved
//! `NO_PENDING_TOKEN` entries, and bounded piece/logprob counts.

use crate::aux_tap::{
    AuxBlock, aux_blocks_encoded_bytes, decode_aux_blocks, encode_aux_blocks,
};
use crate::codec::{FLAG_HAS_AUX, WireDType};
use crate::cursor::{read_bytes, read_u8, read_u16_le, read_u32_le};
use crate::frame::MAC_BYTES;
use crate::leader_ops::{LogprobEntry, MAX_LEADER_PIECE_BYTES, MAX_TOP_LOGPROBS};
use crate::protocol::{NO_PENDING_TOKEN, OP_HEADER_BYTES, OpHeader};
use anyhow::{Context, ensure};

const EMITTED_TOKEN_FIXED_BYTES: usize = 12;

/// Borrowed view of a verified output token entry for zero-copy `StageOutputStepRsp` encoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LeaderDraftTokenOutRef<'a> {
    pub token_id: u32,
    pub is_eos: bool,
    pub is_stop: bool,
    pub piece_bytes: &'a [u8],
    pub logprobs: &'a [LogprobEntry],
}

/// Verified output token entry inside `StageOutputStepRsp`.
#[derive(Clone, Debug, PartialEq)]
pub struct LeaderDraftTokenOut {
    pub token_id: u32,
    pub is_eos: bool,
    pub is_stop: bool,
    pub piece_bytes: Vec<u8>,
    pub logprobs: Vec<LogprobEntry>,
}

impl LeaderDraftTokenOut {
    #[inline]
    pub fn as_ref(&self) -> LeaderDraftTokenOutRef<'_> {
        LeaderDraftTokenOutRef {
            token_id: self.token_id,
            is_eos: self.is_eos,
            is_stop: self.is_stop,
            piece_bytes: &self.piece_bytes,
            logprobs: &self.logprobs,
        }
    }
}

/// Encode a `StageOutputStepRsp` directly from borrowed slices into `out` (supports prefixed
/// buffers such as `AuthenticatedChannel::send_frame_with`).
pub fn encode_stage_output_step_rsp_from_slices_into(
    hdr: &OpHeader,
    accepted_count: u32,
    emitted: &[LeaderDraftTokenOutRef<'_>],
    next_window_tokens: &[u32],
    upstream_rollback_tokens: u32,
    aux_out: &[AuxBlock],
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    ensure!(
        hdr.dtype == WireDType::None,
        "StageOutputStepRsp hdr.dtype must be WireDType::None"
    );
    if hdr.no_hidden_out() {
        ensure!(
            accepted_count == 0
                && emitted.is_empty()
                && next_window_tokens.is_empty()
                && upstream_rollback_tokens == 0,
            "StageOutputStepRsp with OP_FLAG_NO_HIDDEN_OUT must return empty emitted/next_window_tokens and zero accepted/rollback"
        );
    } else {
        let expected_emitted = (accepted_count as usize)
            .checked_add(1)
            .context("accepted_count overflow")?;
        ensure!(
            emitted.len() == expected_emitted,
            "StageOutputStepRsp emitted len {} != accepted_count + 1 ({expected_emitted})",
            emitted.len()
        );
    }
    ensure!(
        next_window_tokens.iter().all(|&t| t != NO_PENDING_TOKEN),
        "StageOutputStepRsp next_window_tokens contains NO_PENDING_TOKEN"
    );

    let mut emitted_bytes = 0usize;
    for item in emitted {
        ensure!(
            item.piece_bytes.len() <= MAX_LEADER_PIECE_BYTES,
            "StageOutputStepRsp piece_bytes exceeds {MAX_LEADER_PIECE_BYTES}"
        );
        ensure!(
            item.logprobs.len() <= MAX_TOP_LOGPROBS as usize,
            "StageOutputStepRsp logprobs exceeds {MAX_TOP_LOGPROBS}"
        );
        let lp_bytes = item
            .logprobs
            .len()
            .checked_mul(LogprobEntry::BYTES)
            .context("logprobs byte len overflow")?;
        emitted_bytes = emitted_bytes
            .checked_add(EMITTED_TOKEN_FIXED_BYTES)
            .and_then(|v| v.checked_add(item.piece_bytes.len()))
            .and_then(|v| v.checked_add(lp_bytes))
            .context("StageOutputStepRsp emitted byte len overflow")?;
    }
    let next_bytes = next_window_tokens
        .len()
        .checked_mul(4)
        .context("next_window_tokens byte len overflow")?;
    let aux_bytes = aux_blocks_encoded_bytes(aux_out)?;
    let total_bytes = StageOutputStepRsp::FIXED_BYTES
        .checked_add(emitted_bytes)
        .and_then(|v| v.checked_add(next_bytes))
        .and_then(|v| v.checked_add(aux_bytes))
        .context("StageOutputStepRsp total byte len overflow")?;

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
        out.extend_from_slice(&accepted_count.to_le_bytes());
        out.extend_from_slice(&(emitted.len() as u32).to_le_bytes());
        out.extend_from_slice(&(next_window_tokens.len() as u32).to_le_bytes());
        out.extend_from_slice(&upstream_rollback_tokens.to_le_bytes());
        debug_assert_eq!(out.len() - payload_start, StageOutputStepRsp::FIXED_BYTES);
        for item in emitted {
            let flags = u8::from(item.is_eos) | (u8::from(item.is_stop) << 1);
            out.extend_from_slice(&item.token_id.to_le_bytes());
            out.push(flags);
            out.push(item.logprobs.len() as u8);
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&(item.piece_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(item.piece_bytes);
            for lp in item.logprobs {
                lp.encode_into(out)?;
            }
        }
        for &tok in next_window_tokens {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        if !aux_out.is_empty() {
            encode_aux_blocks(aux_out, out)?;
        }
        debug_assert_eq!(out.len() - payload_start, total_bytes);
        Ok(())
    })();
    if write_res.is_err() {
        out.truncate(payload_start);
    }
    write_res
}

/// Response payload for `WireOp::StageOutputStep` (`op = 23`).
#[derive(Clone, Debug, PartialEq)]
pub struct StageOutputStepRsp {
    pub hdr: OpHeader,
    pub accepted_count: u32,
    pub emitted: Vec<LeaderDraftTokenOut>,
    pub next_window_tokens: Vec<u32>,
    pub upstream_rollback_tokens: u32,
    pub aux_out: Vec<AuxBlock>,
}

impl StageOutputStepRsp {
    pub const FIXED_BYTES: usize = OP_HEADER_BYTES + 16;

    pub const fn wire_flags_for(has_aux: bool) -> u32 {
        if has_aux { FLAG_HAS_AUX } else { 0 }
    }

    pub fn wire_flags(&self) -> u32 {
        Self::wire_flags_for(!self.aux_out.is_empty())
    }

    pub fn encode_into(&self, out: &mut Vec<u8>) -> anyhow::Result<()> {
        let mut emitted_refs = Vec::with_capacity(self.emitted.len());
        for item in &self.emitted {
            emitted_refs.push(item.as_ref());
        }
        encode_stage_output_step_rsp_from_slices_into(
            &self.hdr,
            self.accepted_count,
            &emitted_refs,
            &self.next_window_tokens,
            self.upstream_rollback_tokens,
            &self.aux_out,
            out,
        )
    }

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    pub fn decode(buf: &[u8], flags: u32, max_window: u32) -> anyhow::Result<Self> {
        ensure!(
            (flags & !FLAG_HAS_AUX) == 0,
            "StageOutputStepRsp only permits FLAG_HAS_AUX, got 0x{flags:08x}"
        );
        ensure!(max_window >= 1, "max_window must be >= 1");
        ensure!(buf.len() >= Self::FIXED_BYTES, "StageOutputStepRsp too short");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        ensure!(
            hdr.dtype == WireDType::None,
            "StageOutputStepRsp hdr.dtype must be WireDType::None"
        );
        let mut off = OP_HEADER_BYTES;
        let accepted_count = read_u32_le(buf, &mut off)?;
        let emitted_count = read_u32_le(buf, &mut off)? as usize;
        let next_window_len = read_u32_le(buf, &mut off)? as usize;
        let upstream_rollback_tokens = read_u32_le(buf, &mut off)?;
        if hdr.no_hidden_out() {
            ensure!(
                accepted_count == 0
                    && emitted_count == 0
                    && next_window_len == 0
                    && upstream_rollback_tokens == 0,
                "StageOutputStepRsp with OP_FLAG_NO_HIDDEN_OUT must return empty emitted/next_window_tokens and zero accepted/rollback"
            );
        } else {
            let expected_emitted = (accepted_count as usize)
                .checked_add(1)
                .context("accepted_count overflow")?;
            ensure!(
                emitted_count == expected_emitted && emitted_count <= max_window as usize,
                "StageOutputStepRsp emitted_count {emitted_count} invalid (expected {expected_emitted} <= {max_window})"
            );
        }
        ensure!(
            next_window_len <= max_window as usize,
            "StageOutputStepRsp next_window_len {next_window_len} > max_window {max_window}"
        );

        let mut emitted = Vec::with_capacity(emitted_count);
        for _ in 0..emitted_count {
            let token_id = read_u32_le(buf, &mut off)?;
            let item_flags = read_u8(buf, &mut off)?;
            ensure!(
                (item_flags & !0b11) == 0,
                "invalid StageOutputStepRsp token flags byte 0x{item_flags:02x}"
            );
            let n_logprobs = read_u8(buf, &mut off)? as usize;
            ensure!(
                n_logprobs <= MAX_TOP_LOGPROBS as usize,
                "StageOutputStepRsp n_logprobs {n_logprobs} > {MAX_TOP_LOGPROBS}"
            );
            let reserved = read_u16_le(buf, &mut off)?;
            ensure!(reserved == 0, "StageOutputStepRsp token reserved bytes must be 0");
            let piece_len = read_u32_le(buf, &mut off)? as usize;
            ensure!(
                piece_len <= MAX_LEADER_PIECE_BYTES,
                "StageOutputStepRsp piece_len {piece_len} out of bounds"
            );
            let piece_bytes =
                read_bytes(buf, &mut off, piece_len, "StageOutputStepRsp piece_bytes")?.to_vec();
            let mut logprobs = Vec::with_capacity(n_logprobs);
            for _ in 0..n_logprobs {
                logprobs.push(LogprobEntry::decode_from(buf, &mut off)?);
            }
            emitted.push(LeaderDraftTokenOut {
                token_id,
                is_eos: (item_flags & 1) != 0,
                is_stop: (item_flags & 2) != 0,
                piece_bytes,
                logprobs,
            });
        }

        let next_bytes = next_window_len
            .checked_mul(4)
            .context("next_window_tokens overflow")?;
        ensure!(
            buf.len().saturating_sub(off) >= next_bytes,
            "truncated StageOutputStepRsp next_window_tokens"
        );
        let mut next_window_tokens = Vec::with_capacity(next_window_len);
        for _ in 0..next_window_len {
            let tok = read_u32_le(buf, &mut off)?;
            ensure!(
                tok != NO_PENDING_TOKEN,
                "StageOutputStepRsp next_window_tokens contains NO_PENDING_TOKEN"
            );
            next_window_tokens.push(tok);
        }

        let aux_out = if (flags & FLAG_HAS_AUX) != 0 {
            let blocks = decode_aux_blocks(buf, &mut off)?;
            ensure!(!blocks.is_empty(), "StageOutputStepRsp set FLAG_HAS_AUX with 0 AuxBlocks");
            blocks
        } else {
            Vec::new()
        };
        ensure!(off == buf.len(), "StageOutputStepRsp has trailing bytes");
        Ok(Self {
            hdr,
            accepted_count,
            emitted,
            next_window_tokens,
            upstream_rollback_tokens,
            aux_out,
        })
    }
}
