//! `ACRD 0.6.0` final-stage 1-shot completion envelope (`WireOp::StageOutputStep = 23`),
//! with zero-copy borrowed `StageOutputStepReqRef` decoding and direct `encode_*_into` codecs.
//!
//! Enables straight-through `TailOutput` pipelines (multi-stage tail-owned output heads and
//! single-stage `N == 1` deployments): the final stage receives the incoming hidden rows (or
//! `token_ids` only when `N == 1` with `WireDType::None`), runs its layers, computes the output
//! head, speculative verification, local `keep(1 + k)`, and next draft proposal inside the
//! accelerator in one call, and returns emitted tokens, `next_window_tokens`, and
//! `upstream_rollback_tokens`.

mod response;

use crate::aux_tap::{
    AuxBlock, AuxBlockRef, MAX_OWNED_TAPS, TapBlock, TapBlockRef, aux_blocks_encoded_bytes,
    decode_aux_blocks_ref, decode_tap_blocks_ref, encode_aux_blocks, encode_tap_blocks,
    tap_blocks_encoded_bytes,
};
use crate::codec::{
    FLAG_HAS_AUX, FLAG_HAS_ROLLBACK, FLAG_HAS_TOKEN_IDS, WireDType, pad_payload_to_64,
    verify_zero_pad_64,
};
use crate::cursor::{read_bytes, read_f32_le, read_u8, read_u32_le, read_u64_le};
use crate::frame::MAC_BYTES;
use crate::leader_ops::{MAX_LEADER_RECENT_TOKENS, validate_sampling_params};
use crate::protocol::{NO_PENDING_TOKEN, OP_HEADER_BYTES, OpHeader};
use anyhow::{Context, ensure};

pub use response::{
    LeaderDraftTokenOut, LeaderDraftTokenOutRef, StageOutputStepRsp,
    encode_stage_output_step_rsp_from_slices_into,
};

/// Borrowed zero-copy view of `WireOp::StageOutputStep` (`op = 23`) request payload.
#[derive(Clone, Debug, PartialEq)]
pub struct StageOutputStepReqRef<'a> {
    pub hdr: OpHeader,
    pub rollback_tokens: u32,
    pub n_tokens: u32,
    pub row_width: u32,
    pub max_draft_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub top_logprobs: u8,
    pub recent_tokens: Vec<u32>,
    pub token_ids: Vec<u32>,
    pub remote_taps: Vec<TapBlockRef<'a>>,
    pub hidden_encoded: &'a [u8],
    pub aux: Vec<AuxBlockRef<'a>>,
}

impl<'a> StageOutputStepReqRef<'a> {
    pub fn wire_flags(&self) -> u32 {
        StageOutputStepReq::wire_flags_for(
            self.hdr.dtype,
            self.rollback_tokens,
            !self.aux.is_empty(),
        )
    }

    pub fn decode(buf: &'a [u8], flags: u32, hidden_dim: u32) -> anyhow::Result<Self> {
        let flag_dtype = WireDType::from_flags(flags)?;
        ensure!(
            (flags & FLAG_HAS_TOKEN_IDS) != 0,
            "StageOutputStepReq requires FLAG_HAS_TOKEN_IDS"
        );
        ensure!(
            buf.len() >= StageOutputStepReq::FIXED_BYTES,
            "StageOutputStepReq too short"
        );
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        ensure!(
            hdr.dtype == flag_dtype,
            "StageOutputStepReq OpHeader.dtype {:?} != frame flags dtype {:?}",
            hdr.dtype,
            flag_dtype
        );
        let mut off = OP_HEADER_BYTES;
        let rollback_tokens = read_u32_le(buf, &mut off)?;
        let flag_rb = (flags & FLAG_HAS_ROLLBACK) != 0;
        ensure!(
            flag_rb == (rollback_tokens > 0),
            "StageOutputStepReq FLAG_HAS_ROLLBACK ({flag_rb}) inconsistent with rollback_tokens={rollback_tokens}"
        );
        let n_tokens = read_u32_le(buf, &mut off)?;
        let row_width = read_u32_le(buf, &mut off)?;
        let max_draft_tokens = read_u32_le(buf, &mut off)?;
        let temperature = read_f32_le(buf, &mut off)?;
        let top_p = read_f32_le(buf, &mut off)?;
        let min_p = read_f32_le(buf, &mut off)?;
        let top_k = read_u32_le(buf, &mut off)?;
        let repeat_penalty = read_f32_le(buf, &mut off)?;
        let seed = read_u64_le(buf, &mut off)?;
        let top_logprobs = read_u8(buf, &mut off)?;
        let res0 = read_u8(buf, &mut off)?;
        let res1 = read_u8(buf, &mut off)?;
        let res2 = read_u8(buf, &mut off)?;
        ensure!(
            res0 == 0 && res1 == 0 && res2 == 0,
            "StageOutputStepReq reserved bytes must be 0"
        );
        let n_recent = read_u32_le(buf, &mut off)? as usize;
        debug_assert_eq!(off, StageOutputStepReq::FIXED_BYTES);

        ensure!(n_tokens > 0, "StageOutputStepReq n_tokens must be > 0");
        ensure!(
            hidden_dim > 0 && row_width > 0 && row_width % hidden_dim == 0,
            "StageOutputStepReq row_width {row_width} not a positive multiple of hidden_dim {hidden_dim}"
        );
        ensure!(
            n_recent <= MAX_LEADER_RECENT_TOKENS,
            "StageOutputStepReq n_recent {n_recent} > {MAX_LEADER_RECENT_TOKENS}"
        );
        validate_sampling_params(
            temperature,
            top_p,
            min_p,
            repeat_penalty,
            top_logprobs,
            n_recent,
        )?;

        let recent_bytes = n_recent.checked_mul(4).context("recent_tokens overflow")?;
        ensure!(
            buf.len().saturating_sub(off) >= recent_bytes,
            "truncated StageOutputStepReq recent_tokens"
        );
        let mut recent_tokens = Vec::with_capacity(n_recent);
        for _ in 0..n_recent {
            recent_tokens.push(read_u32_le(buf, &mut off)?);
        }

        let tok_bytes = (n_tokens as usize)
            .checked_mul(4)
            .context("token_ids overflow")?;
        ensure!(
            buf.len().saturating_sub(off) >= tok_bytes,
            "truncated StageOutputStepReq token_ids"
        );
        let mut token_ids = Vec::with_capacity(n_tokens as usize);
        for _ in 0..n_tokens {
            let tok = read_u32_le(buf, &mut off)?;
            ensure!(
                tok != NO_PENDING_TOKEN,
                "StageOutputStepReq token_ids contains NO_PENDING_TOKEN"
            );
            token_ids.push(tok);
        }

        let remote_taps = decode_tap_blocks_ref(buf, &mut off, MAX_OWNED_TAPS)?;

        ensure!(
            !(hdr.no_hidden_out() && hdr.prefill_final()),
            "StageOutputStepReq cannot combine OP_FLAG_NO_HIDDEN_OUT with OP_FLAG_PREFILL_FINAL"
        );
        ensure!(
            !(hdr.tail_reduce() && hdr.no_hidden_out()),
            "StageOutputStepReq cannot combine OP_FLAG_TAIL_REDUCE with OP_FLAG_NO_HIDDEN_OUT"
        );
        let hidden_encoded = if hdr.dtype == WireDType::None {
            ensure!(
                !hdr.tail_reduce(),
                "StageOutputStepReq with OP_FLAG_TAIL_REDUCE requires non-None dtype"
            );
            &[][..]
        } else {
            let hidden_len = read_u32_le(buf, &mut off)? as usize;
            let hidden_rows = if hdr.tail_reduce() { 1 } else { n_tokens as usize };
            let expected = hdr
                .dtype
                .encoded_matrix_bytes(hidden_rows, row_width as usize)?;
            ensure!(
                hidden_len == expected,
                "StageOutputStepReq hidden_len {hidden_len} != expected {expected}"
            );
            verify_zero_pad_64(buf, &mut off)?;
            debug_assert_eq!(off % 64, 0);
            read_bytes(buf, &mut off, hidden_len, "StageOutputStepReq hidden")?
        };

        let aux = if (flags & FLAG_HAS_AUX) != 0 {
            let blocks = decode_aux_blocks_ref(buf, &mut off)?;
            ensure!(
                !blocks.is_empty(),
                "StageOutputStepReq set FLAG_HAS_AUX with 0 AuxBlocks"
            );
            blocks
        } else {
            Vec::new()
        };
        ensure!(
            off == buf.len(),
            "StageOutputStepReq trailing bytes ({} remaining)",
            buf.len() - off
        );

        Ok(Self {
            hdr,
            rollback_tokens,
            n_tokens,
            row_width,
            max_draft_tokens,
            temperature,
            top_p,
            min_p,
            top_k,
            repeat_penalty,
            seed,
            top_logprobs,
            recent_tokens,
            token_ids,
            remote_taps,
            hidden_encoded,
            aux,
        })
    }

    pub fn into_owned(self) -> StageOutputStepReq {
        StageOutputStepReq {
            hdr: self.hdr,
            rollback_tokens: self.rollback_tokens,
            n_tokens: self.n_tokens,
            row_width: self.row_width,
            max_draft_tokens: self.max_draft_tokens,
            temperature: self.temperature,
            top_p: self.top_p,
            min_p: self.min_p,
            top_k: self.top_k,
            repeat_penalty: self.repeat_penalty,
            seed: self.seed,
            top_logprobs: self.top_logprobs,
            recent_tokens: self.recent_tokens,
            token_ids: self.token_ids,
            remote_taps: self
                .remote_taps
                .into_iter()
                .map(|t| t.to_owned_block())
                .collect(),
            hidden_encoded: self.hidden_encoded.to_vec(),
            aux: self.aux.into_iter().map(|a| a.to_owned_block()).collect(),
        }
    }
}

/// Encode a `StageOutputStepReq` directly from borrowed slices into `out` (supports prefixed
/// buffers such as `AuthenticatedChannel::send_frame_with`).
#[allow(clippy::too_many_arguments)]
pub fn encode_stage_output_step_req_from_slices_into(
    hdr: &OpHeader,
    rollback_tokens: u32,
    n_tokens: u32,
    row_width: u32,
    max_draft_tokens: u32,
    temperature: f32,
    top_p: f32,
    min_p: f32,
    top_k: u32,
    repeat_penalty: f32,
    seed: u64,
    top_logprobs: u8,
    recent_tokens: &[u32],
    token_ids: &[u32],
    remote_taps: &[TapBlock],
    hidden_encoded: &[u8],
    aux: &[AuxBlock],
    hidden_dim: u32,
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    ensure!(n_tokens > 0, "StageOutputStepReq n_tokens must be > 0");
    ensure!(
        hidden_dim > 0 && row_width > 0 && row_width % hidden_dim == 0,
        "StageOutputStepReq row_width {row_width} not a positive multiple of hidden_dim {hidden_dim}"
    );
    validate_sampling_params(
        temperature,
        top_p,
        min_p,
        repeat_penalty,
        top_logprobs,
        recent_tokens.len(),
    )?;
    ensure!(
        token_ids.len() == n_tokens as usize,
        "StageOutputStepReq token_ids len {} != n_tokens {n_tokens}",
        token_ids.len()
    );
    ensure!(
        token_ids.iter().all(|&t| t != NO_PENDING_TOKEN),
        "StageOutputStepReq token_ids contains reserved NO_PENDING_TOKEN"
    );
    ensure!(
        !(hdr.no_hidden_out() && hdr.prefill_final()),
        "StageOutputStepReq cannot combine OP_FLAG_NO_HIDDEN_OUT with OP_FLAG_PREFILL_FINAL"
    );
    ensure!(
        !(hdr.tail_reduce() && hdr.no_hidden_out()),
        "StageOutputStepReq cannot combine OP_FLAG_TAIL_REDUCE with OP_FLAG_NO_HIDDEN_OUT"
    );
    if hdr.dtype == WireDType::None {
        ensure!(
            !hdr.tail_reduce(),
            "StageOutputStepReq with OP_FLAG_TAIL_REDUCE requires non-None dtype"
        );
        ensure!(
            hidden_encoded.is_empty(),
            "StageOutputStepReq with WireDType::None must have empty hidden_encoded"
        );
    } else {
        let hidden_rows = if hdr.tail_reduce() { 1 } else { n_tokens as usize };
        let exp = hdr
            .dtype
            .encoded_matrix_bytes(hidden_rows, row_width as usize)?;
        ensure!(
            hidden_encoded.len() == exp,
            "StageOutputStepReq hidden bytes {} != expected {exp}",
            hidden_encoded.len()
        );
    }

    let recent_bytes = recent_tokens
        .len()
        .checked_mul(4)
        .context("recent_tokens byte len overflow")?;
    let tok_bytes = token_ids
        .len()
        .checked_mul(4)
        .context("token_ids byte len overflow")?;
    let taps_bytes = tap_blocks_encoded_bytes(remote_taps)?;
    let pre_hidden = StageOutputStepReq::FIXED_BYTES
        .checked_add(recent_bytes)
        .and_then(|v| v.checked_add(tok_bytes))
        .and_then(|v| v.checked_add(taps_bytes))
        .context("StageOutputStepReq prefix byte len overflow")?;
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
        .context("StageOutputStepReq total byte len overflow")?;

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
        out.extend_from_slice(&rollback_tokens.to_le_bytes());
        out.extend_from_slice(&n_tokens.to_le_bytes());
        out.extend_from_slice(&row_width.to_le_bytes());
        out.extend_from_slice(&max_draft_tokens.to_le_bytes());
        out.extend_from_slice(&temperature.to_le_bytes());
        out.extend_from_slice(&top_p.to_le_bytes());
        out.extend_from_slice(&min_p.to_le_bytes());
        out.extend_from_slice(&top_k.to_le_bytes());
        out.extend_from_slice(&repeat_penalty.to_le_bytes());
        out.extend_from_slice(&seed.to_le_bytes());
        out.push(top_logprobs);
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&(recent_tokens.len() as u32).to_le_bytes());
        debug_assert_eq!(out.len() - payload_start, StageOutputStepReq::FIXED_BYTES);
        for &tok in recent_tokens {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        for &tok in token_ids {
            out.extend_from_slice(&tok.to_le_bytes());
        }
        encode_tap_blocks(remote_taps, MAX_OWNED_TAPS, out)?;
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

/// Request payload for `WireOp::StageOutputStep` (`op = 23`).
///
/// Non-empty `hidden_encoded` ALWAYS starts at exact `offset % 64 == 0` with strict zero padding.
/// When `hdr.dtype == WireDType::None` (single-stage `N == 1` in-place embed), `hidden_encoded`
/// is omitted (`0` bytes) and `token_ids` drives the step directly.
#[derive(Clone, Debug, PartialEq)]
pub struct StageOutputStepReq {
    pub hdr: OpHeader,
    pub rollback_tokens: u32,
    pub n_tokens: u32,
    pub row_width: u32,
    pub max_draft_tokens: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub top_logprobs: u8,
    pub recent_tokens: Vec<u32>,
    pub token_ids: Vec<u32>,
    pub remote_taps: Vec<TapBlock>,
    pub hidden_encoded: Vec<u8>,
    pub aux: Vec<AuxBlock>,
}

impl StageOutputStepReq {
    /// Fixed prefix size before variable-length arrays (`32B OpHeader + 52B scalars`).
    pub const FIXED_BYTES: usize = OP_HEADER_BYTES + 52;

    pub const fn wire_flags_for(dtype: WireDType, rollback_tokens: u32, has_aux: bool) -> u32 {
        dtype.flag_bits()
            | FLAG_HAS_TOKEN_IDS
            | if rollback_tokens > 0 {
                FLAG_HAS_ROLLBACK
            } else {
                0
            }
            | if has_aux { FLAG_HAS_AUX } else { 0 }
    }

    pub fn wire_flags(&self) -> u32 {
        Self::wire_flags_for(
            self.hdr.dtype,
            self.rollback_tokens,
            !self.aux.is_empty(),
        )
    }

    pub fn encode_into(&self, hidden_dim: u32, out: &mut Vec<u8>) -> anyhow::Result<()> {
        encode_stage_output_step_req_from_slices_into(
            &self.hdr,
            self.rollback_tokens,
            self.n_tokens,
            self.row_width,
            self.max_draft_tokens,
            self.temperature,
            self.top_p,
            self.min_p,
            self.top_k,
            self.repeat_penalty,
            self.seed,
            self.top_logprobs,
            &self.recent_tokens,
            &self.token_ids,
            &self.remote_taps,
            &self.hidden_encoded,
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
        Ok(StageOutputStepReqRef::decode(buf, flags, hidden_dim)?.into_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aux_tap::{AuxKind, TapDescriptor};
    use crate::codec::encode_rows;
    use crate::frame::HEADER_BYTES;
    use crate::header::OP_FLAG_PREFILL_FINAL;
    use crate::leader_ops::LogprobEntry;

    #[test]
    fn stage_output_step_req_roundtrip_with_hidden_and_64b_alignment() {
        let hidden_dim = 64u32;
        let row_width = 64u32;
        let rows = vec![0.25f32; 3 * row_width as usize];
        let mut hidden_encoded = Vec::new();
        encode_rows(WireDType::Q8_0, &rows, 3, row_width as usize, &mut hidden_encoded).unwrap();
        let mut tap_encoded = Vec::new();
        encode_rows(WireDType::Bf16, &rows, 3, 64, &mut tap_encoded).unwrap();
        let req = StageOutputStepReq {
            hdr: OpHeader::new(7, 42, 9, 128, 0, WireDType::Q8_0, 0),
            rollback_tokens: 0,
            n_tokens: 3,
            row_width,
            max_draft_tokens: 7,
            temperature: 0.7,
            top_p: 0.9,
            min_p: 0.05,
            top_k: 40,
            repeat_penalty: 1.05,
            seed: 12345,
            top_logprobs: 2,
            recent_tokens: vec![10, 20, 30],
            token_ids: vec![100, 101, 102],
            remote_taps: vec![TapBlock {
                desc: TapDescriptor {
                    layer_id: 1,
                    tap_order: 0,
                    dtype: WireDType::Bf16,
                    owner_stage_id: 0,
                    tap_width: 64,
                    n_rows: 3,
                },
                data: tap_encoded,
            }],
            hidden_encoded,
            aux: vec![AuxBlock {
                kind: AuxKind::PositionNd,
                dtype: WireDType::None,
                aux_flags: 0,
                target_layer: u32::MAX,
                dim0: 1,
                dim1: 3,
                data: [128u32, 129, 130]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            }],
        };

        let bytes = req.encode(hidden_dim).unwrap();
        assert_eq!(bytes.capacity(), bytes.len());
        let mut prefixed = vec![0xAAu8; HEADER_BYTES];
        req.encode_into(hidden_dim, &mut prefixed).unwrap();
        assert_eq!(&prefixed[HEADER_BYTES..], bytes.as_slice());

        let decoded = StageOutputStepReq::decode(&bytes, req.wire_flags(), hidden_dim).unwrap();
        assert_eq!(decoded, req);
        let decoded_ref =
            StageOutputStepReqRef::decode(&bytes, req.wire_flags(), hidden_dim).unwrap();
        assert_eq!(decoded_ref.remote_taps.len(), 1);
        assert_eq!(decoded_ref.aux.len(), 1);
        assert_eq!(decoded_ref.into_owned(), req);
    }

    #[test]
    fn stage_output_step_req_single_stage_none_dtype_prefill_final() {
        let req = StageOutputStepReq {
            hdr: OpHeader::new(1, 2, 3, 0, 0, WireDType::None, OP_FLAG_PREFILL_FINAL),
            rollback_tokens: 0,
            n_tokens: 4,
            row_width: 128,
            max_draft_tokens: 4,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repeat_penalty: 1.0,
            seed: 0,
            top_logprobs: 0,
            recent_tokens: Vec::new(),
            token_ids: vec![1, 2, 3, 4],
            remote_taps: Vec::new(),
            hidden_encoded: Vec::new(),
            aux: Vec::new(),
        };
        let bytes = req.encode(128).unwrap();
        assert_eq!(bytes.capacity(), bytes.len());
        let decoded = StageOutputStepReq::decode(&bytes, req.wire_flags(), 128).unwrap();
        assert_eq!(decoded, req);
        assert!(decoded.hdr.prefill_final());
        let decoded_ref = StageOutputStepReqRef::decode(&bytes, req.wire_flags(), 128).unwrap();
        assert!(decoded_ref.hidden_encoded.is_empty());
        assert_eq!(decoded_ref.into_owned(), req);
    }

    #[test]
    fn stage_output_step_rsp_roundtrip() {
        let rsp = StageOutputStepRsp {
            hdr: OpHeader::control(7, 42, 9, 131, 0),
            accepted_count: 2,
            emitted: vec![
                LeaderDraftTokenOut {
                    token_id: 101,
                    is_eos: false,
                    is_stop: false,
                    piece_bytes: b"hello".to_vec(),
                    logprobs: vec![LogprobEntry {
                        token_id: 101,
                        logprob: -0.1,
                    }],
                },
                LeaderDraftTokenOut {
                    token_id: 102,
                    is_eos: false,
                    is_stop: false,
                    piece_bytes: b" ".to_vec(),
                    logprobs: Vec::new(),
                },
                LeaderDraftTokenOut {
                    token_id: 103,
                    is_eos: false,
                    is_stop: false,
                    piece_bytes: b"world".to_vec(),
                    logprobs: Vec::new(),
                },
            ],
            next_window_tokens: vec![103, 200, 201, 202],
            upstream_rollback_tokens: 1,
            aux_out: Vec::new(),
        };
        let bytes = rsp.encode().unwrap();
        assert_eq!(bytes.capacity(), bytes.len());
        let mut prefixed = vec![0xBBu8; HEADER_BYTES];
        rsp.encode_into(&mut prefixed).unwrap();
        assert_eq!(&prefixed[HEADER_BYTES..], bytes.as_slice());

        let emitted_refs: Vec<LeaderDraftTokenOutRef<'_>> =
            rsp.emitted.iter().map(LeaderDraftTokenOut::as_ref).collect();
        let mut from_slices = Vec::new();
        encode_stage_output_step_rsp_from_slices_into(
            &rsp.hdr,
            rsp.accepted_count,
            &emitted_refs,
            &rsp.next_window_tokens,
            rsp.upstream_rollback_tokens,
            &rsp.aux_out,
            &mut from_slices,
        )
        .unwrap();
        assert_eq!(from_slices, bytes);

        let decoded = StageOutputStepRsp::decode(&bytes, rsp.wire_flags(), 8).unwrap();
        assert_eq!(decoded, rsp);
    }

    #[test]
    fn no_hidden_out_activation_rsp_and_stage_output_step_bounds() {
        use crate::bounds::FrameBounds;
        use crate::frame::{ACRD_REQ_MAGIC, ACRD_RSP_MAGIC, ACRD_VERSION, FrameHeader, WireOp};
        use crate::handshake::StageRole;
        use crate::header::OP_FLAG_NO_HIDDEN_OUT;
        use crate::protocol::ActivationRsp;

        let req_hdr = OpHeader::new(1, 1, 1, 0, 0, WireDType::Q8_0, OP_FLAG_NO_HIDDEN_OUT);
        let rsp = ActivationRsp {
            hdr: OpHeader::new(1, 1, 1, 64, 0, WireDType::None, OP_FLAG_NO_HIDDEN_OUT),
            out_rows: 0,
            row_width: 128,
            hidden_encoded: Vec::new(),
            taps: Vec::new(),
            aux: Vec::new(),
        };
        rsp.validate_against_req(&req_hdr, 64).unwrap();
        let enc = rsp.encode(128).unwrap();
        let dec = ActivationRsp::decode(&enc, rsp.wire_flags(), 128).unwrap();
        assert_eq!(dec, rsp);

        let bounds = FrameBounds::new(128, 1, 512, 8, 4).unwrap();
        let rsp_fh = FrameHeader {
            magic: ACRD_RSP_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::PrefillChunk,
            flags: rsp.wire_flags(),
            payload_len: enc.len() as u32,
            frame_seq: 0,
        };
        bounds
            .validate_header(&rsp_fh, false, true, Some(StageRole::Tail))
            .unwrap();

        let bad_req_fh = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::StageOutputStep,
            flags: WireDType::Q8_0.flag_bits(),
            payload_len: 128,
            frame_seq: 0,
        };
        assert!(
            bounds
                .validate_header(&bad_req_fh, true, true, Some(StageRole::Host))
                .is_err()
        );
        let good_req_fh = FrameHeader {
            flags: WireDType::Q8_0.flag_bits() | FLAG_HAS_TOKEN_IDS,
            ..bad_req_fh
        };
        bounds
            .validate_header(&good_req_fh, true, true, Some(StageRole::Host))
            .unwrap();

        let tail_zero_bounds = FrameBounds::new(32, 1, 8, 4, 0).unwrap();
        let n_tok = 6u32;
        let hd = 32u32;
        let mut hidden_encoded = Vec::new();
        encode_rows(
            WireDType::Q8_0,
            &vec![0.25f32; (n_tok * hd) as usize],
            n_tok as usize,
            hd as usize,
            &mut hidden_encoded,
        )
        .unwrap();
        let mut remote_taps = Vec::new();
        for order in 0..5u8 {
            remote_taps.push(
                TapBlock::from_f32(
                    TapDescriptor {
                        layer_id: u32::from(order) * 4 + 1,
                        tap_order: order,
                        dtype: WireDType::F32,
                        owner_stage_id: 0,
                        tap_width: hd,
                        n_rows: n_tok,
                    },
                    &vec![0.125f32; (n_tok * hd) as usize],
                )
                .unwrap(),
            );
        }
        let step_req = StageOutputStepReq {
            hdr: OpHeader::new(1, 1, 1, 0, 0, WireDType::Q8_0, OP_FLAG_PREFILL_FINAL),
            rollback_tokens: 0,
            n_tokens: n_tok,
            row_width: hd,
            max_draft_tokens: 3,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repeat_penalty: 1.0,
            seed: 0,
            top_logprobs: 0,
            recent_tokens: Vec::new(),
            token_ids: (1..=n_tok).collect(),
            remote_taps,
            hidden_encoded,
            aux: Vec::new(),
        };
        let step_enc = step_req.encode(hd).unwrap();
        let step_fh = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::StageOutputStep,
            flags: step_req.wire_flags(),
            payload_len: step_enc.len() as u32,
            frame_seq: 0,
        };
        tail_zero_bounds
            .validate_header(&step_fh, true, true, Some(StageRole::Host))
            .unwrap();
    }

    #[test]
    fn stage_output_step_borrowed_ref_and_slice_encode_bit_exact_parity() {
        let hd = 64u32;
        let assert_in_buf = |slice: &[u8], buf: &[u8]| {
            if !slice.is_empty() {
                let start = buf.as_ptr() as usize;
                let end = start + buf.len();
                let ptr = slice.as_ptr() as usize;
                assert!(ptr >= start && ptr + slice.len() <= end);
            }
        };

        for (dtype, rollback, with_taps, with_aux, with_recent) in [
            (WireDType::None, 0u32, false, false, false),
            (WireDType::Q8_0, 2u32, true, true, true),
            (WireDType::Bf16, 0u32, true, false, true),
            (WireDType::F32, 1u32, false, true, false),
        ] {
            let n_tok = 3u32;
            let recent_tokens = if with_recent {
                vec![7, 8, 9, 10]
            } else {
                Vec::new()
            };
            let remote_taps = if with_taps {
                vec![
                    TapBlock {
                        desc: TapDescriptor {
                            layer_id: 4,
                            tap_order: 0,
                            dtype: WireDType::Q8_0,
                            owner_stage_id: 0,
                            tap_width: hd,
                            n_rows: n_tok,
                        },
                        data: vec![
                            0x21;
                            WireDType::Q8_0.encoded_matrix_bytes(n_tok as usize, hd as usize).unwrap()
                        ],
                    },
                    TapBlock {
                        desc: TapDescriptor {
                            layer_id: 12,
                            tap_order: 1,
                            dtype: WireDType::F16,
                            owner_stage_id: 0,
                            tap_width: hd,
                            n_rows: n_tok,
                        },
                        data: vec![
                            0x42;
                            WireDType::F16.encoded_matrix_bytes(n_tok as usize, hd as usize).unwrap()
                        ],
                    },
                ]
            } else {
                Vec::new()
            };
            let hidden_encoded = if dtype == WireDType::None {
                Vec::new()
            } else {
                vec![0x77; dtype.encoded_matrix_bytes(n_tok as usize, hd as usize).unwrap()]
            };
            let aux = if with_aux {
                vec![AuxBlock {
                    kind: AuxKind::PositionNd,
                    dtype: WireDType::None,
                    aux_flags: 0,
                    target_layer: u32::MAX,
                    dim0: 1,
                    dim1: n_tok,
                    data: (0..n_tok).flat_map(|v| (50 + v).to_le_bytes()).collect(),
                }]
            } else {
                Vec::new()
            };
            let req = StageOutputStepReq {
                hdr: OpHeader::new(2, 3, 4, 100, 0, dtype, 0),
                rollback_tokens: rollback,
                n_tokens: n_tok,
                row_width: hd,
                max_draft_tokens: 5,
                temperature: 0.6,
                top_p: 0.95,
                min_p: 0.02,
                top_k: 50,
                repeat_penalty: 1.1,
                seed: 99,
                top_logprobs: 3,
                recent_tokens,
                token_ids: vec![201, 202, 203],
                remote_taps,
                hidden_encoded,
                aux,
            };
            let owned = req.encode(hd).unwrap();
            assert_eq!(owned.capacity(), owned.len());
            let mut prefixed = vec![0xCCu8; HEADER_BYTES];
            encode_stage_output_step_req_from_slices_into(
                &req.hdr,
                req.rollback_tokens,
                req.n_tokens,
                req.row_width,
                req.max_draft_tokens,
                req.temperature,
                req.top_p,
                req.min_p,
                req.top_k,
                req.repeat_penalty,
                req.seed,
                req.top_logprobs,
                &req.recent_tokens,
                &req.token_ids,
                &req.remote_taps,
                &req.hidden_encoded,
                &req.aux,
                hd,
                &mut prefixed,
            )
            .unwrap();
            assert_eq!(&prefixed[HEADER_BYTES..], owned.as_slice());

            let dec_ref = StageOutputStepReqRef::decode(&owned, req.wire_flags(), hd).unwrap();
            assert_in_buf(dec_ref.hidden_encoded, &owned);
            for t in &dec_ref.remote_taps {
                assert_in_buf(t.data, &owned);
            }
            for a in &dec_ref.aux {
                assert_in_buf(a.data, &owned);
            }
            assert_eq!(dec_ref.into_owned(), req);
        }

        // StageOutputStepRsp with aux_out and logprobs.
        let rsp = StageOutputStepRsp {
            hdr: OpHeader::control(2, 3, 4, 102, 0),
            accepted_count: 1,
            emitted: vec![
                LeaderDraftTokenOut {
                    token_id: 201,
                    is_eos: false,
                    is_stop: false,
                    piece_bytes: Vec::new(),
                    logprobs: vec![LogprobEntry {
                        token_id: 201,
                        logprob: -0.05,
                    }],
                },
                LeaderDraftTokenOut {
                    token_id: 202,
                    is_eos: false,
                    is_stop: true,
                    piece_bytes: b"done".to_vec(),
                    logprobs: Vec::new(),
                },
            ],
            next_window_tokens: Vec::new(),
            upstream_rollback_tokens: 1,
            aux_out: vec![AuxBlock {
                kind: AuxKind::PositionNd,
                dtype: WireDType::None,
                aux_flags: 0,
                target_layer: u32::MAX,
                dim0: 1,
                dim1: 1,
                data: 102u32.to_le_bytes().to_vec(),
            }],
        };
        let rsp_bytes = rsp.encode().unwrap();
        assert_eq!(rsp_bytes.capacity(), rsp_bytes.len());
        let refs: Vec<LeaderDraftTokenOutRef<'_>> =
            rsp.emitted.iter().map(LeaderDraftTokenOut::as_ref).collect();
        let mut prefixed_rsp = vec![0x99u8; HEADER_BYTES];
        encode_stage_output_step_rsp_from_slices_into(
            &rsp.hdr,
            rsp.accepted_count,
            &refs,
            &rsp.next_window_tokens,
            rsp.upstream_rollback_tokens,
            &rsp.aux_out,
            &mut prefixed_rsp,
        )
        .unwrap();
        assert_eq!(&prefixed_rsp[HEADER_BYTES..], rsp_bytes.as_slice());
        assert_eq!(
            StageOutputStepRsp::decode(&rsp_bytes, rsp.wire_flags(), 8).unwrap(),
            rsp
        );
    }

    #[test]
    fn head_output_stage_output_step_tail_reduce_no_hidden_out_and_role_rbac() {
        use crate::bounds::authorize_request_role;
        use crate::frame::WireOp;
        use crate::handshake::StageRole;
        use crate::header::{OP_FLAG_NO_HIDDEN_OUT, OP_FLAG_TAIL_REDUCE};

        // RBAC: Only Host is authorized to send StageOutputStep & LeaderChatPrepare;
        // Head, Stage, and Tail are rejected.
        authorize_request_role(StageRole::Host, WireOp::StageOutputStep).unwrap();
        authorize_request_role(StageRole::Host, WireOp::LeaderChatPrepare).unwrap();
        assert!(authorize_request_role(StageRole::Head, WireOp::StageOutputStep).is_err());
        assert!(authorize_request_role(StageRole::Head, WireOp::LeaderChatPrepare).is_err());
        assert!(authorize_request_role(StageRole::Stage, WireOp::StageOutputStep).is_err());
        assert!(authorize_request_role(StageRole::Stage, WireOp::LeaderChatPrepare).is_err());
        assert!(authorize_request_role(StageRole::Tail, WireOp::StageOutputStep).is_err());
        assert!(authorize_request_role(StageRole::Tail, WireOp::LeaderChatPrepare).is_err());

        let hd = 64u32;
        let n_tok = 4u32;
        let mut one_row = Vec::new();
        encode_rows(WireDType::Q8_0, &vec![0.5f32; hd as usize], 1, hd as usize, &mut one_row)
            .unwrap();
        let mut four_rows = Vec::new();
        encode_rows(
            WireDType::Q8_0,
            &vec![0.25f32; (n_tok * hd) as usize],
            n_tok as usize,
            hd as usize,
            &mut four_rows,
        )
        .unwrap();
        let tap = TapBlock::from_f32(
            TapDescriptor {
                layer_id: 24,
                tap_order: 0,
                dtype: WireDType::Bf16,
                owner_stage_id: 1,
                tap_width: hd,
                n_rows: n_tok,
            },
            &vec![0.125f32; (n_tok * hd) as usize],
        )
        .unwrap();

        // 1. OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE: 1 hidden row, n_tokens token_ids & taps.
        let req_tr = StageOutputStepReq {
            hdr: OpHeader::new(
                1,
                2,
                3,
                16,
                0,
                WireDType::Q8_0,
                OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE,
            ),
            rollback_tokens: 0,
            n_tokens: n_tok,
            row_width: hd,
            max_draft_tokens: 3,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repeat_penalty: 1.0,
            seed: 0,
            top_logprobs: 0,
            recent_tokens: Vec::new(),
            token_ids: vec![10, 11, 12, 13],
            remote_taps: vec![tap.clone()],
            hidden_encoded: one_row.clone(),
            aux: Vec::new(),
        };
        let bytes = req_tr.encode(hd).unwrap();
        assert_eq!(StageOutputStepReq::decode(&bytes, req_tr.wire_flags(), hd).unwrap(), req_tr);
        let req_tr_ref = StageOutputStepReqRef::decode(&bytes, req_tr.wire_flags(), hd).unwrap();
        assert_eq!(req_tr_ref.hidden_encoded.len(), one_row.len());
        assert_eq!(req_tr_ref.remote_taps[0].desc.n_rows, n_tok);

        // Full n_tokens hidden rows rejected when OP_FLAG_TAIL_REDUCE is set.
        let mut bad_tr = req_tr.clone();
        bad_tr.hidden_encoded = four_rows.clone();
        assert!(bad_tr.encode(hd).is_err());

        // OP_FLAG_TAIL_REDUCE with WireDType::None rejected.
        let mut bad_none_tr = req_tr.clone();
        bad_none_tr.hdr.dtype = WireDType::None;
        bad_none_tr.hidden_encoded.clear();
        assert!(bad_none_tr.encode(hd).is_err());

        // 2. OP_FLAG_NO_HIDDEN_OUT (intermediate drafter feed): None+taps and Q8_0+full hidden.
        let req_feed_none = StageOutputStepReq {
            hdr: OpHeader::new(1, 2, 4, 0, 0, WireDType::None, OP_FLAG_NO_HIDDEN_OUT),
            hidden_encoded: Vec::new(),
            remote_taps: vec![tap],
            max_draft_tokens: 0,
            ..req_tr.clone()
        };
        let feed_none_bytes = req_feed_none.encode(hd).unwrap();
        assert_eq!(
            StageOutputStepReq::decode(&feed_none_bytes, req_feed_none.wire_flags(), hd).unwrap(),
            req_feed_none
        );

        let req_feed_full = StageOutputStepReq {
            hdr: OpHeader::new(1, 2, 5, 0, 0, WireDType::Q8_0, OP_FLAG_NO_HIDDEN_OUT),
            hidden_encoded: four_rows,
            remote_taps: Vec::new(),
            max_draft_tokens: 0,
            ..req_tr.clone()
        };
        let feed_full_bytes = req_feed_full.encode(hd).unwrap();
        assert_eq!(
            StageOutputStepReq::decode(&feed_full_bytes, req_feed_full.wire_flags(), hd).unwrap(),
            req_feed_full
        );

        // Invalid flag combinations rejected.
        let mut bad_combo1 = req_feed_none.clone();
        bad_combo1.hdr.op_flags = OP_FLAG_NO_HIDDEN_OUT | OP_FLAG_PREFILL_FINAL;
        assert!(bad_combo1.encode(hd).is_err());
        let mut bad_combo2 = req_tr.clone();
        bad_combo2.hdr.op_flags = OP_FLAG_NO_HIDDEN_OUT | OP_FLAG_TAIL_REDUCE;
        assert!(bad_combo2.encode(hd).is_err());

        // 3. StageOutputStepRsp with OP_FLAG_NO_HIDDEN_OUT permits empty emitted/next_window.
        let rsp_feed = StageOutputStepRsp {
            hdr: OpHeader::new(1, 2, 4, 4, 0, WireDType::None, OP_FLAG_NO_HIDDEN_OUT),
            accepted_count: 0,
            emitted: Vec::new(),
            next_window_tokens: Vec::new(),
            upstream_rollback_tokens: 0,
            aux_out: Vec::new(),
        };
        let rsp_bytes = rsp_feed.encode().unwrap();
        assert_eq!(StageOutputStepRsp::decode(&rsp_bytes, rsp_feed.wire_flags(), 8).unwrap(), rsp_feed);

        // Non-empty emitted or non-zero rollback rejected when OP_FLAG_NO_HIDDEN_OUT is set.
        let mut bad_rsp = rsp_feed.clone();
        bad_rsp.upstream_rollback_tokens = 1;
        assert!(bad_rsp.encode().is_err());
        // Empty emitted still rejected when OP_FLAG_NO_HIDDEN_OUT is NOT set.
        let mut bad_normal = rsp_feed;
        bad_normal.hdr.op_flags = 0;
        assert!(bad_normal.encode().is_err());
    }
}
