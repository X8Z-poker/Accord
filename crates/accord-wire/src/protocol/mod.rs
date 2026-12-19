//! `ACRD v1` 64-byte-aligned activation envelopes (`PrefillChunkReq`, `ForwardWindowReq`,
//! `ActivationRsp`), zero-copy borrowed views (`*Ref`), and re-exported `OpHeader` / `ReadyAck`.
//!
//! Input: stage activation requests, `TapDescriptor`s, `AuxBlock`s, or encoded wire frames.
//! Output: 64-byte-aligned activation payloads and validated owned or borrowed request/response structs.
//! Invariants: `hidden_encoded` always starts on a 64-byte boundary with zeroed padding,
//! and `row_width` is always a positive multiple of `hidden_dim`.

mod request;
mod response;

use crate::codec::{
    FLAG_HAS_AUX, FLAG_HAS_ROLLBACK, FLAG_HAS_TOKEN_IDS, WireDType, verify_zero_pad_64,
};
use crate::cursor::read_u32_le;
use anyhow::{Context, ensure};

pub use crate::aux_tap::{
    AUX_BLOCK_HEADER_BYTES, AuxBlock, AuxBlockRef, AuxKind, MAX_AUX_BLOCKS,
    MAX_AUX_SECTION_BYTES, MAX_AUX_TOTAL_BYTES, MAX_OWNED_TAPS, TAP_DESC_BYTES, TapBlock,
    TapBlockRef, TapDescriptor, aux_blocks_encoded_bytes, decode_aux_blocks,
    decode_aux_blocks_ref, decode_tap_blocks, decode_tap_blocks_ref, encode_aux_blocks,
    encode_tap_block_f32_append, encode_tap_blocks,
};
pub use crate::control::{
    ErrorRspPayload, FinalizeTurnReq, FinalizeTurnReqRef, FinalizeTurnRsp, MAX_ERROR_MSG_BYTES,
    RESET_ALL_SLOTS, ResetSessionReq, ResetSessionRsp, RestoreStateReq, RestoreStateRsp,
    SaveStateReq, SaveStateRsp, ShutdownReq, ShutdownRsp, WireErrorCode,
};
pub use crate::header::{
    ALLOWED_OP_FLAGS, CAP_EXPERT_FABRIC, CAP_EXPERT_SWIGLU_CLAMP, CAP_IN_PLACE_HEAD_EMBED,
    CAP_MULTI_SLOT, CAP_NATIVE_DRAFT, CAP_NO_HIDDEN_OUT, CAP_OUTPUT_HEAD, CAP_STAGE_OUTPUT_STEP,
    CAP_TOKENIZER, CAP_VIRTUAL_SLICE, NO_PENDING_TOKEN, OP_FLAG_CLEAR_SNAPS, OP_FLAG_FLUSHED,
    OP_FLAG_NO_HIDDEN_OUT, OP_FLAG_PARK, OP_FLAG_PREFILL_FINAL, OP_FLAG_TAIL_REDUCE,
    OP_HEADER_BYTES, OpHeader, ReadyAck,
};
pub use request::{
    ForwardWindowReqRef, PrefillChunkReqRef, encode_forward_window_req_from_slices_into,
    encode_prefill_chunk_req_from_slices_into,
};
pub use response::{
    ActivationRsp, ActivationRspRef, encode_activation_rsp_f32_append,
    encode_activation_rsp_from_slices_into,
};

/// Request envelope for `WireOp::PrefillChunk` (`op = 5`).
///
/// Non-empty `hidden_encoded` ALWAYS starts at an exact `offset % 64 == 0` inside the encoded
/// payload. When `hdr.dtype == WireDType::None` (Head in-place embed), `token_ids` MUST be
/// populated (`FLAG_HAS_TOKEN_IDS`) and `hidden_encoded` is `0` bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrefillChunkReq {
    pub hdr: OpHeader,
    pub n_tokens: u32,
    pub row_width: u32,
    pub requested_taps: Vec<TapDescriptor>,
    pub token_ids: Vec<u32>,
    pub hidden_encoded: Vec<u8>,
    pub aux: Vec<AuxBlock>,
}

impl PrefillChunkReq {
    pub const FIXED_BYTES: usize = OP_HEADER_BYTES + 12;

    pub const fn wire_flags_for(dtype: WireDType, has_token_ids: bool, has_aux: bool) -> u32 {
        dtype.flag_bits()
            | if has_token_ids { FLAG_HAS_TOKEN_IDS } else { 0 }
            | if has_aux { FLAG_HAS_AUX } else { 0 }
    }

    pub fn wire_flags(&self) -> u32 {
        Self::wire_flags_for(
            self.hdr.dtype,
            !self.token_ids.is_empty(),
            !self.aux.is_empty(),
        )
    }

    pub fn encode_into(&self, hidden_dim: u32, out: &mut Vec<u8>) -> anyhow::Result<()> {
        encode_prefill_chunk_req_from_slices_into(
            &self.hdr,
            self.n_tokens,
            self.row_width,
            &self.requested_taps,
            &self.token_ids,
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

    pub fn peek_fixed(buf: &[u8]) -> anyhow::Result<(OpHeader, u32, u32, usize)> {
        ensure!(buf.len() >= Self::FIXED_BYTES, "PrefillChunkReq too short");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        let mut off = OP_HEADER_BYTES;
        let n_tokens = read_u32_le(buf, &mut off)?;
        let row_width = read_u32_le(buf, &mut off)?;
        let n_taps = read_u32_le(buf, &mut off)? as usize;
        ensure!(n_taps <= MAX_OWNED_TAPS, "PrefillChunkReq too many taps");
        Ok((hdr, n_tokens, row_width, n_taps))
    }

    /// Return `Some((offset, len))` for non-empty `hidden_encoded` in `buf`, or `None` when
    /// `hdr.dtype == WireDType::None`.
    pub fn hidden_offset_in_payload(
        buf: &[u8],
        flags: u32,
    ) -> anyhow::Result<Option<(usize, usize)>> {
        let (hdr, n_tokens, _, n_taps) = Self::peek_fixed(buf)?;
        locate_req_hidden_slice(buf, Self::FIXED_BYTES, hdr.dtype, n_tokens, n_taps, flags)
    }

    pub fn decode(buf: &[u8], flags: u32, hidden_dim: u32) -> anyhow::Result<Self> {
        Ok(PrefillChunkReqRef::decode(buf, flags, hidden_dim)?.into_owned())
    }
}

/// Request envelope for `WireOp::ForwardWindow` (`op = 6`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForwardWindowReq {
    pub hdr: OpHeader,
    pub rollback_tokens: u32,
    pub n_tokens: u32,
    pub row_width: u32,
    pub requested_taps: Vec<TapDescriptor>,
    pub token_ids: Vec<u32>,
    pub hidden_encoded: Vec<u8>,
    pub aux: Vec<AuxBlock>,
}

impl ForwardWindowReq {
    pub const FIXED_BYTES: usize = OP_HEADER_BYTES + 16;

    pub const fn wire_flags_for(
        dtype: WireDType,
        rollback_tokens: u32,
        has_token_ids: bool,
        has_aux: bool,
    ) -> u32 {
        dtype.flag_bits()
            | if rollback_tokens > 0 {
                FLAG_HAS_ROLLBACK
            } else {
                0
            }
            | if has_token_ids { FLAG_HAS_TOKEN_IDS } else { 0 }
            | if has_aux { FLAG_HAS_AUX } else { 0 }
    }

    pub fn wire_flags(&self) -> u32 {
        Self::wire_flags_for(
            self.hdr.dtype,
            self.rollback_tokens,
            !self.token_ids.is_empty(),
            !self.aux.is_empty(),
        )
    }

    pub fn encode_into(&self, hidden_dim: u32, out: &mut Vec<u8>) -> anyhow::Result<()> {
        encode_forward_window_req_from_slices_into(
            &self.hdr,
            self.rollback_tokens,
            self.n_tokens,
            self.row_width,
            &self.requested_taps,
            &self.token_ids,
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

    pub fn peek_fixed(buf: &[u8]) -> anyhow::Result<(OpHeader, u32, u32, u32, usize)> {
        ensure!(buf.len() >= Self::FIXED_BYTES, "ForwardWindowReq too short");
        let hdr = OpHeader::decode(&buf[..OP_HEADER_BYTES])?;
        let mut off = OP_HEADER_BYTES;
        let rollback_tokens = read_u32_le(buf, &mut off)?;
        let n_tokens = read_u32_le(buf, &mut off)?;
        let row_width = read_u32_le(buf, &mut off)?;
        let n_taps = read_u32_le(buf, &mut off)? as usize;
        ensure!(n_taps <= MAX_OWNED_TAPS, "ForwardWindowReq too many taps");
        Ok((hdr, rollback_tokens, n_tokens, row_width, n_taps))
    }

    pub fn hidden_offset_in_payload(
        buf: &[u8],
        flags: u32,
    ) -> anyhow::Result<Option<(usize, usize)>> {
        let (hdr, _, n_tokens, _, n_taps) = Self::peek_fixed(buf)?;
        locate_req_hidden_slice(buf, Self::FIXED_BYTES, hdr.dtype, n_tokens, n_taps, flags)
    }

    pub fn decode(buf: &[u8], flags: u32, hidden_dim: u32) -> anyhow::Result<Self> {
        Ok(ForwardWindowReqRef::decode(buf, flags, hidden_dim)?.into_owned())
    }
}

fn locate_req_hidden_slice(
    buf: &[u8],
    fixed_bytes: usize,
    dtype: WireDType,
    n_tokens: u32,
    n_taps: usize,
    flags: u32,
) -> anyhow::Result<Option<(usize, usize)>> {
    if dtype == WireDType::None {
        return Ok(None);
    }
    let taps_bytes = n_taps.checked_mul(TAP_DESC_BYTES).context("taps overflow")?;
    let tok_bytes = if (flags & FLAG_HAS_TOKEN_IDS) != 0 {
        (n_tokens as usize)
            .checked_mul(4)
            .context("token_ids overflow")?
    } else {
        0
    };
    let mut off = fixed_bytes
        .checked_add(taps_bytes)
        .and_then(|v| v.checked_add(tok_bytes))
        .context("offset overflow")?;
    let hidden_len = read_u32_le(buf, &mut off)? as usize;
    verify_zero_pad_64(buf, &mut off)?;
    ensure!(buf.len().saturating_sub(off) >= hidden_len, "truncated hidden slice");
    Ok(Some((off, hidden_len)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::HEADER_BYTES;
    use crate::handshake::StageRole;

    #[test]
    fn op_header_and_ready_ack_114b_with_capabilities_roundtrip() {
        let hdr = OpHeader::new(7, 42, 99, 128, 3, WireDType::Q8_0, OP_FLAG_TAIL_REDUCE);
        assert!(hdr.tail_reduce());
        assert!(!hdr.is_park());
        let enc = hdr.encode().unwrap();
        assert_eq!(enc.len(), OP_HEADER_BYTES);
        assert_eq!(OpHeader::decode(&enc).unwrap(), hdr);

        let ready = ReadyAck {
            stage_id: 1,
            role: StageRole::Stage,
            max_slots: 4,
            first_layer: 16,
            end_layer: 32,
            slice_sha256: [0x11; 32],
            manifest_id: [0x22; 32],
            plan_epoch: 7,
            capabilities: CAP_IN_PLACE_HEAD_EMBED | CAP_MULTI_SLOT | CAP_STAGE_OUTPUT_STEP,
            hidden_dim: 4096,
            hc_n: 1,
            max_chunk: 512,
            max_window: 8,
            owned_tap_layers: vec![18, 24, 30],
        };
        let ready_bytes = ready.encode().unwrap();
        assert_eq!(ready_bytes.len(), 114 + 3 * 4);
        assert_eq!(ReadyAck::decode(&ready_bytes).unwrap(), ready);

        let mut bad_slots = ready;
        bad_slots.max_slots = 0;
        assert!(bad_slots.encode().is_err());
    }

    #[test]
    fn hidden_encoded_64b_alignment_tail_reduce_out_rows_and_none_head_embed() {
        let sample_tap = |idx: u8| TapDescriptor {
            layer_id: 10 + idx as u32,
            tap_order: idx,
            dtype: WireDType::F16,
            owner_stage_id: 300,
            tap_width: 64,
            n_rows: 1,
        };
        let aux_ple = |n_tok: u32| {
            vec![AuxBlock {
                kind: AuxKind::Ple,
                dtype: WireDType::Q8_0,
                aux_flags: 0,
                target_layer: u32::MAX,
                dim0: n_tok,
                dim1: 32,
                data: vec![
                    0x5Au8;
                    WireDType::Q8_0.encoded_matrix_bytes(n_tok as usize, 32).unwrap()
                ],
            }]
        };

        for n_tokens in [1u32, 3, 7] {
            for n_taps in 0u8..=3 {
                let taps: Vec<TapDescriptor> = (0..n_taps).map(sample_tap).collect();
                for with_tok_ids in [false, true] {
                    let token_ids = if with_tok_ids {
                        (0..n_tokens).map(|i| 100 + i).collect()
                    } else {
                        Vec::new()
                    };
                    let hid_len = WireDType::Q8_0
                        .encoded_matrix_bytes(n_tokens as usize, 64)
                        .unwrap();
                    let pre = PrefillChunkReq {
                        hdr: OpHeader::new(1, 2, 3, 0, 0, WireDType::Q8_0, 0),
                        n_tokens,
                        row_width: 64,
                        requested_taps: taps.clone(),
                        token_ids: token_ids.clone(),
                        hidden_encoded: vec![0xAB; hid_len],
                        aux: aux_ple(n_tokens),
                    };
                    let pre_flags = pre.wire_flags();
                    let pre_bytes = pre.encode(32).unwrap();
                    let mut pre_prefixed = vec![0xEEu8; HEADER_BYTES];
                    pre.encode_into(32, &mut pre_prefixed).unwrap();
                    assert_eq!(&pre_prefixed[HEADER_BYTES..], pre_bytes.as_slice());
                    let (pre_off, pre_len) =
                        PrefillChunkReq::hidden_offset_in_payload(&pre_bytes, pre_flags)
                            .unwrap()
                            .unwrap();
                    assert_eq!(pre_off % 64, 0, "PrefillChunkReq unaligned: off={pre_off}");
                    assert_eq!(pre_len, hid_len);
                    assert_eq!(
                        PrefillChunkReq::decode(&pre_bytes, pre_flags, 32).unwrap(),
                        pre
                    );
                    let pre_ref = PrefillChunkReqRef::decode(&pre_bytes, pre_flags, 32).unwrap();
                    assert_eq!(pre_ref.hidden_encoded.as_ptr(), pre_bytes[pre_off..].as_ptr());
                    assert_eq!(pre_ref.into_owned(), pre);

                    let fw = ForwardWindowReq {
                        hdr: OpHeader::new(1, 2, 4, 16, 1, WireDType::F16, 0),
                        rollback_tokens: 2,
                        n_tokens,
                        row_width: 64,
                        requested_taps: taps.clone(),
                        token_ids,
                        hidden_encoded: vec![
                            0x3C;
                            WireDType::F16.encoded_matrix_bytes(n_tokens as usize, 64).unwrap()
                        ],
                        aux: aux_ple(n_tokens),
                    };
                    let fw_flags = fw.wire_flags();
                    let fw_bytes = fw.encode(32).unwrap();
                    let mut fw_prefixed = vec![0xDDu8; HEADER_BYTES];
                    fw.encode_into(32, &mut fw_prefixed).unwrap();
                    assert_eq!(&fw_prefixed[HEADER_BYTES..], fw_bytes.as_slice());
                    let (fw_off, _) =
                        ForwardWindowReq::hidden_offset_in_payload(&fw_bytes, fw_flags)
                            .unwrap()
                            .unwrap();
                    assert_eq!(fw_off % 64, 0, "ForwardWindowReq unaligned: off={fw_off}");
                    assert_eq!(
                        ForwardWindowReq::decode(&fw_bytes, fw_flags, 32).unwrap(),
                        fw
                    );
                    let fw_ref = ForwardWindowReqRef::decode(&fw_bytes, fw_flags, 32).unwrap();
                    assert_eq!(fw_ref.hidden_encoded.as_ptr(), fw_bytes[fw_off..].as_ptr());
                    assert_eq!(fw_ref.into_owned(), fw);
                }

                // ActivationRsp hidden_encoded MUST always start at exact offset 64!
                let tap_blocks: Vec<TapBlock> = taps
                    .iter()
                    .map(|&d| {
                        let mut td = d;
                        td.n_rows = n_tokens;
                        TapBlock {
                            desc: td,
                            data: vec![0u8; td.expected_bytes().unwrap()],
                        }
                    })
                    .collect();
                let rsp = ActivationRsp {
                    hdr: OpHeader::new(1, 2, 3, n_tokens, 0, WireDType::Q8_0, 0),
                    out_rows: n_tokens,
                    row_width: 64,
                    hidden_encoded: vec![
                        0x77;
                        WireDType::Q8_0.encoded_matrix_bytes(n_tokens as usize, 64).unwrap()
                    ],
                    taps: tap_blocks,
                    aux: aux_ple(n_tokens),
                };
                let rsp_flags = rsp.wire_flags();
                let rsp_bytes = rsp.encode(32).unwrap();
                let mut rsp_prefixed = vec![0xCCu8; HEADER_BYTES];
                rsp.encode_into(32, &mut rsp_prefixed).unwrap();
                assert_eq!(&rsp_prefixed[HEADER_BYTES..], rsp_bytes.as_slice());
                assert_eq!(&rsp_bytes[48..64], &[0u8; 16]);
                assert_eq!(rsp_bytes[64], 0x77);
                let dec_rsp = ActivationRsp::decode(&rsp_bytes, rsp_flags, 32).unwrap();
                assert_eq!(dec_rsp, rsp);
                let dec_rsp_ref = ActivationRspRef::decode(&rsp_bytes, rsp_flags, 32).unwrap();
                assert_eq!(dec_rsp_ref.hidden_encoded.as_ptr(), rsp_bytes[64..].as_ptr());
                dec_rsp_ref
                    .validate_against_req(
                        &OpHeader::new(1, 2, 3, 0, 0, WireDType::Q8_0, 0),
                        n_tokens,
                    )
                    .unwrap();
                assert_eq!(dec_rsp_ref.into_owned(), rsp);
                dec_rsp
                    .validate_against_req(
                        &OpHeader::new(1, 2, 3, 0, 0, WireDType::Q8_0, 0),
                        n_tokens,
                    )
                    .unwrap();
            }
        }

        // OP_FLAG_TAIL_REDUCE response with out_rows > 1 MUST be rejected!
        let bad_tail = ActivationRsp {
            hdr: OpHeader::new(1, 2, 3, 4, 0, WireDType::Q8_0, OP_FLAG_TAIL_REDUCE),
            out_rows: 4,
            row_width: 64,
            hidden_encoded: vec![0; WireDType::Q8_0.encoded_matrix_bytes(4, 64).unwrap()],
            taps: vec![],
            aux: vec![],
        };
        assert!(bad_tail.encode(32).is_err());

        // Head in-place embed: dtype = WireDType::None + token_ids (0-byte hidden_encoded).
        let head_pre = PrefillChunkReq {
            hdr: OpHeader::new(1, 9, 1, 0, 0, WireDType::None, 0),
            n_tokens: 3,
            row_width: 64,
            requested_taps: vec![],
            token_ids: vec![11, 22, 33],
            hidden_encoded: vec![],
            aux: vec![],
        };
        let hp_flags = head_pre.wire_flags();
        assert_eq!(hp_flags, FLAG_HAS_TOKEN_IDS);
        let hp_bytes = head_pre.encode(32).unwrap();
        assert!(
            PrefillChunkReq::hidden_offset_in_payload(&hp_bytes, hp_flags)
                .unwrap()
                .is_none()
        );
        assert_eq!(
            PrefillChunkReq::decode(&hp_bytes, hp_flags, 32).unwrap(),
            head_pre
        );
        assert_eq!(
            PrefillChunkReqRef::decode(&hp_bytes, hp_flags, 32)
                .unwrap()
                .into_owned(),
            head_pre
        );
    }

    #[test]
    fn exact_capacity_and_no_hidden_out_borrowed_parity() {
        let no_hid = ActivationRsp {
            hdr: OpHeader::new(1, 2, 3, 16, 0, WireDType::None, OP_FLAG_NO_HIDDEN_OUT),
            out_rows: 0,
            row_width: 64,
            hidden_encoded: Vec::new(),
            taps: Vec::new(),
            aux: Vec::new(),
        };
        let bytes = no_hid.encode(32).unwrap();
        assert_eq!(bytes.len(), ActivationRsp::HIDDEN_OFFSET);
        assert_eq!(bytes.capacity(), bytes.len());
        let rsp_ref = ActivationRspRef::decode(&bytes, no_hid.wire_flags(), 32).unwrap();
        assert!(rsp_ref.hidden_encoded.is_empty());
        assert_eq!(rsp_ref.out_rows, 0);
        let req_hdr = OpHeader::new(1, 2, 3, 0, 0, WireDType::Q8_0, OP_FLAG_NO_HIDDEN_OUT);
        rsp_ref.validate_against_req(&req_hdr, 16).unwrap();
        assert_eq!(rsp_ref.into_owned(), no_hid);
    }

    #[test]
    fn borrowed_ref_and_encode_into_bit_exact_parity_all_variants() {
        let assert_in_buf = |slice: &[u8], buf: &[u8]| {
            if !slice.is_empty() {
                let start = buf.as_ptr() as usize;
                let end = start + buf.len();
                let ptr = slice.as_ptr() as usize;
                assert!(
                    ptr >= start && ptr + slice.len() <= end,
                    "borrowed slice must point directly inside rx buffer"
                );
            }
        };

        let tap_desc = |order: u8, n_rows: u32, dtype: WireDType| TapDescriptor {
            layer_id: 2 + u32::from(order) * 4,
            tap_order: order,
            dtype,
            owner_stage_id: 1,
            tap_width: 64,
            n_rows,
        };
        let make_tap_block = |order: u8, n_rows: u32, dtype: WireDType| {
            let desc = tap_desc(order, n_rows, dtype);
            TapBlock {
                desc,
                data: vec![0x30 + order; desc.expected_bytes().unwrap()],
            }
        };
        let make_aux = |n_rows: u32| -> Vec<AuxBlock> {
            let remote =
                AuxBlock::into_remote_tap_from_block(make_tap_block(0, n_rows, WireDType::Bf16))
                    .unwrap();
            let pos = AuxBlock {
                kind: AuxKind::PositionNd,
                dtype: WireDType::None,
                aux_flags: 0,
                target_layer: u32::MAX,
                dim0: 1,
                dim1: n_rows,
                data: (0..n_rows).flat_map(|i| (10 + i).to_le_bytes()).collect(),
            };
            vec![remote, pos]
        };

        // 1. PrefillChunkReq: empty hidden (None), non-empty hidden (Q8_0/F32/F16/Bf16), with/without taps & aux.
        for (dtype, with_taps, with_aux) in [
            (WireDType::None, false, false),
            (WireDType::None, true, true),
            (WireDType::Q8_0, false, false),
            (WireDType::Bf16, true, false),
            (WireDType::F16, false, true),
            (WireDType::F32, true, true),
        ] {
            let n_tokens = 3u32;
            let requested_taps = if with_taps {
                vec![
                    tap_desc(0, n_tokens, WireDType::Q8_0),
                    tap_desc(1, n_tokens, WireDType::F16),
                ]
            } else {
                Vec::new()
            };
            let token_ids = if dtype == WireDType::None || with_taps {
                vec![11, 22, 33]
            } else {
                Vec::new()
            };
            let hidden_encoded = if dtype == WireDType::None {
                Vec::new()
            } else {
                vec![0x5A; dtype.encoded_matrix_bytes(n_tokens as usize, 64).unwrap()]
            };
            let aux = if with_aux { make_aux(n_tokens) } else { Vec::new() };
            let req = PrefillChunkReq {
                hdr: OpHeader::new(5, 7, 9, 12, 0, dtype, 0),
                n_tokens,
                row_width: 64,
                requested_taps,
                token_ids,
                hidden_encoded,
                aux,
            };
            let owned_bytes = req.encode(32).unwrap();
            assert_eq!(owned_bytes.capacity(), owned_bytes.len());

            let mut prefixed = vec![0xFFu8; HEADER_BYTES];
            encode_prefill_chunk_req_from_slices_into(
                &req.hdr,
                req.n_tokens,
                req.row_width,
                &req.requested_taps,
                &req.token_ids,
                &req.hidden_encoded,
                &req.aux,
                32,
                &mut prefixed,
            )
            .unwrap();
            assert_eq!(&prefixed[HEADER_BYTES..], owned_bytes.as_slice());

            let flags = req.wire_flags();
            assert_eq!(
                flags,
                PrefillChunkReq::wire_flags_for(
                    req.hdr.dtype,
                    !req.token_ids.is_empty(),
                    !req.aux.is_empty()
                )
            );
            let dec_owned = PrefillChunkReq::decode(&owned_bytes, flags, 32).unwrap();
            let dec_ref = PrefillChunkReqRef::decode(&owned_bytes, flags, 32).unwrap();
            assert_eq!(dec_owned, req);
            assert_in_buf(dec_ref.hidden_encoded, &owned_bytes);
            for a in &dec_ref.aux {
                assert_in_buf(a.data, &owned_bytes);
            }
            assert_eq!(dec_ref.into_owned(), req);
        }

        // 2. ForwardWindowReq: rollback 0 vs >0, empty hidden vs non-empty hidden, taps & aux.
        for (dtype, rollback, with_taps, with_aux) in [
            (WireDType::None, 0u32, false, false),
            (WireDType::None, 3u32, true, true),
            (WireDType::Q8_0, 0u32, true, false),
            (WireDType::F16, 2u32, true, true),
        ] {
            let n_tokens = 4u32;
            let req = ForwardWindowReq {
                hdr: OpHeader::new(5, 8, 10, 20, 1, dtype, 0),
                rollback_tokens: rollback,
                n_tokens,
                row_width: 64,
                requested_taps: if with_taps {
                    vec![tap_desc(0, n_tokens, WireDType::Bf16)]
                } else {
                    Vec::new()
                },
                token_ids: if dtype == WireDType::None || rollback > 0 {
                    vec![1, 2, 3, 4]
                } else {
                    Vec::new()
                },
                hidden_encoded: if dtype == WireDType::None {
                    Vec::new()
                } else {
                    vec![0x7E; dtype.encoded_matrix_bytes(n_tokens as usize, 64).unwrap()]
                },
                aux: if with_aux { make_aux(n_tokens) } else { Vec::new() },
            };
            let owned_bytes = req.encode(32).unwrap();
            assert_eq!(owned_bytes.capacity(), owned_bytes.len());

            let mut prefixed = vec![0xAAu8; HEADER_BYTES];
            encode_forward_window_req_from_slices_into(
                &req.hdr,
                req.rollback_tokens,
                req.n_tokens,
                req.row_width,
                &req.requested_taps,
                &req.token_ids,
                &req.hidden_encoded,
                &req.aux,
                32,
                &mut prefixed,
            )
            .unwrap();
            assert_eq!(&prefixed[HEADER_BYTES..], owned_bytes.as_slice());

            let flags = req.wire_flags();
            let dec_ref = ForwardWindowReqRef::decode(&owned_bytes, flags, 32).unwrap();
            assert_in_buf(dec_ref.hidden_encoded, &owned_bytes);
            for a in &dec_ref.aux {
                assert_in_buf(a.data, &owned_bytes);
            }
            assert_eq!(dec_ref.into_owned(), req);
        }

        // 3. ActivationRsp: NO_HIDDEN_OUT, TAIL_REDUCE, full multi-row + taps + aux.
        for (op_flags, dtype, out_rows, with_taps, with_aux) in [
            (OP_FLAG_NO_HIDDEN_OUT, WireDType::None, 0u32, false, false),
            (OP_FLAG_NO_HIDDEN_OUT, WireDType::None, 0u32, true, true),
            (OP_FLAG_TAIL_REDUCE, WireDType::Q8_0, 1u32, true, false),
            (0u8, WireDType::Bf16, 4u32, true, true),
        ] {
            let tap_rows = if out_rows == 0 { 4 } else { out_rows };
            let taps = if with_taps {
                vec![
                    make_tap_block(0, tap_rows, WireDType::Q8_0),
                    make_tap_block(1, tap_rows, WireDType::F32),
                ]
            } else {
                Vec::new()
            };
            let aux = if with_aux { make_aux(tap_rows) } else { Vec::new() };
            let hidden_encoded = if out_rows == 0 {
                Vec::new()
            } else {
                vec![0x44; dtype.encoded_matrix_bytes(out_rows as usize, 64).unwrap()]
            };
            let rsp = ActivationRsp {
                hdr: OpHeader::new(5, 9, 11, 24, 0, dtype, op_flags),
                out_rows,
                row_width: 64,
                hidden_encoded,
                taps,
                aux,
            };
            let owned_bytes = rsp.encode(32).unwrap();
            assert_eq!(owned_bytes.capacity(), owned_bytes.len());

            let mut prefixed = vec![0xBBu8; HEADER_BYTES];
            encode_activation_rsp_from_slices_into(
                &rsp.hdr,
                rsp.out_rows,
                rsp.row_width,
                &rsp.hidden_encoded,
                &rsp.taps,
                &rsp.aux,
                32,
                &mut prefixed,
            )
            .unwrap();
            assert_eq!(&prefixed[HEADER_BYTES..], owned_bytes.as_slice());

            let flags = rsp.wire_flags();
            let dec_ref = ActivationRspRef::decode(&owned_bytes, flags, 32).unwrap();
            assert_in_buf(dec_ref.hidden_encoded, &owned_bytes);
            for t in &dec_ref.taps {
                assert_in_buf(t.data, &owned_bytes);
            }
            for a in &dec_ref.aux {
                assert_in_buf(a.data, &owned_bytes);
            }
            let req_hdr = OpHeader::new(5, 9, 11, 20, 0, WireDType::Q8_0, op_flags);
            dec_ref.validate_against_req(&req_hdr, tap_rows).unwrap();
            assert_eq!(dec_ref.into_owned(), rsp);
        }
    }

    #[test]
    fn activation_rsp_f32_append_matches_from_slices_and_rolls_back_on_nan() {
        use crate::codec::encode_rows;

        let make_f32 = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i % 29) as f32 - 14.0) * 0.125 + seed).collect()
        };
        let make_desc = |order: u8, n_rows: u32, dtype: WireDType| TapDescriptor {
            layer_id: 4 + u32::from(order) * 3,
            tap_order: order,
            dtype,
            owner_stage_id: 2,
            tap_width: 64,
            n_rows,
        };
        for (op_flags, dtype, out_rows, with_taps, with_aux) in [
            (OP_FLAG_NO_HIDDEN_OUT, WireDType::None, 0u32, false, false),
            (OP_FLAG_NO_HIDDEN_OUT, WireDType::None, 0u32, true, true),
            (OP_FLAG_TAIL_REDUCE, WireDType::Q8_0, 1u32, true, false),
            (0u8, WireDType::F32, 3u32, true, true),
            (0u8, WireDType::Bf16, 4u32, true, false),
            (0u8, WireDType::F16, 2u32, false, true),
        ] {
            let hdr = OpHeader::new(3, 10, 11, 32, 1, dtype, op_flags);
            let hidden_f32 = if out_rows == 0 {
                Vec::new()
            } else {
                make_f32(out_rows as usize * 64, 0.25)
            };
            let mut hidden_enc = Vec::new();
            if out_rows > 0 {
                encode_rows(dtype, &hidden_f32, out_rows as usize, 64, &mut hidden_enc).unwrap();
            }
            let tap_rows = if out_rows == 0 { 3 } else { out_rows };
            let tap0_f32 = make_f32(tap_rows as usize * 64, -0.5);
            let tap1_f32 = make_f32(tap_rows as usize * 64, 1.0);
            let d0 = make_desc(0, tap_rows, WireDType::Q8_0);
            let d1 = make_desc(1, tap_rows, WireDType::Bf16);
            let tap_blocks = if with_taps {
                vec![
                    TapBlock::from_f32(d0, &tap0_f32).unwrap(),
                    TapBlock::from_f32(d1, &tap1_f32).unwrap(),
                ]
            } else {
                Vec::new()
            };
            let tap_slices: Vec<(TapDescriptor, &[f32])> = if with_taps {
                vec![(d0, &tap0_f32), (d1, &tap1_f32)]
            } else {
                Vec::new()
            };
            let aux = if with_aux {
                vec![AuxBlock {
                    kind: AuxKind::PositionNd,
                    dtype: WireDType::None,
                    aux_flags: 0,
                    target_layer: u32::MAX,
                    dim0: 1,
                    dim1: 2,
                    data: vec![1, 0, 0, 0, 2, 0, 0, 0],
                }]
            } else {
                Vec::new()
            };
            let mut expected = vec![0x99u8; HEADER_BYTES];
            encode_activation_rsp_from_slices_into(
                &hdr, out_rows, 64, &hidden_enc, &tap_blocks, &aux, 32, &mut expected,
            )
            .unwrap();
            let mut actual = vec![0x99u8; HEADER_BYTES];
            encode_activation_rsp_f32_append(
                &hdr, out_rows, 64, &hidden_f32, &tap_slices, &aux, 32, &mut actual,
            )
            .unwrap();
            assert_eq!(actual, expected, "mismatch for dtype={dtype:?} flags={op_flags}");
        }

        // NaN in hidden_f32 or tap slice must fail and roll back `out` to prefix length.
        let hdr = OpHeader::new(1, 1, 1, 1, 0, WireDType::F32, 0);
        let mut buf = vec![0xABu8; HEADER_BYTES];
        let mut bad_hid = vec![0.0f32; 64];
        bad_hid[7] = f32::NAN;
        assert!(encode_activation_rsp_f32_append(&hdr, 1, 64, &bad_hid, &[], &[], 32, &mut buf).is_err());
        assert_eq!(buf.len(), HEADER_BYTES);

        let good_hid = vec![0.5f32; 64];
        let mut bad_tap = vec![0.0f32; 64];
        bad_tap[3] = f32::INFINITY;
        let td = make_desc(0, 1, WireDType::F32);
        assert!(
            encode_activation_rsp_f32_append(
                &hdr, 1, 64, &good_hid, &[(td, &bad_tap)], &[], 32, &mut buf
            )
            .is_err()
        );
        assert_eq!(buf.len(), HEADER_BYTES);
    }
}
