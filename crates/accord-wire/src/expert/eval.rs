//! Hot-path `ExpertEval` (`op = 27`) unified weighted-reduce 64-byte-aligned request/response
//! codecs and zero-copy views.
//!
//! Input: encoded `x_rows` / `out_rows` (`Q8_0` / `BF16` / `F16` / `F32`), `ExpertEvalPair` lists,
//! and finite `f32` routing weights.
//! Output: 64-byte-aligned zero-padded wire payloads and validated borrowed/owned structs.
//! Invariants: `x_rows` and `out_rows` start at exact `offset % 64 == 0` with zeroed padding,
//! `eval_flags == 0`, every `active_tok_idx < n_active_tokens`, every weight is finite, and
//! responses always carry `n_out_rows == n_active_tokens` weighted-sum rows.

use super::{MAX_EXPERT_EVAL_ACTIVE_TOKENS, MAX_EXPERT_EVAL_PAIRS, MAX_EXPERT_N_EMBD};
use crate::codec::{
    WireDType, align_up_64, encode_rows_append, pad_payload_to_64, pad_to_64, verify_zero_pad_64,
};
use crate::cursor::{read_bytes, read_f32_le, read_u8, read_u16_le, read_u32_le, read_u64_le};
use anyhow::{Context, ensure};

#[inline]
pub(super) fn ensure_eval_flags_zero(eval_flags: u8, label: &str) -> anyhow::Result<()> {
    ensure!(
        eval_flags == 0,
        "InvalidHeader: {label} eval_flags must be 0, got 0x{eval_flags:02x}"
    );
    Ok(())
}

fn validate_eval_req_inputs(
    n_embd: u32,
    n_active_tokens: u16,
    dtype: WireDType,
    eval_flags: u8,
    pairs: &[ExpertEvalPair],
    weights: &[f32],
) -> anyhow::Result<u16> {
    ensure!(dtype != WireDType::None, "ExpertEvalReq requires numeric WireDType");
    ensure_eval_flags_zero(eval_flags, "ExpertEvalReq")?;
    ensure!(
        n_embd > 0 && n_embd <= MAX_EXPERT_N_EMBD,
        "ExpertEvalReq invalid n_embd {n_embd}"
    );
    ensure!(
        (1..=MAX_EXPERT_EVAL_ACTIVE_TOKENS).contains(&n_active_tokens),
        "ExpertEvalReq n_active_tokens {n_active_tokens} out of range 1..={MAX_EXPERT_EVAL_ACTIVE_TOKENS}"
    );
    let n_pairs = u16::try_from(pairs.len()).context("ExpertEvalReq n_pairs overflow")?;
    ensure!(
        (1..=MAX_EXPERT_EVAL_PAIRS).contains(&n_pairs),
        "ExpertEvalReq n_pairs {n_pairs} out of range 1..={MAX_EXPERT_EVAL_PAIRS}"
    );
    ensure!(
        weights.len() == pairs.len(),
        "ExpertEvalReq weights len {} != pairs len {}",
        weights.len(),
        pairs.len()
    );
    for p in pairs {
        ensure!(
            p.active_tok_idx < n_active_tokens,
            "ExpertEvalReq active_tok_idx {} >= n_active_tokens {n_active_tokens}",
            p.active_tok_idx
        );
    }
    for (idx, &w) in weights.iter().enumerate() {
        ensure!(w.is_finite(), "ExpertEvalReq non-finite weight at index {idx}");
    }
    Ok(n_pairs)
}

#[allow(clippy::too_many_arguments)]
fn write_eval_req_prefix(
    plan_epoch: u64,
    layer_id: u32,
    n_embd: u32,
    n_active_tokens: u16,
    n_pairs: u16,
    dtype: WireDType,
    pairs: &[ExpertEvalPair],
    weights: &[f32],
    out: &mut Vec<u8>,
) {
    out.extend_from_slice(&plan_epoch.to_le_bytes());
    out.extend_from_slice(&layer_id.to_le_bytes());
    out.extend_from_slice(&n_embd.to_le_bytes());
    out.extend_from_slice(&n_active_tokens.to_le_bytes());
    out.extend_from_slice(&n_pairs.to_le_bytes());
    out.push(dtype.as_u8());
    out.push(0u8);
    out.extend_from_slice(&0u16.to_le_bytes());
    for p in pairs {
        out.extend_from_slice(&p.active_tok_idx.to_le_bytes());
        out.extend_from_slice(&p.expert_id.to_le_bytes());
    }
    for &w in weights {
        out.extend_from_slice(&w.to_le_bytes());
    }
}

/// Decoded fixed header metadata for `ExpertEval` request (`op = 27`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertEvalReqHeader {
    pub plan_epoch: u64,
    pub layer_id: u32,
    pub n_embd: u32,
    pub n_active_tokens: u16,
    pub n_pairs: u16,
    pub dtype: WireDType,
    pub eval_flags: u8,
}

/// `(active_tok_idx, expert_id)` evaluation entry (`4 B`) inside `ExpertEvalReq`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertEvalPair {
    pub active_tok_idx: u16,
    pub expert_id: u16,
}

impl ExpertEvalPair {
    pub const BYTES: usize = 4;
}

/// Borrowed zero-copy view of `ExpertEval` request (`op = 27`).
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertEvalReqRef<'a> {
    pub plan_epoch: u64,
    pub layer_id: u32,
    pub n_embd: u32,
    pub n_active_tokens: u16,
    pub dtype: WireDType,
    pub eval_flags: u8,
    pub pairs: Vec<ExpertEvalPair>,
    pub weights: Vec<f32>,
    pub x_rows: &'a [u8],
}

/// Decode a unified weighted-reduce `ExpertEval` request (`op = 27`) into caller-owned reusable
/// `pairs_out` and `weights_out` buffers with zero per-frame allocations.
pub fn decode_expert_eval_req_into<'a>(
    buf: &'a [u8],
    frame_flags: u32,
    pairs_out: &mut Vec<ExpertEvalPair>,
    weights_out: &mut Vec<f32>,
) -> anyhow::Result<(ExpertEvalReqHeader, &'a [u8])> {
    let flag_dtype = WireDType::from_flags_non_none(frame_flags)?;
    ensure!(buf.len() >= ExpertEvalReq::FIXED_BYTES, "ExpertEvalReq too short");
    let mut off = 0usize;
    let plan_epoch = read_u64_le(buf, &mut off)?;
    let layer_id = read_u32_le(buf, &mut off)?;
    let n_embd = read_u32_le(buf, &mut off)?;
    let n_active_tokens = read_u16_le(buf, &mut off)?;
    let n_pairs = read_u16_le(buf, &mut off)?;
    let dtype = WireDType::from_u8(read_u8(buf, &mut off)?)?;
    let eval_flags = read_u8(buf, &mut off)?;
    let pad = read_u16_le(buf, &mut off)?;

    ensure!(
        dtype == flag_dtype,
        "ExpertEvalReq dtype {:?} != frame flags dtype {:?}",
        dtype,
        flag_dtype
    );
    ensure_eval_flags_zero(eval_flags, "ExpertEvalReq")?;
    ensure!(pad == 0, "ExpertEvalReq _pad must be 0, got 0x{pad:04x}");
    ensure!(
        n_embd > 0 && n_embd <= MAX_EXPERT_N_EMBD,
        "ExpertEvalReq invalid n_embd {n_embd}"
    );
    ensure!(
        (1..=MAX_EXPERT_EVAL_ACTIVE_TOKENS).contains(&n_active_tokens),
        "ExpertEvalReq n_active_tokens {n_active_tokens} out of range 1..={MAX_EXPERT_EVAL_ACTIVE_TOKENS}"
    );
    ensure!(
        (1..=MAX_EXPERT_EVAL_PAIRS).contains(&n_pairs),
        "ExpertEvalReq n_pairs {n_pairs} out of range 1..={MAX_EXPERT_EVAL_PAIRS}"
    );

    let pairs_and_weights_bytes = (n_pairs as usize) * (ExpertEvalPair::BYTES + 4);
    let x_offset = align_up_64(ExpertEvalReq::FIXED_BYTES + pairs_and_weights_bytes);
    let x_bytes = dtype.encoded_matrix_bytes(n_active_tokens as usize, n_embd as usize)?;
    let expected_len = x_offset
        .checked_add(x_bytes)
        .context("ExpertEvalReq total len overflow")?;
    ensure!(
        buf.len() == expected_len,
        "ExpertEvalReq length {} != expected {expected_len}",
        buf.len()
    );

    pairs_out.clear();
    pairs_out.reserve(n_pairs as usize);
    for _ in 0..n_pairs {
        let active_tok_idx = read_u16_le(buf, &mut off)?;
        let expert_id = read_u16_le(buf, &mut off)?;
        ensure!(
            active_tok_idx < n_active_tokens,
            "ExpertEvalReq active_tok_idx {active_tok_idx} >= n_active_tokens {n_active_tokens}"
        );
        pairs_out.push(ExpertEvalPair {
            active_tok_idx,
            expert_id,
        });
    }
    weights_out.clear();
    weights_out.reserve(n_pairs as usize);
    for idx in 0..n_pairs {
        let w = read_f32_le(buf, &mut off)?;
        ensure!(w.is_finite(), "ExpertEvalReq non-finite weight at index {idx}");
        weights_out.push(w);
    }
    verify_zero_pad_64(buf, &mut off)?;
    debug_assert_eq!(off, x_offset);
    let x_rows = read_bytes(buf, &mut off, x_bytes, "ExpertEvalReq x_rows")?;
    debug_assert_eq!(off, buf.len());

    Ok((
        ExpertEvalReqHeader {
            plan_epoch,
            layer_id,
            n_embd,
            n_active_tokens,
            n_pairs,
            dtype,
            eval_flags,
        },
        x_rows,
    ))
}

impl<'a> ExpertEvalReqRef<'a> {
    pub fn decode(buf: &'a [u8], frame_flags: u32) -> anyhow::Result<Self> {
        let mut pairs = Vec::new();
        let mut weights = Vec::new();
        let (hdr, x_rows) =
            decode_expert_eval_req_into(buf, frame_flags, &mut pairs, &mut weights)?;
        Ok(Self {
            plan_epoch: hdr.plan_epoch,
            layer_id: hdr.layer_id,
            n_embd: hdr.n_embd,
            n_active_tokens: hdr.n_active_tokens,
            dtype: hdr.dtype,
            eval_flags: hdr.eval_flags,
            pairs,
            weights,
            x_rows,
        })
    }
}

/// Append a unified weighted-reduce `ExpertEval` request (`op = 27`) directly onto `out`
/// (suitable for `AuthenticatedChannel::send_frame_with`), encoding `x_f32` in-place after
/// 64-byte zero padding relative to payload start with zero intermediate buffers.
#[allow(clippy::too_many_arguments)]
pub fn encode_expert_eval_req_f32_append(
    plan_epoch: u64,
    layer_id: u32,
    n_embd: u32,
    n_active_tokens: u16,
    dtype: WireDType,
    pairs: &[ExpertEvalPair],
    weights: &[f32],
    x_f32: &[f32],
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let n_pairs = validate_eval_req_inputs(n_embd, n_active_tokens, dtype, 0, pairs, weights)?;
    let expected_x = dtype.encoded_matrix_bytes(n_active_tokens as usize, n_embd as usize)?;
    let x_offset =
        align_up_64(ExpertEvalReq::FIXED_BYTES + pairs.len() * (ExpertEvalPair::BYTES + 4));
    let payload_total = x_offset
        .checked_add(expected_x)
        .context("ExpertEvalReq total len overflow")?;

    let payload_start = out.len();
    out.reserve(payload_total.saturating_add(crate::frame::MAC_BYTES));
    write_eval_req_prefix(
        plan_epoch,
        layer_id,
        n_embd,
        n_active_tokens,
        n_pairs,
        dtype,
        pairs,
        weights,
        out,
    );
    pad_payload_to_64(out, payload_start);
    debug_assert_eq!(out.len() - payload_start, x_offset);
    if let Err(err) = encode_rows_append(
        dtype,
        x_f32,
        n_active_tokens as usize,
        n_embd as usize,
        out,
    ) {
        out.truncate(payload_start);
        return Err(err);
    }
    debug_assert_eq!(out.len() - payload_start, payload_total);
    Ok(())
}

/// Encode a unified weighted-reduce `ExpertEval` request (`op = 27`) into `out`
/// (64-byte zero-padded before `x_rows`).
#[allow(clippy::too_many_arguments)]
pub fn encode_expert_eval_req_into(
    plan_epoch: u64,
    layer_id: u32,
    n_embd: u32,
    n_active_tokens: u16,
    dtype: WireDType,
    pairs: &[ExpertEvalPair],
    weights: &[f32],
    x_rows: &[u8],
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    let n_pairs = validate_eval_req_inputs(n_embd, n_active_tokens, dtype, 0, pairs, weights)?;
    let expected_x = dtype.encoded_matrix_bytes(n_active_tokens as usize, n_embd as usize)?;
    ensure!(
        x_rows.len() == expected_x,
        "ExpertEvalReq x_rows bytes {} != expected {expected_x}",
        x_rows.len()
    );

    let x_offset =
        align_up_64(ExpertEvalReq::FIXED_BYTES + pairs.len() * (ExpertEvalPair::BYTES + 4));
    let total = x_offset
        .checked_add(x_rows.len())
        .context("ExpertEvalReq total len overflow")?;
    out.clear();
    out.reserve(total);
    write_eval_req_prefix(
        plan_epoch,
        layer_id,
        n_embd,
        n_active_tokens,
        n_pairs,
        dtype,
        pairs,
        weights,
        out,
    );
    pad_to_64(out);
    debug_assert_eq!(out.len(), x_offset);
    out.extend_from_slice(x_rows);
    debug_assert_eq!(out.len(), total);
    Ok(())
}

/// Owned `ExpertEval` request (`op = 27`).
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertEvalReq {
    pub plan_epoch: u64,
    pub layer_id: u32,
    pub n_embd: u32,
    pub n_active_tokens: u16,
    pub dtype: WireDType,
    pub eval_flags: u8,
    pub pairs: Vec<ExpertEvalPair>,
    pub weights: Vec<f32>,
    pub x_rows: Vec<u8>,
}

impl ExpertEvalReq {
    pub const FIXED_BYTES: usize = 24;

    pub fn max_payload_bytes(dtype: WireDType) -> anyhow::Result<usize> {
        let prefix = align_up_64(
            Self::FIXED_BYTES + (MAX_EXPERT_EVAL_PAIRS as usize) * (ExpertEvalPair::BYTES + 4),
        );
        let x_max = dtype.encoded_matrix_bytes(
            MAX_EXPERT_EVAL_ACTIVE_TOKENS as usize,
            MAX_EXPERT_N_EMBD as usize,
        )?;
        prefix
            .checked_add(x_max)
            .context("ExpertEvalReq max bound overflow")
    }

    pub const fn wire_flags(&self) -> u32 {
        self.dtype.flag_bits()
    }

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        ensure_eval_flags_zero(self.eval_flags, "ExpertEvalReq")?;
        let mut out = Vec::new();
        encode_expert_eval_req_into(
            self.plan_epoch,
            self.layer_id,
            self.n_embd,
            self.n_active_tokens,
            self.dtype,
            &self.pairs,
            &self.weights,
            &self.x_rows,
            &mut out,
        )?;
        Ok(out)
    }

    pub fn decode(buf: &[u8], frame_flags: u32) -> anyhow::Result<Self> {
        let view = ExpertEvalReqRef::decode(buf, frame_flags)?;
        Ok(Self {
            plan_epoch: view.plan_epoch,
            layer_id: view.layer_id,
            n_embd: view.n_embd,
            n_active_tokens: view.n_active_tokens,
            dtype: view.dtype,
            eval_flags: view.eval_flags,
            pairs: view.pairs,
            weights: view.weights,
            x_rows: view.x_rows.to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::codec::{WireDType, align_up_64, decode_rows, encode_rows};
    use crate::frame::{AuthenticatedChannel, FrameBounds, WireOp, authorize_request_role};
    use crate::handshake::{EdgeKind, PeerCredentialPolicy, ReplayGuard, SecurityProfile, StageRole};
    use crate::header::CAP_EXPERT_FABRIC;
    use std::net::{TcpListener, TcpStream};
    use std::thread;

    #[test]
    fn expert_hello_assign_load_eval_roundtrip_all_dtypes_and_zero_pad() {
        let h_req = ExpertHelloReq::new();
        let h_req_bytes = h_req.encode().unwrap();
        assert_eq!(h_req_bytes.len(), 8);
        assert_eq!(ExpertHelloReq::decode(&h_req_bytes).unwrap(), h_req);

        let h_rsp = ExpertHelloRsp {
            server_version: 1,
            cpu_threads: 8,
            max_ram_bytes: 24 * 1024 * 1024 * 1024,
            capabilities: CAP_EXPERT_FABRIC,
            max_batch_tokens: 16,
            format_ids: vec![6, 8, 12, 23, 0x0001_0001],
            reserved: 0,
        };
        let h_rsp_bytes = h_rsp.encode().unwrap();
        assert_eq!(h_rsp_bytes.len(), 32 + 5 * 4);
        assert_eq!(ExpertHelloRsp::decode(&h_rsp_bytes).unwrap(), h_rsp);

        // Reject duplicate format_ids, > 256 formats, and max_batch_tokens == 0.
        let mut dup_rsp = h_rsp.clone();
        dup_rsp.format_ids.push(8);
        assert!(dup_rsp.encode().is_err());

        let mut too_many = h_rsp.clone();
        too_many.format_ids = (0..=MAX_EXPERT_HELLO_FORMATS as u32).collect();
        assert!(too_many.encode().is_err());

        let mut zero_batch = h_rsp.clone();
        zero_batch.max_batch_tokens = 0;
        assert!(zero_batch.encode().is_err());

        let assign_reset = ExpertAssignReq {
            plan_epoch: 7,
            n_layers: 2,
            n_experts: 16,
            n_embd: 2560,
            ff_dim: 640,
            flags: ASSIGN_FLAG_RESET,
            model_hash: None,
            layer_specs: vec![
                ExpertLayerSpec {
                    gate_format_id: 23,
                    up_format_id: 23,
                    down_format_id: 12,
                    flags: EXPERT_ACT_SWIGLU,
                },
                ExpertLayerSpec {
                    gate_format_id: 8,
                    up_format_id: 8,
                    down_format_id: 8,
                    flags: EXPERT_ACT_GEGLU,
                },
            ],
            assignments: vec![
                ExpertIdPair { layer_id: 0, expert_id: 3 },
                ExpertIdPair { layer_id: 1, expert_id: 15 },
            ],
        };
        let assign_bytes = assign_reset.encode().unwrap();
        assert_eq!(ExpertAssignReq::decode(&assign_bytes).unwrap(), assign_reset);

        let load_req = ExpertLoadReq {
            plan_epoch: 7,
            flags: EXPERT_LOAD_FLAG_FINAL,
            items: vec![
                ExpertLoadItem {
                    layer_id: 0,
                    expert_id: 3,
                    gate_bytes: vec![1, 2, 3, 4],
                    up_bytes: vec![5, 6],
                    down_bytes: vec![7, 8, 9],
                    extra_bytes: Vec::new(),
                },
                ExpertLoadItem {
                    layer_id: 1,
                    expert_id: 15,
                    gate_bytes: vec![10],
                    up_bytes: vec![11],
                    down_bytes: vec![12],
                    extra_bytes: vec![0xDE, 0xAD, 0xBE, 0xEF],
                },
            ],
        };
        let load_bytes = load_req.encode().unwrap();
        assert_eq!(load_bytes.len(), 16 + 20 + 9 + 20 + 7);
        assert_eq!(ExpertLoadReq::decode(&load_bytes).unwrap(), load_req);

        let load_rsp = ExpertLoadRsp {
            plan_epoch: 7,
            loaded_items: 2,
            total_loaded: 2,
            loaded_bytes: 16,
        };
        assert_eq!(ExpertLoadRsp::decode(&load_rsp.encode()).unwrap(), load_rsp);

        let pairs = vec![
            ExpertEvalPair { active_tok_idx: 0, expert_id: 3 },
            ExpertEvalPair { active_tok_idx: 1, expert_id: 15 },
            ExpertEvalPair { active_tok_idx: 1, expert_id: 3 },
        ];
        let weights = vec![0.6f32, 0.25, 0.15];
        let n_embd = 64u32;
        let x_f32: Vec<f32> = (0..(2 * n_embd as usize))
            .map(|i| (i as f32 - 32.0) * 0.0625)
            .collect();
        let out_f32: Vec<f32> = (0..(2 * n_embd as usize))
            .map(|i| (i as f32) * 0.125)
            .collect();

        for dtype in [WireDType::F32, WireDType::Bf16, WireDType::F16, WireDType::Q8_0] {
            let mut x_enc = Vec::new();
            encode_rows(dtype, &x_f32, 2, n_embd as usize, &mut x_enc).unwrap();
            let req = ExpertEvalReq {
                plan_epoch: 7,
                layer_id: 1,
                n_embd,
                n_active_tokens: 2,
                dtype,
                eval_flags: 0,
                pairs: pairs.clone(),
                weights: weights.clone(),
                x_rows: x_enc.clone(),
            };
            let req_bytes = req.encode().unwrap();
            let x_off = align_up_64(24 + pairs.len() * 8);
            assert_eq!(x_off % 64, 0);
            assert_eq!(&req_bytes[24 + pairs.len() * 8..x_off], &vec![0u8; x_off - (24 + pairs.len() * 8)]);
            assert_eq!(ExpertEvalReq::decode(&req_bytes, req.wire_flags()).unwrap(), req);

            let mut appended = vec![0xAAu8; 7];
            encode_expert_eval_req_f32_append(
                7, 1, n_embd, 2, dtype, &pairs, &weights, &x_f32, &mut appended,
            )
            .unwrap();
            assert_eq!(&appended[7..], req_bytes.as_slice());

            let mut out_enc = Vec::new();
            encode_rows(dtype, &out_f32, 2, n_embd as usize, &mut out_enc).unwrap();
            let rsp = ExpertEvalRsp {
                plan_epoch: 7,
                layer_id: 1,
                n_embd,
                n_out_rows: 2,
                dtype,
                eval_flags: 0,
                compute_us: 432,
                out_rows: out_enc,
            };
            let rsp_bytes = rsp.encode().unwrap();
            assert_eq!(&rsp_bytes[24..64], &[0u8; 40]);
            assert_eq!(ExpertEvalRsp::decode(&rsp_bytes, rsp.wire_flags()).unwrap(), rsp);

            let mut rsp_appended = vec![0x55u8; 3];
            encode_expert_eval_rsp_f32_append(
                7, 1, n_embd, 2, dtype, 432, &out_f32, &mut rsp_appended,
            )
            .unwrap();
            assert_eq!(&rsp_appended[3..], rsp_bytes.as_slice());

            let mut dec = vec![0.0f32; 2 * n_embd as usize];
            decode_rows(dtype, &rsp.out_rows, 2, n_embd as usize, &mut dec).unwrap();
            assert!((dec[0] - out_f32[0]).abs() < 0.05);
        }
    }

    #[test]
    fn rejects_nonzero_eval_flags_nonfinite_weights_and_corrupt_padding() {
        let mut x_enc = Vec::new();
        encode_rows(WireDType::F32, &[1.0f32; 32], 1, 32, &mut x_enc).unwrap();
        let base_req = ExpertEvalReq {
            plan_epoch: 1,
            layer_id: 0,
            n_embd: 32,
            n_active_tokens: 1,
            dtype: WireDType::F32,
            eval_flags: 0,
            pairs: vec![ExpertEvalPair { active_tok_idx: 0, expert_id: 0 }],
            weights: vec![1.0],
            x_rows: x_enc.clone(),
        };

        // Non-zero eval_flags rejected on encode and decode (including old 0x01 bit).
        for bad_flag in [0x01u8, 0x02, 0x80, 0xFF] {
            let mut r = base_req.clone();
            r.eval_flags = bad_flag;
            assert!(r.encode().is_err());

            let mut raw = base_req.encode().unwrap();
            raw[21] = bad_flag;
            assert!(ExpertEvalReq::decode(&raw, WireDType::F32.flag_bits()).is_err());
        }

        // Non-finite weights rejected on encode and decode.
        for bad_w in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut r = base_req.clone();
            r.weights = vec![bad_w];
            assert!(r.encode().is_err());

            let mut raw = base_req.encode().unwrap();
            raw[28..32].copy_from_slice(&bad_w.to_le_bytes());
            assert!(ExpertEvalReq::decode(&raw, WireDType::F32.flag_bits()).is_err());
        }

        // Non-zero 64B padding rejected.
        let mut bad_pad = base_req.encode().unwrap();
        bad_pad[32] = 0xFF;
        assert!(ExpertEvalReq::decode(&bad_pad, WireDType::F32.flag_bits()).is_err());

        // Response non-zero eval_flags and non-zero padding rejected.
        let base_rsp = ExpertEvalRsp {
            plan_epoch: 1,
            layer_id: 0,
            n_embd: 32,
            n_out_rows: 1,
            dtype: WireDType::F32,
            eval_flags: 0,
            compute_us: 10,
            out_rows: x_enc,
        };
        let mut bad_rsp = base_rsp.clone();
        bad_rsp.eval_flags = 1;
        assert!(bad_rsp.encode().is_err());
        let mut raw_rsp = base_rsp.encode().unwrap();
        raw_rsp[19] = 1;
        assert!(ExpertEvalRsp::decode(&raw_rsp, WireDType::F32.flag_bits()).is_err());
        let mut raw_rsp_pad = base_rsp.encode().unwrap();
        raw_rsp_pad[40] = 1;
        assert!(ExpertEvalRsp::decode(&raw_rsp_pad, WireDType::F32.flag_bits()).is_err());
    }

    #[test]
    fn authorize_request_role_allows_all_four_roles_for_expert_ops() {
        for role in [
            StageRole::Host,
            StageRole::Head,
            StageRole::Stage,
            StageRole::Tail,
        ] {
            for op in [
                WireOp::ExpertHello,
                WireOp::ExpertAssign,
                WireOp::ExpertLoad,
                WireOp::ExpertEval,
            ] {
                authorize_request_role(role, op).unwrap();
            }
        }
        assert!(authorize_request_role(StageRole::Tail, WireOp::ResetSession).is_err());
    }

    #[test]
    fn authenticated_channel_eval_loopback_with_tail_initiator() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let secret = b"expert-eval-weighted-loopback-32".to_vec();
        let bounds = FrameBounds::expert_worker();

        let srv_secret = secret.clone();
        let srv = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let mut guard = ReplayGuard::default();
            let policy = PeerCredentialPolicy {
                expected_responder_id: "accord-expert-worker".to_owned(),
                expected_responder_role: StageRole::Stage,
                expected_edge_kind: EdgeKind::HostToWorker,
                allowed_initiator_id: None,
                allowed_initiator_roles: vec![
                    StageRole::Host,
                    StageRole::Head,
                    StageRole::Stage,
                    StageRole::Tail,
                ],
                min_security_profile: SecurityProfile::TrustedBus,
            };
            let mut ch = AuthenticatedChannel::accept_responder(
                sock,
                &srv_secret,
                &policy,
                bounds,
                &mut guard,
            )
            .unwrap();
            let (fh, payload) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(fh.op, WireOp::ExpertEval);
            let mut pairs = Vec::new();
            let mut weights = Vec::new();
            let (hdr, x_rows) =
                decode_expert_eval_req_into(payload, fh.flags, &mut pairs, &mut weights).unwrap();
            let x_owned = x_rows.to_vec();
            assert_eq!(hdr.eval_flags, 0);
            assert_eq!(pairs.len(), 2);
            assert_eq!(weights, vec![0.25, 0.75]);
            let mut rsp_buf = Vec::new();
            encode_expert_eval_rsp_into(
                hdr.plan_epoch,
                hdr.layer_id,
                hdr.n_embd,
                hdr.n_active_tokens,
                hdr.dtype,
                12,
                &x_owned,
                &mut rsp_buf,
            )
            .unwrap();
            ch.send_frame(WireOp::ExpertEval, hdr.dtype.flag_bits(), &rsp_buf)
                .unwrap();
        });

        let sock = TcpStream::connect(addr).unwrap();
        let mut cli = AuthenticatedChannel::connect_initiator(
            sock,
            &secret,
            EdgeKind::HostToWorker,
            StageRole::Tail,
            StageRole::Stage,
            "tail-client",
            "accord-expert-worker",
            bounds,
        )
        .unwrap();
        let pairs = [
            ExpertEvalPair { active_tok_idx: 0, expert_id: 1 },
            ExpertEvalPair { active_tok_idx: 0, expert_id: 2 },
        ];
        let weights = [0.25f32, 0.75f32];
        let x_f32 = [2.0f32; 32];
        cli.send_frame_with(WireOp::ExpertEval, WireDType::Q8_0.flag_bits(), |dst| {
            encode_expert_eval_req_f32_append(
                1, 0, 32, 1, WireDType::Q8_0, &pairs, &weights, &x_f32, dst,
            )
        })
        .unwrap();
        let (rh, rp) = cli.recv_frame().unwrap().unwrap();
        let rsp = ExpertEvalRspRef::decode(rp, rh.flags).unwrap();
        assert_eq!(rsp.n_out_rows, 1);
        assert_eq!(rsp.eval_flags, 0);
        drop(cli);
        srv.join().unwrap();
    }
}
