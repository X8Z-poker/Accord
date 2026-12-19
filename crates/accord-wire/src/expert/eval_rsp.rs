//! `ExpertEval` (`op = 27`) response codecs (`ExpertEvalRsp`, `ExpertEvalRspRef`, and zero-copy
//! `f32` append encoder) with 64-byte-aligned output rows.
//!
//! Input: encoded `out_rows` bytes or decoded `f32` matrices (`[n_active_tokens, n_embd]`).
//! Output: 64-byte-aligned zero-padded wire response payloads and validated structs.
//! Invariants: `out_rows` always starts at offset 64 with zeroed padding, `eval_flags == 0`,
//! and `1 <= n_out_rows <= MAX_EXPERT_EVAL_ACTIVE_TOKENS`.

use super::{MAX_EXPERT_EVAL_ACTIVE_TOKENS, MAX_EXPERT_N_EMBD};
use super::eval::ensure_eval_flags_zero;
use crate::codec::{
    WireDType, align_up_64, encode_rows_append, pad_payload_to_64, pad_to_64, verify_zero_pad_64,
};
use crate::cursor::{read_bytes, read_u8, read_u16_le, read_u32_le, read_u64_le};
use anyhow::{Context, ensure};

fn validate_eval_rsp_inputs(
    n_embd: u32,
    n_out_rows: u16,
    dtype: WireDType,
    eval_flags: u8,
) -> anyhow::Result<()> {
    ensure!(dtype != WireDType::None, "ExpertEvalRsp requires numeric WireDType");
    ensure_eval_flags_zero(eval_flags, "ExpertEvalRsp")?;
    ensure!(
        n_embd > 0 && n_embd <= MAX_EXPERT_N_EMBD,
        "ExpertEvalRsp invalid n_embd {n_embd}"
    );
    ensure!(
        (1..=MAX_EXPERT_EVAL_ACTIVE_TOKENS).contains(&n_out_rows),
        "ExpertEvalRsp n_out_rows {n_out_rows} out of range 1..={MAX_EXPERT_EVAL_ACTIVE_TOKENS}"
    );
    Ok(())
}

fn write_eval_rsp_header(
    plan_epoch: u64,
    layer_id: u32,
    n_embd: u32,
    n_out_rows: u16,
    dtype: WireDType,
    compute_us: u32,
    out: &mut Vec<u8>,
) {
    out.extend_from_slice(&plan_epoch.to_le_bytes());
    out.extend_from_slice(&layer_id.to_le_bytes());
    out.extend_from_slice(&n_embd.to_le_bytes());
    out.extend_from_slice(&n_out_rows.to_le_bytes());
    out.push(dtype.as_u8());
    out.push(0u8);
    out.extend_from_slice(&compute_us.to_le_bytes());
}

/// Borrowed zero-copy view of `ExpertEval` response (`op = 27`, `n_out_rows == n_active_tokens`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertEvalRspRef<'a> {
    pub plan_epoch: u64,
    pub layer_id: u32,
    pub n_embd: u32,
    pub n_out_rows: u16,
    pub dtype: WireDType,
    pub eval_flags: u8,
    pub compute_us: u32,
    pub out_rows: &'a [u8],
}

impl<'a> ExpertEvalRspRef<'a> {
    pub fn decode(buf: &'a [u8], frame_flags: u32) -> anyhow::Result<Self> {
        let flag_dtype = WireDType::from_flags_non_none(frame_flags)?;
        ensure!(buf.len() >= ExpertEvalRsp::OUT_OFFSET, "ExpertEvalRsp too short");
        let mut off = 0usize;
        let plan_epoch = read_u64_le(buf, &mut off)?;
        let layer_id = read_u32_le(buf, &mut off)?;
        let n_embd = read_u32_le(buf, &mut off)?;
        let n_out_rows = read_u16_le(buf, &mut off)?;
        let dtype = WireDType::from_u8(read_u8(buf, &mut off)?)?;
        let eval_flags = read_u8(buf, &mut off)?;
        let compute_us = read_u32_le(buf, &mut off)?;

        ensure!(
            dtype == flag_dtype,
            "ExpertEvalRsp dtype {:?} != frame flags dtype {:?}",
            dtype,
            flag_dtype
        );
        validate_eval_rsp_inputs(n_embd, n_out_rows, dtype, eval_flags)?;
        verify_zero_pad_64(buf, &mut off)?;
        debug_assert_eq!(off, ExpertEvalRsp::OUT_OFFSET);
        let out_bytes = dtype.encoded_matrix_bytes(n_out_rows as usize, n_embd as usize)?;
        let expected_len = ExpertEvalRsp::OUT_OFFSET
            .checked_add(out_bytes)
            .context("ExpertEvalRsp total len overflow")?;
        ensure!(
            buf.len() == expected_len,
            "ExpertEvalRsp length {} != expected {expected_len}",
            buf.len()
        );
        let out_rows = read_bytes(buf, &mut off, out_bytes, "ExpertEvalRsp out_rows")?;
        debug_assert_eq!(off, buf.len());

        Ok(Self {
            plan_epoch,
            layer_id,
            n_embd,
            n_out_rows,
            dtype,
            eval_flags,
            compute_us,
            out_rows,
        })
    }
}

/// Encode an `ExpertEval` response into `out` (`out_rows` always starts at offset 64).
#[allow(clippy::too_many_arguments)]
pub fn encode_expert_eval_rsp_into(
    plan_epoch: u64,
    layer_id: u32,
    n_embd: u32,
    n_out_rows: u16,
    dtype: WireDType,
    compute_us: u32,
    out_rows: &[u8],
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    validate_eval_rsp_inputs(n_embd, n_out_rows, dtype, 0)?;
    let expected_out = dtype.encoded_matrix_bytes(n_out_rows as usize, n_embd as usize)?;
    ensure!(
        out_rows.len() == expected_out,
        "ExpertEvalRsp out_rows bytes {} != expected {expected_out}",
        out_rows.len()
    );
    let total = ExpertEvalRsp::OUT_OFFSET
        .checked_add(out_rows.len())
        .context("ExpertEvalRsp total len overflow")?;
    out.clear();
    out.reserve(total);
    write_eval_rsp_header(plan_epoch, layer_id, n_embd, n_out_rows, dtype, compute_us, out);
    pad_to_64(out);
    debug_assert_eq!(out.len(), ExpertEvalRsp::OUT_OFFSET);
    out.extend_from_slice(out_rows);
    debug_assert_eq!(out.len(), total);
    Ok(())
}

/// Append an `ExpertEval` response (`op = 27`) directly onto `out` (suitable for
/// `AuthenticatedChannel::send_frame_with`), encoding `out_f32` in-place at payload offset 64.
#[allow(clippy::too_many_arguments)]
pub fn encode_expert_eval_rsp_f32_append(
    plan_epoch: u64,
    layer_id: u32,
    n_embd: u32,
    n_out_rows: u16,
    dtype: WireDType,
    compute_us: u32,
    out_f32: &[f32],
    out: &mut Vec<u8>,
) -> anyhow::Result<()> {
    validate_eval_rsp_inputs(n_embd, n_out_rows, dtype, 0)?;
    let expected_out = dtype.encoded_matrix_bytes(n_out_rows as usize, n_embd as usize)?;
    let payload_total = ExpertEvalRsp::OUT_OFFSET
        .checked_add(expected_out)
        .context("ExpertEvalRsp total len overflow")?;

    let payload_start = out.len();
    out.reserve(payload_total.saturating_add(crate::frame::MAC_BYTES));
    write_eval_rsp_header(plan_epoch, layer_id, n_embd, n_out_rows, dtype, compute_us, out);
    pad_payload_to_64(out, payload_start);
    debug_assert_eq!(out.len() - payload_start, ExpertEvalRsp::OUT_OFFSET);
    if let Err(err) =
        encode_rows_append(dtype, out_f32, n_out_rows as usize, n_embd as usize, out)
    {
        out.truncate(payload_start);
        return Err(err);
    }
    debug_assert_eq!(out.len() - payload_start, payload_total);
    Ok(())
}

/// Owned `ExpertEval` response (`op = 27`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertEvalRsp {
    pub plan_epoch: u64,
    pub layer_id: u32,
    pub n_embd: u32,
    pub n_out_rows: u16,
    pub dtype: WireDType,
    pub eval_flags: u8,
    pub compute_us: u32,
    pub out_rows: Vec<u8>,
}

impl ExpertEvalRsp {
    pub const FIXED_BYTES: usize = 24;
    pub const OUT_OFFSET: usize = align_up_64(Self::FIXED_BYTES);

    pub fn max_payload_bytes(dtype: WireDType) -> anyhow::Result<usize> {
        let out_max = dtype.encoded_matrix_bytes(
            MAX_EXPERT_EVAL_ACTIVE_TOKENS as usize,
            MAX_EXPERT_N_EMBD as usize,
        )?;
        Self::OUT_OFFSET
            .checked_add(out_max)
            .context("ExpertEvalRsp max bound overflow")
    }

    pub const fn wire_flags(&self) -> u32 {
        self.dtype.flag_bits()
    }

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        ensure_eval_flags_zero(self.eval_flags, "ExpertEvalRsp")?;
        let mut out = Vec::new();
        encode_expert_eval_rsp_into(
            self.plan_epoch,
            self.layer_id,
            self.n_embd,
            self.n_out_rows,
            self.dtype,
            self.compute_us,
            &self.out_rows,
            &mut out,
        )?;
        Ok(out)
    }

    pub fn decode(buf: &[u8], frame_flags: u32) -> anyhow::Result<Self> {
        let view = ExpertEvalRspRef::decode(buf, frame_flags)?;
        Ok(Self {
            plan_epoch: view.plan_epoch,
            layer_id: view.layer_id,
            n_embd: view.n_embd,
            n_out_rows: view.n_out_rows,
            dtype: view.dtype,
            eval_flags: view.eval_flags,
            compute_us: view.compute_us,
            out_rows: view.out_rows.to_vec(),
        })
    }
}
