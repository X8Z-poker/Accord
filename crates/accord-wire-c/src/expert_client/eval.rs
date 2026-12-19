//! Asynchronous weighted-reduce `ExpertEval` C-ABI entry points
//! (`acrd_expert_client_eval_begin` and `acrd_expert_client_eval_finish`).
//!
//! Role: validates stamped `AcrdExpertEvalReq` and finite `weights_f32`, encodes the wire frame
//! directly from caller `x_f32` into a reusable header-prefixed buffer (eliminating intermediate
//! `f32` mailbox copies), hands the buffer to the I/O thread with minimal lock hold and
//! unlocked `notify_one()`, and decodes `[expected_active_tokens, n_embd]` directly into `out_f32`.
//! Input: live `AcrdExpertClient`, stamped `AcrdExpertEvalReq`, output buffer, telemetry pointers.
//! Output: `0` ok, `-1` validation/wire/worker error, `-3` transport error, `-2` panic.
//! Invariants: zero dangling pointers after `eval_begin`; `in_flight` always cleared on `eval_finish`.

use super::worker::{IoCmd, IoResult};
use super::{
    AcrdExpertClient, MAX_F32_SLICE_ELEMS, check_mailbox_alive, client_mut, finish_client_result,
    io_err_to_anyhow, transport_err,
};
use crate::ffi_expert::{AcrdExpertEvalReq, clear_c_err};
use crate::ffi_types::read_extensible_struct;
use accord_wire::{
    ExpertEvalPair, HEADER_BYTES, MAX_EXPERT_EVAL_ACTIVE_TOKENS, MAX_EXPERT_EVAL_PAIRS,
    MAX_EXPERT_N_EMBD, WireDType, decode_rows, encode_expert_eval_req_f32_append,
};
use anyhow::{Context, ensure};
use std::ffi::c_char;
use std::panic::AssertUnwindSafe;
use std::time::Instant;

/// Begin an asynchronous unified weighted-reduce `ExpertEval` (`op = 27`).
///
/// # Safety
/// Caller must pass valid pointers to live `client`, stamped `req` with readable arrays, and
/// optional `(err_buf, err_cap)`.
// SAFETY: Exported C-ABI symbol name `acrd_expert_client_eval_begin` matches `include/accord_wire.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn acrd_expert_client_eval_begin(
    client: *mut AcrdExpertClient,
    req_ptr: *const AcrdExpertEvalReq,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
        unsafe { clear_c_err(err_buf, err_cap) };
        let run = || -> anyhow::Result<()> {
            // SAFETY: Caller guarantees exclusive access to a live `AcrdExpertClient`.
            let cli = unsafe { client_mut(client)? };
            ensure!(!cli.in_flight, "ExpertEval already in flight (call eval_finish first)");
            // SAFETY: `read_extensible_struct` validates null, alignment, version, and size.
            let req = unsafe {
                read_extensible_struct(
                    req_ptr,
                    AcrdExpertEvalReq::V4_BASE_SIZE,
                    "acrd_expert_eval_req_t",
                )?
            };
            ensure!(
                req.eval_flags == 0,
                "acrd_expert_eval_req_t.eval_flags must be 0, got 0x{:02x}",
                req.eval_flags
            );
            ensure!(
                req.reserved0 == 0,
                "acrd_expert_eval_req_t.reserved0 must be 0, got {}",
                req.reserved0
            );
            let dtype = if req.wire_dtype == 0 {
                cli.wire_dtype
            } else {
                let dt = WireDType::from_u8(req.wire_dtype)?;
                ensure!(
                    dt != WireDType::None,
                    "wire_dtype must be numeric (F32=1, BF16=2, F16=3, Q8_0=4)"
                );
                dt
            };
            ensure!(
                req.n_embd > 0 && req.n_embd <= MAX_EXPERT_N_EMBD,
                "invalid n_embd {}",
                req.n_embd
            );
            if dtype == WireDType::Q8_0 {
                ensure!(
                    req.n_embd % 32 == 0,
                    "Q8_0 wire dtype requires n_embd % 32 == 0, got {}",
                    req.n_embd
                );
            }
            ensure!(
                (1..=MAX_EXPERT_EVAL_ACTIVE_TOKENS).contains(&req.n_active_tokens),
                "n_active_tokens {} out of range 1..={MAX_EXPERT_EVAL_ACTIVE_TOKENS}",
                req.n_active_tokens
            );
            ensure!(
                (1..=MAX_EXPERT_EVAL_PAIRS).contains(&req.n_pairs),
                "n_pairs {} out of range 1..={MAX_EXPERT_EVAL_PAIRS}",
                req.n_pairs
            );
            ensure!(!req.pairs.is_null() && req.pairs.is_aligned(), "pairs pointer is null or unaligned");
            ensure!(
                !req.weights_f32.is_null() && req.weights_f32.is_aligned(),
                "weights_f32 pointer is null or unaligned"
            );
            ensure!(!req.x_f32.is_null() && req.x_f32.is_aligned(), "x_f32 pointer is null or unaligned");

            let n_embd_usize = req.n_embd as usize;
            let active_elems = (req.n_active_tokens as usize)
                .checked_mul(n_embd_usize)
                .context("active x_f32 element count overflow")?;
            ensure!(active_elems <= MAX_F32_SLICE_ELEMS, "x_f32 slice exceeds isize::MAX");

            // SAFETY: All pointers verified non-null, aligned, and bounds-checked above.
            let raw_pairs = unsafe { std::slice::from_raw_parts(req.pairs, req.n_pairs as usize) };
            let raw_weights =
                unsafe { std::slice::from_raw_parts(req.weights_f32, req.n_pairs as usize) };
            let x_slice = unsafe { std::slice::from_raw_parts(req.x_f32, active_elems) };

            cli.eval_pairs_scratch.clear();
            cli.eval_pairs_scratch.reserve(raw_pairs.len());
            for (idx, p) in raw_pairs.iter().enumerate() {
                ensure!(
                    p.active_tok_idx < req.n_active_tokens,
                    "pairs[{idx}].active_tok_idx={} >= n_active_tokens {}",
                    p.active_tok_idx,
                    req.n_active_tokens
                );
                cli.eval_pairs_scratch.push(ExpertEvalPair {
                    active_tok_idx: p.active_tok_idx,
                    expert_id: p.expert_id,
                });
            }
            for (idx, &w) in raw_weights.iter().enumerate() {
                ensure!(w.is_finite(), "weights_f32[{idx}] is non-finite");
            }

            // Encode directly from caller `x_slice` into reusable header-prefixed `eval_tx_buf`
            // outside the mailbox lock (0 intermediate `f32` copy, 0 dangling pointers after return).
            cli.eval_tx_buf.clear();
            cli.eval_tx_buf.resize(HEADER_BYTES, 0);
            encode_expert_eval_req_f32_append(
                req.plan_epoch,
                req.layer_id,
                req.n_embd,
                req.n_active_tokens,
                dtype,
                &cli.eval_pairs_scratch,
                raw_weights,
                x_slice,
                &mut cli.eval_tx_buf,
            )?;

            {
                let mut mb = cli.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
                check_mailbox_alive(&mb)?;
                std::mem::swap(&mut cli.eval_tx_buf, &mut mb.eval_tx_buf);
                mb.result_ready = false;
                mb.result = IoResult::None;
                mb.cmd = IoCmd::Eval {
                    plan_epoch: req.plan_epoch,
                    layer_id: req.layer_id,
                    n_embd: req.n_embd,
                    n_active_tokens: req.n_active_tokens,
                    wire_dtype: dtype,
                };
            }
            cli.pending_n_embd = n_embd_usize;
            cli.pending_n_active_tokens = req.n_active_tokens;
            cli.pending_start = Instant::now();
            cli.in_flight = true;
            cli.shared.cv_worker.notify_one();
            Ok(())
        };
        // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
        unsafe { finish_client_result(run(), err_buf, err_cap) }
    }));
    res.unwrap_or(-2)
}

/// Complete the in-flight `ExpertEval` and decode `[expected_active_tokens, n_embd]` rows
/// directly into `out_f32` without intermediate `f32` mailbox copies.
///
/// # Safety
/// Caller must pass a valid `client` pointer, a valid aligned `out_f32` buffer holding at least
/// `expected_active_tokens * n_embd` floats, and optional aligned telemetry out-pointers.
// SAFETY: Exported C-ABI symbol name `acrd_expert_client_eval_finish` matches `include/accord_wire.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn acrd_expert_client_eval_finish(
    client: *mut AcrdExpertClient,
    out_f32: *mut f32,
    expected_active_tokens: u16,
    out_compute_us: *mut u32,
    out_wall_us: *mut u32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
        unsafe { clear_c_err(err_buf, err_cap) };
        let run = || -> anyhow::Result<()> {
            // SAFETY: Caller guarantees exclusive access to a live `AcrdExpertClient`.
            let cli = unsafe { client_mut(client)? };
            ensure!(cli.in_flight, "no ExpertEval currently in flight");

            let io_res = {
                let mut mb = cli.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
                while !mb.result_ready && !mb.worker_exited {
                    mb = cli.shared.cv_caller.wait(mb).unwrap_or_else(|e| e.into_inner());
                }
                std::mem::swap(&mut cli.eval_tx_buf, &mut mb.eval_tx_buf);
                std::mem::swap(&mut cli.eval_rx_buf, &mut mb.eval_rx_payload);
                std::mem::replace(&mut mb.result, IoResult::None)
            };
            cli.in_flight = false;
            let wall_us = cli.pending_start.elapsed().as_micros().min(u32::MAX as u128) as u32;

            if !out_wall_us.is_null() {
                ensure!(out_wall_us.is_aligned(), "out_wall_us pointer is unaligned");
                // SAFETY: Verified non-null and aligned; caller guarantees writable storage.
                unsafe { *out_wall_us = wall_us };
            }

            let (compute_us, n_out_rows, dtype, rows_offset, rows_len) = match io_res {
                IoResult::EvalOk {
                    compute_us,
                    n_out_rows,
                    dtype,
                    rows_offset,
                    rows_len,
                } => (compute_us, n_out_rows, dtype, rows_offset, rows_len),
                IoResult::Err { msg, transport } => return Err(io_err_to_anyhow(msg, transport)),
                _ => {
                    return Err(transport_err(
                        "Expert Fabric I/O worker exited before completing ExpertEval",
                    ));
                }
            };

            ensure!(
                expected_active_tokens == cli.pending_n_active_tokens
                    && n_out_rows == expected_active_tokens,
                "ExpertEvalRsp n_out_rows ({n_out_rows}) != expected_active_tokens ({expected_active_tokens})"
            );

            if !out_compute_us.is_null() {
                ensure!(out_compute_us.is_aligned(), "out_compute_us pointer is unaligned");
                // SAFETY: Verified non-null and aligned; caller guarantees writable storage.
                unsafe { *out_compute_us = compute_us };
            }

            let n_embd = cli.pending_n_embd;
            let out_elems = (expected_active_tokens as usize)
                .checked_mul(n_embd)
                .context("out_f32 elements overflow")?;
            ensure!(out_elems <= MAX_F32_SLICE_ELEMS, "out_f32 total elements exceed isize::MAX");
            ensure!(!out_f32.is_null() && out_f32.is_aligned(), "out_f32 pointer is null or unaligned");
            let rows_end = rows_offset
                .checked_add(rows_len)
                .context("ExpertEvalRsp row slice overflow")?;
            ensure!(
                rows_end <= cli.eval_rx_buf.len(),
                "ExpertEvalRsp row slice exceeds rx buffer"
            );

            // SAFETY: Verified non-null, aligned, and `out_elems` matches caller buffer size.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_f32, out_elems) };
            decode_rows(
                dtype,
                &cli.eval_rx_buf[rows_offset..rows_end],
                expected_active_tokens as usize,
                n_embd,
                dst,
            )?;
            Ok(())
        };
        // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
        unsafe { finish_client_result(run(), err_buf, err_cap) }
    }));
    res.unwrap_or(-2)
}
