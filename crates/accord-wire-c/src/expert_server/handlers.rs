//! Per-opcode frame handlers and reusable scratch buffers for Expert Fabric TCP servers
//! (`op = 24..=27`: `ExpertHello`, `ExpertAssign`, `ExpertLoad`, `ExpertEval`).
//!
//! Role: decodes authenticated request payloads into reusable scratch storage, invokes unified
//! C worker callbacks (`on_hello`, `on_assign`, `on_load`, `on_eval` weighted reduce), and streams
//! responses back without per-frame heap allocations.
//! Input: `AuthenticatedChannel`, `ResolvedExpertCallbacks`, `ExpertServerScratch`, `FrameHeader`, payload.
//! Output: `Ok(true)` on `Shutdown`, `Ok(false)` to continue serving, or `Err` on fatal I/O failure.
//! Invariants: never passes dangling non-null pointers for empty slices; zeroes weighted output
//! scratch before invoking `on_eval` so tokens with 0 pairs produce exact zeros.

use super::ResolvedExpertCallbacks;
use crate::ffi_expert::{
    ACRD_EXPERT_MAX_FORMATS, AcrdExpertEvalPair, AcrdExpertHello, AcrdExpertIdPair,
    AcrdExpertLayerSpec, AcrdExpertLoadItem,
};
use crate::ffi_types::ACRD_CABI_VERSION;
use crate::send_error_rsp;
use accord_wire::{
    ASSIGN_FLAG_KEEP_EXISTING, AuthenticatedChannel, ExpertAssignKeepExisting, ExpertAssignReq,
    ExpertAssignRsp, ExpertEvalPair, ExpertHelloReq, ExpertHelloRsp, ExpertLoadReqRef,
    ExpertLoadRsp, FrameHeader, OpHeader, ShutdownReq, ShutdownRsp, WireErrorCode, WireOp,
    decode_expert_eval_req_into, decode_rows, encode_expert_eval_rsp_f32_append,
    expert_assign_bitmap_bytes,
};
use anyhow::Context;
use std::time::Instant;

#[inline]
fn slice_ptr_or_null<T>(slice: &[T]) -> *const T {
    if slice.is_empty() {
        std::ptr::null()
    } else {
        slice.as_ptr()
    }
}

pub(super) struct ExpertServerScratch {
    tx_payload: Vec<u8>,
    f32_in: Vec<f32>,
    f32_out: Vec<f32>,
    layer_specs: Vec<AcrdExpertLayerSpec>,
    assignments: Vec<AcrdExpertIdPair>,
    missing_bitmap: Vec<u8>,
    load_items: Vec<AcrdExpertLoadItem>,
    eval_pairs_wire: Vec<ExpertEvalPair>,
    eval_weights: Vec<f32>,
    eval_pairs: Vec<AcrdExpertEvalPair>,
}

impl ExpertServerScratch {
    pub(super) fn new() -> Self {
        Self {
            tx_payload: Vec::new(),
            f32_in: Vec::new(),
            f32_out: Vec::new(),
            layer_specs: Vec::new(),
            assignments: Vec::new(),
            missing_bitmap: Vec::new(),
            load_items: Vec::new(),
            eval_pairs_wire: Vec::new(),
            eval_weights: Vec::new(),
            eval_pairs: Vec::new(),
        }
    }
}

pub(super) fn dispatch_expert_frame<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    cbs: &ResolvedExpertCallbacks,
    scratch: &mut ExpertServerScratch,
    fh: FrameHeader,
    rx_payload: &[u8],
) -> anyhow::Result<bool> {
    match fh.op {
        WireOp::Ping => {
            ch.send_frame(WireOp::Ping, 0, rx_payload)?;
        }
        WireOp::Shutdown => {
            let req = ShutdownReq::decode(rx_payload)?;
            let rsp = ShutdownRsp { hdr: req.hdr };
            ch.send_frame(WireOp::Shutdown, 0, &rsp.encode()?)?;
            return Ok(true);
        }
        WireOp::ExpertHello => {
            handle_hello(ch, cbs, rx_payload)?;
        }
        WireOp::ExpertAssign => {
            handle_assign(ch, cbs, scratch, rx_payload)?;
        }
        WireOp::ExpertLoad => {
            handle_load(ch, cbs, scratch, rx_payload)?;
        }
        WireOp::ExpertEval => {
            handle_eval(ch, cbs, scratch, fh.flags, rx_payload)?;
        }
        other => {
            let dummy = OpHeader::control(0, 0, 0, 0, 0);
            send_error_rsp(
                ch,
                WireErrorCode::ProtocolViolation,
                &dummy,
                &format!("unsupported op {other:?} on Expert Fabric worker"),
            );
        }
    }
    Ok(false)
}

fn handle_hello<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    cbs: &ResolvedExpertCallbacks,
    rx_payload: &[u8],
) -> anyhow::Result<()> {
    let dummy = OpHeader::control(0, 0, 0, 0, 0);
    if let Err(e) = ExpertHelloReq::decode(rx_payload) {
        send_error_rsp(ch, WireErrorCode::ProtocolViolation, &dummy, &format!("{e:#}"));
        return Ok(());
    }
    let mut out_hello = AcrdExpertHello::default();
    // SAFETY: `on_hello` and `cbs.user_data` are caller-provided callbacks; `out_hello` is stamped & aligned.
    let rc = unsafe { (cbs.on_hello)(cbs.user_data, &mut out_hello) };
    if rc != 0 {
        send_error_rsp(
            ch,
            WireErrorCode::InternalError,
            &dummy,
            &format!("on_hello callback failed with code {rc}"),
        );
        return Ok(());
    }
    let min_hello_size = std::mem::size_of::<AcrdExpertHello>();
    if out_hello.abi_version != ACRD_CABI_VERSION
        || (out_hello.struct_size as usize) < min_hello_size
    {
        send_error_rsp(
            ch,
            WireErrorCode::InternalError,
            &dummy,
            &format!(
                "on_hello returned invalid AcrdExpertHello header (abi_version={}, struct_size={}, expected abi_version={ACRD_CABI_VERSION}, struct_size>={min_hello_size})",
                out_hello.abi_version, out_hello.struct_size
            ),
        );
        return Ok(());
    }
    let n_formats = out_hello.n_formats as usize;
    if n_formats > ACRD_EXPERT_MAX_FORMATS {
        send_error_rsp(
            ch,
            WireErrorCode::InternalError,
            &dummy,
            &format!("on_hello returned n_formats {n_formats} > {ACRD_EXPERT_MAX_FORMATS}"),
        );
        return Ok(());
    }
    let rsp = ExpertHelloRsp {
        server_version: if out_hello.server_version == 0 {
            accord_wire::EXPERT_PROTOCOL_VERSION
        } else {
            out_hello.server_version
        },
        cpu_threads: out_hello.cpu_threads,
        max_ram_bytes: out_hello.max_ram_bytes,
        capabilities: out_hello.capabilities,
        max_batch_tokens: out_hello.max_batch_tokens,
        format_ids: out_hello.format_ids[..n_formats].to_vec(),
        reserved: out_hello.reserved0,
    };
    let encoded = match rsp.encode() {
        Ok(b) => b,
        Err(e) => {
            send_error_rsp(ch, WireErrorCode::InternalError, &dummy, &format!("{e:#}"));
            return Ok(());
        }
    };
    ch.send_frame(WireOp::ExpertHello, 0, &encoded)?;
    Ok(())
}

fn handle_assign<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    cbs: &ResolvedExpertCallbacks,
    scratch: &mut ExpertServerScratch,
    rx_payload: &[u8],
) -> anyhow::Result<()> {
    let dummy = OpHeader::control(0, 0, 0, 0, 0);
    let req = match ExpertAssignReq::decode(rx_payload) {
        Ok(r) => r,
        Err(e) => {
            send_error_rsp(ch, WireErrorCode::ProtocolViolation, &dummy, &format!("{e:#}"));
            return Ok(());
        }
    };
    let hdr = OpHeader::control(req.plan_epoch, 0, 0, 0, 0);
    let keep_existing = (req.flags & ASSIGN_FLAG_KEEP_EXISTING) != 0;
    let n_assignments = req.assignments.len();

    scratch.layer_specs.clear();
    scratch
        .layer_specs
        .extend(req.layer_specs.iter().map(|s| AcrdExpertLayerSpec {
            gate_format_id: s.gate_format_id,
            up_format_id: s.up_format_id,
            down_format_id: s.down_format_id,
            flags: s.flags,
        }));
    scratch.assignments.clear();
    scratch
        .assignments
        .extend(req.assignments.iter().map(|a| AcrdExpertIdPair {
            layer_id: a.layer_id,
            expert_id: a.expert_id,
        }));

    let model_hash_ptr = match req.model_hash {
        Some(ref h) => h.as_ptr(),
        None => std::ptr::null(),
    };
    let mut empty_bitmap_sentinel: u8 = 0;
    let (bitmap_ptr, bitmap_len) = if keep_existing {
        let len = expert_assign_bitmap_bytes(n_assignments);
        scratch.missing_bitmap.clear();
        scratch.missing_bitmap.resize(len, 0u8);
        let ptr = if len == 0 {
            &mut empty_bitmap_sentinel as *mut u8
        } else {
            scratch.missing_bitmap.as_mut_ptr()
        };
        (ptr, len)
    } else {
        scratch.missing_bitmap.clear();
        (std::ptr::null_mut(), 0usize)
    };

    let mut total_assigned: u32 = 0;
    let mut allocated_bytes: u64 = 0;
    let mut reused_count: u32 = 0;
    // SAFETY: `on_assign` and `cbs.user_data` are caller-provided callbacks; all slices and
    // output pointers are valid, aligned, and live for the duration of this call.
    let rc = unsafe {
        (cbs.on_assign)(
            cbs.user_data,
            req.plan_epoch,
            req.n_layers,
            req.n_experts,
            req.n_embd,
            req.ff_dim,
            req.flags,
            model_hash_ptr,
            slice_ptr_or_null(&scratch.layer_specs),
            scratch.layer_specs.len(),
            slice_ptr_or_null(&scratch.assignments),
            scratch.assignments.len(),
            &mut total_assigned,
            &mut allocated_bytes,
            &mut reused_count,
            bitmap_ptr,
            bitmap_len,
        )
    };
    if rc != 0 {
        send_error_rsp(
            ch,
            WireErrorCode::InternalError,
            &hdr,
            &format!("on_assign callback failed with code {rc}"),
        );
        return Ok(());
    }

    let keep_existing_rsp = if keep_existing {
        if (reused_count as usize) > n_assignments {
            send_error_rsp(
                ch,
                WireErrorCode::InternalError,
                &hdr,
                &format!("on_assign returned reused_count ({reused_count}) > n_assignments ({n_assignments})"),
            );
            return Ok(());
        }
        Some(ExpertAssignKeepExisting {
            already_loaded_count: reused_count,
            missing_bitmap: std::mem::take(&mut scratch.missing_bitmap),
        })
    } else {
        None
    };

    let rsp = ExpertAssignRsp {
        plan_epoch: req.plan_epoch,
        accepted_count: n_assignments as u32,
        total_assigned,
        allocated_bytes,
        keep_existing: keep_existing_rsp,
    };
    let encode_res = rsp.encode_into(&mut scratch.tx_payload);
    if let Some(ke) = rsp.keep_existing {
        scratch.missing_bitmap = ke.missing_bitmap;
    }
    if let Err(e) = encode_res {
        send_error_rsp(
            ch,
            WireErrorCode::InternalError,
            &hdr,
            &format!("ExpertAssignRsp encode failed: {e:#}"),
        );
        return Ok(());
    }
    ch.send_frame(WireOp::ExpertAssign, 0, &scratch.tx_payload)?;
    Ok(())
}

fn handle_load<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    cbs: &ResolvedExpertCallbacks,
    scratch: &mut ExpertServerScratch,
    rx_payload: &[u8],
) -> anyhow::Result<()> {
    let dummy = OpHeader::control(0, 0, 0, 0, 0);
    let req = match ExpertLoadReqRef::decode(rx_payload) {
        Ok(r) => r,
        Err(e) => {
            send_error_rsp(ch, WireErrorCode::ProtocolViolation, &dummy, &format!("{e:#}"));
            return Ok(());
        }
    };
    scratch.load_items.clear();
    scratch
        .load_items
        .extend(req.items.iter().map(|it| AcrdExpertLoadItem {
            layer_id: it.layer_id,
            expert_id: it.expert_id,
            gate_ptr: slice_ptr_or_null(it.gate_bytes),
            gate_len: it.gate_bytes.len() as u32,
            up_ptr: slice_ptr_or_null(it.up_bytes),
            up_len: it.up_bytes.len() as u32,
            down_ptr: slice_ptr_or_null(it.down_bytes),
            down_len: it.down_bytes.len() as u32,
            extra_ptr: slice_ptr_or_null(it.extra_bytes),
            extra_len: it.extra_bytes.len() as u32,
        }));

    let mut total_loaded: u32 = 0;
    let mut loaded_bytes: u64 = 0;
    // SAFETY: `on_load` and `cbs.user_data` are caller-provided callbacks; `scratch.load_items`
    // borrows valid slices inside `rx_payload` which stays immutable during this call.
    let rc = unsafe {
        (cbs.on_load)(
            cbs.user_data,
            req.plan_epoch,
            req.flags,
            slice_ptr_or_null(&scratch.load_items),
            scratch.load_items.len(),
            &mut total_loaded,
            &mut loaded_bytes,
        )
    };
    if rc != 0 {
        let hdr = OpHeader::control(req.plan_epoch, 0, 0, 0, 0);
        send_error_rsp(
            ch,
            WireErrorCode::InternalError,
            &hdr,
            &format!("on_load callback failed with code {rc}"),
        );
        return Ok(());
    }
    let rsp = ExpertLoadRsp {
        plan_epoch: req.plan_epoch,
        loaded_items: req.items.len() as u32,
        total_loaded,
        loaded_bytes,
    };
    ch.send_frame(WireOp::ExpertLoad, 0, &rsp.encode())?;
    Ok(())
}

fn handle_eval<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    cbs: &ResolvedExpertCallbacks,
    scratch: &mut ExpertServerScratch,
    frame_flags: u32,
    rx_payload: &[u8],
) -> anyhow::Result<()> {
    let dummy = OpHeader::control(0, 0, 0, 0, 0);
    let (req_hdr, x_rows) = match decode_expert_eval_req_into(
        rx_payload,
        frame_flags,
        &mut scratch.eval_pairs_wire,
        &mut scratch.eval_weights,
    ) {
        Ok(r) => r,
        Err(e) => {
            send_error_rsp(ch, WireErrorCode::ProtocolViolation, &dummy, &format!("{e:#}"));
            return Ok(());
        }
    };
    let hdr = OpHeader::control(req_hdr.plan_epoch, 0, 0, 0, 0);
    let n_embd = req_hdr.n_embd as usize;
    let n_active = req_hdr.n_active_tokens as usize;
    let n_pairs = scratch.eval_pairs_wire.len();
    let elems = n_active
        .checked_mul(n_embd)
        .context("ExpertEval elems overflow")?;

    if scratch.f32_in.len() < elems {
        scratch.f32_in.resize(elems, 0.0);
    }
    if let Err(e) = decode_rows(
        req_hdr.dtype,
        x_rows,
        n_active,
        n_embd,
        &mut scratch.f32_in[..elems],
    ) {
        send_error_rsp(
            ch,
            WireErrorCode::ProtocolViolation,
            &hdr,
            &format!("ExpertEval decode_rows failed: {e:#}"),
        );
        return Ok(());
    }
    scratch.eval_pairs.clear();
    scratch
        .eval_pairs
        .extend(scratch.eval_pairs_wire.iter().map(|p| AcrdExpertEvalPair {
            active_tok_idx: p.active_tok_idx,
            expert_id: p.expert_id,
        }));
    if scratch.f32_out.len() < elems {
        let old_len = scratch.f32_out.len();
        scratch.f32_out[..old_len].fill(0.0);
        scratch.f32_out.resize(elems, 0.0);
    } else {
        scratch.f32_out[..elems].fill(0.0);
    }

    let mut compute_us: u32 = 0;
    let t0 = Instant::now();
    // SAFETY: `on_eval` and `cbs.user_data` are caller-provided callbacks; `eval_pairs`,
    // `eval_weights`, `f32_in`, `f32_out`, and `compute_us` are valid, aligned, non-overlapping.
    let rc = unsafe {
        (cbs.on_eval)(
            cbs.user_data,
            req_hdr.plan_epoch,
            req_hdr.layer_id,
            req_hdr.n_embd,
            req_hdr.n_active_tokens,
            n_pairs as u16,
            scratch.eval_pairs.as_ptr(),
            scratch.eval_weights.as_ptr(),
            scratch.f32_in.as_ptr(),
            scratch.f32_out.as_mut_ptr(),
            &mut compute_us,
        )
    };
    if compute_us == 0 {
        compute_us = t0.elapsed().as_micros().min(u32::MAX as u128) as u32;
    }
    if rc != 0 {
        send_error_rsp(
            ch,
            WireErrorCode::InternalError,
            &hdr,
            &format!("on_eval callback failed with code {rc}"),
        );
        return Ok(());
    }

    let dtype = req_hdr.dtype;
    let out_slice = &scratch.f32_out[..elems];
    if let Err(e) = ch.send_frame_with(WireOp::ExpertEval, dtype.flag_bits(), |dst| {
        encode_expert_eval_rsp_f32_append(
            req_hdr.plan_epoch,
            req_hdr.layer_id,
            req_hdr.n_embd,
            req_hdr.n_active_tokens,
            dtype,
            compute_us,
            out_slice,
            dst,
        )
    }) {
        if !ch.is_poisoned() {
            send_error_rsp(
                ch,
                WireErrorCode::InternalError,
                &hdr,
                &format!("ExpertEval encode failed: {e:#}"),
            );
            return Ok(());
        }
        return Err(e);
    }
    Ok(())
}
