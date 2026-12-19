//! Unified synchronous `ExpertAssign` C-ABI entry point (`acrd_expert_client_assign`).
//!
//! Role: validates extensible v4 `AcrdExpertAssignReq` and optional `AcrdExpertAssignRsp`
//! (including `model_hash`, `layer_specs`, `assignments`, and `KEEP_EXISTING` `missing_bitmap`),
//! sends `ExpertAssign` (`op = 25`) through the background I/O thread, and writes the response.
//! Input: live `AcrdExpertClient`, stamped `AcrdExpertAssignReq`, optional `AcrdExpertAssignRsp`.
//! Output: `0` ok, `-1` validation/wire/worker error, `-3` transport error, `-2` panic.
//! Invariants: outputs are only written after the response validates against the originating request.

use super::{AcrdExpertClient, client_mut, finish_client_result, run_sync_assign};
use crate::ffi_expert::{AcrdExpertAssignReq, AcrdExpertAssignRsp, clear_c_err};
use crate::ffi_types::{read_extensible_struct, write_extensible_struct};
use accord_wire::{
    ASSIGN_FLAG_HAS_MODEL_HASH, ASSIGN_FLAG_KEEP_EXISTING, ExpertAssignReq, ExpertIdPair,
    ExpertLayerSpec, HEADER_BYTES, MAC_BYTES, MAX_EXPERT_ASSIGNMENTS_PER_FRAME, MAX_EXPERT_LAYERS,
    expert_assign_bitmap_bytes,
};
use anyhow::{Context, ensure};
use std::ffi::c_char;
use std::panic::AssertUnwindSafe;

unsafe fn assign_client_impl(
    client: *mut AcrdExpertClient,
    req_ptr: *const AcrdExpertAssignReq,
    out_rsp_ptr: *mut AcrdExpertAssignRsp,
) -> anyhow::Result<()> {
    // SAFETY: Caller guarantees exclusive access to a live `AcrdExpertClient`.
    let cli = unsafe { client_mut(client)? };
    // SAFETY: `read_extensible_struct` validates null, alignment, version, and size.
    let req = unsafe {
        read_extensible_struct(
            req_ptr,
            AcrdExpertAssignReq::V4_BASE_SIZE,
            "acrd_expert_assign_req_t",
        )?
    };
    ensure!(
        req.reserved0 == [0u8; 3],
        "acrd_expert_assign_req_t.reserved0 must be zero"
    );
    ensure!(
        req.n_layer_specs <= MAX_EXPERT_LAYERS,
        "n_layer_specs {} exceeds {MAX_EXPERT_LAYERS}",
        req.n_layer_specs
    );
    ensure!(
        req.n_assignments <= MAX_EXPERT_ASSIGNMENTS_PER_FRAME,
        "n_assignments {} exceeds {MAX_EXPERT_ASSIGNMENTS_PER_FRAME}",
        req.n_assignments
    );

    let mut flags = req.flags;
    let model_hash = if req.has_model_hash != 0 {
        flags |= ASSIGN_FLAG_HAS_MODEL_HASH;
        Some(req.model_hash)
    } else {
        ensure!(
            (flags & ASSIGN_FLAG_HAS_MODEL_HASH) == 0,
            "ACRD_ASSIGN_FLAG_HAS_MODEL_HASH requires has_model_hash != 0"
        );
        None
    };

    let keep_existing = (flags & ASSIGN_FLAG_KEEP_EXISTING) != 0;
    let required_bitmap_bytes = if keep_existing {
        expert_assign_bitmap_bytes(req.n_assignments)
    } else {
        0
    };

    let caller_rsp = if out_rsp_ptr.is_null() {
        ensure!(
            !keep_existing,
            "out_rsp is required when ACRD_ASSIGN_FLAG_KEEP_EXISTING is set"
        );
        None
    } else {
        // SAFETY: `read_extensible_struct` validates null, alignment, version, and size.
        let r = unsafe {
            read_extensible_struct(
                out_rsp_ptr,
                AcrdExpertAssignRsp::V4_BASE_SIZE,
                "acrd_expert_assign_rsp_t",
            )?
        };
        ensure!(
            r.reserved0 == 0,
            "acrd_expert_assign_rsp_t.reserved0 must be 0, got {}",
            r.reserved0
        );
        if keep_existing {
            ensure!(
                r.missing_bitmap_cap >= required_bitmap_bytes,
                "missing_bitmap_cap {} < required {required_bitmap_bytes}",
                r.missing_bitmap_cap
            );
            ensure!(
                r.missing_bitmap_cap <= isize::MAX as usize,
                "missing_bitmap_cap {} exceeds isize::MAX",
                r.missing_bitmap_cap
            );
            if required_bitmap_bytes > 0 {
                ensure!(
                    !r.out_missing_bitmap.is_null(),
                    "out_missing_bitmap is null with ACRD_ASSIGN_FLAG_KEEP_EXISTING"
                );
            }
        }
        Some(r)
    };

    let specs_vec = if req.n_layer_specs == 0 {
        Vec::new()
    } else {
        ensure!(
            !req.layer_specs.is_null() && req.layer_specs.is_aligned(),
            "layer_specs is null or unaligned with n_layer_specs > 0"
        );
        // SAFETY: Verified non-null, aligned, and bounded; caller guarantees readable elements.
        let raw = unsafe { std::slice::from_raw_parts(req.layer_specs, req.n_layer_specs) };
        raw.iter()
            .map(|s| ExpertLayerSpec {
                gate_format_id: s.gate_format_id,
                up_format_id: s.up_format_id,
                down_format_id: s.down_format_id,
                flags: s.flags,
            })
            .collect()
    };
    let assign_vec = if req.n_assignments == 0 {
        Vec::new()
    } else {
        ensure!(
            !req.assignments.is_null() && req.assignments.is_aligned(),
            "assignments is null or unaligned with n_assignments > 0"
        );
        // SAFETY: Verified non-null, aligned, and bounded; caller guarantees readable elements.
        let raw = unsafe { std::slice::from_raw_parts(req.assignments, req.n_assignments) };
        raw.iter()
            .map(|a| ExpertIdPair {
                layer_id: a.layer_id,
                expert_id: a.expert_id,
            })
            .collect()
    };

    let wire_req = ExpertAssignReq {
        plan_epoch: req.plan_epoch,
        n_layers: req.n_layers,
        n_experts: req.n_experts,
        n_embd: req.n_embd,
        ff_dim: req.ff_dim,
        flags,
        model_hash,
        layer_specs: specs_vec,
        assignments: assign_vec,
    };
    let payload = wire_req.encode()?;
    cli.sync_buf.clear();
    cli.sync_buf
        .reserve(HEADER_BYTES + payload.len() + MAC_BYTES);
    cli.sync_buf.resize(HEADER_BYTES, 0);
    cli.sync_buf.extend_from_slice(&payload);
    let rsp = run_sync_assign(cli, req.plan_epoch, keep_existing, req.n_assignments)?;

    if let Some(mut c_rsp) = caller_rsp {
        c_rsp.plan_epoch = rsp.plan_epoch;
        c_rsp.accepted_count = rsp.accepted_count;
        c_rsp.total_assigned = rsp.total_assigned;
        c_rsp.allocated_bytes = rsp.allocated_bytes;
        if keep_existing {
            let ke = rsp
                .keep_existing
                .as_ref()
                .context("ExpertAssignRsp missing KEEP_EXISTING metadata")?;
            c_rsp.reused_count = ke.already_loaded_count;
            c_rsp.out_missing_bitmap_len = ke.missing_bitmap.len();
            if required_bitmap_bytes > 0 {
                // SAFETY: Verified non-null and `missing_bitmap_cap >= required_bitmap_bytes` above.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(c_rsp.out_missing_bitmap, required_bitmap_bytes)
                };
                dst.copy_from_slice(&ke.missing_bitmap);
            }
        } else {
            c_rsp.reused_count = 0;
            c_rsp.out_missing_bitmap_len = 0;
        }
        // SAFETY: `out_rsp_ptr` was validated above.
        unsafe {
            write_extensible_struct(
                out_rsp_ptr,
                c_rsp,
                AcrdExpertAssignRsp::V4_BASE_SIZE,
                "acrd_expert_assign_rsp_t",
            )?;
        }
    }
    Ok(())
}

/// Synchronously send `ExpertAssign` (`op = 25`) and wait for worker acknowledgement.
///
/// # Safety
/// Caller must pass valid pointers to live `client`, stamped `req`, optional stamped `out_rsp`,
/// and optional `(err_buf, err_cap)`.
// SAFETY: Exported C-ABI symbol name `acrd_expert_client_assign` matches `include/accord_wire.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn acrd_expert_client_assign(
    client: *mut AcrdExpertClient,
    req: *const AcrdExpertAssignReq,
    out_rsp: *mut AcrdExpertAssignRsp,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
        unsafe { clear_c_err(err_buf, err_cap) };
        // SAFETY: Preconditions forwarded from `acrd_expert_client_assign`.
        let out = unsafe { assign_client_impl(client, req, out_rsp) };
        // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
        unsafe { finish_client_result(out, err_buf, err_cap) }
    }));
    res.unwrap_or(-2)
}
