//! Unified authenticated TCP server C-ABI (`acrd_serve_expert_tcp`) for Expert Fabric
//! workers (`op = 24..=27`).
//!
//! Role: validates extensible v4 `AcrdServerConfig` and `AcrdExpertServerCallbacks`, delegates
//! TCP accept + auth + framing to shared `tcp_server::serve_authenticated_tcp`, and dispatches
//! frames to `handlers`.
//! Input: validated `AcrdServerConfig`, `AcrdExpertServerCallbacks`, and optional `AtomicU8` stop flag.
//! Output: `0` on clean stop/shutdown, `-1` on fatal config/bind error, `-2` on caught panic.
//! Invariants: never panics across FFI; honors `peer_id`, `allowed_initiator_id`, `on_listening`,
//! and all four initiator roles (`Host`, `Head`, `Stage`, `Tail`).

mod handlers;

use crate::ffi_expert::{
    AcrdExpertServerCallbacks, EXPERT_RESPONDER_ID, OnExpertAssignRawFn, OnExpertEvalRawFn,
    OnExpertHelloRawFn, OnExpertLoadRawFn,
};
use crate::ffi_types::{AcrdServerConfig, read_extensible_struct};
use crate::tcp_server::{ServerSpec, serve_authenticated_tcp};
use accord_wire::{FrameBounds, StageRole};
use anyhow::Context;
use handlers::{ExpertServerScratch, dispatch_expert_frame};
use std::ffi::c_void;
use std::sync::atomic::AtomicU8;

#[derive(Clone, Copy)]
pub(super) struct ResolvedExpertCallbacks {
    pub(super) user_data: *mut c_void,
    pub(super) on_hello: OnExpertHelloRawFn,
    pub(super) on_assign: OnExpertAssignRawFn,
    pub(super) on_load: OnExpertLoadRawFn,
    pub(super) on_eval: OnExpertEvalRawFn,
}

unsafe fn read_validated_expert_callbacks(
    cbs: *const AcrdExpertServerCallbacks,
) -> anyhow::Result<ResolvedExpertCallbacks> {
    // SAFETY: `read_extensible_struct` validates null, alignment, `abi_version`, and `struct_size`.
    let val = unsafe {
        read_extensible_struct(
            cbs,
            AcrdExpertServerCallbacks::V4_BASE_SIZE,
            "acrd_expert_server_callbacks_t",
        )?
    };
    let on_hello = val
        .on_hello
        .context("acrd_expert_server_callbacks_t.on_hello is null")?;
    let on_assign = val
        .on_assign
        .context("acrd_expert_server_callbacks_t.on_assign is null")?;
    let on_load = val
        .on_load
        .context("acrd_expert_server_callbacks_t.on_load is null")?;
    let on_eval = val
        .on_eval
        .context("acrd_expert_server_callbacks_t.on_eval is null")?;
    Ok(ResolvedExpertCallbacks {
        user_data: val.user_data,
        on_hello,
        on_assign,
        on_load,
        on_eval,
    })
}

fn serve_expert_tcp_impl(
    srv_cfg: &AcrdServerConfig,
    cbs: &ResolvedExpertCallbacks,
    stop_flag: Option<&AtomicU8>,
) -> anyhow::Result<()> {
    let spec = ServerSpec {
        default_peer_id: Some(EXPERT_RESPONDER_ID),
        responder_role: StageRole::Stage,
        allowed_initiator_roles: vec![
            StageRole::Host,
            StageRole::Head,
            StageRole::Stage,
            StageRole::Tail,
        ],
        bounds: FrameBounds::expert_worker(),
        default_io_timeout_secs: 300,
        fallback_on_listening: None,
        fallback_on_listening_ctx: std::ptr::null_mut(),
    };
    let mut scratch = ExpertServerScratch::new();
    serve_authenticated_tcp(srv_cfg, spec, stop_flag, |ch, fh, rx_payload| {
        dispatch_expert_frame(ch, cbs, &mut scratch, fh, rx_payload)
    })
}

/// Unified authenticated TCP server C-ABI entry point for Expert Fabric workers (`op = 24..=27`).
///
/// # Safety
/// Caller must pass valid, properly aligned pointers to initialized `AcrdServerConfig` and
/// `AcrdExpertServerCallbacks` (`abi_version == ACRD_CABI_VERSION`), and when `stop_flag` is
/// non-null it must remain valid for atomic `u8` reads until this function returns.
// SAFETY: Exported C-ABI symbol name `acrd_serve_expert_tcp` is unique and matches `include/accord_wire.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn acrd_serve_expert_tcp(
    srv_cfg: *const AcrdServerConfig,
    cbs: *const AcrdExpertServerCallbacks,
    stop_flag: *const AtomicU8,
) -> i32 {
    std::panic::catch_unwind(|| {
        // SAFETY: `read_extensible_struct` validates null, alignment, version, and size.
        let cfg_val = match unsafe {
            read_extensible_struct(
                srv_cfg,
                AcrdServerConfig::V4_BASE_SIZE,
                "acrd_server_config_t",
            )
        } {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[accord-wire-c] expert server config error: {e:#}");
                return -1;
            }
        };
        // SAFETY: `read_validated_expert_callbacks` validates null, alignment, version, and size.
        let cbs_val = match unsafe { read_validated_expert_callbacks(cbs) } {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[accord-wire-c] expert server callbacks error: {e:#}");
                return -1;
            }
        };
        let stop_ref = if stop_flag.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees non-null `stop_flag` remains valid for atomic `u8` reads
            // for the entire duration of `acrd_serve_expert_tcp` (`AtomicU8` has alignment 1).
            Some(unsafe { &*stop_flag })
        };
        match serve_expert_tcp_impl(&cfg_val, &cbs_val, stop_ref) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("[accord-wire-c] expert server fatal error: {e:#}");
                -1
            }
        }
    })
    .unwrap_or(-2)
}
