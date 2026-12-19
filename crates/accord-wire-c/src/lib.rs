//! Unified 9-symbol C-ABI v4 wrapper (`accord-wire-c`) for `ACRD 0.6.0`.
//!
//! Exports exactly 9 C-ABI symbols matching `include/accord_wire.h`:
//! `acrd_cabi_version`, `acrd_serve_stage_tcp`, `acrd_serve_expert_tcp`, and the 6
//! `acrd_expert_client_{connect,destroy,assign,load,eval_begin,eval_finish}` functions.
//! Input: stamped `AcrdServerConfig`, `AcrdStageConfig`, `AcrdStageCallbacks`, and stop flag.
//! Output: authenticated TCP stage/expert worker loops returning `0`, `-1`, `-2`, or `-3`.
//! Invariants: all wire auth, bounds checks, 64-byte alignment, and codecs delegate to `accord-wire`.

use accord_wire::{
    AuthenticatedChannel, CAP_IN_PLACE_HEAD_EMBED, CAP_OUTPUT_HEAD, CAP_STAGE_OUTPUT_STEP,
    ErrorRspPayload, FrameBounds, MAX_OWNED_TAPS, OpHeader, ReadyAck, StageRole, WireDType,
    WireErrorCode, WireOp, compute_row_width, zeroize_bytes,
};
use anyhow::{Context, ensure};
use std::ffi::{CStr, c_char};
use std::sync::atomic::AtomicU8;

mod buf_stream;
mod dispatch;
mod expert_client;
mod expert_server;
mod ffi_expert;
mod ffi_types;
mod ops_control;
mod session;
#[cfg(test)]
mod stage_hardening_tests;
mod stoppable_io;
mod taps;
mod tcp_server;

pub use expert_client::{
    AcrdExpertClient, acrd_expert_client_assign, acrd_expert_client_connect,
    acrd_expert_client_destroy, acrd_expert_client_eval_begin, acrd_expert_client_eval_finish,
    acrd_expert_client_load,
};
pub use expert_server::acrd_serve_expert_tcp;
pub use ffi_expert::*;
pub use ffi_types::*;
use tcp_server::{ServerSpec, serve_authenticated_tcp};

pub(crate) struct ScratchBufs {
    pub(crate) f32_in: Vec<f32>,
    pub(crate) f32_out: Vec<f32>,
    pub(crate) tap_f32_buf: Vec<f32>,
    pub(crate) tap_views: Vec<AcrdTapView>,
    pub(crate) chat_rsp_buf: Vec<u8>,
    pub(crate) err_buf: [u8; 512],
}

impl ScratchBufs {
    fn new(max_rows: usize, row_width: usize) -> anyhow::Result<Self> {
        let _ = max_rows
            .checked_mul(row_width)
            .context("scratch buffer max_rows * row_width overflow")?;
        Ok(Self {
            f32_in: Vec::new(),
            f32_out: Vec::new(),
            tap_f32_buf: Vec::new(),
            tap_views: Vec::new(),
            chat_rsp_buf: Vec::new(),
            err_buf: [0u8; 512],
        })
    }

    pub(crate) fn ensure_f32_out(&mut self, needed: usize) {
        if self.f32_out.len() < needed {
            self.f32_out.resize(needed, 0.0);
        }
    }
}

pub(crate) struct ZeroizeBytes(pub(crate) Vec<u8>);

impl ZeroizeBytes {
    pub(crate) fn as_slice(&self) -> &[u8] {
        &self.0
    }
}

impl Drop for ZeroizeBytes {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

pub(crate) struct ZeroizeString(pub(crate) String);

impl ZeroizeString {
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

impl Drop for ZeroizeString {
    fn drop(&mut self) {
        let mut bytes = std::mem::take(&mut self.0).into_bytes();
        zeroize_bytes(&mut bytes);
    }
}

pub(crate) struct DispatchRuntime<'a> {
    pub(crate) cfg: &'a AcrdStageConfig,
    pub(crate) role: StageRole,
    pub(crate) allows_in_place_embed: bool,
    pub(crate) cb: &'a AcrdStageCallbacks,
    pub(crate) out_quant: WireDType,
    pub(crate) row_width: usize,
    pub(crate) row_width_u32: u32,
    pub(crate) max_rows: usize,
    pub(crate) owned_tap_layers: &'a [u32],
}

// SAFETY: Caller must guarantee that if `ptr` is non-null, it points to a valid
// NUL-terminated C string that remains readable for the duration of this call.
pub(crate) unsafe fn read_c_str(ptr: *const c_char, label: &str) -> anyhow::Result<String> {
    ensure!(!ptr.is_null(), "{label} pointer is null");
    // SAFETY: `ptr` was verified non-null above, and caller guarantees a valid NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .with_context(|| format!("{label} is not valid UTF-8"))?;
    Ok(s.to_owned())
}

pub(crate) fn c_err_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

pub(crate) fn send_error_rsp<S: std::io::Read + std::io::Write>(
    ch: &mut AuthenticatedChannel<S>,
    code: WireErrorCode,
    hdr: &OpHeader,
    msg: &str,
) {
    let payload = ErrorRspPayload {
        code,
        slot_id: hdr.slot_id,
        plan_epoch: hdr.plan_epoch,
        req_id: hdr.req_id,
        op_seq: hdr.op_seq,
        message: msg.to_owned(),
    };
    if let Ok(bytes) = payload.encode() {
        let _ = ch.send_frame(WireOp::ErrorRsp, 0, &bytes);
    }
}

fn serve_stage_tcp_impl(
    srv_cfg: &AcrdServerConfig,
    stage_cfg: &AcrdStageConfig,
    cb: &AcrdStageCallbacks,
    stop_flag: Option<&AtomicU8>,
) -> anyhow::Result<()> {
    ensure!(
        stage_cfg.reserved0 == 0,
        "acrd_stage_config_t.reserved0 must be 0, got {}",
        stage_cfg.reserved0
    );
    let role = StageRole::from_u8(stage_cfg.role)?;
    ensure!(role != StageRole::Host, "acrd_serve_stage_tcp role cannot be Host");
    if role == StageRole::Stage {
        ensure!(
            cb.on_stage_output_step.is_none()
                && (stage_cfg.capabilities & CAP_STAGE_OUTPUT_STEP) == 0,
            "StageRole::Stage cannot register on_stage_output_step or advertise CAP_STAGE_OUTPUT_STEP"
        );
        ensure!(
            cb.on_chat_prepare_json.is_none(),
            "StageRole::Stage cannot register on_chat_prepare_json"
        );
    }
    let effective_caps = if role == StageRole::Head && cb.on_stage_output_step.is_some() {
        stage_cfg.capabilities | CAP_STAGE_OUTPUT_STEP | CAP_OUTPUT_HEAD
    } else {
        stage_cfg.capabilities
    };
    let out_quant = WireDType::from_u8(stage_cfg.wire_quant)?;
    ensure!(
        out_quant != WireDType::None,
        "wire_quant must be numeric (F32/BF16/F16/Q8_0)"
    );
    let row_width = compute_row_width(stage_cfg.hidden_dim, stage_cfg.hc_n)?;
    let row_width_u32 = u32::try_from(row_width).context("row_width overflow")?;

    let owned_tap_layers = if stage_cfg.n_owned_taps == 0 {
        Vec::new()
    } else {
        ensure!(
            stage_cfg.n_owned_taps <= MAX_OWNED_TAPS,
            "n_owned_taps {} exceeds MAX_OWNED_TAPS ({MAX_OWNED_TAPS})",
            stage_cfg.n_owned_taps
        );
        ensure!(
            !stage_cfg.owned_tap_layers.is_null() && stage_cfg.owned_tap_layers.is_aligned(),
            "owned_tap_layers is null or unaligned with n_owned_taps > 0"
        );
        // SAFETY: Verified non-null, aligned, and bounded; caller guarantees readable elements.
        unsafe { std::slice::from_raw_parts(stage_cfg.owned_tap_layers, stage_cfg.n_owned_taps) }
            .to_vec()
    };

    let max_bound_taps = if role == StageRole::Tail
        || (effective_caps & CAP_STAGE_OUTPUT_STEP) != 0
    {
        MAX_OWNED_TAPS
    } else {
        owned_tap_layers.len().max(1)
    };
    let bounds = FrameBounds::new(
        stage_cfg.hidden_dim,
        stage_cfg.hc_n,
        stage_cfg.max_chunk,
        stage_cfg.max_window,
        max_bound_taps,
    )?;

    let ready_ack = ReadyAck {
        stage_id: stage_cfg.stage_id,
        role,
        max_slots: stage_cfg.max_slots.max(1),
        first_layer: stage_cfg.first_layer,
        end_layer: stage_cfg.end_layer,
        slice_sha256: stage_cfg.slice_sha256,
        manifest_id: stage_cfg.manifest_id,
        plan_epoch: stage_cfg.plan_epoch,
        capabilities: effective_caps,
        hidden_dim: stage_cfg.hidden_dim,
        hc_n: stage_cfg.hc_n.max(1),
        max_chunk: stage_cfg.max_chunk,
        max_window: stage_cfg.max_window,
        owned_tap_layers: owned_tap_layers.clone(),
    };
    let mut session = session::StageSessionState::new(ready_ack)?;

    let max_rows = stage_cfg.max_chunk.max(stage_cfg.max_window) as usize;
    let mut scratch = ScratchBufs::new(max_rows, row_width)?;
    let allows_in_place_embed = role == StageRole::Head
        || (role == StageRole::Tail
            && stage_cfg.first_layer == 0
            && (effective_caps & CAP_IN_PLACE_HEAD_EMBED) != 0);
    let rt = DispatchRuntime {
        cfg: stage_cfg,
        role,
        allows_in_place_embed,
        cb,
        out_quant,
        row_width,
        row_width_u32,
        max_rows,
        owned_tap_layers: &owned_tap_layers,
    };

    let spec = ServerSpec {
        default_peer_id: None,
        responder_role: role,
        allowed_initiator_roles: vec![StageRole::Host],
        bounds,
        default_io_timeout_secs: 600,
        fallback_on_listening: cb.on_listening,
        fallback_on_listening_ctx: cb.user_ctx,
    };
    serve_authenticated_tcp(srv_cfg, spec, stop_flag, |ch, fh, rx_payload| {
        dispatch::dispatch_frame(ch, &rt, &mut scratch, &mut session, fh, rx_payload)
    })
}

/// Return the compiled C-ABI version (`ACRD_CABI_VERSION`) matching `include/accord_wire.h`.
// SAFETY: Exported C-ABI symbol name `acrd_cabi_version` is unique and matches `include/accord_wire.h`.
#[unsafe(no_mangle)]
pub extern "C" fn acrd_cabi_version() -> u32 {
    ACRD_CABI_VERSION
}

/// Unified Stage TCP Server C-ABI entry point matching `include/accord_wire.h`.
///
/// When `stop_flag` is NULL, runs in blocking mode until `Shutdown` (`op = 13`). When non-NULL,
/// writing any non-zero value to `*stop_flag` stops the server cleanly within `<= 250 ms`.
///
/// # Safety
/// Caller must pass valid, aligned, ABI-stamped pointers to `AcrdServerConfig`, `AcrdStageConfig`,
/// and `AcrdStageCallbacks`, and when `stop_flag` is non-null it must remain valid for atomic `u8`
/// reads until `acrd_serve_stage_tcp` returns.
// SAFETY: Exported C-ABI symbol name `acrd_serve_stage_tcp` is unique and matches `include/accord_wire.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn acrd_serve_stage_tcp(
    srv_cfg: *const AcrdServerConfig,
    stage_cfg: *const AcrdStageConfig,
    cbs: *const AcrdStageCallbacks,
    stop_flag: *const AtomicU8,
) -> i32 {
    std::panic::catch_unwind(|| {
        // SAFETY: `read_extensible_struct` verifies null, alignment, `abi_version`, and `struct_size`.
        let srv_val = match unsafe {
            read_extensible_struct(
                srv_cfg,
                AcrdServerConfig::V4_BASE_SIZE,
                "acrd_server_config_t",
            )
        } {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[accord-wire-c] stage server config error: {e:#}");
                return -1;
            }
        };
        let stage_val = match unsafe {
            read_extensible_struct(
                stage_cfg,
                AcrdStageConfig::V4_BASE_SIZE,
                "acrd_stage_config_t",
            )
        } {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[accord-wire-c] stage config error: {e:#}");
                return -1;
            }
        };
        let cb_val = match unsafe {
            read_extensible_struct(
                cbs,
                AcrdStageCallbacks::V4_BASE_SIZE,
                "acrd_stage_callbacks_t",
            )
        } {
            Ok(v) => v,
            Err(e) => {
                eprintln!("[accord-wire-c] stage callbacks error: {e:#}");
                return -1;
            }
        };
        let stop_ref = if stop_flag.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees non-null `stop_flag` remains valid for atomic `u8` reads.
            Some(unsafe { &*stop_flag })
        };
        match serve_stage_tcp_impl(&srv_val, &stage_val, &cb_val, stop_ref) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("[accord-wire-c] stage server fatal error: {e:#}");
                -1
            }
        }
    })
    .unwrap_or(-2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_wire::{
        ActivationRsp, CAP_NO_HIDDEN_OUT, CAP_OUTPUT_HEAD, CAP_STAGE_OUTPUT_STEP, CAP_TOKENIZER,
        EdgeKind, OP_FLAG_NO_HIDDEN_OUT, OP_FLAG_PREFILL_FINAL, PrefillChunkReq, ShutdownReq,
        StageOutputStepReq, StageOutputStepRsp, encode_rows,
    };
    use std::ffi::{CString, c_int, c_void};
    use std::net::TcpStream;
    use std::sync::mpsc;
    use std::time::Duration;

    struct MockCtx {
        port_tx: Option<mpsc::Sender<u16>>,
        emitted: Vec<AcrdEmittedToken>,
        next_tokens: Vec<u32>,
    }

    unsafe extern "C" fn mock_on_listening(ctx: *mut c_void, bound_port: u16) {
        let m = unsafe { &mut *(ctx as *mut MockCtx) };
        if let Some(tx) = m.port_tx.take() {
            let _ = tx.send(bound_port);
        }
    }

    unsafe extern "C" fn mock_on_forward(
        _ctx: *mut c_void,
        req: *const AcrdForwardView,
        out_hidden_f32: *mut f32,
        out_hidden_cap: usize,
        out_rows: *mut u32,
        out_new_pos: *mut u32,
        _err_buf: *mut c_char,
        _err_cap: usize,
    ) -> c_int {
        let r = unsafe { &*req };
        unsafe { *out_new_pos = r.position + r.n_tokens };
        if (r.op_flags & OP_FLAG_NO_HIDDEN_OUT) != 0 {
            assert!(
                out_hidden_f32.is_null() && out_hidden_cap == 0,
                "NO_HIDDEN_OUT must pass null output buffer and zero capacity"
            );
            unsafe { *out_rows = 0 };
            return 0;
        }
        let n = (r.n_tokens as usize) * (r.row_width as usize);
        if n > out_hidden_cap {
            return -1;
        }
        let dst = unsafe { std::slice::from_raw_parts_mut(out_hidden_f32, n) };
        if r.hidden_in_f32.is_null() {
            for (i, v) in dst.iter_mut().enumerate() {
                *v = (i % 16) as f32 * 0.25;
            }
        } else {
            let src = unsafe { std::slice::from_raw_parts(r.hidden_in_f32, n) };
            for i in 0..n {
                dst[i] = src[i] + 1.0;
            }
        }
        unsafe { *out_rows = r.n_tokens };
        0
    }

    unsafe extern "C" fn mock_on_stage_output_step(
        ctx: *mut c_void,
        req: *const AcrdForwardView,
        _sampling: *const AcrdSamplingParams,
        _max_draft: u32,
        out_res: *mut AcrdOutputStepResult,
        _err_buf: *mut c_char,
        _err_cap: usize,
    ) -> c_int {
        let m = unsafe { &mut *(ctx as *mut MockCtx) };
        let r = unsafe { &*req };
        m.emitted.clear();
        m.emitted.push(AcrdEmittedToken {
            token_id: 777,
            item_flags: 0,
            piece_utf8: b"ok".as_ptr(),
            piece_len: 2,
        });
        m.next_tokens = vec![777, 778, 779];
        let o = unsafe { &mut *out_res };
        o.new_committed_pos = r.position + 1;
        o.accepted_count = 0;
        o.upstream_rollback_tokens = r.n_tokens.saturating_sub(1);
        o.emitted = m.emitted.as_ptr();
        o.emitted_count = m.emitted.len();
        o.next_window_tokens = m.next_tokens.as_ptr();
        o.next_window_len = m.next_tokens.len();
        0
    }

    #[test]
    fn c_abi_v4_stage_server_loopback_end_to_end() {
        assert_eq!(acrd_cabi_version(), 4);
        let secret = [0x42u8; 32];
        let listen = CString::new("127.0.0.1:0").unwrap();
        let peer_id = CString::new("node0.stage_1").unwrap();
        let allowed_init = CString::new("host_0").unwrap();
        let (tx, rx) = mpsc::channel();

        let server = std::thread::spawn(move || {
            let mut ctx = Box::new(MockCtx {
                port_tx: Some(tx),
                emitted: Vec::new(),
                next_tokens: Vec::new(),
            });
            let ctx_ptr = (&mut *ctx as *mut MockCtx) as *mut c_void;
            let srv_cfg = AcrdServerConfig {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
                listen_addr: listen.as_ptr(),
                peer_id: peer_id.as_ptr(),
                allowed_initiator_id: allowed_init.as_ptr(),
                secret: secret.as_ptr(),
                secret_len: secret.len(),
                secret_file_path: std::ptr::null(),
                io_timeout_secs: 10,
                reserved0: 0,
                on_listening: Some(mock_on_listening),
                on_listening_ctx: ctx_ptr,
            };
            let stage_cfg = AcrdStageConfig {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
                stage_id: 1,
                role: StageRole::Tail as u8,
                wire_quant: WireDType::Q8_0 as u8,
                max_slots: 2,
                reserved0: 0,
                first_layer: 8,
                end_layer: 48,
                hidden_dim: 64,
                hc_n: 1,
                max_chunk: 64,
                max_window: 8,
                plan_epoch: 1,
                capabilities: CAP_OUTPUT_HEAD
                    | CAP_STAGE_OUTPUT_STEP
                    | CAP_NO_HIDDEN_OUT
                    | CAP_TOKENIZER,
                manifest_id: [0xAB; 32],
                slice_sha256: [0xCD; 32],
                owned_tap_layers: std::ptr::null(),
                n_owned_taps: 0,
            };
            let cb = AcrdStageCallbacks {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
                user_ctx: ctx_ptr,
                on_listening: None,
                on_forward: Some(mock_on_forward),
                on_stage_output_step: Some(mock_on_stage_output_step),
                on_finalize_turn: None,
                on_reset: None,
                on_save_state: None,
                on_restore_state: None,
                on_chat_prepare_json: None,
                on_collect_taps: None,
            };
            let rc = unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) };
            assert_eq!(rc, 0);
        });

        let port = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let bounds = FrameBounds::new(64, 1, 64, 8, 1).unwrap();

        // Wrong initiator_id must be rejected by allowed_initiator_id policy!
        let bad_stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        assert!(
            AuthenticatedChannel::connect_initiator(
                bad_stream,
                &secret,
                EdgeKind::HostToWorker,
                StageRole::Host,
                StageRole::Tail,
                "wrong_host",
                "node0.stage_1",
                bounds,
            )
            .is_err()
        );

        let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let mut ch = AuthenticatedChannel::connect_initiator(
            stream,
            &secret,
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Tail,
            "host_0",
            "node0.stage_1",
            bounds,
        )
        .unwrap();

        ch.send_frame(WireOp::HelloReady, 0, &[]).unwrap();
        let (fh, payload) = ch.recv_frame().unwrap().unwrap();
        assert_eq!(fh.op, WireOp::HelloReady);
        let ready = ReadyAck::decode(payload).unwrap();
        assert_eq!(ready.role, StageRole::Tail);
        assert_ne!(ready.capabilities & CAP_STAGE_OUTPUT_STEP, 0);

        let mut hidden_in = Vec::new();
        encode_rows(WireDType::Q8_0, &vec![0.5f32; 4 * 64], 4, 64, &mut hidden_in).unwrap();
        let pf_req = PrefillChunkReq {
            hdr: OpHeader::new(1, 1, 1, 0, 0, WireDType::Q8_0, OP_FLAG_NO_HIDDEN_OUT),
            n_tokens: 4,
            row_width: 64,
            requested_taps: Vec::new(),
            token_ids: Vec::new(),
            hidden_encoded: hidden_in.clone(),
            aux: Vec::new(),
        };
        ch.send_frame(WireOp::PrefillChunk, pf_req.wire_flags(), &pf_req.encode(64).unwrap())
            .unwrap();
        let (fh, payload) = ch.recv_frame().unwrap().unwrap();
        let pf_rsp = ActivationRsp::decode(payload, fh.flags, 64).unwrap();
        pf_rsp.validate_against_req(&pf_req.hdr, 4).unwrap();
        assert_eq!(pf_rsp.out_rows, 0);

        let step_req = StageOutputStepReq {
            hdr: OpHeader::new(1, 1, 2, 4, 0, WireDType::Q8_0, OP_FLAG_PREFILL_FINAL),
            rollback_tokens: 0,
            n_tokens: 4,
            row_width: 64,
            max_draft_tokens: 2,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repeat_penalty: 1.0,
            seed: 0,
            top_logprobs: 0,
            recent_tokens: Vec::new(),
            token_ids: vec![10, 11, 12, 13],
            remote_taps: Vec::new(),
            hidden_encoded: hidden_in,
            aux: Vec::new(),
        };
        ch.send_frame(
            WireOp::StageOutputStep,
            step_req.wire_flags(),
            &step_req.encode(64).unwrap(),
        )
        .unwrap();
        let (fh, payload) = ch.recv_frame().unwrap().unwrap();
        let step_rsp = StageOutputStepRsp::decode(payload, fh.flags, 8).unwrap();
        assert_eq!(step_rsp.emitted[0].token_id, 777);
        assert_eq!(step_rsp.next_window_tokens, vec![777, 778, 779]);

        let sd = ShutdownReq {
            hdr: OpHeader::control(1, 1, 3, 5, 0),
        };
        ch.send_frame(WireOp::Shutdown, 0, &sd.encode().unwrap()).unwrap();
        let (fh, _) = ch.recv_frame().unwrap().unwrap();
        assert_eq!(fh.op, WireOp::Shutdown);
        server.join().unwrap();
    }

    #[test]
    fn scratch_bufs_allocates_f32_out_lazily_on_demand() {
        let mut s = ScratchBufs::new(4096, 8192).unwrap();
        assert!(s.f32_out.is_empty());
        assert_eq!(s.f32_out.capacity(), 0);
        s.ensure_f32_out(128);
        assert_eq!(s.f32_out.len(), 128);
        s.ensure_f32_out(64);
        assert_eq!(s.f32_out.len(), 128);
        s.ensure_f32_out(512);
        assert_eq!(s.f32_out.len(), 512);
        assert!(ScratchBufs::new(usize::MAX, 2).is_err());
    }

    #[test]
    fn c_abi_v4_stage_server_cooperative_stop_and_secret_bounds() {
        let stop = std::sync::Arc::new(AtomicU8::new(0));
        let stop_bg = std::sync::Arc::clone(&stop);
        let (tx, rx) = mpsc::channel();
        let secret = [0x11u8; 32];

        let th = std::thread::spawn(move || {
            let listen = CString::new("127.0.0.1:0").unwrap();
            let peer_id = CString::new("stop.stage_0").unwrap();
            let mut ctx = Box::new(MockCtx {
                port_tx: Some(tx),
                emitted: Vec::new(),
                next_tokens: Vec::new(),
            });
            let ctx_ptr = (&mut *ctx as *mut MockCtx) as *mut c_void;
            let srv_cfg = AcrdServerConfig {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
                listen_addr: listen.as_ptr(),
                peer_id: peer_id.as_ptr(),
                allowed_initiator_id: std::ptr::null(),
                secret: secret.as_ptr(),
                secret_len: secret.len(),
                secret_file_path: std::ptr::null(),
                io_timeout_secs: 10,
                reserved0: 0,
                on_listening: Some(mock_on_listening),
                on_listening_ctx: ctx_ptr,
            };
            let stage_cfg = AcrdStageConfig {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
                stage_id: 0,
                role: StageRole::Stage as u8,
                wire_quant: WireDType::Q8_0 as u8,
                max_slots: 1,
                reserved0: 0,
                first_layer: 0,
                end_layer: 4,
                hidden_dim: 64,
                hc_n: 1,
                max_chunk: 64,
                max_window: 8,
                plan_epoch: 1,
                capabilities: 0,
                manifest_id: [0; 32],
                slice_sha256: [0; 32],
                owned_tap_layers: std::ptr::null(),
                n_owned_taps: 0,
            };
            let cb = AcrdStageCallbacks {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
                user_ctx: ctx_ptr,
                on_listening: None,
                on_forward: Some(mock_on_forward),
                on_stage_output_step: None,
                on_finalize_turn: None,
                on_reset: None,
                on_save_state: None,
                on_restore_state: None,
                on_chat_prepare_json: None,
                on_collect_taps: None,
            };
            unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, &*stop_bg) }
        });

        let _port = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        stop.store(1, std::sync::atomic::Ordering::Release);
        assert_eq!(th.join().unwrap(), 0);

        // Short raw secret (< 32 B) must be rejected cleanly.
        let short = [0xAAu8; 16];
        let listen = CString::new("127.0.0.1:0").unwrap();
        let peer_id = CString::new("bad.stage_0").unwrap();
        let bad_srv = AcrdServerConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
            listen_addr: listen.as_ptr(),
            peer_id: peer_id.as_ptr(),
            allowed_initiator_id: std::ptr::null(),
            secret: short.as_ptr(),
            secret_len: short.len(),
            secret_file_path: std::ptr::null(),
            io_timeout_secs: 5,
            reserved0: 0,
            on_listening: None,
            on_listening_ctx: std::ptr::null_mut(),
        };
        let stage_cfg = AcrdStageConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
            stage_id: 0,
            role: StageRole::Stage as u8,
            wire_quant: WireDType::Q8_0 as u8,
            max_slots: 1,
            reserved0: 0,
            first_layer: 0,
            end_layer: 4,
            hidden_dim: 64,
            hc_n: 1,
            max_chunk: 64,
            max_window: 8,
            plan_epoch: 1,
            capabilities: 0,
            manifest_id: [0; 32],
            slice_sha256: [0; 32],
            owned_tap_layers: std::ptr::null(),
            n_owned_taps: 0,
        };
        let cb = AcrdStageCallbacks {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
            user_ctx: std::ptr::null_mut(),
            on_listening: None,
            on_forward: Some(mock_on_forward),
            on_stage_output_step: None,
            on_finalize_turn: None,
            on_reset: None,
            on_save_state: None,
            on_restore_state: None,
            on_chat_prepare_json: None,
            on_collect_taps: None,
        };
        assert_eq!(
            unsafe { acrd_serve_stage_tcp(&bad_srv, &stage_cfg, &cb, std::ptr::null()) },
            -1
        );
    }

    unsafe extern "C" fn mock_head_output_step(
        ctx: *mut c_void,
        req: *const AcrdForwardView,
        _sampling: *const AcrdSamplingParams,
        _max_draft: u32,
        out_res: *mut AcrdOutputStepResult,
        _err_buf: *mut c_char,
        _err_cap: usize,
    ) -> c_int {
        let m = unsafe { &mut *(ctx as *mut MockCtx) };
        let r = unsafe { &*req };
        let o = unsafe { &mut *out_res };
        if (r.op_flags & OP_FLAG_NO_HIDDEN_OUT) != 0 {
            assert_eq!(r.is_prefill, 1);
            assert!(r.hidden_in_f32.is_null());
            o.new_committed_pos = r.position + r.n_tokens;
            o.accepted_count = 0;
            o.upstream_rollback_tokens = 0;
            o.emitted = std::ptr::null();
            o.emitted_count = 0;
            o.next_window_tokens = std::ptr::null();
            o.next_window_len = 0;
            return 0;
        }
        assert_eq!(r.is_prefill, 1);
        assert_ne!(r.op_flags & accord_wire::OP_FLAG_TAIL_REDUCE, 0);
        assert!(!r.hidden_in_f32.is_null());
        let first_val = unsafe { *r.hidden_in_f32 };
        assert!((first_val - 0.5).abs() < 0.05);
        m.emitted.clear();
        m.emitted.push(AcrdEmittedToken {
            token_id: 888,
            item_flags: 0,
            piece_utf8: b"ho".as_ptr(),
            piece_len: 2,
        });
        m.next_tokens = vec![888, 889];
        o.new_committed_pos = r.position + r.n_tokens;
        o.accepted_count = 0;
        o.upstream_rollback_tokens = 0;
        o.emitted = m.emitted.as_ptr();
        o.emitted_count = m.emitted.len();
        o.next_window_tokens = m.next_tokens.as_ptr();
        o.next_window_len = m.next_tokens.len();
        0
    }

    #[test]
    fn c_abi_v4_head_output_caps_tail_reduce_no_hidden_out_and_stage_role_rejection() {
        use accord_wire::{OP_FLAG_TAIL_REDUCE, TapBlock, TapDescriptor};
        let secret = [0x33u8; 32];
        let listen = CString::new("127.0.0.1:0").unwrap();
        let peer_id = CString::new("host.stage_0").unwrap();

        // StageRole::Stage registering on_stage_output_step MUST fail closed (-1).
        let bad_srv = AcrdServerConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
            listen_addr: listen.as_ptr(),
            peer_id: peer_id.as_ptr(),
            allowed_initiator_id: std::ptr::null(),
            secret: secret.as_ptr(),
            secret_len: secret.len(),
            secret_file_path: std::ptr::null(),
            io_timeout_secs: 5,
            reserved0: 0,
            on_listening: None,
            on_listening_ctx: std::ptr::null_mut(),
        };
        let bad_stage_cfg = AcrdStageConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
            stage_id: 1,
            role: StageRole::Stage as u8,
            wire_quant: WireDType::Q8_0 as u8,
            max_slots: 1,
            reserved0: 0,
            first_layer: 4,
            end_layer: 8,
            hidden_dim: 64,
            hc_n: 1,
            max_chunk: 64,
            max_window: 8,
            plan_epoch: 1,
            capabilities: 0,
            manifest_id: [0; 32],
            slice_sha256: [0; 32],
            owned_tap_layers: std::ptr::null(),
            n_owned_taps: 0,
        };
        let bad_cb = AcrdStageCallbacks {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
            user_ctx: std::ptr::null_mut(),
            on_listening: None,
            on_forward: Some(mock_on_forward),
            on_stage_output_step: Some(mock_head_output_step),
            on_finalize_turn: None,
            on_reset: None,
            on_save_state: None,
            on_restore_state: None,
            on_chat_prepare_json: None,
            on_collect_taps: None,
        };
        assert_eq!(
            unsafe { acrd_serve_stage_tcp(&bad_srv, &bad_stage_cfg, &bad_cb, std::ptr::null()) },
            -1
        );

        // StageRole::Head with on_stage_output_step != NULL auto-advertises CAP_STAGE_OUTPUT_STEP | CAP_OUTPUT_HEAD.
        let (tx, rx) = mpsc::channel();
        let server = std::thread::spawn(move || {
            let listen = CString::new("127.0.0.1:0").unwrap();
            let peer_id = CString::new("host.stage_0").unwrap();
            let mut ctx = Box::new(MockCtx {
                port_tx: Some(tx),
                emitted: Vec::new(),
                next_tokens: Vec::new(),
            });
            let ctx_ptr = (&mut *ctx as *mut MockCtx) as *mut c_void;
            let srv_cfg = AcrdServerConfig {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
                listen_addr: listen.as_ptr(),
                peer_id: peer_id.as_ptr(),
                allowed_initiator_id: std::ptr::null(),
                secret: secret.as_ptr(),
                secret_len: secret.len(),
                secret_file_path: std::ptr::null(),
                io_timeout_secs: 10,
                reserved0: 0,
                on_listening: Some(mock_on_listening),
                on_listening_ctx: ctx_ptr,
            };
            let stage_cfg = AcrdStageConfig {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
                stage_id: 0,
                role: StageRole::Head as u8,
                wire_quant: WireDType::Q8_0 as u8,
                max_slots: 1,
                reserved0: 0,
                first_layer: 0,
                end_layer: 4,
                hidden_dim: 64,
                hc_n: 1,
                max_chunk: 64,
                max_window: 8,
                plan_epoch: 1,
                capabilities: accord_wire::CAP_IN_PLACE_HEAD_EMBED,
                manifest_id: [0x11; 32],
                slice_sha256: [0x22; 32],
                owned_tap_layers: std::ptr::null(),
                n_owned_taps: 0,
            };
            let cb = AcrdStageCallbacks {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
                user_ctx: ctx_ptr,
                on_listening: None,
                on_forward: Some(mock_on_forward),
                on_stage_output_step: Some(mock_head_output_step),
                on_finalize_turn: None,
                on_reset: None,
                on_save_state: None,
                on_restore_state: None,
                on_chat_prepare_json: None,
                on_collect_taps: None,
            };
            assert_eq!(
                unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) },
                0
            );
        });

        let port = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let bounds = FrameBounds::new(64, 1, 64, 8, 4).unwrap();
        let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let mut ch = AuthenticatedChannel::connect_initiator(
            stream,
            &secret,
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Head,
            "host_0",
            "host.stage_0",
            bounds,
        )
        .unwrap();

        ch.send_frame(WireOp::HelloReady, 0, &[]).unwrap();
        let (fh, pay) = ch.recv_frame().unwrap().unwrap();
        assert_eq!(fh.op, WireOp::HelloReady);
        let ready = ReadyAck::decode(pay).unwrap();
        assert_eq!(ready.role, StageRole::Head);
        assert_ne!(ready.capabilities & CAP_STAGE_OUTPUT_STEP, 0);
        assert_ne!(ready.capabilities & CAP_OUTPUT_HEAD, 0);

        let tap = TapBlock::from_f32(
            TapDescriptor {
                layer_id: 6,
                tap_order: 0,
                dtype: WireDType::Bf16,
                owner_stage_id: 1,
                tap_width: 64,
                n_rows: 4,
            },
            &vec![0.25f32; 4 * 64],
        )
        .unwrap();

        // 1. Intermediate drafter-feed call: WireDType::None + OP_FLAG_NO_HIDDEN_OUT + remote_taps.
        let feed_req = StageOutputStepReq {
            hdr: OpHeader::new(1, 1, 1, 0, 0, WireDType::None, OP_FLAG_NO_HIDDEN_OUT),
            rollback_tokens: 0,
            n_tokens: 4,
            row_width: 64,
            max_draft_tokens: 0,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repeat_penalty: 1.0,
            seed: 0,
            top_logprobs: 0,
            recent_tokens: Vec::new(),
            token_ids: vec![1, 2, 3, 4],
            remote_taps: vec![tap.clone()],
            hidden_encoded: Vec::new(),
            aux: Vec::new(),
        };
        ch.send_frame(
            WireOp::StageOutputStep,
            feed_req.wire_flags(),
            &feed_req.encode(64).unwrap(),
        )
        .unwrap();
        let (fh, pay) = ch.recv_frame().unwrap().unwrap();
        let feed_rsp = StageOutputStepRsp::decode(pay, fh.flags, 8).unwrap();
        assert!(feed_rsp.hdr.no_hidden_out());
        assert!(feed_rsp.emitted.is_empty());
        assert!(feed_rsp.next_window_tokens.is_empty());
        assert_eq!(feed_rsp.hdr.position, 4);

        // 2. Final chunk: OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE (1 hidden row, 4 tokens & taps).
        let mut one_row = Vec::new();
        encode_rows(WireDType::Q8_0, &vec![0.5f32; 64], 1, 64, &mut one_row).unwrap();
        let final_req = StageOutputStepReq {
            hdr: OpHeader::new(
                1,
                1,
                2,
                4,
                0,
                WireDType::Q8_0,
                OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE,
            ),
            rollback_tokens: 0,
            n_tokens: 4,
            row_width: 64,
            max_draft_tokens: 2,
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repeat_penalty: 1.0,
            seed: 0,
            top_logprobs: 0,
            recent_tokens: Vec::new(),
            token_ids: vec![5, 6, 7, 8],
            remote_taps: vec![tap],
            hidden_encoded: one_row,
            aux: Vec::new(),
        };
        ch.send_frame(
            WireOp::StageOutputStep,
            final_req.wire_flags(),
            &final_req.encode(64).unwrap(),
        )
        .unwrap();
        let (fh, pay) = ch.recv_frame().unwrap().unwrap();
        let final_rsp = StageOutputStepRsp::decode(pay, fh.flags, 8).unwrap();
        assert!(!final_rsp.hdr.no_hidden_out());
        assert_eq!(final_rsp.emitted[0].token_id, 888);
        assert_eq!(final_rsp.next_window_tokens, vec![888, 889]);
        assert_eq!(final_rsp.hdr.position, 8);

        let sd = ShutdownReq {
            hdr: OpHeader::control(1, 1, 3, 8, 0),
        };
        ch.send_frame(WireOp::Shutdown, 0, &sd.encode().unwrap()).unwrap();
        let (fh, _) = ch.recv_frame().unwrap().unwrap();
        assert_eq!(fh.op, WireOp::Shutdown);
        server.join().unwrap();
    }
}
