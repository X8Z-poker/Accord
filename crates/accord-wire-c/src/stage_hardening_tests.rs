//! Unit tests covering stage worker bounds, session state machine invariants, and pre-auth timeout.
//!
//! Verifies rejection of oversized `n_tokens`, stale `plan_epoch`, out-of-range `slot_id`,
//! non-monotonic `(req_id, op_seq)`, `EpochTainted` quarantine and `ResetSession` recovery,
//! `WireDType::None` on non-`Head` roles, `FinalizeTurn` `row_width` mismatch, `ErrorRsp` on
//! NaN/malformed frames, and strict wall-clock pre-auth handshake timeout with post-auth restore.

use crate::stoppable_io::StoppableStream;
use crate::tcp_server::{ServerSpec, serve_authenticated_tcp_with_pre_auth_timeout};
use crate::{
    ACRD_CABI_VERSION, AcrdEmittedToken, AcrdForwardView, AcrdOutputStepResult, AcrdSamplingParams,
    AcrdServerConfig, AcrdStageCallbacks, AcrdStageConfig, acrd_serve_stage_tcp,
};
use accord_wire::{
    AuthenticatedChannel, CAP_IN_PLACE_HEAD_EMBED, CAP_NO_HIDDEN_OUT, CAP_OUTPUT_HEAD,
    CAP_STAGE_OUTPUT_STEP, EdgeKind, ErrorRspPayload, FLAG_HAS_TOKEN_IDS, FinalizeTurnReq,
    ForwardWindowReq, FrameBounds, NO_PENDING_TOKEN, OP_FLAG_FLUSHED, OP_FLAG_NO_HIDDEN_OUT,
    OP_FLAG_PREFILL_FINAL, OpHeader, PrefillChunkReq, RESET_ALL_SLOTS, ReadyAck, ResetSessionReq,
    ResetSessionRsp, ShutdownReq, StageOutputStepReq, StageRole, WireDType, WireErrorCode, WireOp,
    encode_rows,
};
use std::ffi::{CString, c_char, c_int, c_void};
use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

struct TestCtx {
    port_tx: Option<mpsc::Sender<u16>>,
    forward_calls: Arc<AtomicUsize>,
    step_calls: Arc<AtomicUsize>,
    fail_next_forward: Arc<AtomicBool>,
    emitted: Vec<AcrdEmittedToken>,
}

unsafe extern "C" fn test_on_listening(ctx: *mut c_void, port: u16) {
    let c = unsafe { &mut *(ctx as *mut TestCtx) };
    if let Some(tx) = c.port_tx.take() {
        let _ = tx.send(port);
    }
}

unsafe extern "C" fn test_on_forward(
    ctx: *mut c_void,
    req: *const AcrdForwardView,
    out_hidden: *mut f32,
    out_cap: usize,
    out_rows: *mut u32,
    out_new_pos: *mut u32,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int {
    let c = unsafe { &mut *(ctx as *mut TestCtx) };
    c.forward_calls.fetch_add(1, Ordering::SeqCst);
    if c.fail_next_forward.swap(false, Ordering::SeqCst) {
        let msg = b"injected forward failure\0";
        let n = msg.len().min(err_cap);
        unsafe { std::ptr::copy_nonoverlapping(msg.as_ptr() as *const c_char, err_buf, n) };
        return -1;
    }
    let r = unsafe { &*req };
    unsafe { *out_new_pos = r.position + r.n_tokens };
    if (r.op_flags & OP_FLAG_NO_HIDDEN_OUT) != 0 {
        unsafe { *out_rows = 0 };
        return 0;
    }
    let elems = (r.n_tokens as usize) * (r.row_width as usize);
    assert!(elems <= out_cap);
    unsafe { std::slice::from_raw_parts_mut(out_hidden, elems).fill(0.25) };
    unsafe { *out_rows = r.n_tokens };
    0
}

unsafe extern "C" fn test_on_step(
    ctx: *mut c_void,
    req: *const AcrdForwardView,
    _sampling: *const AcrdSamplingParams,
    _max_draft: u32,
    out_res: *mut AcrdOutputStepResult,
    _err_buf: *mut c_char,
    _err_cap: usize,
) -> c_int {
    let c = unsafe { &mut *(ctx as *mut TestCtx) };
    c.step_calls.fetch_add(1, Ordering::SeqCst);
    let r = unsafe { &*req };
    let o = unsafe { &mut *out_res };
    if (r.op_flags & OP_FLAG_NO_HIDDEN_OUT) != 0 {
        o.new_committed_pos = r.position + r.n_tokens;
        o.emitted_count = 0;
        return 0;
    }
    c.emitted.clear();
    c.emitted.push(AcrdEmittedToken {
        token_id: 42,
        item_flags: 0,
        piece_utf8: b"x".as_ptr(),
        piece_len: 1,
    });
    o.new_committed_pos = r.position + 1;
    o.emitted = c.emitted.as_ptr();
    o.emitted_count = 1;
    0
}

fn spawn_stage(
    role: StageRole,
    max_chunk: u32,
    max_window: u32,
    max_slots: u16,
    secret: [u8; 32],
) -> (
    u16,
    Arc<AtomicUsize>,
    Arc<AtomicUsize>,
    Arc<AtomicBool>,
    std::thread::JoinHandle<i32>,
) {
    let (tx, rx) = mpsc::channel();
    let forward_calls = Arc::new(AtomicUsize::new(0));
    let step_calls = Arc::new(AtomicUsize::new(0));
    let fail_next = Arc::new(AtomicBool::new(false));
    let fc = Arc::clone(&forward_calls);
    let sc = Arc::clone(&step_calls);
    let fnx = Arc::clone(&fail_next);
    let handle = std::thread::spawn(move || {
        let listen = CString::new("127.0.0.1:0").unwrap();
        let peer_id = CString::new("node0.stage_t").unwrap();
        let mut ctx = Box::new(TestCtx {
            port_tx: Some(tx),
            forward_calls: fc,
            step_calls: sc,
            fail_next_forward: fnx,
            emitted: Vec::new(),
        });
        let ctx_ptr = (&mut *ctx as *mut TestCtx) as *mut c_void;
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
            on_listening: Some(test_on_listening),
            on_listening_ctx: ctx_ptr,
        };
        let caps = if role == StageRole::Stage {
            CAP_NO_HIDDEN_OUT
        } else {
            CAP_NO_HIDDEN_OUT | CAP_OUTPUT_HEAD | CAP_STAGE_OUTPUT_STEP
        };
        let stage_cfg = AcrdStageConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
            stage_id: 0,
            role: role as u8,
            wire_quant: WireDType::F32 as u8,
            max_slots,
            reserved0: 0,
            first_layer: 0,
            end_layer: 4,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk,
            max_window,
            plan_epoch: 1,
            capabilities: caps,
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
            on_forward: Some(test_on_forward),
            on_stage_output_step: (role != StageRole::Stage).then_some(test_on_step),
            on_finalize_turn: None,
            on_reset: None,
            on_save_state: None,
            on_restore_state: None,
            on_chat_prepare_json: None,
            on_collect_taps: None,
        };
        unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) }
    });
    let port = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    (port, forward_calls, step_calls, fail_next, handle)
}

fn connect_client(
    port: u16,
    role: StageRole,
    secret: &[u8; 32],
    bounds: FrameBounds,
) -> AuthenticatedChannel<TcpStream> {
    let stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    AuthenticatedChannel::connect_initiator(
        stream,
        secret,
        EdgeKind::HostToWorker,
        StageRole::Host,
        role,
        "host_0",
        "node0.stage_t",
        bounds,
    )
    .unwrap()
}

fn recv_error(ch: &mut AuthenticatedChannel<TcpStream>) -> ErrorRspPayload {
    let (fh, pay) = ch.recv_frame().unwrap().unwrap();
    assert_eq!(fh.op, WireOp::ErrorRsp, "expected ErrorRsp, got {:?}", fh.op);
    ErrorRspPayload::decode(pay).unwrap()
}

fn shutdown_server(ch: &mut AuthenticatedChannel<TcpStream>, epoch: u64, req_id: u64, op_seq: u64) {
    let sd = ShutdownReq {
        hdr: OpHeader::control(epoch, req_id, op_seq, 0, 0),
    };
    ch.send_frame(WireOp::Shutdown, 0, &sd.encode().unwrap()).unwrap();
    let (fh, _) = ch.recv_frame().unwrap().unwrap();
    assert_eq!(fh.op, WireOp::Shutdown);
}

#[test]
fn rejects_oversized_n_tokens_before_allocation_or_callback() {
    let secret = [0x55u8; 32];
    let (port, fwd_calls, step_calls, _, srv) = spawn_stage(StageRole::Head, 4, 2, 1, secret);
    let client_bounds = FrameBounds::new(32, 1, 64, 64, 16).unwrap();
    let mut ch = connect_client(port, StageRole::Head, &secret, client_bounds);

    // 1. PrefillChunk with n_tokens = 10_000 (WireDType::None + huge n_tokens) rejected via peek.
    let mut raw_pf = Vec::new();
    let pf_hdr = OpHeader::new(1, 1, 1, 0, 0, WireDType::None, 0);
    raw_pf.extend_from_slice(&pf_hdr.encode().unwrap());
    raw_pf.extend_from_slice(&10_000u32.to_le_bytes()); // n_tokens > max_chunk (4)
    raw_pf.extend_from_slice(&32u32.to_le_bytes()); // row_width
    raw_pf.extend_from_slice(&0u32.to_le_bytes()); // n_taps
    ch.send_frame(WireOp::PrefillChunk, FLAG_HAS_TOKEN_IDS, &raw_pf).unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::BoundsExceeded);

    // 2. ForwardWindow with n_tokens = 3 > max_window (2).
    let fw = ForwardWindowReq {
        hdr: OpHeader::new(1, 1, 2, 0, 0, WireDType::None, 0),
        rollback_tokens: 0,
        n_tokens: 3,
        row_width: 32,
        requested_taps: Vec::new(),
        token_ids: vec![1, 2, 3],
        hidden_encoded: Vec::new(),
        aux: Vec::new(),
    };
    ch.send_frame(WireOp::ForwardWindow, fw.wire_flags(), &fw.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::BoundsExceeded);

    // 3. StageOutputStep decode-mode with n_tokens = 3 > max_window (2).
    let step_dec = StageOutputStepReq {
        hdr: OpHeader::new(1, 1, 3, 0, 0, WireDType::None, 0),
        rollback_tokens: 0,
        n_tokens: 3,
        row_width: 32,
        max_draft_tokens: 0,
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        repeat_penalty: 1.0,
        seed: 0,
        top_logprobs: 0,
        recent_tokens: Vec::new(),
        token_ids: vec![1, 2, 3],
        remote_taps: Vec::new(),
        hidden_encoded: Vec::new(),
        aux: Vec::new(),
    };
    ch.send_frame(
        WireOp::StageOutputStep,
        step_dec.wire_flags(),
        &step_dec.encode(32).unwrap(),
    )
    .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::BoundsExceeded);

    // 4. StageOutputStep prefill-mode with n_tokens = 5 > max_chunk (4) (even with raw header).
    let mut raw_step = vec![0u8; StageOutputStepReq::FIXED_BYTES];
    let st_hdr = OpHeader::new(1, 1, 4, 0, 0, WireDType::None, OP_FLAG_PREFILL_FINAL);
    raw_step[..32].copy_from_slice(&st_hdr.encode().unwrap());
    raw_step[36..40].copy_from_slice(&5_000_000u32.to_le_bytes()); // n_tokens >> max_chunk
    raw_step[40..44].copy_from_slice(&32u32.to_le_bytes());
    ch.send_frame(WireOp::StageOutputStep, FLAG_HAS_TOKEN_IDS, &raw_step)
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::BoundsExceeded);

    assert_eq!(fwd_calls.load(Ordering::SeqCst), 0);
    assert_eq!(step_calls.load(Ordering::SeqCst), 0);
    shutdown_server(&mut ch, 1, 1, 5);
    assert_eq!(srv.join().unwrap(), 0);
}

#[test]
fn enforces_epoch_slot_sequence_dtype_role_finalize_and_taint_recovery() {
    let secret = [0x66u8; 32];
    let (port, fwd_calls, _, fail_next, srv) = spawn_stage(StageRole::Tail, 4, 2, 2, secret);
    let bounds = FrameBounds::new(32, 1, 4, 2, 1).unwrap();
    let mut ch = connect_client(port, StageRole::Tail, &secret, bounds);

    let mut enc_row = Vec::new();
    encode_rows(WireDType::F32, &[0.5f32; 32], 1, 32, &mut enc_row).unwrap();

    // Wrong plan_epoch -> EpochMismatch.
    let bad_ep = PrefillChunkReq {
        hdr: OpHeader::new(9, 1, 1, 0, 0, WireDType::F32, 0),
        n_tokens: 1,
        row_width: 32,
        requested_taps: Vec::new(),
        token_ids: Vec::new(),
        hidden_encoded: enc_row.clone(),
        aux: Vec::new(),
    };
    ch.send_frame(WireOp::PrefillChunk, bad_ep.wire_flags(), &bad_ep.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::EpochMismatch);

    // Out-of-range slot_id -> BoundsExceeded.
    let bad_slot = PrefillChunkReq {
        hdr: OpHeader::new(1, 1, 1, 0, 2, WireDType::F32, 0),
        ..bad_ep.clone()
    };
    ch.send_frame(WireOp::PrefillChunk, bad_slot.wire_flags(), &bad_slot.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::BoundsExceeded);

    // WireDType::None on Tail -> ProtocolViolation.
    let bad_dtype = PrefillChunkReq {
        hdr: OpHeader::new(1, 1, 1, 0, 0, WireDType::None, 0),
        n_tokens: 1,
        row_width: 32,
        requested_taps: Vec::new(),
        token_ids: vec![7],
        hidden_encoded: Vec::new(),
        aux: Vec::new(),
    };
    ch.send_frame(WireOp::PrefillChunk, bad_dtype.wire_flags(), &bad_dtype.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::ProtocolViolation);

    // WireDType::None on Tail StageOutputStep -> ProtocolViolation.
    let bad_step_dtype = StageOutputStepReq {
        hdr: OpHeader::new(1, 1, 1, 0, 0, WireDType::None, OP_FLAG_NO_HIDDEN_OUT),
        rollback_tokens: 0,
        n_tokens: 1,
        row_width: 32,
        max_draft_tokens: 0,
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        repeat_penalty: 1.0,
        seed: 0,
        top_logprobs: 0,
        recent_tokens: Vec::new(),
        token_ids: vec![7],
        remote_taps: Vec::new(),
        hidden_encoded: Vec::new(),
        aux: Vec::new(),
    };
    ch.send_frame(
        WireOp::StageOutputStep,
        bad_step_dtype.wire_flags(),
        &bad_step_dtype.encode(32).unwrap(),
    )
    .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::ProtocolViolation);

    // Malformed truncated PrefillChunk -> ProtocolViolation without dropping TCP.
    ch.send_frame(WireOp::PrefillChunk, FLAG_HAS_TOKEN_IDS, &[0u8; 4])
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::ProtocolViolation);

    // FinalizeTurn with WireDType::None flush on Tail -> ProtocolViolation.
    let bad_fin_dtype = FinalizeTurnReq::flush(
        OpHeader::new(1, 1, 1, 0, 0, WireDType::None, OP_FLAG_FLUSHED),
        7,
        32,
        Vec::new(),
    );
    ch.send_frame(
        WireOp::FinalizeTurn,
        bad_fin_dtype.wire_flags(),
        &bad_fin_dtype.encode().unwrap(),
    )
    .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::ProtocolViolation);

    // FinalizeTurn with mismatched row_width -> ProtocolViolation.
    let bad_fin_rw = FinalizeTurnReq::no_flush(OpHeader::control(1, 1, 1, 0, 0), 64);
    ch.send_frame(
        WireOp::FinalizeTurn,
        bad_fin_rw.wire_flags(),
        &bad_fin_rw.encode().unwrap(),
    )
    .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::ProtocolViolation);
    let _ = NO_PENDING_TOKEN;

    // NaN payload -> NonFiniteData without dropping TCP.
    let mut nan_row = vec![0u8; 32 * 4];
    nan_row[0..4].copy_from_slice(&f32::NAN.to_le_bytes());
    let nan_req = PrefillChunkReq {
        hdr: OpHeader::new(1, 1, 1, 0, 0, WireDType::F32, 0),
        n_tokens: 1,
        row_width: 32,
        requested_taps: Vec::new(),
        token_ids: Vec::new(),
        hidden_encoded: nan_row,
        aux: Vec::new(),
    };
    ch.send_frame(WireOp::PrefillChunk, nan_req.wire_flags(), &nan_req.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::NonFiniteData);

    // Valid PrefillChunk (req=1, op=2) commits sequence.
    let ok_req = PrefillChunkReq {
        hdr: OpHeader::new(1, 1, 2, 0, 0, WireDType::F32, OP_FLAG_NO_HIDDEN_OUT),
        ..bad_ep.clone()
    };
    ch.send_frame(WireOp::PrefillChunk, ok_req.wire_flags(), &ok_req.encode(32).unwrap())
        .unwrap();
    assert_eq!(ch.recv_frame().unwrap().unwrap().0.op, WireOp::PrefillChunk);

    // Replayed op_seq -> ProtocolViolation.
    ch.send_frame(WireOp::PrefillChunk, ok_req.wire_flags(), &ok_req.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::ProtocolViolation);

    // Stale req_id -> ProtocolViolation.
    let stale_req = PrefillChunkReq {
        hdr: OpHeader::new(1, 0, 99, 1, 0, WireDType::F32, OP_FLAG_NO_HIDDEN_OUT),
        ..bad_ep.clone()
    };
    ch.send_frame(WireOp::PrefillChunk, stale_req.wire_flags(), &stale_req.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::ProtocolViolation);

    // Callback error taints session -> subsequent ops return EpochTainted.
    fail_next.store(true, Ordering::SeqCst);
    let fail_req = PrefillChunkReq {
        hdr: OpHeader::new(1, 1, 3, 1, 0, WireDType::F32, OP_FLAG_NO_HIDDEN_OUT),
        ..bad_ep.clone()
    };
    ch.send_frame(WireOp::PrefillChunk, fail_req.wire_flags(), &fail_req.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::InternalError);

    let after_fail = PrefillChunkReq {
        hdr: OpHeader::new(1, 1, 4, 1, 0, WireDType::F32, OP_FLAG_NO_HIDDEN_OUT),
        ..bad_ep.clone()
    };
    ch.send_frame(
        WireOp::PrefillChunk,
        after_fail.wire_flags(),
        &after_fail.encode(32).unwrap(),
    )
    .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::EpochTainted);

    // LeaderChatPrepare while tainted -> EpochTainted.
    ch.send_frame(WireOp::LeaderChatPrepare, 0, b"{}").unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::EpochTainted);

    // ResetSession with same epoch while tainted -> EpochMismatch.
    let same_ep_reset = ResetSessionReq::new(OpHeader::control(1, 2, 1, 0, RESET_ALL_SLOTS), false);
    ch.send_frame(WireOp::ResetSession, 0, &same_ep_reset.encode().unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::EpochMismatch);

    // ResetSession with single slot while tainted -> ProtocolViolation.
    let one_slot_reset = ResetSessionReq::new(OpHeader::control(2, 2, 1, 0, 0), false);
    ch.send_frame(WireOp::ResetSession, 0, &one_slot_reset.encode().unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::ProtocolViolation);

    // ResetSession with newer epoch + RESET_ALL_SLOTS lifts taint and updates HelloReady epoch.
    let good_reset = ResetSessionReq::new(OpHeader::control(2, 2, 1, 0, RESET_ALL_SLOTS), true);
    ch.send_frame(WireOp::ResetSession, 0, &good_reset.encode().unwrap())
        .unwrap();
    let (fh, pay) = ch.recv_frame().unwrap().unwrap();
    assert_eq!(fh.op, WireOp::ResetSession);
    let rrsp = ResetSessionRsp::decode(pay).unwrap();
    assert_eq!(rrsp.hdr.plan_epoch, 2);
    assert!(rrsp.quarantine_lifted);
    assert!(rrsp.cleared_snapshots);

    ch.send_frame(WireOp::HelloReady, 0, &[]).unwrap();
    let (_, ready_pay) = ch.recv_frame().unwrap().unwrap();
    assert_eq!(ReadyAck::decode(ready_pay).unwrap().plan_epoch, 2);

    // Next request at epoch 2 succeeds.
    let ep2_req = PrefillChunkReq {
        hdr: OpHeader::new(2, 2, 2, 0, 0, WireDType::F32, OP_FLAG_NO_HIDDEN_OUT),
        ..bad_ep
    };
    ch.send_frame(WireOp::PrefillChunk, ep2_req.wire_flags(), &ep2_req.encode(32).unwrap())
        .unwrap();
    assert_eq!(ch.recv_frame().unwrap().unwrap().0.op, WireOp::PrefillChunk);
    assert_eq!(fwd_calls.load(Ordering::SeqCst), 3);

    shutdown_server(&mut ch, 2, 2, 3);
    assert_eq!(srv.join().unwrap(), 0);
}

#[test]
fn pre_auth_deadline_drops_idle_and_trickle_peers_and_restores_post_auth_timeout() {
    // 1. Unit check: StoppableStream::with_deadline stops 1-byte trickle reads at the deadline,
    //    and restore_io_timeout restores the longer post-auth read timeout.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let client_th = std::thread::spawn(move || {
        let mut s = TcpStream::connect(addr).unwrap();
        for _ in 0..20 {
            if s.write_all(&[0xAB]).is_err() {
                break;
            }
            std::thread::sleep(Duration::from_millis(40));
        }
    });
    let (srv_sock, _) = listener.accept().unwrap();
    let mut wrapped = StoppableStream::with_deadline(
        srv_sock,
        None,
        Duration::from_secs(30),
        Duration::from_millis(200),
    );
    let mut buf = [0u8; 64];
    let t0 = Instant::now();
    let err = wrapped.read_exact(&mut buf).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::TimedOut);
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "trickle read bypassed pre-auth deadline: {:?}",
        t0.elapsed()
    );
    wrapped.restore_io_timeout(Duration::from_secs(30));
    assert_eq!(
        wrapped.tcp_stream().read_timeout().unwrap(),
        Some(Duration::from_secs(30))
    );
    let _ = client_th.join();

    // Also verify new() helper for default non-deadline streams.
    let (s1, _s2) = {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let a = l.local_addr().unwrap();
        let c = TcpStream::connect(a).unwrap();
        let (s, _) = l.accept().unwrap();
        (s, c)
    };
    let plain = StoppableStream::new(s1, None, Duration::from_secs(12));
    assert_eq!(
        plain.tcp_stream().read_timeout().unwrap(),
        Some(Duration::from_secs(12))
    );

    // 2. End-to-end: idle unauthenticated socket times out quickly (200 ms) despite 30 s
    //    io_timeout, letting a legitimate peer connect and authenticate right after.
    let secret = [0x77u8; 32];
    let stop = Arc::new(AtomicU8::new(0));
    let stop_bg = Arc::clone(&stop);
    let (port_tx, port_rx) = mpsc::channel();
    let observed_post_auth_timeouts =
        Arc::new(std::sync::Mutex::new(None::<(Option<Duration>, Option<Duration>)>));
    let obs_bg = Arc::clone(&observed_post_auth_timeouts);

    unsafe extern "C" fn on_listen_u16(ctx: *mut c_void, port: u16) {
        let tx = unsafe { &mut *(ctx as *mut Option<mpsc::Sender<u16>>) };
        if let Some(ch) = tx.take() {
            let _ = ch.send(port);
        }
    }

    let srv_th = std::thread::spawn(move || {
        let listen = CString::new("127.0.0.1:0").unwrap();
        let peer_id = CString::new("node0.preauth").unwrap();
        let mut tx_box = Box::new(Some(port_tx));
        let srv_cfg = AcrdServerConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
            listen_addr: listen.as_ptr(),
            peer_id: peer_id.as_ptr(),
            allowed_initiator_id: std::ptr::null(),
            secret: secret.as_ptr(),
            secret_len: secret.len(),
            secret_file_path: std::ptr::null(),
            io_timeout_secs: 30,
            reserved0: 0,
            on_listening: Some(on_listen_u16),
            on_listening_ctx: (&mut *tx_box as *mut Option<mpsc::Sender<u16>>) as *mut c_void,
        };
        let spec = ServerSpec {
            default_peer_id: None,
            responder_role: StageRole::Stage,
            allowed_initiator_roles: vec![StageRole::Host],
            bounds: FrameBounds::new(32, 1, 4, 2, 1).unwrap(),
            default_io_timeout_secs: 30,
            fallback_on_listening: None,
            fallback_on_listening_ctx: std::ptr::null_mut(),
        };
        serve_authenticated_tcp_with_pre_auth_timeout(
            &srv_cfg,
            spec,
            Some(&*stop_bg),
            Duration::from_millis(200),
            |ch, fh, pay| {
                *obs_bg.lock().unwrap() = Some((
                    ch.stream_mut().read_timeout().unwrap(),
                    ch.stream_mut().write_timeout().unwrap(),
                ));
                ch.send_frame(fh.op, 0, pay)?;
                Ok(true)
            },
        )
        .unwrap();
    });

    let port = port_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let _idle_attacker = TcpStream::connect(("127.0.0.1", port)).unwrap();
    std::thread::sleep(Duration::from_millis(30));

    let t_start = Instant::now();
    let legit_stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    let mut ch = AuthenticatedChannel::connect_initiator(
        legit_stream,
        &secret,
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        "host_0",
        "node0.preauth",
        FrameBounds::new(32, 1, 4, 2, 1).unwrap(),
    )
    .unwrap();
    ch.send_frame(WireOp::Ping, 0, b"hi").unwrap();
    let (fh, pay) = ch.recv_frame().unwrap().unwrap();
    assert_eq!(fh.op, WireOp::Ping);
    assert_eq!(pay, b"hi");
    assert!(
        t_start.elapsed() < Duration::from_secs(3),
        "legitimate peer was stalled by idle attacker: {:?}",
        t_start.elapsed()
    );
    // With stop_flag active, socket read_timeout is restored to the 200 ms poll slice (with 30 s
    // cumulative io_timeout) and write_timeout is restored to the full 30 s.
    assert_eq!(
        *observed_post_auth_timeouts.lock().unwrap(),
        Some((Some(Duration::from_millis(200)), Some(Duration::from_secs(30))))
    );
    srv_th.join().unwrap();
}

#[test]
fn single_stage_tail_with_in_place_embed_accepts_none_dtype_and_multistage_tail_rejects() {
    fn spawn_tail(first_layer: u32, extra_caps: u64, secret: [u8; 32]) -> (u16, std::thread::JoinHandle<i32>) {
        let (tx, rx) = mpsc::channel();
        let h = std::thread::spawn(move || {
            let listen = CString::new("127.0.0.1:0").unwrap();
            let peer_id = CString::new("node0.stage_t").unwrap();
            let mut ctx = Box::new(TestCtx {
                port_tx: Some(tx),
                forward_calls: Arc::new(AtomicUsize::new(0)),
                step_calls: Arc::new(AtomicUsize::new(0)),
                fail_next_forward: Arc::new(AtomicBool::new(false)),
                emitted: Vec::new(),
            });
            let ctx_ptr = (&mut *ctx as *mut TestCtx) as *mut c_void;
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
                on_listening: Some(test_on_listening),
                on_listening_ctx: ctx_ptr,
            };
            let stage_cfg = AcrdStageConfig {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
                stage_id: 0,
                role: StageRole::Tail as u8,
                wire_quant: WireDType::F32 as u8,
                max_slots: 1,
                reserved0: 0,
                first_layer,
                end_layer: first_layer + 4,
                hidden_dim: 32,
                hc_n: 1,
                max_chunk: 4,
                max_window: 2,
                plan_epoch: 1,
                capabilities: CAP_NO_HIDDEN_OUT | CAP_OUTPUT_HEAD | CAP_STAGE_OUTPUT_STEP | extra_caps,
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
                on_forward: Some(test_on_forward),
                on_stage_output_step: Some(test_on_step),
                on_finalize_turn: None,
                on_reset: None,
                on_save_state: None,
                on_restore_state: None,
                on_chat_prepare_json: None,
                on_collect_taps: None,
            };
            unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) }
        });
        (rx.recv_timeout(Duration::from_secs(5)).unwrap(), h)
    }

    let secret = [0x88u8; 32];
    let bounds = FrameBounds::new(32, 1, 4, 2, 1).unwrap();

    // 1. Single-stage Tail (first_layer == 0 + CAP_IN_PLACE_HEAD_EMBED) accepts WireDType::None.
    let (port, srv) = spawn_tail(0, CAP_IN_PLACE_HEAD_EMBED, secret);
    let mut ch = connect_client(port, StageRole::Tail, &secret, bounds);
    let pf = PrefillChunkReq {
        hdr: OpHeader::new(1, 1, 1, 0, 0, WireDType::None, OP_FLAG_NO_HIDDEN_OUT),
        n_tokens: 2,
        row_width: 32,
        requested_taps: Vec::new(),
        token_ids: vec![1, 2],
        hidden_encoded: Vec::new(),
        aux: Vec::new(),
    };
    ch.send_frame(WireOp::PrefillChunk, pf.wire_flags(), &pf.encode(32).unwrap())
        .unwrap();
    assert_eq!(ch.recv_frame().unwrap().unwrap().0.op, WireOp::PrefillChunk);

    let step = StageOutputStepReq {
        hdr: OpHeader::new(1, 1, 2, 2, 0, WireDType::None, OP_FLAG_PREFILL_FINAL),
        rollback_tokens: 0,
        n_tokens: 1,
        row_width: 32,
        max_draft_tokens: 0,
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        repeat_penalty: 1.0,
        seed: 0,
        top_logprobs: 0,
        recent_tokens: Vec::new(),
        token_ids: vec![3],
        remote_taps: Vec::new(),
        hidden_encoded: Vec::new(),
        aux: Vec::new(),
    };
    ch.send_frame(WireOp::StageOutputStep, step.wire_flags(), &step.encode(32).unwrap())
        .unwrap();
    assert_eq!(ch.recv_frame().unwrap().unwrap().0.op, WireOp::StageOutputStep);

    let fin = FinalizeTurnReq::flush(
        OpHeader::new(1, 1, 3, 3, 0, WireDType::None, OP_FLAG_FLUSHED),
        4,
        32,
        Vec::new(),
    );
    ch.send_frame(WireOp::FinalizeTurn, fin.wire_flags(), &fin.encode().unwrap())
        .unwrap();
    assert_eq!(ch.recv_frame().unwrap().unwrap().0.op, WireOp::FinalizeTurn);
    shutdown_server(&mut ch, 1, 1, 4);
    assert_eq!(srv.join().unwrap(), 0);

    // 2. Multi-stage Tail (first_layer > 0) still rejects WireDType::None even with the cap bit.
    let (port2, srv2) = spawn_tail(4, CAP_IN_PLACE_HEAD_EMBED, secret);
    let mut ch2 = connect_client(port2, StageRole::Tail, &secret, bounds);
    ch2.send_frame(WireOp::PrefillChunk, pf.wire_flags(), &pf.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch2).code, WireErrorCode::ProtocolViolation);
    ch2.send_frame(WireOp::StageOutputStep, step.wire_flags(), &step.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch2).code, WireErrorCode::ProtocolViolation);
    ch2.send_frame(WireOp::FinalizeTurn, fin.wire_flags(), &fin.encode().unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch2).code, WireErrorCode::ProtocolViolation);
    shutdown_server(&mut ch2, 1, 1, 4);
    assert_eq!(srv2.join().unwrap(), 0);
}

#[test]
fn direct_activation_and_tap_encode_wire_parity_and_nan_taint() {
    use crate::AcrdTapOut;
    use accord_wire::{
        ActivationRsp, FinalizeTurnRsp, TapBlock, TapDescriptor,
        encode_activation_rsp_from_slices_into,
    };

    struct ParityCtx {
        port_tx: Option<mpsc::Sender<u16>>,
        nan_hidden: Arc<AtomicBool>,
        nan_tap: Arc<AtomicBool>,
        tap_data0: Vec<f32>,
        tap_data1: Vec<f32>,
        tap_outs: Vec<AcrdTapOut>,
    }

    unsafe extern "C" fn on_listen(ctx: *mut c_void, port: u16) {
        let c = unsafe { &mut *(ctx as *mut ParityCtx) };
        if let Some(tx) = c.port_tx.take() {
            let _ = tx.send(port);
        }
    }

    unsafe extern "C" fn on_fwd(
        ctx: *mut c_void,
        req: *const AcrdForwardView,
        out_hidden: *mut f32,
        out_cap: usize,
        out_rows: *mut u32,
        out_new_pos: *mut u32,
        _err_buf: *mut c_char,
        _err_cap: usize,
    ) -> c_int {
        let c = unsafe { &mut *(ctx as *mut ParityCtx) };
        let r = unsafe { &*req };
        unsafe { *out_new_pos = r.position + r.n_tokens };
        let elems = (r.n_tokens as usize) * (r.row_width as usize);
        assert!(elems <= out_cap);
        let dst = unsafe { std::slice::from_raw_parts_mut(out_hidden, elems) };
        for (i, v) in dst.iter_mut().enumerate() {
            *v = (i as f32 - 16.0) * 0.125;
        }
        if c.nan_hidden.swap(false, Ordering::SeqCst) {
            dst[0] = f32::NAN;
        }
        unsafe { *out_rows = r.n_tokens };
        0
    }

    unsafe extern "C" fn on_taps(
        ctx: *mut c_void,
        req: *const AcrdForwardView,
        out_taps: *mut *const AcrdTapOut,
        out_n_taps: *mut usize,
        _err_buf: *mut c_char,
        _err_cap: usize,
    ) -> c_int {
        let c = unsafe { &mut *(ctx as *mut ParityCtx) };
        let r = unsafe { &*req };
        let elems = (r.n_tokens as usize) * (r.row_width as usize);
        c.tap_data0 = (0..elems).map(|i| (i as f32) * 0.25 - 2.0).collect();
        c.tap_data1 = (0..elems).map(|i| (i as f32) * -0.0625 + 1.5).collect();
        if c.nan_tap.swap(false, Ordering::SeqCst) {
            c.tap_data1[elems - 1] = f32::INFINITY;
        }
        c.tap_outs.clear();
        c.tap_outs.push(AcrdTapOut {
            layer_id: 2,
            tap_order: 0,
            _pad0: 0,
            _pad1: 0,
            tap_width: r.row_width,
            n_rows: r.n_tokens,
            data_f32: c.tap_data0.as_ptr(),
        });
        c.tap_outs.push(AcrdTapOut {
            layer_id: 3,
            tap_order: 1,
            _pad0: 0,
            _pad1: 0,
            tap_width: r.row_width,
            n_rows: r.n_tokens,
            data_f32: c.tap_data1.as_ptr(),
        });
        unsafe {
            *out_taps = c.tap_outs.as_ptr();
            *out_n_taps = c.tap_outs.len();
        }
        0
    }

    unsafe extern "C" fn on_fin(
        _ctx: *mut c_void,
        _slot_id: u16,
        position: u32,
        _tok: u32,
        _in_ptr: *const f32,
        out_ptr: *mut f32,
        out_cap: usize,
        out_flushed: *mut u8,
        out_final_pos: *mut u32,
        _err_buf: *mut c_char,
        _err_cap: usize,
    ) -> c_int {
        assert!(out_cap >= 32);
        let dst = unsafe { std::slice::from_raw_parts_mut(out_ptr, 32) };
        for (i, v) in dst.iter_mut().enumerate() {
            *v = (i as f32) * 0.5 - 4.0;
        }
        unsafe {
            *out_flushed = 1;
            *out_final_pos = position + 1;
        }
        0
    }

    let secret = [0x99u8; 32];
    let nan_hidden = Arc::new(AtomicBool::new(false));
    let nan_tap = Arc::new(AtomicBool::new(false));
    let nh_bg = Arc::clone(&nan_hidden);
    let nt_bg = Arc::clone(&nan_tap);
    let (tx, rx) = mpsc::channel();
    let srv = std::thread::spawn(move || {
        let listen = CString::new("127.0.0.1:0").unwrap();
        let peer_id = CString::new("node0.stage_t").unwrap();
        let owned = [2u32, 3u32];
        let mut ctx = Box::new(ParityCtx {
            port_tx: Some(tx),
            nan_hidden: nh_bg,
            nan_tap: nt_bg,
            tap_data0: Vec::new(),
            tap_data1: Vec::new(),
            tap_outs: Vec::new(),
        });
        let ctx_ptr = (&mut *ctx as *mut ParityCtx) as *mut c_void;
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
            on_listening: Some(on_listen),
            on_listening_ctx: ctx_ptr,
        };
        let stage_cfg = AcrdStageConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
            stage_id: 1,
            role: StageRole::Stage as u8,
            wire_quant: WireDType::Q8_0 as u8,
            max_slots: 1,
            reserved0: 0,
            first_layer: 2,
            end_layer: 4,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 4,
            max_window: 2,
            plan_epoch: 1,
            capabilities: 0,
            manifest_id: [0x11; 32],
            slice_sha256: [0x22; 32],
            owned_tap_layers: owned.as_ptr(),
            n_owned_taps: owned.len(),
        };
        let cb = AcrdStageCallbacks {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
            user_ctx: ctx_ptr,
            on_listening: None,
            on_forward: Some(on_fwd),
            on_stage_output_step: None,
            on_finalize_turn: Some(on_fin),
            on_reset: None,
            on_save_state: None,
            on_restore_state: None,
            on_chat_prepare_json: None,
            on_collect_taps: Some(on_taps),
        };
        unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) }
    });

    let port = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let bounds = FrameBounds::new(32, 1, 4, 2, 2).unwrap();
    let mut ch = connect_client(port, StageRole::Stage, &secret, bounds);

    let mut enc_in2 = Vec::new();
    encode_rows(WireDType::Q8_0, &[0.5f32; 64], 2, 32, &mut enc_in2).unwrap();
    let d0 = TapDescriptor {
        layer_id: 2,
        tap_order: 0,
        dtype: WireDType::Q8_0,
        owner_stage_id: 1,
        tap_width: 32,
        n_rows: 2,
    };
    let d1 = TapDescriptor { layer_id: 3, tap_order: 1, ..d0 };
    let pf = PrefillChunkReq {
        hdr: OpHeader::new(1, 1, 1, 0, 0, WireDType::Q8_0, 0),
        n_tokens: 2,
        row_width: 32,
        requested_taps: vec![d0, d1],
        token_ids: Vec::new(),
        hidden_encoded: enc_in2.clone(),
        aux: Vec::new(),
    };
    ch.send_frame(WireOp::PrefillChunk, pf.wire_flags(), &pf.encode(32).unwrap())
        .unwrap();
    let (fh, pay) = ch.recv_frame().unwrap().unwrap();
    assert_eq!(fh.op, WireOp::PrefillChunk);
    assert_eq!(fh.flags, ActivationRsp::wire_flags_for(WireDType::Q8_0, false));

    let exp_hid_f32: Vec<f32> = (0..64).map(|i| (i as f32 - 16.0) * 0.125).collect();
    let mut exp_hid = Vec::new();
    encode_rows(WireDType::Q8_0, &exp_hid_f32, 2, 32, &mut exp_hid).unwrap();
    let exp_t0 = TapBlock::from_f32(d0, &(0..64).map(|i| (i as f32) * 0.25 - 2.0).collect::<Vec<_>>()).unwrap();
    let exp_t1 = TapBlock::from_f32(d1, &(0..64).map(|i| (i as f32) * -0.0625 + 1.5).collect::<Vec<_>>()).unwrap();
    let exp_hdr = OpHeader::new(1, 1, 1, 2, 0, WireDType::Q8_0, 0);
    let mut exp_bytes = Vec::new();
    encode_activation_rsp_from_slices_into(&exp_hdr, 2, 32, &exp_hid, &[exp_t0, exp_t1], &[], 32, &mut exp_bytes).unwrap();
    assert_eq!(pay, exp_bytes.as_slice());

    // FinalizeTurn flushed row wire parity.
    let mut enc_in1 = Vec::new();
    encode_rows(WireDType::Q8_0, &[0.25f32; 32], 1, 32, &mut enc_in1).unwrap();
    let fin = FinalizeTurnReq::flush(
        OpHeader::new(1, 1, 2, 2, 0, WireDType::Q8_0, OP_FLAG_FLUSHED),
        99,
        32,
        enc_in1.clone(),
    );
    ch.send_frame(WireOp::FinalizeTurn, fin.wire_flags(), &fin.encode().unwrap())
        .unwrap();
    let (fh, pay) = ch.recv_frame().unwrap().unwrap();
    assert_eq!(fh.op, WireOp::FinalizeTurn);
    let mut exp_fin_hid = Vec::new();
    encode_rows(WireDType::Q8_0, &(0..32).map(|i| (i as f32) * 0.5 - 4.0).collect::<Vec<_>>(), 1, 32, &mut exp_fin_hid).unwrap();
    let exp_fin = FinalizeTurnRsp {
        hdr: OpHeader::new(1, 1, 2, 3, 0, WireDType::Q8_0, OP_FLAG_FLUSHED),
        flushed: true,
        row_width: 32,
        flushed_hidden_encoded: exp_fin_hid,
    };
    assert_eq!(pay, exp_fin.encode().unwrap().as_slice());

    // NaN in hidden output -> NonFiniteData + tainted session, TCP stays open.
    nan_hidden.store(true, Ordering::SeqCst);
    let fw1 = ForwardWindowReq {
        hdr: OpHeader::new(1, 1, 3, 3, 0, WireDType::Q8_0, 0),
        rollback_tokens: 0,
        n_tokens: 1,
        row_width: 32,
        requested_taps: Vec::new(),
        token_ids: Vec::new(),
        hidden_encoded: enc_in1.clone(),
        aux: Vec::new(),
    };
    ch.send_frame(WireOp::ForwardWindow, fw1.wire_flags(), &fw1.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::NonFiniteData);

    let fw_tainted = ForwardWindowReq { hdr: OpHeader::new(1, 1, 4, 3, 0, WireDType::Q8_0, 0), ..fw1.clone() };
    ch.send_frame(WireOp::ForwardWindow, fw_tainted.wire_flags(), &fw_tainted.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::EpochTainted);

    // Reset lifts taint, then Inf in tap -> NonFiniteData + tainted session.
    let reset = ResetSessionReq::new(OpHeader::control(2, 2, 1, 0, RESET_ALL_SLOTS), false);
    ch.send_frame(WireOp::ResetSession, 0, &reset.encode().unwrap()).unwrap();
    assert_eq!(ch.recv_frame().unwrap().unwrap().0.op, WireOp::ResetSession);

    nan_tap.store(true, Ordering::SeqCst);
    let fw2 = ForwardWindowReq {
        hdr: OpHeader::new(2, 2, 2, 0, 0, WireDType::Q8_0, 0),
        requested_taps: vec![TapDescriptor { n_rows: 1, ..d0 }, TapDescriptor { n_rows: 1, ..d1 }],
        ..fw1
    };
    ch.send_frame(WireOp::ForwardWindow, fw2.wire_flags(), &fw2.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::NonFiniteData);

    let fw2_after = ForwardWindowReq { hdr: OpHeader::new(2, 2, 3, 0, 0, WireDType::Q8_0, 0), ..fw2 };
    ch.send_frame(WireOp::ForwardWindow, fw2_after.wire_flags(), &fw2_after.encode(32).unwrap())
        .unwrap();
    assert_eq!(recv_error(&mut ch).code, WireErrorCode::EpochTainted);

    shutdown_server(&mut ch, 2, 2, 4);
    assert_eq!(srv.join().unwrap(), 0);
}
