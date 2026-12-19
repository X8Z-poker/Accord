//! Unit and loopback integration tests for `LiveClusterBackend` and `Utf8Assembler`.
//!
//! Input: mock/reference stage workers and synthetic chat requests.
//! Output: assertions covering speculative drafting, tail-output prefix reuse, deferred park
//! cancellation, taint recovery, and split multi-byte UTF-8 reassembly.
//! Invariants: test-only module declared via `#[cfg(test)] mod tests;` in `live_chat/mod.rs`.

use super::*;
use crate::gateway::{ChatMessage, TurnStep};
use accord_engine::{
    ClusterManifest, ManifestBody, ManifestStageSpec, PipelineRoutingMode, ReferenceStageBackend,
    StageBackend, StageConnectTarget, StageWorkerConfig, StageWorkerSession,
};
use accord_wire::{
    ACRD_VERSION, AuthenticatedChannel, EdgeKind, PeerCredentialPolicy, ReplayGuard, StageRole,
    hex_encode_32, sha256,
};
use std::collections::BTreeMap;
use std::net::{SocketAddr, TcpListener};
use std::thread;
use std::time::Duration;

#[allow(clippy::too_many_arguments)]
fn spawn_test_stage<B: StageBackend + 'static>(
    manifest_id: [u8; 32],
    stage_id: u16,
    responder_id: &'static str,
    role: StageRole,
    first: u32,
    end: u32,
    slice_sha: [u8; 32],
    taps: Vec<u32>,
    secret: Vec<u8>,
    backend: B,
) -> (SocketAddr, thread::JoinHandle<anyhow::Result<()>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || -> anyhow::Result<()> {
        let (stream, _) = listener.accept()?;
        let cfg = StageWorkerConfig {
            stage_id,
            role,
            first_layer: first,
            end_layer: end,
            slice_sha256: slice_sha,
            manifest_id,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 64,
            max_window: 4,
            max_slots: 1,
            owned_tap_layers: taps,
        };
        let bounds = cfg.frame_bounds()?;
        let policy = PeerCredentialPolicy::host_to_stage("host_main", responder_id, role);
        let mut replay = ReplayGuard::new(64);
        let mut ch = AuthenticatedChannel::accept_responder(
            stream,
            &secret,
            &policy,
            bounds,
            &mut replay,
        )?;
        let mut session = StageWorkerSession::new(cfg, backend);
        session.serve(&mut ch)
    });
    (addr, handle)
}

fn build_tail_output_live_backend(
    park_budget: u64,
) -> (
    LiveClusterBackend,
    Vec<thread::JoinHandle<anyhow::Result<()>>>,
) {
    let s0 = b"lc-tail-secret-0-head-32bytes---".to_vec();
    let s1 = b"lc-tail-secret-1-mid--32bytes---".to_vec();
    let s2 = b"lc-tail-secret-2-tail-32bytes---".to_vec();
    let sha0 = sha256(b"lc-s0");
    let sha1 = sha256(b"lc-s1");
    let sha2 = sha256(b"lc-s2");
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "lc-tail".to_string(),
        arch: "qwen3moe".to_string(),
        source_shard_digests: vec![hex_encode_32(&sha0)],
        auxiliary_digests: BTreeMap::new(),
        hidden_dim: 32,
        hc_n: 1,
        wire_quant: ActivationQuant::Q8_0,
        stages: vec![
            ManifestStageSpec {
                stage_id: 0,
                island_id: "host_main".to_string(),
                unit_id: "gpu1".to_string(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1,
                island_id: "w1".to_string(),
                unit_id: "gpu1".to_string(),
                role: StageRole::Stage,
                first_layer: 2,
                end_layer: 4,
                slice_sha256: hex_encode_32(&sha1),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 2,
                island_id: "w2".to_string(),
                unit_id: "gpu1".to_string(),
                role: StageRole::Tail,
                first_layer: 4,
                end_layer: 6,
                slice_sha256: hex_encode_32(&sha2),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
        ],
    })
    .unwrap();
    let mid = manifest.manifest_id;
    let (a0, h0) = spawn_test_stage(
        mid, 0, "host_main.s0", StageRole::Head, 0, 2, sha0, vec![], s0.clone(),
        ReferenceStageBackend::new(0, 0, 2, 32),
    );
    let (a1, h1) = spawn_test_stage(
        mid, 1, "w1.s1", StageRole::Stage, 2, 4, sha1, vec![], s1.clone(),
        ReferenceStageBackend::new(1, 2, 4, 32),
    );
    let (a2, h2) = spawn_test_stage(
        mid, 2, "w2.s2", StageRole::Tail, 4, 6, sha2, vec![], s2.clone(),
        ReferenceStageBackend::new(2, 4, 6, 32),
    );
    let targets = vec![
        StageConnectTarget::tcp(0, "host_main", "host_main.s0", StageRole::Head, a0, s0),
        StageConnectTarget::tcp(1, "w1", "w1.s1", StageRole::Stage, a1, s1),
        StageConnectTarget::tcp(2, "w2", "w2.s2", StageRole::Tail, a2, s2),
    ];
    let coord = ClusterCoordinator::connect(
        "host_main",
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        64,
        4,
        Duration::from_secs(5),
    )
    .unwrap();
    let _ = EdgeKind::HostToWorker;
    let backend = LiveClusterBackend::new(coord, ActivationQuant::Q8_0, park_budget, park_budget)
        .unwrap();
    (backend, vec![h0, h1, h2])
}

fn simple_chat_req(user_text: &str) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: None,
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: user_text.to_string(),
            ..Default::default()
        }],
        max_tokens: None,
        max_completion_tokens: None,
        stream: Some(true),
        temperature: Some(0.0),
        top_p: None,
        seed: Some(7),
        ..Default::default()
    }
}

#[test]
fn utf8_assembler_joins_split_japanese_codepoints_without_empty_deltas() {
    let mut asm = Utf8Assembler::default();
    // "あ" = [0xE3, 0x81, 0x82]
    assert_eq!(asm.push_and_drain(&[0xE3]), "");
    assert_eq!(asm.push_and_drain(&[0x81]), "");
    assert_eq!(asm.push_and_drain(&[0x82, b'!']), "あ!");
    assert_eq!(asm.flush_lossy(), "");
}

#[test]
fn deferred_park_cancels_cleanly_when_new_turn_starts_immediately() {
    let (backend, handles) = build_tail_output_live_backend(2 * 1024 * 1024);
    let cancel = Arc::new(AtomicBool::new(false));
    backend.set_hold_before_park(true);

    // Turn 1: finalize synchronously completes FinalizeTurn while Park stays pending.
    let req1 = simple_chat_req("Turn 1 prompt");
    let p1_len = backend.count_prompt_tokens(&req1).unwrap();
    let mut sess1 = backend.start_turn(&req1, "local", 2, Arc::clone(&cancel)).unwrap();
    for _ in 0..2 {
        assert!(matches!(sess1.next_step(&cancel).unwrap(), TurnStep::Token(_)));
    }
    sess1.finalize_turn().unwrap();
    {
        let coord_h = backend.coordinator_handle();
        let c = lock_or_recover(&coord_h);
        assert_eq!(c.pending_token(), None, "FinalizeTurn MUST complete synchronously");
        assert_eq!(c.forwarded_pos() as usize, p1_len + 2);
        assert_eq!(c.checkpoints().len(), 0, "Park MUST be deferred after finalize_turn()");
    }
    drop(sess1);

    // Immediately start Turn 2 (different prompt!) BEFORE Turn 1's deferred Park runs.
    let req2 = simple_chat_req("Completely different Turn 2 prompt!");
    let p2_len = backend.count_prompt_tokens(&req2).unwrap();
    let mut sess2 = backend.start_turn(&req2, "local", 2, Arc::clone(&cancel)).unwrap();

    // Release Turn 1's held Park worker: generation guard MUST cancel/skip it!
    backend.set_hold_before_park(false);
    let st_after_cancel = backend.wait_for_park_settlement(1);
    assert_eq!(st_after_cancel.cancelled, 1, "stale Turn 1 Park MUST be cancelled");
    assert_eq!(st_after_cancel.completed, 0, "stale Turn 1 Park MUST NOT save Turn 2 state");
    {
        let coord_h = backend.coordinator_handle();
        let c = lock_or_recover(&coord_h);
        assert_eq!(c.checkpoints().len(), 0, "no stale snapshot may be published");
    }

    // Complete Turn 2 normally and let Turn 2's deferred Park complete cleanly.
    for _ in 0..2 {
        assert!(matches!(sess2.next_step(&cancel).unwrap(), TurnStep::Token(_)));
    }
    sess2.finalize_turn().unwrap();
    let st_final = backend.wait_for_park_settlement(2);
    assert_eq!(st_final.cancelled, 1);
    assert_eq!(st_final.completed, 1);
    {
        let coord_h = backend.coordinator_handle();
        let c = lock_or_recover(&coord_h);
        assert!(!c.is_tainted());
        assert_eq!(c.forwarded_pos() as usize, p2_len + 2);
        assert_eq!(c.checkpoints().len(), 1);
    }

    drop(sess2);
    drop(backend);
    for h in handles {
        h.join().unwrap().unwrap();
    }
}

#[test]
fn recover_if_tainted_escapes_deadlock_after_failed_reset_session_attempts() {
    let sha0 = sha256(b"rec-s0");
    let sha1 = sha256(b"rec-s1");
    let s0 = b"rec-secret-0-head-32-bytes------".to_vec();
    let s1 = b"rec-secret-1-tail-32-bytes------".to_vec();
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "rec-test".into(),
        arch: "qwen3moe".into(),
        source_shard_digests: vec![hex_encode_32(&sha0)],
        auxiliary_digests: BTreeMap::new(),
        hidden_dim: 32,
        hc_n: 1,
        wire_quant: ActivationQuant::Q8_0,
        stages: vec![
            ManifestStageSpec {
                stage_id: 0,
                island_id: "host_main".into(),
                unit_id: "gpu1".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1,
                island_id: "w1".into(),
                unit_id: "gpu1".into(),
                role: StageRole::Tail,
                first_layer: 2,
                end_layer: 4,
                slice_sha256: hex_encode_32(&sha1),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
        ],
    })
    .unwrap();
    let mid = manifest.manifest_id;

    // Stage 0 stays alive across reconnects and applies every ResetSession.
    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a0 = l0.local_addr().unwrap();
    let s0_srv = s0.clone();
    let h0 = thread::spawn(move || {
        let cfg = StageWorkerConfig {
            stage_id: 0,
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 2,
            slice_sha256: sha0,
            manifest_id: mid,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 16,
            max_window: 4,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let bounds = cfg.frame_bounds().unwrap();
        let policy = PeerCredentialPolicy::host_to_stage("host_main", "host_main.s0", StageRole::Head);
        let mut replay = ReplayGuard::new(64);
        let mut sess = StageWorkerSession::new(cfg, ReferenceStageBackend::new(0, 0, 2, 32));
        let (sock, _) = l0.accept().unwrap();
        let mut ch = AuthenticatedChannel::accept_responder(
            sock, &s0_srv, &policy, bounds, &mut replay,
        )
        .unwrap();
        let _ = sess.serve(&mut ch);
    });

    // Stage 1: conn 0 answers HelloReady(1) then drops on ResetSession(2);
    // conn 1 answers HelloReady(1) then drops on ResetSession(3);
    // conn 2 serves normally and ACKs ResetSession(4)!
    let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a1 = l1.local_addr().unwrap();
    let s1_srv = s1.clone();
    let h1 = thread::spawn(move || {
        let cfg = StageWorkerConfig {
            stage_id: 1,
            role: StageRole::Tail,
            first_layer: 2,
            end_layer: 4,
            slice_sha256: sha1,
            manifest_id: mid,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 16,
            max_window: 4,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let bounds = cfg.frame_bounds().unwrap();
        let policy = PeerCredentialPolicy::host_to_stage("host_main", "w1.s1", StageRole::Tail);
        let mut replay = ReplayGuard::new(64);
        let mut sess = StageWorkerSession::new(cfg.clone(), ReferenceStageBackend::new(1, 2, 4, 32));

        for conn_idx in 0..3 {
            let (sock, _) = l1.accept().unwrap();
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &s1_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            if conn_idx < 2 {
                let (hdr, _) = ch.recv_frame().unwrap().unwrap();
                assert_eq!(hdr.op, accord_wire::WireOp::HelloReady);
                ch.send_frame(
                    accord_wire::WireOp::HelloReady,
                    0,
                    &cfg.ready_ack(1).encode().unwrap(),
                )
                .unwrap();
                // Fail the ResetSession request by closing connection.
                let (hdr, _) = ch.recv_frame().unwrap().unwrap();
                assert_eq!(hdr.op, accord_wire::WireOp::ResetSession);
                drop(ch);
            } else {
                let _ = sess.serve(&mut ch);
            }
        }
    });

    let targets = vec![
        StageConnectTarget::tcp(0, "host_main", "host_main.s0", StageRole::Head, a0, s0),
        StageConnectTarget::tcp(1, "w1", "w1.s1", StageRole::Tail, a1, s1),
    ];
    let mut coord = ClusterCoordinator::connect(
        "host_main",
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        16,
        4,
        Duration::from_secs(3),
    )
    .unwrap();

    // Taint coordinator by triggering a failed reset on Stage 1 (epoch 2 dispatches to Stage 0, fails on Stage 1).
    let ep2 = coord.next_recovery_epoch().unwrap();
    assert_eq!(ep2, 2);
    assert!(coord.reset_session(ep2, false).is_err());
    assert!(coord.is_tainted());
    assert_eq!(coord.plan_epoch(), 1);

    // First recover_if_tainted: tries next_recovery_epoch=3 (fails on Stage 1 conn 1),
    // then retries with next_recovery_epoch=4 (succeeds on Stage 1 conn 2!).
    recover_if_tainted(&mut coord).unwrap();
    assert!(!coord.is_tainted());
    assert_eq!(coord.plan_epoch(), 4);

    coord.shutdown_all();
    h0.join().unwrap();
    h1.join().unwrap();
}

#[test]
fn live_cluster_backend_tail_output_c_abi_e2e() {
    use accord_engine::{ClusterCoordinator, PipelineRoutingMode, StageConnectTarget};
    use accord_engine::vault_cache::{ClusterManifest, ManifestBody, ManifestStageSpec};
    use accord_wire::{
        ACRD_VERSION, CAP_IN_PLACE_HEAD_EMBED, CAP_NATIVE_DRAFT, CAP_NO_HIDDEN_OUT,
        CAP_OUTPUT_HEAD, CAP_STAGE_OUTPUT_STEP, CAP_TOKENIZER, OP_FLAG_NO_HIDDEN_OUT,
        OP_FLAG_PREFILL_FINAL, StageRole, WireDType, hex_encode_32, sha256,
    };
    use accord_wire_c::{
        ACRD_CABI_VERSION, AcrdEmittedToken, AcrdForwardView, AcrdOutputStepResult,
        AcrdSamplingParams, AcrdServerConfig, AcrdStageCallbacks, AcrdStageConfig,
        acrd_serve_stage_tcp,
    };
    const ACRD_ROLE_HEAD: u8 = 1;
    const ACRD_ROLE_TAIL: u8 = 3;
    const ACRD_DTYPE_Q8_0: u8 = 4;
    const ACRD_TOKEN_FLAG_EOS: u8 = 0x01;
    use std::collections::BTreeMap;
    use std::ffi::CString;
    use std::sync::mpsc;
    use std::time::Duration;

    struct S0Ctx {
        tx: mpsc::Sender<u16>,
        pos: u32,
        pending_win: u32,
        last_rb: u32,
    }
    struct S1Ctx {
        tx: mpsc::Sender<u16>,
        pos: u32,
        step_calls: u32,
        emitted_buf: Vec<AcrdEmittedToken>,
        next_win_buf: Vec<u32>,
    }

    unsafe extern "C" fn s0_listen(ctx: *mut std::ffi::c_void, port: u16) {
        let c = unsafe { &*(ctx as *const S0Ctx) };
        let _ = c.tx.send(port);
    }
    unsafe extern "C" fn s0_forward(
        ctx: *mut std::ffi::c_void,
        req: *const AcrdForwardView,
        out_hidden: *mut f32,
        out_hidden_cap: usize,
        out_rows: *mut u32,
        out_new_pos: *mut u32,
        _err: *mut std::ffi::c_char,
        _err_cap: usize,
    ) -> i32 {
        let c = unsafe { &mut *(ctx as *mut S0Ctx) };
        let r = unsafe { &*req };
        if c.pending_win > 0 {
            c.last_rb = r.rollback_tokens;
            let kept = c.pending_win.saturating_sub(r.rollback_tokens).max(1);
            c.pos += kept;
            c.pending_win = 0;
        }
        let n = r.n_tokens as usize;
        let rw = r.row_width as usize;
        assert!(n * rw <= out_hidden_cap);
        let out = unsafe { std::slice::from_raw_parts_mut(out_hidden, n * rw) };
        for i in 0..n {
            let tid = unsafe { *r.token_ids.add(i) } as f32;
            for d in 0..rw {
                out[i * rw + d] = tid * 0.01;
            }
        }
        unsafe { *out_rows = r.n_tokens };
        if r.is_prefill != 0 {
            c.pos += r.n_tokens;
            unsafe { *out_new_pos = c.pos };
        } else {
            c.pending_win = r.n_tokens;
            unsafe { *out_new_pos = c.pos + r.n_tokens };
        }
        0
    }
    unsafe extern "C" fn s0_finalize(
        ctx: *mut std::ffi::c_void,
        _slot: u16,
        expected_pos: u32,
        _pending: u32,
        _in_h: *const f32,
        _out_h: *mut f32,
        _out_cap: usize,
        out_flushed: *mut u8,
        out_final_pos: *mut u32,
        _err: *mut std::ffi::c_char,
        _err_cap: usize,
    ) -> i32 {
        let c = unsafe { &mut *(ctx as *mut S0Ctx) };
        if c.pending_win > 0 {
            let kept = expected_pos.saturating_sub(c.pos).clamp(1, c.pending_win);
            c.pos += kept;
            c.pending_win = 0;
        }
        unsafe {
            *out_flushed = 0;
            *out_final_pos = c.pos;
        }
        0
    }
    unsafe extern "C" fn s0_reset(
        ctx: *mut std::ffi::c_void,
        _slot: u16,
        _clear: u8,
        _err: *mut std::ffi::c_char,
        _err_cap: usize,
    ) -> i32 {
        let c = unsafe { &mut *(ctx as *mut S0Ctx) };
        c.pos = 0;
        c.pending_win = 0;
        0
    }

    unsafe extern "C" fn s1_listen(ctx: *mut std::ffi::c_void, port: u16) {
        let c = unsafe { &*(ctx as *const S1Ctx) };
        let _ = c.tx.send(port);
    }
    unsafe extern "C" fn s1_forward(
        ctx: *mut std::ffi::c_void,
        req: *const AcrdForwardView,
        _out_hidden: *mut f32,
        _out_hidden_cap: usize,
        out_rows: *mut u32,
        out_new_pos: *mut u32,
        _err: *mut std::ffi::c_char,
        _err_cap: usize,
    ) -> i32 {
        let c = unsafe { &mut *(ctx as *mut S1Ctx) };
        let r = unsafe { &*req };
        assert_ne!(r.op_flags & OP_FLAG_NO_HIDDEN_OUT, 0);
        c.pos += r.n_tokens;
        unsafe {
            *out_rows = 0;
            *out_new_pos = c.pos;
        }
        0
    }
    unsafe extern "C" fn s1_step(
        ctx: *mut std::ffi::c_void,
        req: *const AcrdForwardView,
        _sampling: *const AcrdSamplingParams,
        _max_draft: u32,
        out_res: *mut AcrdOutputStepResult,
        _err: *mut std::ffi::c_char,
        _err_cap: usize,
    ) -> i32 {
        const P0: &[u8] = b"Hello";
        const P1: &[u8] = b" ACRD";
        const P2: &[u8] = b" 0.6!";
        let c = unsafe { &mut *(ctx as *mut S1Ctx) };
        let r = unsafe { &*req };
        c.emitted_buf.clear();
        c.next_win_buf.clear();
        let (acc, rb) = if (r.op_flags & OP_FLAG_PREFILL_FINAL) != 0 {
            c.pos += r.n_tokens;
            c.step_calls = 0;
            c.emitted_buf.push(AcrdEmittedToken {
                token_id: 100,
                item_flags: 0,
                piece_utf8: P0.as_ptr(),
                piece_len: P0.len(),
            });
            c.next_win_buf.extend_from_slice(&[100, 101, 102]);
            (0u32, 0u32)
        } else if c.step_calls == 0 {
            c.step_calls += 1;
            // Accept 1 draft (101), reject 102 -> bonus 103, upstream rollback = 1.
            c.pos += 2;
            c.emitted_buf.push(AcrdEmittedToken {
                token_id: 101,
                item_flags: 0,
                piece_utf8: P1.as_ptr(),
                piece_len: P1.len(),
            });
            c.emitted_buf.push(AcrdEmittedToken {
                token_id: 103,
                item_flags: 0,
                piece_utf8: P2.as_ptr(),
                piece_len: P2.len(),
            });
            c.next_win_buf.extend_from_slice(&[103, 999]);
            (1u32, 1u32)
        } else {
            // Emit EOS on final step.
            c.pos += 1;
            c.emitted_buf.push(AcrdEmittedToken {
                token_id: 2,
                item_flags: ACRD_TOKEN_FLAG_EOS,
                piece_utf8: std::ptr::null(),
                piece_len: 0,
            });
            (0u32, r.n_tokens.saturating_sub(1))
        };
        unsafe {
            (*out_res).new_committed_pos = c.pos;
            (*out_res).accepted_count = acc;
            (*out_res).upstream_rollback_tokens = rb;
            (*out_res).emitted = c.emitted_buf.as_ptr();
            (*out_res).emitted_count = c.emitted_buf.len();
            (*out_res).next_window_tokens = if c.next_win_buf.is_empty() {
                std::ptr::null()
            } else {
                c.next_win_buf.as_ptr()
            };
            (*out_res).next_window_len = c.next_win_buf.len();
        }
        0
    }
    unsafe extern "C" fn s1_chat_prepare(
        _ctx: *mut std::ffi::c_void,
        _req: *const std::ffi::c_char,
        _req_len: usize,
        rsp_buf: *mut std::ffi::c_char,
        rsp_cap: usize,
        out_len: *mut usize,
        _err: *mut std::ffi::c_char,
        _err_cap: usize,
    ) -> i32 {
        // 6 prompt tokens (> max_chunk=4 so multi-chunk prefill with NO_HIDDEN_OUT is exercised!)
        let json = br#"{"prompt_ids":[10,11,12,13,14,15],"generation_suffix_ids":[],"eos_ids":[2]}"#;
        assert!(json.len() <= rsp_cap);
        unsafe {
            std::ptr::copy_nonoverlapping(json.as_ptr(), rsp_buf as *mut u8, json.len());
            *out_len = json.len();
        }
        0
    }
    unsafe extern "C" fn s1_finalize(
        ctx: *mut std::ffi::c_void,
        _slot: u16,
        _expected_pos: u32,
        _pending: u32,
        _in_h: *const f32,
        _out_h: *mut f32,
        _out_cap: usize,
        out_flushed: *mut u8,
        out_final_pos: *mut u32,
        _err: *mut std::ffi::c_char,
        _err_cap: usize,
    ) -> i32 {
        let c = unsafe { &mut *(ctx as *mut S1Ctx) };
        unsafe {
            *out_flushed = 0;
            *out_final_pos = c.pos;
        }
        0
    }
    unsafe extern "C" fn s1_reset(
        ctx: *mut std::ffi::c_void,
        _slot: u16,
        _clear: u8,
        _err: *mut std::ffi::c_char,
        _err_cap: usize,
    ) -> i32 {
        let c = unsafe { &mut *(ctx as *mut S1Ctx) };
        c.pos = 0;
        c.step_calls = 0;
        0
    }

    let sha0 = sha256(b"cli-tail-e2e-s0");
    let sha1 = sha256(b"cli-tail-e2e-s1");
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "tail-cli-e2e".into(),
        arch: "qwen35moe".into(),
        source_shard_digests: vec![hex_encode_32(&sha0), hex_encode_32(&sha1)],
        auxiliary_digests: BTreeMap::new(),
        hidden_dim: 32,
        hc_n: 1,
        wire_quant: WireDType::Q8_0,
        stages: vec![
            ManifestStageSpec {
                stage_id: 0,
                island_id: "host_main".into(),
                unit_id: "gpu0".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 4,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1,
                island_id: "w1".into(),
                unit_id: "gpu0".into(),
                role: StageRole::Tail,
                first_layer: 4,
                end_layer: 8,
                slice_sha256: hex_encode_32(&sha1),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
        ],
    })
    .unwrap();
    let mid = manifest.manifest_id;
    let sec0 = b"cli-tail-e2e-secret-stage-0-32b!".to_vec();
    let sec1 = b"cli-tail-e2e-secret-stage-1-32b!".to_vec();

    let (tx0, rx0) = mpsc::channel();
    let sec0_srv = sec0.clone();
    let h0 = thread::spawn(move || {
        let listen = CString::new("127.0.0.1:0").unwrap();
        let wid = CString::new("host_main.s0").unwrap();
        let mut ctx = S0Ctx { tx: tx0, pos: 0, pending_win: 0, last_rb: 0 };
        let ctx_ptr: *mut std::ffi::c_void = (&mut ctx as *mut S0Ctx).cast();
        let srv_cfg = AcrdServerConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
            listen_addr: listen.as_ptr(),
            peer_id: wid.as_ptr(),
            allowed_initiator_id: std::ptr::null(),
            secret: sec0_srv.as_ptr(),
            secret_len: sec0_srv.len(),
            secret_file_path: std::ptr::null(),
            io_timeout_secs: 10,
            reserved0: 0,
            on_listening: Some(s0_listen),
            on_listening_ctx: ctx_ptr,
        };
        let stage_cfg = AcrdStageConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
            stage_id: 0,
            role: ACRD_ROLE_HEAD,
            wire_quant: ACRD_DTYPE_Q8_0,
            max_slots: 1,
            reserved0: 0,
            first_layer: 0,
            end_layer: 4,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 4,
            max_window: 4,
            plan_epoch: 1,
            capabilities: CAP_IN_PLACE_HEAD_EMBED | CAP_NO_HIDDEN_OUT,
            manifest_id: mid,
            slice_sha256: sha0,
            owned_tap_layers: std::ptr::null(),
            n_owned_taps: 0,
        };
        let cb = AcrdStageCallbacks {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
            user_ctx: ctx_ptr,
            on_listening: None,
            on_forward: Some(s0_forward),
            on_stage_output_step: None,
            on_finalize_turn: Some(s0_finalize),
            on_reset: Some(s0_reset),
            on_save_state: None,
            on_restore_state: None,
            on_chat_prepare_json: None,
            on_collect_taps: None,
        };
        assert_eq!(
            unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) },
            0
        );
        ctx.last_rb
    });

    let (tx1, rx1) = mpsc::channel();
    let sec1_srv = sec1.clone();
    let h1 = thread::spawn(move || {
        let listen = CString::new("127.0.0.1:0").unwrap();
        let wid = CString::new("w1.s1").unwrap();
        let mut ctx = S1Ctx {
            tx: tx1,
            pos: 0,
            step_calls: 0,
            emitted_buf: Vec::new(),
            next_win_buf: Vec::new(),
        };
        let ctx_ptr: *mut std::ffi::c_void = (&mut ctx as *mut S1Ctx).cast();
        let srv_cfg = AcrdServerConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
            listen_addr: listen.as_ptr(),
            peer_id: wid.as_ptr(),
            allowed_initiator_id: std::ptr::null(),
            secret: sec1_srv.as_ptr(),
            secret_len: sec1_srv.len(),
            secret_file_path: std::ptr::null(),
            io_timeout_secs: 10,
            reserved0: 0,
            on_listening: Some(s1_listen),
            on_listening_ctx: ctx_ptr,
        };
        let stage_cfg = AcrdStageConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
            stage_id: 1,
            role: ACRD_ROLE_TAIL,
            wire_quant: ACRD_DTYPE_Q8_0,
            max_slots: 1,
            reserved0: 0,
            first_layer: 4,
            end_layer: 8,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 4,
            max_window: 4,
            plan_epoch: 1,
            capabilities: CAP_OUTPUT_HEAD
                | CAP_NATIVE_DRAFT
                | CAP_STAGE_OUTPUT_STEP
                | CAP_TOKENIZER
                | CAP_NO_HIDDEN_OUT,
            manifest_id: mid,
            slice_sha256: sha1,
            owned_tap_layers: std::ptr::null(),
            n_owned_taps: 0,
        };
        let cb = AcrdStageCallbacks {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
            user_ctx: ctx_ptr,
            on_listening: None,
            on_forward: Some(s1_forward),
            on_stage_output_step: Some(s1_step),
            on_finalize_turn: Some(s1_finalize),
            on_reset: Some(s1_reset),
            on_save_state: None,
            on_restore_state: None,
            on_chat_prepare_json: Some(s1_chat_prepare),
            on_collect_taps: None,
        };
        assert_eq!(
            unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) },
            0
        );
    });

    let a0: std::net::SocketAddr = format!("127.0.0.1:{}", rx0.recv().unwrap()).parse().unwrap();
    let a1: std::net::SocketAddr = format!("127.0.0.1:{}", rx1.recv().unwrap()).parse().unwrap();

    let targets = vec![
        StageConnectTarget::tcp(0, "host_main", "host_main.s0", StageRole::Head, a0, sec0),
        StageConnectTarget::tcp(1, "w1", "w1.s1", StageRole::Tail, a1, sec1),
    ];
    let coord = ClusterCoordinator::connect(
        "host_main",
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        4,
        4,
        Duration::from_secs(5),
    )
    .unwrap();
    assert!(coord.supports_tail_output());

    let backend = LiveClusterBackend::new(coord, WireDType::Q8_0, 0, 0).unwrap();
    let req = simple_chat_req("hi");
    assert_eq!(backend.count_prompt_tokens(&req).unwrap(), 6);

    let cancel = Arc::new(AtomicBool::new(false));
    let mut sess = backend.start_turn(&req, "owner-1", 16, Arc::clone(&cancel)).unwrap();
    let mut out = String::new();
    let finish_reason = loop {
        match sess.next_step(&cancel).unwrap() {
            TurnStep::Token(t) => out.push_str(&t),
            TurnStep::KeepAlive => {}
            TurnStep::Finished { finish_reason } => break finish_reason,
        }
    };
    assert_eq!(out, "Hello ACRD 0.6!");
    assert_eq!(finish_reason, "stop");
    assert_eq!(sess.generated_tokens(), Some(3));
    sess.finalize_turn().unwrap();

    // Run a second turn to confirm automatic slot reset on new prompt works cleanly!
    let mut sess2 = backend.start_turn(&req, "owner-2", 16, Arc::clone(&cancel)).unwrap();
    let mut out2 = String::new();
    let finish2 = loop {
        match sess2.next_step(&cancel).unwrap() {
            TurnStep::Token(t) => out2.push_str(&t),
            TurnStep::KeepAlive => {}
            TurnStep::Finished { finish_reason } => break finish_reason,
        }
    };
    assert_eq!(out2, "Hello ACRD 0.6!");
    assert_eq!(finish2, "stop");
    sess2.finalize_turn().unwrap();

    lock_or_recover(&backend.coord).shutdown_all();
    let last_rb = h0.join().unwrap();
    assert_eq!(last_rb, 1, "Stage 0 must receive piggybacked rollback=1 from TailOutput step");
    h1.join().unwrap();
}

#[test]
fn live_cluster_backend_tail_output_collects_and_forwards_upstream_dflash_taps() {
    use accord_wire::{
        CAP_NATIVE_DRAFT, CAP_NO_HIDDEN_OUT, CAP_OUTPUT_HEAD, CAP_STAGE_OUTPUT_STEP,
        CAP_TOKENIZER, WireDType,
    };
    use accord_wire_c::{
        ACRD_CABI_VERSION, AcrdEmittedToken, AcrdForwardView, AcrdOutputStepResult,
        AcrdSamplingParams, AcrdServerConfig, AcrdStageCallbacks, AcrdStageConfig,
        acrd_serve_stage_tcp,
    };
    use std::ffi::CString;
    use std::sync::mpsc;

    const ACRD_ROLE_TAIL: u8 = 3;
    const ACRD_DTYPE_Q8_0: u8 = 4;

    struct TailTapCtx {
        tx: mpsc::Sender<u16>,
        fwd_taps: Vec<(u32, u32)>,
        step_taps: Vec<(bool, u32, u32)>,
        emitted_buf: Vec<AcrdEmittedToken>,
        next_win_buf: Vec<u32>,
    }
    unsafe extern "C" fn s1_listen(ctx: *mut std::ffi::c_void, port: u16) {
        let _ = unsafe { &*(ctx as *const TailTapCtx) }.tx.send(port);
    }
    unsafe extern "C" fn s1_forward(
        ctx: *mut std::ffi::c_void,
        req: *const AcrdForwardView,
        _out_f32: *mut f32,
        _out_cap: usize,
        out_rows: *mut u32,
        out_new_pos: *mut u32,
        _err: *mut std::ffi::c_char,
        _err_cap: usize,
    ) -> i32 {
        let c = unsafe { &mut *(ctx as *mut TailTapCtx) };
        let r = unsafe { &*req };
        if r.n_remote_taps > 0 {
            let views = unsafe { std::slice::from_raw_parts(r.remote_taps, r.n_remote_taps) };
            for tv in views {
                c.fwd_taps.push((tv.layer_id, tv.n_rows));
            }
        }
        unsafe {
            *out_rows = 0;
            *out_new_pos = r.position + r.n_tokens;
        }
        0
    }
    unsafe extern "C" fn s1_step(
        ctx: *mut std::ffi::c_void,
        req: *const AcrdForwardView,
        _sampling: *const AcrdSamplingParams,
        _max_draft: u32,
        out: *mut AcrdOutputStepResult,
        _err: *mut std::ffi::c_char,
        _err_cap: usize,
    ) -> i32 {
        let c = unsafe { &mut *(ctx as *mut TailTapCtx) };
        let r = unsafe { &*req };
        if r.n_remote_taps > 0 {
            let views = unsafe { std::slice::from_raw_parts(r.remote_taps, r.n_remote_taps) };
            for tv in views {
                c.step_taps.push((r.is_prefill != 0, tv.layer_id, tv.n_rows));
            }
        }
        c.emitted_buf.clear();
        c.next_win_buf.clear();
        let o = unsafe { &mut *out };
        if r.is_prefill != 0 {
            c.emitted_buf.push(AcrdEmittedToken {
                token_id: 50,
                item_flags: 0,
                piece_utf8: b"Hi".as_ptr(),
                piece_len: 2,
            });
            c.next_win_buf.extend_from_slice(&[50, 51, 52]);
            o.new_committed_pos = r.position + r.n_tokens;
            o.accepted_count = 0;
            o.upstream_rollback_tokens = 0;
        } else {
            c.emitted_buf.push(AcrdEmittedToken {
                token_id: 2,
                item_flags: 1, // EOS
                piece_utf8: std::ptr::null(),
                piece_len: 0,
            });
            o.new_committed_pos = r.position + 1;
            o.accepted_count = 0;
            o.upstream_rollback_tokens = r.n_tokens.saturating_sub(1);
        }
        o.emitted = c.emitted_buf.as_ptr();
        o.emitted_count = c.emitted_buf.len();
        o.next_window_tokens = c.next_win_buf.as_ptr();
        o.next_window_len = c.next_win_buf.len();
        0
    }
    unsafe extern "C" fn s1_chat(
        _ctx: *mut std::ffi::c_void,
        _req: *const std::ffi::c_char,
        _req_len: usize,
        rsp: *mut std::ffi::c_char,
        rsp_cap: usize,
        out_len: *mut usize,
        _err: *mut std::ffi::c_char,
        _err_cap: usize,
    ) -> i32 {
        let body = br#"{"prompt_ids":[1,2,3,4,5,6],"generation_suffix_ids":[],"eos_ids":[2],"vocab_size":256}"#;
        if body.len() > rsp_cap {
            return -1;
        }
        unsafe {
            std::ptr::copy_nonoverlapping(body.as_ptr(), rsp as *mut u8, body.len());
            *out_len = body.len();
        }
        0
    }

    let sha0 = sha256(b"cli-tail-taps-s0");
    let sha1 = sha256(b"cli-tail-taps-s1");
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "tail-taps-e2e".into(),
        arch: "qwen4exp".into(),
        source_shard_digests: vec![hex_encode_32(&sha0), hex_encode_32(&sha1)],
        auxiliary_digests: BTreeMap::new(),
        hidden_dim: 32,
        hc_n: 1,
        wire_quant: WireDType::Q8_0,
        stages: vec![
            ManifestStageSpec {
                stage_id: 0,
                island_id: "worker_cpu".into(),
                unit_id: "cpu".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 4,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: vec![1],
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1,
                island_id: "host_main".into(),
                unit_id: "gpu0".into(),
                role: StageRole::Tail,
                first_layer: 4,
                end_layer: 8,
                slice_sha256: hex_encode_32(&sha1),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
        ],
    })
    .unwrap();
    let mid = manifest.manifest_id;
    let sec0 = b"cli-tail-tap-secret-stage-0-32b!".to_vec();
    let sec1 = b"cli-tail-tap-secret-stage-1-32b!".to_vec();

    // Stage 0: ReferenceStageBackend (max_chunk = 64 in spawn_test_stage, so override with local spawn max_chunk = 4).
    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a0 = l0.local_addr().unwrap();
    let sec0_srv = sec0.clone();
    let h0 = thread::spawn(move || -> anyhow::Result<()> {
        let (sock, _) = l0.accept()?;
        let cfg = StageWorkerConfig {
            stage_id: 0,
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 4,
            slice_sha256: sha0,
            manifest_id: mid,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 4,
            max_window: 4,
            max_slots: 1,
            owned_tap_layers: vec![1],
        };
        let bounds = cfg.frame_bounds()?;
        let policy = PeerCredentialPolicy::host_to_stage("host_main", "worker_cpu.s0", StageRole::Head);
        let mut replay = ReplayGuard::new(32);
        let mut ch = AuthenticatedChannel::accept_responder(sock, &sec0_srv, &policy, bounds, &mut replay)?;
        let mut sess = StageWorkerSession::new(cfg, ReferenceStageBackend::new(0, 0, 4, 32));
        sess.serve(&mut ch)
    });

    let (tx1, rx1) = mpsc::channel();
    let sec1_srv = sec1.clone();
    let h1 = thread::spawn(move || {
        let listen = CString::new("127.0.0.1:0").unwrap();
        let wid = CString::new("host_main.s1").unwrap();
        let mut ctx = TailTapCtx {
            tx: tx1,
            fwd_taps: Vec::new(),
            step_taps: Vec::new(),
            emitted_buf: Vec::new(),
            next_win_buf: Vec::new(),
        };
        let ctx_ptr: *mut std::ffi::c_void = (&mut ctx as *mut TailTapCtx).cast();
        let srv_cfg = AcrdServerConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
            listen_addr: listen.as_ptr(),
            peer_id: wid.as_ptr(),
            allowed_initiator_id: std::ptr::null(),
            secret: sec1_srv.as_ptr(),
            secret_len: sec1_srv.len(),
            secret_file_path: std::ptr::null(),
            io_timeout_secs: 10,
            reserved0: 0,
            on_listening: Some(s1_listen),
            on_listening_ctx: ctx_ptr,
        };
        let stage_cfg = AcrdStageConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
            stage_id: 1,
            role: ACRD_ROLE_TAIL,
            wire_quant: ACRD_DTYPE_Q8_0,
            max_slots: 1,
            reserved0: 0,
            first_layer: 4,
            end_layer: 8,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 4,
            max_window: 4,
            plan_epoch: 1,
            capabilities: CAP_OUTPUT_HEAD
                | CAP_NATIVE_DRAFT
                | CAP_STAGE_OUTPUT_STEP
                | CAP_TOKENIZER
                | CAP_NO_HIDDEN_OUT,
            manifest_id: mid,
            slice_sha256: sha1,
            owned_tap_layers: std::ptr::null(),
            n_owned_taps: 0,
        };
        let cb = AcrdStageCallbacks {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
            user_ctx: ctx_ptr,
            on_listening: None,
            on_forward: Some(s1_forward),
            on_stage_output_step: Some(s1_step),
            on_finalize_turn: None,
            on_reset: None,
            on_save_state: None,
            on_restore_state: None,
            on_chat_prepare_json: Some(s1_chat),
            on_collect_taps: None,
        };
        assert_eq!(
            unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) },
            0
        );
        (ctx.fwd_taps, ctx.step_taps)
    });

    let a1: SocketAddr = format!("127.0.0.1:{}", rx1.recv().unwrap()).parse().unwrap();
    let targets = vec![
        StageConnectTarget::tcp(0, "worker_cpu", "worker_cpu.s0", StageRole::Head, a0, sec0),
        StageConnectTarget::tcp(1, "host_main", "host_main.s1", StageRole::Tail, a1, sec1),
    ];
    let coord = ClusterCoordinator::connect(
        "host_main",
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        4,
        4,
        Duration::from_secs(5),
    )
    .unwrap();
    let backend = LiveClusterBackend::new(coord, WireDType::Q8_0, 0, 0).unwrap();
    assert_eq!(backend.remote_tap_descs.len(), 1);
    assert_eq!(backend.remote_tap_descs[0].layer_id, 1);
    assert_eq!(backend.remote_tap_descs[0].owner_stage_id, 0);

    let req = simple_chat_req("hi");
    let cancel = Arc::new(AtomicBool::new(false));
    let mut sess = backend.start_turn(&req, "owner-1", 8, Arc::clone(&cancel)).unwrap();
    let mut text = String::new();
    loop {
        match sess.next_step(&cancel).unwrap() {
            TurnStep::Token(t) => text.push_str(&t),
            TurnStep::KeepAlive => {}
            TurnStep::Finished { .. } => break,
        }
    }
    assert_eq!(text, "Hi");

    lock_or_recover(&backend.coord).shutdown_all();
    h0.join().unwrap().unwrap();
    let (fwd_taps, step_taps) = h1.join().unwrap();
    assert_eq!(fwd_taps, vec![(1, 4)], "chunk 0 prefill must forward upstream tap layer 1");
    assert_eq!(
        step_taps,
        vec![(true, 1, 2), (false, 1, 3)],
        "prefill_final and decode step must both receive upstream tap layer 1"
    );
}

#[test]
fn live_cluster_backend_rejects_stage_without_tail_output_capability() {
    let sha0 = sha256(b"no-tail-cap-s0");
    let sec0 = b"no-tail-cap-secret-0-32-bytes---".to_vec();
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "legacy-check".into(),
        arch: "qwen3moe".into(),
        source_shard_digests: vec![hex_encode_32(&sha0)],
        auxiliary_digests: BTreeMap::new(),
        hidden_dim: 32,
        hc_n: 1,
        wire_quant: ActivationQuant::Q8_0,
        stages: vec![ManifestStageSpec {
            stage_id: 0,
            island_id: "host_main".into(),
            unit_id: "gpu0".into(),
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 2,
            slice_sha256: hex_encode_32(&sha0),
            owned_tap_layers: vec![],
            disk_spill: false,
        }],
    })
    .unwrap();
    let mid = manifest.manifest_id;
    let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
    let a0 = l0.local_addr().unwrap();
    let sec0_srv = sec0.clone();
    let h0 = thread::spawn(move || {
        let cfg = StageWorkerConfig {
            stage_id: 0,
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 2,
            slice_sha256: sha0,
            manifest_id: mid,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 16,
            max_window: 4,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let bounds = cfg.frame_bounds().unwrap();
        let policy = PeerCredentialPolicy::host_to_stage("host_main", "host_main.s0", StageRole::Head);
        let mut replay = ReplayGuard::new(32);
        let (sock, _) = l0.accept().unwrap();
        let mut ch = AuthenticatedChannel::accept_responder(sock, &sec0_srv, &policy, bounds, &mut replay).unwrap();
        let (hdr, _) = ch.recv_frame().unwrap().unwrap();
        assert_eq!(hdr.op, accord_wire::WireOp::HelloReady);
        // Reply with plain cfg.ready_ack(1) which lacks CAP_STAGE_OUTPUT_STEP.
        ch.send_frame(accord_wire::WireOp::HelloReady, 0, &cfg.ready_ack(1).encode().unwrap()).unwrap();
        let _ = ch.recv_frame();
    });
    let targets = vec![StageConnectTarget::tcp(
        0, "host_main", "host_main.s0", StageRole::Head, a0, sec0,
    )];
    let coord = ClusterCoordinator::connect(
        "host_main",
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        16,
        4,
        Duration::from_secs(3),
    )
    .unwrap();
    assert!(!coord.supports_tail_output());
    let err = LiveClusterBackend::new(coord, ActivationQuant::Q8_0, 0, 0)
        .err()
        .expect("LiveClusterBackend::new must reject workers without CAP_STAGE_OUTPUT_STEP")
        .to_string();
    assert!(err.contains("CAP_STAGE_OUTPUT_STEP"), "got: {err}");
    h0.join().unwrap();
}

#[test]
fn remote_tap_descs_use_post_layer_order_zero_across_multiple_taps_and_stages() {
    let make_ack = |stage_id: u16, role: StageRole, first: u32, end: u32, taps: Vec<u32>| {
        accord_wire::ReadyAck {
            stage_id,
            role,
            max_slots: 1,
            first_layer: first,
            end_layer: end,
            slice_sha256: [0u8; 32],
            manifest_id: [1u8; 32],
            plan_epoch: 1,
            capabilities: 0,
            hidden_dim: 2560,
            hc_n: 4,
            max_chunk: 512,
            max_window: 16,
            owned_tap_layers: taps,
        }
    };
    let s0 = make_ack(0, StageRole::Head, 0, 16, vec![5, 15]);
    let s1 = make_ack(1, StageRole::Stage, 16, 32, vec![23, 31]);
    let s2 = make_ack(2, StageRole::Tail, 32, 48, vec![39]);

    let descs = build_remote_tap_descs(&[&s0, &s1, &s2], ActivationQuant::F32);
    assert_eq!(descs.len(), 4);
    assert!(
        descs.iter().all(|d| d.tap_order == 0),
        "all remote tap descriptors must use PostLayer tap_order 0: {descs:?}"
    );
    assert!(descs.iter().all(|d| d.dtype == ActivationQuant::F32));
    assert!(descs.iter().all(|d| d.tap_width == 2560 && d.n_rows == 1));
    let keys: Vec<(u16, u32)> = descs
        .iter()
        .map(|d| (d.owner_stage_id, d.layer_id))
        .collect();
    assert_eq!(keys, vec![(0, 5), (0, 15), (1, 23), (1, 31)]);
    assert!(build_remote_tap_descs(&[&s2], ActivationQuant::F32).is_empty());
}

#[test]
fn remote_tap_descs_and_output_owner_detection_handle_head_output_vs_tail_output() {
    use accord_wire::{CAP_NATIVE_DRAFT, CAP_STAGE_OUTPUT_STEP};

    let make_ack =
        |stage_id: u16, role: StageRole, first: u32, end: u32, caps: u64, taps: Vec<u32>| {
            accord_wire::ReadyAck {
                stage_id,
                role,
                max_slots: 1,
                first_layer: first,
                end_layer: end,
                slice_sha256: [0u8; 32],
                manifest_id: [1u8; 32],
                plan_epoch: 1,
                capabilities: caps,
                hidden_dim: 2560,
                hc_n: 4,
                max_chunk: 512,
                max_window: 8,
                owned_tap_layers: taps,
            }
        };

    // 1. HeadOutput (Stage 0 advertises CAP_STAGE_OUTPUT_STEP | CAP_NATIVE_DRAFT,
    //    Stage 1..2 are pure Stage workers without CAP_STAGE_OUTPUT_STEP):
    //    remote taps MUST be collected ONLY from &acks[1..] (Stage 1 and Stage 2), tap_order = 0!
    let ho_s0 = make_ack(
        0,
        StageRole::Head,
        0,
        16,
        CAP_STAGE_OUTPUT_STEP | CAP_NATIVE_DRAFT,
        vec![5], // Even if populated, HeadOutput must exclude Stage 0 from remote taps.
    );
    let ho_s1 = make_ack(1, StageRole::Stage, 16, 32, 0, vec![23]);
    let ho_s2 = make_ack(2, StageRole::Stage, 32, 48, 0, vec![39, 45]);
    let ho_acks = [&ho_s0, &ho_s1, &ho_s2];
    assert!(is_head_output_acks(&ho_acks));
    assert_eq!(resolve_output_owner_ack_idx(&ho_acks).unwrap(), 0);
    let ho_taps = build_remote_tap_descs(&ho_acks, ActivationQuant::Q8_0);
    let ho_keys: Vec<(u16, u32, u8)> = ho_taps
        .iter()
        .map(|d| (d.owner_stage_id, d.layer_id, d.tap_order))
        .collect();
    assert_eq!(ho_keys, vec![(1, 23, 0), (2, 39, 0), (2, 45, 0)]);

    // 2. TailOutput (Stage 2 advertises CAP_STAGE_OUTPUT_STEP):
    //    remote taps collected from &acks[..2] (Stage 0 and Stage 1).
    let to_s0 = make_ack(0, StageRole::Head, 0, 16, 0, vec![5]);
    let to_s1 = make_ack(1, StageRole::Stage, 16, 32, 0, vec![23]);
    let to_s2 = make_ack(2, StageRole::Tail, 32, 48, CAP_STAGE_OUTPUT_STEP, vec![39]);
    let to_acks = [&to_s0, &to_s1, &to_s2];
    assert!(!is_head_output_acks(&to_acks));
    assert_eq!(resolve_output_owner_ack_idx(&to_acks).unwrap(), 2);
    let to_taps = build_remote_tap_descs(&to_acks, ActivationQuant::Q8_0);
    let to_keys: Vec<(u16, u32, u8)> = to_taps
        .iter()
        .map(|d| (d.owner_stage_id, d.layer_id, d.tap_order))
        .collect();
    assert_eq!(to_keys, vec![(0, 5, 0), (1, 23, 0)]);

    // 3. When both Stage 0 and Stage N-1 advertise CAP_STAGE_OUTPUT_STEP (e.g. reference
    //    backend in TailOutput), is_head_output_acks stays false (TailOutput precedence).
    let both = [&ho_s0, &to_s2];
    assert!(!is_head_output_acks(&both));
    assert_eq!(resolve_output_owner_ack_idx(&both).unwrap(), 1);

    // 4. Neither advertises CAP_STAGE_OUTPUT_STEP -> fail closed.
    let neither = [&to_s0, &ho_s2];
    assert!(!is_head_output_acks(&neither));
    assert!(resolve_output_owner_ack_idx(&neither).is_err());

    // 5. Single stage with CAP_STAGE_OUTPUT_STEP -> TailOutput index 0, empty remote taps.
    assert!(!is_head_output_acks(&[&ho_s0]));
    assert_eq!(resolve_output_owner_ack_idx(&[&ho_s0]).unwrap(), 0);
    assert!(build_remote_tap_descs(&[&ho_s0], ActivationQuant::Q8_0).is_empty());
}

#[test]
fn live_cluster_backend_accepts_head_output_and_picks_stage0_native_draft() {
    use accord_wire::{CAP_NATIVE_DRAFT, CAP_STAGE_OUTPUT_STEP, FrameBounds, ReadyAck, WireOp};

    let sha0 = sha256(b"ho-live-s0");
    let sha1 = sha256(b"ho-live-s1");
    let sec0 = b"ho-live-secret-stage0-32-bytes!!".to_vec();
    let sec1 = b"ho-live-secret-stage1-32-bytes!!".to_vec();
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "ho-live".into(),
        arch: "qwen3moe".into(),
        source_shard_digests: vec![hex_encode_32(&sha0)],
        auxiliary_digests: BTreeMap::new(),
        hidden_dim: 32,
        hc_n: 1,
        wire_quant: ActivationQuant::Q8_0,
        stages: vec![
            ManifestStageSpec {
                stage_id: 0,
                island_id: "host_main".into(),
                unit_id: "gpu0".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1,
                island_id: "edge_node".into(),
                unit_id: "cpu0".into(),
                role: StageRole::Tail,
                first_layer: 2,
                end_layer: 4,
                slice_sha256: hex_encode_32(&sha1),
                owned_tap_layers: vec![3],
                disk_spill: false,
            },
        ],
    })
    .unwrap();
    let mid = manifest.manifest_id;

    let spawn_ack_stage = |stage_id: u16,
                           responder_id: &'static str,
                           role: StageRole,
                           first: u32,
                           end: u32,
                           slice_sha: [u8; 32],
                           caps: u64,
                           taps: Vec<u32>,
                           secret: Vec<u8>| {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let h = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let bounds = FrameBounds::new(32, 1, 16, 8, 64).unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host_main", responder_id, role);
            let mut replay = ReplayGuard::new(64);
            let mut ch =
                AuthenticatedChannel::accept_responder(sock, &secret, &policy, bounds, &mut replay)
                    .unwrap();
            let (hdr, _) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(hdr.op, WireOp::HelloReady);
            let ack = ReadyAck {
                stage_id,
                role,
                max_slots: 1,
                first_layer: first,
                end_layer: end,
                slice_sha256: slice_sha,
                manifest_id: mid,
                plan_epoch: 1,
                capabilities: caps,
                hidden_dim: 32,
                hc_n: 1,
                max_chunk: 16,
                max_window: 8,
                owned_tap_layers: taps,
            };
            ch.send_frame(WireOp::HelloReady, 0, &ack.encode().unwrap())
                .unwrap();
            let _ = ch.recv_frame();
        });
        (addr, h)
    };

    let (a0, h0) = spawn_ack_stage(
        0,
        "host_main.s0",
        StageRole::Head,
        0,
        2,
        sha0,
        CAP_STAGE_OUTPUT_STEP | CAP_NATIVE_DRAFT,
        vec![],
        sec0.clone(),
    );
    let (a1, h1) = spawn_ack_stage(
        1,
        "edge_node.s1",
        StageRole::Tail,
        2,
        4,
        sha1,
        0,
        vec![3],
        sec1.clone(),
    );
    let targets = vec![
        StageConnectTarget::tcp(0, "host_main", "host_main.s0", StageRole::Head, a0, sec0),
        StageConnectTarget::tcp(1, "edge_node", "edge_node.s1", StageRole::Tail, a1, sec1),
    ];
    let coord = ClusterCoordinator::connect(
        "host_main",
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        16,
        8,
        Duration::from_secs(3),
    )
    .unwrap();
    let backend = LiveClusterBackend::new(coord, ActivationQuant::Q8_0, 0, 0)
        .expect("LiveClusterBackend::new must accept HeadOutput Stage 0 CAP_STAGE_OUTPUT_STEP");
    assert_eq!(
        backend.speculative_max_draft(),
        Some(7),
        "HeadOutput must read CAP_NATIVE_DRAFT from Stage 0"
    );
    assert_eq!(backend.remote_tap_descs.len(), 1);
    assert_eq!(backend.remote_tap_descs[0].owner_stage_id, 1);
    assert_eq!(backend.remote_tap_descs[0].layer_id, 3);
    assert_eq!(backend.remote_tap_descs[0].tap_order, 0);
    drop(backend);
    h0.join().unwrap();
    h1.join().unwrap();
}
