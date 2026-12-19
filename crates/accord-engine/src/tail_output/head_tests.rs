//! Loopback end-to-end tests for same-process `HeadOutput` over `WireOp::StageOutputStep` (`op = 23`).
//!
//! Covers 2-stage and 3-stage `HeadOutput` prefill (fast overlapped, DFlash2 remote-tap feed,
//! and MTP full-hidden feed), decode with rollback isolation (`Stage 0` `rb = 0`, `Stage 1..N-1`
//! `rb = pending_remote_rollback`), `FinalizeTurn` pending-token flush, and fail-closed topology checks.

use super::*;
use crate::coordinator::{PipelineRoutingMode, StageConnectTarget};
use crate::vault_cache::{ClusterManifest, ManifestBody, ManifestStageSpec};
use accord_wire::{
    CAP_NATIVE_DRAFT, CAP_NO_HIDDEN_OUT, CAP_OUTPUT_HEAD, CAP_STAGE_OUTPUT_STEP, CAP_TOKENIZER,
    OP_FLAG_NO_HIDDEN_OUT, OP_FLAG_PREFILL_FINAL, OP_FLAG_TAIL_REDUCE, StageRole, hex_encode_32,
};
use accord_wire_c::{
    AcrdEmittedToken, AcrdForwardView, AcrdOutputStepResult, AcrdSamplingParams, AcrdServerConfig,
    AcrdStageCallbacks, AcrdStageConfig, AcrdTapOut, acrd_serve_stage_tcp,
};
use std::collections::BTreeMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::mpsc;
use std::time::Duration;

#[derive(Debug, Clone)]
struct StepLog {
    n_tokens: u32,
    op_flags: u8,
    rollback: u32,
    has_hidden: bool,
    tap_layers: Vec<u32>,
}

struct HeadMockResult {
    fwd_rollbacks: Vec<u32>,
    step_logs: Vec<StepLog>,
    finalize_calls: Vec<(u32, u32)>,
}

struct RemoteMockResult {
    prefill_flags: Vec<(u32, u32, u8)>,
    decode_rollbacks: Vec<u32>,
    finalize_calls: Vec<(u32, u32)>,
}

struct HeadMockCtx {
    port_tx: Option<mpsc::Sender<u16>>,
    fwd_rollbacks: Vec<u32>,
    step_logs: Vec<StepLog>,
    finalize_calls: Vec<(u32, u32)>,
    emitted: Vec<AcrdEmittedToken>,
    next_tokens: Vec<u32>,
    decode_step_idx: u32,
}

struct RemoteMockCtx {
    port_tx: Option<mpsc::Sender<u16>>,
    owned_tap_layer: Option<u32>,
    prefill_flags: Vec<(u32, u32, u8)>,
    decode_rollbacks: Vec<u32>,
    finalize_calls: Vec<(u32, u32)>,
    tap_buf: Vec<f32>,
    tap_out: Vec<AcrdTapOut>,
}

unsafe extern "C" fn head_listen(ctx: *mut c_void, port: u16) {
    let c = unsafe { &mut *(ctx as *mut HeadMockCtx) };
    if let Some(tx) = c.port_tx.take() {
        let _ = tx.send(port);
    }
}

unsafe extern "C" fn remote_listen(ctx: *mut c_void, port: u16) {
    let c = unsafe { &mut *(ctx as *mut RemoteMockCtx) };
    if let Some(tx) = c.port_tx.take() {
        let _ = tx.send(port);
    }
}

unsafe extern "C" fn head_forward(
    ctx: *mut c_void,
    req: *const AcrdForwardView,
    out_hidden_f32: *mut f32,
    out_hidden_cap: usize,
    out_rows: *mut u32,
    out_new_pos: *mut u32,
    _err_buf: *mut c_char,
    _err_cap: usize,
) -> c_int {
    let c = unsafe { &mut *(ctx as *mut HeadMockCtx) };
    let r = unsafe { &*req };
    if r.is_prefill == 0 {
        c.fwd_rollbacks.push(r.rollback_tokens);
    }
    let toks = unsafe { std::slice::from_raw_parts(r.token_ids, r.n_tokens as usize) };
    let rw = r.row_width as usize;
    assert!(toks.len() * rw <= out_hidden_cap);
    let out = unsafe { std::slice::from_raw_parts_mut(out_hidden_f32, toks.len() * rw) };
    for (ti, &tok) in toks.iter().enumerate() {
        for d in 0..rw {
            out[ti * rw + d] = ((tok % 17) as f32) * 0.125 + (d % 4) as f32 * 0.0625;
        }
    }
    unsafe {
        *out_rows = r.n_tokens;
        *out_new_pos = r.position + r.n_tokens;
    }
    0
}

unsafe extern "C" fn head_output_step(
    ctx: *mut c_void,
    req: *const AcrdForwardView,
    _sampling: *const AcrdSamplingParams,
    _max_draft: u32,
    out_res: *mut AcrdOutputStepResult,
    _err_buf: *mut c_char,
    _err_cap: usize,
) -> c_int {
    let c = unsafe { &mut *(ctx as *mut HeadMockCtx) };
    let r = unsafe { &*req };
    let tap_layers = if r.n_remote_taps == 0 {
        Vec::new()
    } else {
        let views = unsafe { std::slice::from_raw_parts(r.remote_taps, r.n_remote_taps) };
        views.iter().map(|v| v.layer_id).collect()
    };
    c.step_logs.push(StepLog {
        n_tokens: r.n_tokens,
        op_flags: r.op_flags,
        rollback: r.rollback_tokens,
        has_hidden: !r.hidden_in_f32.is_null(),
        tap_layers,
    });
    let o = unsafe { &mut *out_res };
    if (r.op_flags & OP_FLAG_NO_HIDDEN_OUT) != 0 {
        o.new_committed_pos = r.position + r.n_tokens;
        o.accepted_count = 0;
        o.upstream_rollback_tokens = 0;
        o.emitted = std::ptr::null();
        o.emitted_count = 0;
        o.next_window_tokens = std::ptr::null();
        o.next_window_len = 0;
        return 0;
    }
    c.emitted.clear();
    if (r.op_flags & OP_FLAG_PREFILL_FINAL) != 0 {
        c.emitted.push(AcrdEmittedToken {
            token_id: 500,
            item_flags: 0,
            piece_utf8: b"Hi".as_ptr(),
            piece_len: 2,
        });
        c.next_tokens = vec![500, 501, 502, 503];
        o.new_committed_pos = r.position + r.n_tokens;
        o.accepted_count = 0;
        o.upstream_rollback_tokens = 0;
    } else {
        c.decode_step_idx += 1;
        c.emitted.push(AcrdEmittedToken {
            token_id: 501 + c.decode_step_idx,
            item_flags: 0,
            piece_utf8: b"a".as_ptr(),
            piece_len: 1,
        });
        c.emitted.push(AcrdEmittedToken {
            token_id: 600 + c.decode_step_idx,
            item_flags: 0,
            piece_utf8: b"b".as_ptr(),
            piece_len: 1,
        });
        c.next_tokens = vec![600 + c.decode_step_idx, 610, 611, 612];
        o.new_committed_pos = r.position + 2;
        o.accepted_count = 1;
        o.upstream_rollback_tokens = r.n_tokens.saturating_sub(2);
    }
    o.emitted = c.emitted.as_ptr();
    o.emitted_count = c.emitted.len();
    o.next_window_tokens = c.next_tokens.as_ptr();
    o.next_window_len = c.next_tokens.len();
    0
}

unsafe extern "C" fn head_finalize(
    ctx: *mut c_void,
    _slot_id: u16,
    expected_pos: u32,
    pending_token: u32,
    _pending_hidden: *const f32,
    _out_hidden: *mut f32,
    _out_cap: usize,
    out_flushed: *mut u8,
    out_final_pos: *mut u32,
    _err_buf: *mut c_char,
    _err_cap: usize,
) -> c_int {
    let c = unsafe { &mut *(ctx as *mut HeadMockCtx) };
    c.finalize_calls.push((expected_pos, pending_token));
    unsafe {
        *out_flushed = 0;
        *out_final_pos = expected_pos;
    }
    0
}

unsafe extern "C" fn head_chat_prepare(
    _ctx: *mut c_void,
    _req_json: *const c_char,
    _req_len: usize,
    rsp_buf: *mut c_char,
    rsp_cap: usize,
    out_len: *mut usize,
    _err_buf: *mut c_char,
    _err_cap: usize,
) -> c_int {
    let json = br#"{"prompt_ids":[1,2,3,4,5],"generation_suffix_ids":[],"eos_ids":[2],"vocab_size":1024}"#;
    if json.len() > rsp_cap {
        return -1;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(json.as_ptr(), rsp_buf as *mut u8, json.len());
        *out_len = json.len();
    }
    0
}

unsafe extern "C" fn remote_forward(
    ctx: *mut c_void,
    req: *const AcrdForwardView,
    out_hidden_f32: *mut f32,
    out_hidden_cap: usize,
    out_rows: *mut u32,
    out_new_pos: *mut u32,
    _err_buf: *mut c_char,
    _err_cap: usize,
) -> c_int {
    let c = unsafe { &mut *(ctx as *mut RemoteMockCtx) };
    let r = unsafe { &*req };
    if r.is_prefill != 0 {
        c.prefill_flags.push((r.position, r.n_tokens, r.op_flags));
    } else {
        c.decode_rollbacks.push(r.rollback_tokens);
    }
    let rw = r.row_width as usize;
    let in_slice = unsafe { std::slice::from_raw_parts(r.hidden_in_f32, (r.n_tokens as usize) * rw) };
    if (r.op_flags & OP_FLAG_NO_HIDDEN_OUT) != 0 {
        unsafe { *out_rows = 0 };
    } else if (r.op_flags & OP_FLAG_TAIL_REDUCE) != 0 {
        assert!(rw <= out_hidden_cap);
        let last_off = ((r.n_tokens as usize) - 1) * rw;
        let out = unsafe { std::slice::from_raw_parts_mut(out_hidden_f32, rw) };
        for d in 0..rw {
            out[d] = in_slice[last_off + d] + 0.5;
        }
        unsafe { *out_rows = 1 };
    } else {
        let total = (r.n_tokens as usize) * rw;
        assert!(total <= out_hidden_cap);
        let out = unsafe { std::slice::from_raw_parts_mut(out_hidden_f32, total) };
        for i in 0..total {
            out[i] = in_slice[i] + 0.5;
        }
        unsafe { *out_rows = r.n_tokens };
    }
    unsafe { *out_new_pos = r.position + r.n_tokens };
    0
}

unsafe extern "C" fn remote_collect_taps(
    ctx: *mut c_void,
    req: *const AcrdForwardView,
    out_taps: *mut *const AcrdTapOut,
    out_n_taps: *mut usize,
    _err_buf: *mut c_char,
    _err_cap: usize,
) -> c_int {
    let c = unsafe { &mut *(ctx as *mut RemoteMockCtx) };
    let r = unsafe { &*req };
    let Some(layer_id) = c.owned_tap_layer else {
        unsafe {
            *out_taps = std::ptr::null();
            *out_n_taps = 0;
        }
        return 0;
    };
    let elems = (r.n_tokens as usize) * (r.row_width as usize);
    c.tap_buf.clear();
    c.tap_buf.resize(elems, (layer_id as f32) * 0.01);
    c.tap_out.clear();
    c.tap_out.push(AcrdTapOut {
        layer_id,
        tap_order: 0,
        _pad0: 0,
        _pad1: 0,
        tap_width: r.row_width,
        n_rows: r.n_tokens,
        data_f32: c.tap_buf.as_ptr(),
    });
    unsafe {
        *out_taps = c.tap_out.as_ptr();
        *out_n_taps = c.tap_out.len();
    }
    0
}

unsafe extern "C" fn remote_dummy_output_step(
    _ctx: *mut c_void,
    _req: *const AcrdForwardView,
    _sampling: *const AcrdSamplingParams,
    _max_draft: u32,
    _out_res: *mut AcrdOutputStepResult,
    _err_buf: *mut c_char,
    _err_cap: usize,
) -> c_int {
    -1
}

unsafe extern "C" fn remote_finalize(
    ctx: *mut c_void,
    _slot_id: u16,
    expected_pos: u32,
    pending_token: u32,
    _pending_hidden: *const f32,
    _out_hidden: *mut f32,
    _out_cap: usize,
    out_flushed: *mut u8,
    out_final_pos: *mut u32,
    _err_buf: *mut c_char,
    _err_cap: usize,
) -> c_int {
    let c = unsafe { &mut *(ctx as *mut RemoteMockCtx) };
    c.finalize_calls.push((expected_pos, pending_token));
    unsafe {
        *out_flushed = 0;
        *out_final_pos = expected_pos;
    }
    0
}

fn spawn_head_stage(
    manifest_id: [u8; 32],
    slice_sha: [u8; 32],
    secret: [u8; 32],
    end_layer: u32,
    max_chunk: u32,
    extra_caps: u64,
    with_output_step: bool,
) -> (u16, std::thread::JoinHandle<HeadMockResult>) {
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let listen = CString::new("127.0.0.1:0").unwrap();
        let wid = CString::new("host.stage_0").unwrap();
        let mut ctx = Box::new(HeadMockCtx {
            port_tx: Some(tx),
            fwd_rollbacks: Vec::new(),
            step_logs: Vec::new(),
            finalize_calls: Vec::new(),
            emitted: Vec::new(),
            next_tokens: Vec::new(),
            decode_step_idx: 0,
        });
        let ctx_ptr = (&mut *ctx as *mut HeadMockCtx) as *mut c_void;
        let srv_cfg = AcrdServerConfig {
            abi_version: accord_wire_c::ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
            listen_addr: listen.as_ptr(),
            peer_id: wid.as_ptr(),
            allowed_initiator_id: std::ptr::null(),
            secret: secret.as_ptr(),
            secret_len: secret.len(),
            secret_file_path: std::ptr::null(),
            io_timeout_secs: 10,
            reserved0: 0,
            on_listening: Some(head_listen),
            on_listening_ctx: ctx_ptr,
        };
        let stage_cfg = AcrdStageConfig {
            abi_version: accord_wire_c::ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
            stage_id: 0,
            role: StageRole::Head as u8,
            wire_quant: WireDType::Q8_0 as u8,
            max_slots: 1,
            reserved0: 0,
            first_layer: 0,
            end_layer,
            hidden_dim: 64,
            hc_n: 1,
            max_chunk,
            max_window: 8,
            plan_epoch: 1,
            capabilities: CAP_IN_PLACE_HEAD_EMBED | extra_caps,
            manifest_id,
            slice_sha256: slice_sha,
            owned_tap_layers: std::ptr::null(),
            n_owned_taps: 0,
        };
        let cb = AcrdStageCallbacks {
            abi_version: accord_wire_c::ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
            user_ctx: ctx_ptr,
            on_listening: None,
            on_forward: Some(head_forward),
            on_stage_output_step: if with_output_step { Some(head_output_step) } else { None },
            on_finalize_turn: Some(head_finalize),
            on_reset: None,
            on_save_state: None,
            on_restore_state: None,
            on_chat_prepare_json: if (extra_caps & CAP_TOKENIZER) != 0 {
                Some(head_chat_prepare)
            } else {
                None
            },
            on_collect_taps: None,
        };
        assert_eq!(
            unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) },
            0
        );
        HeadMockResult {
            fwd_rollbacks: ctx.fwd_rollbacks,
            step_logs: ctx.step_logs,
            finalize_calls: ctx.finalize_calls,
        }
    });
    let port = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    (port, handle)
}

#[allow(clippy::too_many_arguments)]
fn spawn_remote_stage(
    stage_id: u16,
    peer_name: &'static str,
    role: StageRole,
    first_layer: u32,
    end_layer: u32,
    manifest_id: [u8; 32],
    slice_sha: [u8; 32],
    secret: [u8; 32],
    max_chunk: u32,
    caps: u64,
    owned_tap_layer: Option<u32>,
    with_output_step: bool,
) -> (u16, std::thread::JoinHandle<RemoteMockResult>) {
    let (tx, rx) = mpsc::channel();
    let handle = std::thread::spawn(move || {
        let listen = CString::new("127.0.0.1:0").unwrap();
        let wid = CString::new(peer_name).unwrap();
        let taps_vec: Vec<u32> = owned_tap_layer.into_iter().collect();
        let mut ctx = Box::new(RemoteMockCtx {
            port_tx: Some(tx),
            owned_tap_layer,
            prefill_flags: Vec::new(),
            decode_rollbacks: Vec::new(),
            finalize_calls: Vec::new(),
            tap_buf: Vec::new(),
            tap_out: Vec::new(),
        });
        let ctx_ptr = (&mut *ctx as *mut RemoteMockCtx) as *mut c_void;
        let srv_cfg = AcrdServerConfig {
            abi_version: accord_wire_c::ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
            listen_addr: listen.as_ptr(),
            peer_id: wid.as_ptr(),
            allowed_initiator_id: std::ptr::null(),
            secret: secret.as_ptr(),
            secret_len: secret.len(),
            secret_file_path: std::ptr::null(),
            io_timeout_secs: 10,
            reserved0: 0,
            on_listening: Some(remote_listen),
            on_listening_ctx: ctx_ptr,
        };
        let stage_cfg = AcrdStageConfig {
            abi_version: accord_wire_c::ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
            stage_id,
            role: role as u8,
            wire_quant: WireDType::Q8_0 as u8,
            max_slots: 1,
            reserved0: 0,
            first_layer,
            end_layer,
            hidden_dim: 64,
            hc_n: 1,
            max_chunk,
            max_window: 8,
            plan_epoch: 1,
            capabilities: caps,
            manifest_id,
            slice_sha256: slice_sha,
            owned_tap_layers: if taps_vec.is_empty() {
                std::ptr::null()
            } else {
                taps_vec.as_ptr()
            },
            n_owned_taps: taps_vec.len(),
        };
        let cb = AcrdStageCallbacks {
            abi_version: accord_wire_c::ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageCallbacks>() as u32,
            user_ctx: ctx_ptr,
            on_listening: None,
            on_forward: Some(remote_forward),
            on_stage_output_step: if with_output_step { Some(remote_dummy_output_step) } else { None },
            on_finalize_turn: Some(remote_finalize),
            on_reset: None,
            on_save_state: None,
            on_restore_state: None,
            on_chat_prepare_json: None,
            on_collect_taps: if owned_tap_layer.is_some() {
                Some(remote_collect_taps)
            } else {
                None
            },
        };
        assert_eq!(
            unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, std::ptr::null()) },
            0
        );
        RemoteMockResult {
            prefill_flags: ctx.prefill_flags,
            decode_rollbacks: ctx.decode_rollbacks,
            finalize_calls: ctx.finalize_calls,
        }
    });
    let port = rx.recv_timeout(Duration::from_secs(5)).unwrap();
    (port, handle)
}

#[test]
fn two_stage_head_output_fast_prefill_decode_rollback_and_finalize_flush() {
    let sec0 = [0x11u8; 32];
    let sec1 = [0x22u8; 32];
    let sha0 = [0xA0u8; 32];
    let sha1 = [0xB1u8; 32];
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: accord_wire::ACRD_VERSION,
        model_id: "test-head-output-2s".into(),
        arch: "qwen35moe".into(),
        hidden_dim: 64,
        hc_n: 1,
        wire_quant: WireDType::Q8_0,
        source_shard_digests: vec![hex_encode_32(&[0x55u8; 32])],
        auxiliary_digests: BTreeMap::new(),
        stages: vec![
            ManifestStageSpec {
                stage_id: 0,
                island_id: "host".into(),
                unit_id: "gpu0".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 12,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: Vec::new(),
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1,
                island_id: "remote".into(),
                unit_id: "cpu0".into(),
                role: StageRole::Stage,
                first_layer: 12,
                end_layer: 24,
                slice_sha256: hex_encode_32(&sha1),
                owned_tap_layers: Vec::new(),
                disk_spill: false,
            },
        ],
    })
    .unwrap();

    let (p0, t0) = spawn_head_stage(
        manifest.manifest_id,
        sha0,
        sec0,
        12,
        8,
        CAP_TOKENIZER,
        true,
    );
    let (p1, t1) = spawn_remote_stage(
        1,
        "remote.stage_1",
        StageRole::Stage,
        12,
        24,
        manifest.manifest_id,
        sha1,
        sec1,
        8,
        CAP_NO_HIDDEN_OUT,
        None,
        false,
    );

    let targets = vec![
        StageConnectTarget::tcp(
            0, "host", "host.stage_0", StageRole::Head,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p0), sec0.to_vec(),
        ),
        StageConnectTarget::tcp(
            1, "remote", "remote.stage_1", StageRole::Stage,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p1), sec1.to_vec(),
        ),
    ];
    let mut coord = ClusterCoordinator::connect(
        "host_0", manifest, 1, &targets, PipelineRoutingMode::HostRelay,
        8, 8, Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(coord.output_topology(), OutputTopology::HeadOutput);
    assert_eq!(coord.output_stage_index(), 0);
    assert_eq!(coord.tokenizer_stage_index(), 0);
    assert!(coord.supports_output_step());
    assert!(coord.supports_tail_output());
    assert!(!coord.tail_supports_native_draft());

    let prep = coord
        .leader_prepare_chat(&accord_wire::LeaderChatPrepareReq {
            messages: Vec::new(),
            enable_thinking: None,
        })
        .unwrap();
    assert_eq!(prep.prompt_ids, vec![1, 2, 3, 4, 5]);

    // 20 tokens / max_chunk=8 -> 3 chunks [8, 8, 4]: fast overlapped pipeline!
    let prompt: Vec<u32> = (1..=20).collect();
    let params = LeaderSampleParams::default();
    let pf = coord
        .prefill_tail_output(&prompt, WireDType::Q8_0, &[], &params, 0, &[])
        .unwrap();
    assert_eq!(pf.emitted[0].token_id, 500);
    assert_eq!(coord.forwarded_pos(), 20);

    // Decode step 1 -> returns upstream_rollback=2; step 2 -> Stage 0 gets rb=0, Stage 1 gets rb=2!
    let s1 = coord
        .step_tail_output(&pf.next_window_tokens, WireDType::Q8_0, &[], &params, 3, &[])
        .unwrap();
    assert_eq!(s1.upstream_rollback_tokens, 2);
    assert_eq!(coord.forwarded_pos(), 22);
    let s2 = coord
        .step_tail_output(&s1.next_window_tokens, WireDType::Q8_0, &[], &params, 3, &[])
        .unwrap();
    assert_eq!(s2.upstream_rollback_tokens, 2);
    assert_eq!(coord.forwarded_pos(), 24);
    assert_eq!(coord.pending_token(), Some(602));

    // FinalizeTurn flushes pending_token=602 via HeadOutput (Stage 0 rb=0 -> Stage 1 rb=2 -> parallel FinalizeTurn;
    // Stage 0 skips the redundant StageOutputStep flush RPC when CAP_NATIVE_DRAFT is absent).
    let (fin_pos, _) = coord.finalize_turn_with_leader_embed(WireDType::Q8_0, None).unwrap();
    assert_eq!(fin_pos, 25);
    assert_eq!(coord.pending_token(), None);

    coord.shutdown_all();
    let h0 = t0.join().unwrap();
    let r1 = t1.join().unwrap();

    // Stage 0 NEVER received a non-zero rollback on ForwardWindow or StageOutputStep!
    assert_eq!(h0.fwd_rollbacks, vec![0, 0, 0], "Stage 0 decode/flush rollbacks must always be 0");
    assert!(h0.step_logs.iter().all(|l| l.rollback == 0));
    // Stage 0 saw: 1 prefill final (PREFILL_FINAL | TAIL_REDUCE) + 2 decode steps (no flush RPC without native draft).
    assert_eq!(h0.step_logs.len(), 3);
    assert_eq!(h0.step_logs[0].op_flags, OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE);
    assert_eq!(h0.step_logs[0].n_tokens, 4);
    assert_eq!(h0.finalize_calls, vec![(25, NO_PENDING_TOKEN)]);

    // Stage 1 prefill: 2x NO_HIDDEN_OUT, 1x TAIL_REDUCE; decode/flush rollbacks: [0, 2, 2].
    assert_eq!(
        r1.prefill_flags,
        vec![
            (0, 8, OP_FLAG_NO_HIDDEN_OUT),
            (8, 8, OP_FLAG_NO_HIDDEN_OUT),
            (16, 4, OP_FLAG_TAIL_REDUCE),
        ]
    );
    assert_eq!(r1.decode_rollbacks, vec![0, 2, 2]);
    assert_eq!(r1.finalize_calls, vec![(25, NO_PENDING_TOKEN)]);
}

#[test]
fn two_stage_head_output_dflash2_remote_taps_and_mtp_prefill_feed() {
    // Part A: DFlash2 (CAP_NATIVE_DRAFT + remote tap on Stage 1)
    let sec0 = [0x31u8; 32];
    let sec1 = [0x32u8; 32];
    let sha0 = [0xC0u8; 32];
    let sha1 = [0xC1u8; 32];
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: accord_wire::ACRD_VERSION,
        model_id: "test-head-dflash2".into(),
        arch: "qwen35moe".into(),
        hidden_dim: 64,
        hc_n: 1,
        wire_quant: WireDType::Q8_0,
        source_shard_digests: vec![hex_encode_32(&[0x66u8; 32])],
        auxiliary_digests: BTreeMap::new(),
        stages: vec![
            ManifestStageSpec {
                stage_id: 0,
                island_id: "host".into(),
                unit_id: "gpu0".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 8,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: Vec::new(),
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1,
                island_id: "remote".into(),
                unit_id: "gpu1".into(),
                role: StageRole::Stage,
                first_layer: 8,
                end_layer: 16,
                slice_sha256: hex_encode_32(&sha1),
                owned_tap_layers: vec![10],
                disk_spill: false,
            },
        ],
    })
    .unwrap();

    let (p0, t0) = spawn_head_stage(
        manifest.manifest_id, sha0, sec0, 8, 8, CAP_NATIVE_DRAFT, true,
    );
    let (p1, t1) = spawn_remote_stage(
        1, "remote.stage_1", StageRole::Stage, 8, 16, manifest.manifest_id, sha1, sec1, 8,
        CAP_NO_HIDDEN_OUT, Some(10), false,
    );
    let targets = vec![
        StageConnectTarget::tcp(
            0, "host", "host.stage_0", StageRole::Head,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p0), sec0.to_vec(),
        ),
        StageConnectTarget::tcp(
            1, "remote", "remote.stage_1", StageRole::Stage,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p1), sec1.to_vec(),
        ),
    ];
    let mut coord = ClusterCoordinator::connect(
        "host_0", manifest.clone(), 1, &targets, PipelineRoutingMode::HostRelay,
        8, 8, Duration::from_secs(10),
    )
    .unwrap();
    assert!(coord.tail_supports_native_draft());
    let tap10 = vec![TapDescriptor {
        layer_id: 10,
        tap_order: 0,
        dtype: WireDType::Q8_0,
        owner_stage_id: 1,
        tap_width: 64,
        n_rows: 1,
    }];
    let prompt: Vec<u32> = (1..=20).collect();
    let params = LeaderSampleParams::default();
    let pf = coord
        .prefill_tail_output(&prompt, WireDType::Q8_0, &tap10, &params, 3, &[])
        .unwrap();
    let s1 = coord
        .step_tail_output(&pf.next_window_tokens, WireDType::Q8_0, &tap10, &params, 3, &[])
        .unwrap();
    assert_eq!(s1.accepted_count, 1);
    let (fin_pos, _) = coord.finalize_turn_with_leader_embed(WireDType::Q8_0, None).unwrap();
    assert_eq!(fin_pos, 23);
    coord.shutdown_all();
    let h0 = t0.join().unwrap();
    let _r1 = t1.join().unwrap();

    // Expect: 2x intermediate drafter feed (NO_HIDDEN_OUT, has_hidden=false, tap 10),
    // 1x PREFILL_FINAL | TAIL_REDUCE (has_hidden=true, tap 10), 1x decode (tap 10), 1x flush (tap 10).
    assert_eq!(h0.step_logs.len(), 5);
    assert_eq!(h0.step_logs[0].op_flags, OP_FLAG_NO_HIDDEN_OUT);
    assert!(!h0.step_logs[0].has_hidden);
    assert_eq!(h0.step_logs[0].tap_layers, vec![10]);
    assert_eq!(h0.step_logs[1].op_flags, OP_FLAG_NO_HIDDEN_OUT);
    assert!(!h0.step_logs[1].has_hidden);
    assert_eq!(h0.step_logs[2].op_flags, OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE);
    assert!(h0.step_logs[2].has_hidden);
    assert_eq!(h0.step_logs[2].tap_layers, vec![10]);
    assert_eq!(h0.step_logs[3].op_flags, 0);
    assert_eq!(h0.step_logs[3].tap_layers, vec![10]);
    assert_eq!(h0.step_logs[4].op_flags, OP_FLAG_NO_HIDDEN_OUT);
    assert!(!h0.step_logs[4].has_hidden, "DFlash2 flush must skip redundant hidden transfer");
    assert_eq!(h0.step_logs[4].tap_layers, vec![10]);

    // Part B: MTP (CAP_NATIVE_DRAFT, requested_taps = []) -> full hidden_N on every chunk!
    let manifest_mtp = ClusterManifest::from_body(ManifestBody {
        stages: vec![
            manifest.body.stages[0].clone(),
            ManifestStageSpec {
                owned_tap_layers: Vec::new(),
                disk_spill: false,
                ..manifest.body.stages[1].clone()
            },
        ],
        ..manifest.body
    })
    .unwrap();
    let (p0, t0) = spawn_head_stage(
        manifest_mtp.manifest_id, sha0, sec0, 8, 8, CAP_NATIVE_DRAFT, true,
    );
    let (p1, t1) = spawn_remote_stage(
        1, "remote.stage_1", StageRole::Stage, 8, 16, manifest_mtp.manifest_id, sha1, sec1, 8,
        CAP_NO_HIDDEN_OUT, None, false,
    );
    let targets = vec![
        StageConnectTarget::tcp(
            0, "host", "host.stage_0", StageRole::Head,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p0), sec0.to_vec(),
        ),
        StageConnectTarget::tcp(
            1, "remote", "remote.stage_1", StageRole::Stage,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p1), sec1.to_vec(),
        ),
    ];
    let mut coord = ClusterCoordinator::connect(
        "host_0", manifest_mtp, 1, &targets, PipelineRoutingMode::HostRelay,
        8, 8, Duration::from_secs(10),
    )
    .unwrap();
    let _pf = coord
        .prefill_tail_output(&prompt, WireDType::Q8_0, &[], &params, 3, &[])
        .unwrap();
    coord.shutdown_all();
    let h0 = t0.join().unwrap();
    let r1 = t1.join().unwrap();
    assert_eq!(r1.prefill_flags, vec![(0, 8, 0), (8, 8, 0), (16, 4, 0)]);
    assert_eq!(h0.step_logs.len(), 3);
    assert_eq!(h0.step_logs[0].op_flags, OP_FLAG_NO_HIDDEN_OUT);
    assert!(h0.step_logs[0].has_hidden);
    assert_eq!(h0.step_logs[1].op_flags, OP_FLAG_NO_HIDDEN_OUT);
    assert!(h0.step_logs[1].has_hidden);
    assert_eq!(h0.step_logs[2].op_flags, OP_FLAG_PREFILL_FINAL);
    assert!(h0.step_logs[2].has_hidden);
}

#[test]
fn three_stage_head_output_remote_taps_rollback_and_ambiguous_fail_closed() {
    let sec0 = [0x41u8; 32];
    let sec1 = [0x42u8; 32];
    let sec2 = [0x43u8; 32];
    let sha0 = [0xD0u8; 32];
    let sha1 = [0xD1u8; 32];
    let sha2 = [0xD2u8; 32];
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: accord_wire::ACRD_VERSION,
        model_id: "test-head-output-3s".into(),
        arch: "qwen35moe".into(),
        hidden_dim: 64,
        hc_n: 1,
        wire_quant: WireDType::Q8_0,
        source_shard_digests: vec![hex_encode_32(&[0x77u8; 32])],
        auxiliary_digests: BTreeMap::new(),
        stages: vec![
            ManifestStageSpec {
                stage_id: 0,
                island_id: "host".into(),
                unit_id: "gpu0".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 4,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: Vec::new(),
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1,
                island_id: "mid".into(),
                unit_id: "cpu0".into(),
                role: StageRole::Stage,
                first_layer: 4,
                end_layer: 8,
                slice_sha256: hex_encode_32(&sha1),
                owned_tap_layers: vec![5],
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 2,
                island_id: "far".into(),
                unit_id: "cpu1".into(),
                role: StageRole::Stage,
                first_layer: 8,
                end_layer: 12,
                slice_sha256: hex_encode_32(&sha2),
                owned_tap_layers: vec![11],
                disk_spill: false,
            },
        ],
    })
    .unwrap();

    let (p0, t0) = spawn_head_stage(
        manifest.manifest_id, sha0, sec0, 4, 8, CAP_NATIVE_DRAFT, true,
    );
    let (p1, t1) = spawn_remote_stage(
        1, "mid.stage_1", StageRole::Stage, 4, 8, manifest.manifest_id, sha1, sec1, 8,
        CAP_NO_HIDDEN_OUT, Some(5), false,
    );
    let (p2, t2) = spawn_remote_stage(
        2, "far.stage_2", StageRole::Stage, 8, 12, manifest.manifest_id, sha2, sec2, 8,
        CAP_NO_HIDDEN_OUT, Some(11), false,
    );
    let targets = vec![
        StageConnectTarget::tcp(
            0, "host", "host.stage_0", StageRole::Head,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p0), sec0.to_vec(),
        ),
        StageConnectTarget::tcp(
            1, "mid", "mid.stage_1", StageRole::Stage,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p1), sec1.to_vec(),
        ),
        StageConnectTarget::tcp(
            2, "far", "far.stage_2", StageRole::Stage,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), p2), sec2.to_vec(),
        ),
    ];
    let mut coord = ClusterCoordinator::connect(
        "host_0", manifest, 1, &targets, PipelineRoutingMode::HostRelay,
        8, 8, Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(coord.output_topology(), OutputTopology::HeadOutput);
    let taps = vec![
        TapDescriptor {
            layer_id: 5, tap_order: 0, dtype: WireDType::Q8_0,
            owner_stage_id: 1, tap_width: 64, n_rows: 1,
        },
        TapDescriptor {
            layer_id: 11, tap_order: 0, dtype: WireDType::Q8_0,
            owner_stage_id: 2, tap_width: 64, n_rows: 1,
        },
    ];
    let params = LeaderSampleParams::default();
    let prompt: Vec<u32> = (1..=12).collect();
    let pf = coord
        .prefill_tail_output(&prompt, WireDType::Q8_0, &taps, &params, 3, &[])
        .unwrap();
    let s1 = coord
        .step_tail_output(&pf.next_window_tokens, WireDType::Q8_0, &taps, &params, 3, &[])
        .unwrap();
    let _s2 = coord
        .step_tail_output(&s1.next_window_tokens, WireDType::Q8_0, &taps, &params, 3, &[])
        .unwrap();
    let (fin_pos, _) = coord.finalize_turn_with_leader_embed(WireDType::Q8_0, None).unwrap();
    assert_eq!(fin_pos, 17);
    coord.shutdown_all();

    let h0 = t0.join().unwrap();
    let r1 = t1.join().unwrap();
    let r2 = t2.join().unwrap();
    assert_eq!(h0.fwd_rollbacks, vec![0, 0, 0]);
    assert_eq!(r1.decode_rollbacks, vec![0, 2, 2]);
    assert_eq!(r2.decode_rollbacks, vec![0, 2, 2]);
    for log in &h0.step_logs {
        assert_eq!(log.tap_layers, vec![5, 11], "remote taps from Stage 1 and Stage 2 must be sorted");
    }

    // Ambiguous topology (BOTH Stage 0 and Stage 1 advertise CAP_STAGE_OUTPUT_STEP) MUST fail closed!
    let ambig_manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: accord_wire::ACRD_VERSION,
        model_id: "ambiguous-topology".into(),
        arch: "qwen35moe".into(),
        hidden_dim: 64,
        hc_n: 1,
        wire_quant: WireDType::Q8_0,
        source_shard_digests: vec![hex_encode_32(&[0x88u8; 32])],
        auxiliary_digests: BTreeMap::new(),
        stages: vec![
            ManifestStageSpec {
                stage_id: 0, island_id: "host".into(), unit_id: "gpu0".into(),
                role: StageRole::Head, first_layer: 0, end_layer: 4,
                slice_sha256: hex_encode_32(&sha0), owned_tap_layers: Vec::new(),
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1, island_id: "tail".into(), unit_id: "gpu1".into(),
                role: StageRole::Tail, first_layer: 4, end_layer: 8,
                slice_sha256: hex_encode_32(&sha1), owned_tap_layers: Vec::new(),
                disk_spill: false,
            },
        ],
    })
    .unwrap();
    let (ap0, at0) = spawn_head_stage(ambig_manifest.manifest_id, sha0, sec0, 4, 8, 0, true);
    let (ap1, at1) = spawn_remote_stage(
        1, "tail.stage_1", StageRole::Tail, 4, 8, ambig_manifest.manifest_id, sha1, sec1, 8,
        CAP_STAGE_OUTPUT_STEP | CAP_OUTPUT_HEAD, None, true,
    );
    let atargets = vec![
        StageConnectTarget::tcp(
            0, "host", "host.stage_0", StageRole::Head,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), ap0), sec0.to_vec(),
        ),
        StageConnectTarget::tcp(
            1, "tail", "tail.stage_1", StageRole::Tail,
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), ap1), sec1.to_vec(),
        ),
    ];
    let mut ambig_coord = ClusterCoordinator::connect(
        "host_0", ambig_manifest.clone(), 1, &atargets, PipelineRoutingMode::HostRelay,
        8, 8, Duration::from_secs(10),
    )
    .unwrap();
    assert!(ambig_coord.detect_output_topology().is_err());
    assert!(!ambig_coord.supports_output_step());
    assert!(!ambig_coord.supports_tail_output());
    assert!(ambig_coord.prefill_tail_output(&[1, 2, 3], WireDType::Q8_0, &[], &params, 0, &[]).is_err());
    assert!(ambig_coord.step_tail_output(&[1, 2], WireDType::Q8_0, &[], &params, 0, &[]).is_err());
    ambig_coord.shutdown_all();
    let _ = at0.join().unwrap();
    let _ = at1.join().unwrap();

    // Manifest still rejects StageRole::Head at last_idx for N >= 2.
    let mut bad_body = ambig_manifest.body;
    bad_body.stages[1].role = StageRole::Head;
    assert!(ClusterManifest::from_body(bad_body).is_err());
}

#[test]
fn reference_stage_worker_session_two_stage_head_output_prefill_decode_and_finalize() {
    use crate::ref_backend::ReferenceStageBackend;
    use crate::worker::{StageWorkerConfig, StageWorkerSession};
    use accord_wire::{AuthenticatedChannel, PeerCredentialPolicy, ReplayGuard};
    use std::net::TcpListener;

    let sec0 = [0x51u8; 32];
    let sec1 = [0x52u8; 32];
    let sha0 = [0xE0u8; 32];
    let sha1 = [0xE1u8; 32];
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: accord_wire::ACRD_VERSION,
        model_id: "test-ref-head-output".into(),
        arch: "qwen35moe".into(),
        hidden_dim: 64,
        hc_n: 1,
        wire_quant: WireDType::Q8_0,
        source_shard_digests: vec![hex_encode_32(&[0x99u8; 32])],
        auxiliary_digests: BTreeMap::new(),
        stages: vec![
            ManifestStageSpec {
                stage_id: 0,
                island_id: "host".into(),
                unit_id: "gpu0".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 4,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: Vec::new(),
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1,
                island_id: "remote".into(),
                unit_id: "cpu0".into(),
                role: StageRole::Stage,
                first_layer: 4,
                end_layer: 8,
                slice_sha256: hex_encode_32(&sha1),
                owned_tap_layers: vec![6],
                disk_spill: false,
            },
        ],
    })
    .unwrap();
    let mid = manifest.manifest_id;

    let spawn_ref = |stage_id: u16,
                     peer_id: &'static str,
                     role: StageRole,
                     first_layer: u32,
                     end_layer: u32,
                     slice_sha256: [u8; 32],
                     owned_tap_layers: Vec<u32>,
                     secret: [u8; 32],
                     head_output: bool| {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || -> anyhow::Result<()> {
            let (sock, _) = listener.accept()?;
            let cfg = StageWorkerConfig {
                stage_id,
                role,
                first_layer,
                end_layer,
                slice_sha256,
                manifest_id: mid,
                initial_plan_epoch: 1,
                hidden_dim: 64,
                hc_n: 1,
                max_chunk: 8,
                max_window: 8,
                max_slots: 1,
                owned_tap_layers,
            };
            let bounds = cfg.frame_bounds()?;
            let policy = PeerCredentialPolicy::host_to_stage("host_0", peer_id, role);
            let mut replay = ReplayGuard::new(32);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock,
                &secret,
                &policy,
                bounds,
                &mut replay,
            )?;
            let mut backend = ReferenceStageBackend::new(stage_id as u8, first_layer, end_layer, 64);
            backend.head_output = head_output;
            let mut sess = StageWorkerSession::new(cfg, backend).with_wire_dtype(WireDType::Q8_0);
            sess.serve(&mut ch)
        });
        (addr, handle)
    };

    let (a0, h0) = spawn_ref(0, "host.s0", StageRole::Head, 0, 4, sha0, vec![], sec0, true);
    let (a1, h1) = spawn_ref(1, "remote.s1", StageRole::Stage, 4, 8, sha1, vec![6], sec1, false);
    let targets = vec![
        StageConnectTarget::tcp(0, "host", "host.s0", StageRole::Head, a0, sec0.to_vec()),
        StageConnectTarget::tcp(1, "remote", "remote.s1", StageRole::Stage, a1, sec1.to_vec()),
    ];
    let mut coord = ClusterCoordinator::connect(
        "host_0",
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        8,
        8,
        Duration::from_secs(10),
    )
    .unwrap();
    assert_eq!(coord.output_topology(), OutputTopology::HeadOutput);
    assert_eq!(coord.output_stage_index(), 0);

    let tap6 = vec![TapDescriptor {
        layer_id: 6,
        tap_order: 0,
        dtype: WireDType::Q8_0,
        owner_stage_id: 1,
        tap_width: 64,
        n_rows: 1,
    }];
    let params = LeaderSampleParams::default();
    let prompt: Vec<u32> = (1..=12).collect();

    // 1. Multi-chunk prefill exercising OP_FLAG_TAIL_REDUCE on StageRole::Stage (Stage 1) -> Stage 0 U-turn.
    let pf = coord
        .prefill_tail_output(&prompt, WireDType::Q8_0, &tap6, &params, 0, &[])
        .unwrap();
    assert_eq!(coord.forwarded_pos(), 12);
    let t0 = pf.emitted[0].token_id;

    // 2. Decode with n_tokens > 1 + remote_taps (Stage 0 trims rb=2; Stage 1 gets rb=2 next step).
    let d1 = coord
        .step_tail_output(&[t0, t0 + 1, t0 + 2], WireDType::Q8_0, &tap6, &params, 2, &[])
        .unwrap();
    assert_eq!(d1.upstream_rollback_tokens, 2);
    assert_eq!(coord.forwarded_pos(), 13);
    let t1 = d1.emitted[0].token_id;

    // 3. Decode with n_tokens == 1 + remote_taps (rb=0 on Stage 0, rb=2 on Stage 1; must NOT double-advance Stage 0 history!).
    let d2 = coord
        .step_tail_output(&[t1], WireDType::Q8_0, &tap6, &params, 0, &[])
        .unwrap();
    assert_eq!(d2.upstream_rollback_tokens, 0);
    assert_eq!(coord.forwarded_pos(), 14);

    // 4. Subsequent 1-token decode + FinalizeTurn flush verifies Stage 0 & Stage 1 KV positions stay 100% locked!
    let t2 = d2.emitted[0].token_id;
    let d3 = coord
        .step_tail_output(&[t2], WireDType::Q8_0, &tap6, &params, 0, &[])
        .unwrap();
    assert_eq!(coord.forwarded_pos(), 15);
    assert_eq!(coord.pending_token(), Some(d3.emitted[0].token_id));

    let (fin_pos, _) = coord.finalize_turn_with_leader_embed(WireDType::Q8_0, None).unwrap();
    assert_eq!(fin_pos, 16);
    assert_eq!(coord.pending_token(), None);

    coord.shutdown_all();
    h0.join().unwrap().unwrap();
    h1.join().unwrap().unwrap();
}
