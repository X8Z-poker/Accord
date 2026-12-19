//! Unit and loopback integration tests for `accord-ios-agent` C-ABI and in-process worker lifecycle.
//!
//! Role: verifies exact `AccordIosEngineVtable` ABI layout, malformed-pointer/version rejection,
//! memory diagnostics JSON formatting, cache/unlink helpers, re-exported `accord-wire-c` symbols,
//! and end-to-end authenticated `Probe` -> `StartWorker` -> `HelloReady` -> `StopWorker` ->
//! `accord_ios_agent_stop` lifecycle over loopback TCP using `acrd_serve_stage_tcp`.
//! Inputs: mock C-ABI vtable and isolated temporary `ACCORD_HOME` directories.
//! Outputs: deterministic pass/fail assertions without touching real user state or network peers.
//! Invariants: tests serialize `accord_ios_set_home_dir` via a static mutex and clean up temp dirs.

use super::*;
use accord_cli::keystore::{AgentHostEntry, AgentState, set_accord_home_override};
use accord_wire::{
    AgentControlReq, AgentControlRsp, AgentLogRole, AgentLogsReq, AgentTelemetryReq,
    AuthenticatedChannel, CAP_NO_HIDDEN_OUT, EdgeKind, FrameBounds, ReadyAck, ResourceBox,
    StageRole, WireDType, WireOp, derive_edge_secret, encode_slice_chunk, hex_decode_32,
    hex_encode_32, sha256,
};
use accord_wire_c::{
    ACRD_CABI_VERSION, AcrdExpertEvalPair, AcrdExpertHello, AcrdExpertIdPair, AcrdExpertLayerSpec,
    AcrdExpertLoadItem, AcrdExpertServerCallbacks, AcrdForwardView, AcrdServerConfig,
    AcrdStageCallbacks, AcrdStageConfig,
};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Duration;

static IOS_TEST_HOME_LOCK: Mutex<()> = Mutex::new(());
static IOS_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempIosHome {
    _guard: std::sync::MutexGuard<'static, ()>,
    dir: PathBuf,
}

impl TempIosHome {
    fn new(tag: &str) -> Self {
        let guard = IOS_TEST_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let seq = IOS_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "accord_ios_agent_{tag}_{}_{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cdir = CString::new(dir.to_string_lossy().as_ref()).unwrap();
        let mut err = [0i8; 256];
        // SAFETY: `cdir` is NUL-terminated and `err` has 256 writable bytes.
        let rc = unsafe { accord_ios_set_home_dir(cdir.as_ptr(), err.as_mut_ptr(), err.len()) };
        assert_eq!(rc, 0, "accord_ios_set_home_dir failed");
        telemetry::reset_telemetry_and_logs_for_test();
        Self { _guard: guard, dir }
    }
}

impl Drop for TempIosHome {
    fn drop(&mut self) {
        set_accord_home_override(None);
        let _ = fs::remove_dir_all(&self.dir);
    }
}

struct MockEngineCtx {
    starts: AtomicUsize,
    exits: AtomicUsize,
    seen_argv0_matches: AtomicBool,
}

unsafe extern "C" fn mock_get_capabilities(
    _ctx: *mut c_void,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> c_int {
    let json = r#"{"plugin":"mock-metal-engine","protocol":"acrd-0.6","backends":["metal"],"roles":["stage","tail"],"architectures":["qwen35moe"],"drafters":["none"],"modalities":["text"],"virtual_slice":true}"#;
    // SAFETY: Caller passes valid `(out_buf, out_cap, out_len)`.
    match unsafe { write_c_out_with_len(out_buf, out_cap, out_len, json) } {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

unsafe extern "C" fn mock_get_probe(
    _ctx: *mut c_void,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> c_int {
    let json = r#"{"schema_version":1,"os":"ios","os_page_bytes":16384,"devices":[{"adapter_id":"metal:0","backend":"metal","device_index":0,"vendor":"apple","gen_id":"apple_m3","name":"Mock Apple M3 GPU","is_unified_memory":true,"total_bytes":8589934592,"free_bytes":6000000000,"est_bw_bps":100000000000,"has_dp4":true,"subgroup_size":32}]}"#;
    // SAFETY: Caller passes valid `(out_buf, out_cap, out_len)`.
    match unsafe { write_c_out_with_len(out_buf, out_cap, out_len, json) } {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

unsafe extern "C" fn mock_on_forward(
    _ctx: *mut c_void,
    req: *const AcrdForwardView,
    _out_hidden_f32: *mut f32,
    _out_hidden_cap: usize,
    out_rows: *mut u32,
    out_new_pos: *mut u32,
    _err_buf: *mut c_char,
    _err_cap: usize,
) -> c_int {
    // SAFETY: `accord-wire-c` passes valid pointers for `req`, `out_rows`, `out_new_pos`.
    unsafe {
        let r = &*req;
        *out_new_pos = r.position + r.n_tokens;
        *out_rows = 0;
    }
    0
}

unsafe extern "C" fn mock_expert_on_hello(
    _ud: *mut c_void,
    out_hello: *mut AcrdExpertHello,
) -> i32 {
    // SAFETY: `accord-wire-c` passes a valid writable `AcrdExpertHello` pointer.
    unsafe {
        (*out_hello).server_version = 1;
        (*out_hello).cpu_threads = 4;
        (*out_hello).max_ram_bytes = 4 * 1024 * 1024 * 1024;
        (*out_hello).max_batch_tokens = 32;
    }
    0
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn mock_expert_on_assign(
    _ud: *mut c_void,
    _plan_epoch: u64,
    _n_layers: u32,
    _n_experts: u32,
    _n_embd: u32,
    _ff_dim: u32,
    _flags: u32,
    _model_hash_32: *const u8,
    _layer_specs: *const AcrdExpertLayerSpec,
    _n_layer_specs: usize,
    _assignments: *const AcrdExpertIdPair,
    _n_assignments: usize,
    _out_total_assigned: *mut u32,
    _out_allocated_bytes: *mut u64,
    _out_reused_count: *mut u32,
    _out_missing_bitmap: *mut u8,
    _missing_bitmap_len: usize,
) -> i32 {
    0
}

unsafe extern "C" fn mock_expert_on_load(
    _ud: *mut c_void,
    _plan_epoch: u64,
    _flags: u32,
    _items: *const AcrdExpertLoadItem,
    _n_items: usize,
    _out_total_loaded: *mut u32,
    _out_loaded_bytes: *mut u64,
) -> i32 {
    0
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn mock_expert_on_eval(
    _ud: *mut c_void,
    _plan_epoch: u64,
    _layer_id: u32,
    _n_embd: u32,
    _n_active_tokens: u16,
    _n_pairs: u16,
    _pairs: *const AcrdExpertEvalPair,
    _weights_f32: *const f32,
    _x_f32: *const f32,
    _out_f32: *mut f32,
    _out_compute_us: *mut u32,
) -> i32 {
    0
}

unsafe extern "C" fn mock_run_worker(
    ctx: *mut c_void,
    argc: c_int,
    argv: *const *const c_char,
    edge_secret_hex: *const c_char,
    stop_flag: *const AtomicU8,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int {
    // SAFETY: `ctx` points to `MockEngineCtx` alive until `accord_ios_agent_stop` joins this thread.
    let m = unsafe { &*(ctx as *const MockEngineCtx) };
    m.starts.fetch_add(1, Ordering::SeqCst);

    let mut args = Vec::new();
    // SAFETY: `argv` has `argc` valid NUL-terminated C strings.
    let slice = unsafe { std::slice::from_raw_parts(argv, argc as usize) };
    for &p in slice {
        let s = unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned();
        args.push(s);
    }
    if args.first().map(String::as_str) == Some("mock-metal-engine") {
        m.seen_argv0_matches.store(true, Ordering::SeqCst);
    }

    let find_flag = |flag: &str| -> Option<String> {
        args.windows(2)
            .find(|w| w[0] == flag)
            .map(|w| w[1].clone())
    };
    let listen_raw = find_flag("--listen").unwrap_or_else(|| "tcp://127.0.0.1:0".into());
    let listen_addr = listen_raw.strip_prefix("tcp://").unwrap_or(&listen_raw);
    let worker_id = find_flag("--worker-id").unwrap_or_else(|| "ios_1.stage_1".into());
    let stage_id: u16 = find_flag("--stage-id")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let first_layer: u32 = find_flag("--first-layer")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let end_layer: u32 = find_flag("--end-layer")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let manifest_hex = find_flag("--manifest-id").unwrap_or_else(|| "11".repeat(32));
    let slice_hex = find_flag("--slice-sha256").unwrap_or_else(|| "22".repeat(32));
    let secret_hex = unsafe { CStr::from_ptr(edge_secret_hex) }
        .to_str()
        .expect("edge_secret_hex must be valid UTF-8");
    let secret_bytes = hex_decode_32(secret_hex).expect("edge_secret_hex must be 64-char hex");
    let listen_c = CString::new(listen_addr).unwrap();
    let worker_c = CString::new(worker_id).unwrap();

    let srv_cfg = AcrdServerConfig {
        abi_version: ACRD_CABI_VERSION,
        struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
        listen_addr: listen_c.as_ptr(),
        peer_id: worker_c.as_ptr(),
        allowed_initiator_id: std::ptr::null(),
        secret: secret_bytes.as_ptr(),
        secret_len: secret_bytes.len(),
        secret_file_path: std::ptr::null(),
        io_timeout_secs: 10,
        reserved0: 0,
        on_listening: None,
        on_listening_ctx: std::ptr::null_mut(),
    };
    let rc = if args.iter().any(|a| a == "--accord-expert-worker") {
        let ep_cb = AcrdExpertServerCallbacks {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdExpertServerCallbacks>() as u32,
            user_data: std::ptr::null_mut(),
            on_hello: Some(mock_expert_on_hello),
            on_assign: Some(mock_expert_on_assign),
            on_load: Some(mock_expert_on_load),
            on_eval: Some(mock_expert_on_eval),
        };
        // SAFETY: `srv_cfg`, `ep_cb`, and `stop_flag` are valid for `acrd_serve_expert_tcp`.
        let r = unsafe { acrd_serve_expert_tcp(&srv_cfg, &ep_cb, stop_flag) };
        if r != 0 {
            unsafe { write_c_err(err_buf, err_cap, "acrd_serve_expert_tcp failed") };
        }
        r
    } else {
        let stage_cfg = AcrdStageConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdStageConfig>() as u32,
            stage_id,
            role: StageRole::Stage as u8,
            wire_quant: WireDType::Q8_0 as u8,
            max_slots: 1,
            reserved0: 0,
            first_layer,
            end_layer,
            hidden_dim: 64,
            hc_n: 1,
            max_chunk: 64,
            max_window: 8,
            plan_epoch: 1,
            capabilities: CAP_NO_HIDDEN_OUT,
            manifest_id: hex_decode_32(&manifest_hex).unwrap_or([0u8; 32]),
            slice_sha256: hex_decode_32(&slice_hex).unwrap_or([0u8; 32]),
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

        // SAFETY: `srv_cfg`, `stage_cfg`, `cb`, and `stop_flag` are valid for `acrd_serve_stage_tcp`.
        let r = unsafe { acrd_serve_stage_tcp(&srv_cfg, &stage_cfg, &cb, stop_flag) };
        if r != 0 {
            unsafe { write_c_err(err_buf, err_cap, "acrd_serve_stage_tcp failed") };
        }
        r
    };
    m.exits.fetch_add(1, Ordering::SeqCst);
    rc
}

fn c_buf_to_str(buf: &[i8]) -> String {
    let bytes: Vec<u8> = buf.iter().take_while(|&&b| b != 0).map(|&b| b as u8).collect();
    String::from_utf8(bytes).unwrap()
}

fn rpc_roundtrip(
    ch: &mut AuthenticatedChannel<TcpStream>,
    req: &AgentControlReq,
) -> AgentControlRsp {
    ch.send_frame(WireOp::AgentRpc, 0, &req.encode().unwrap())
        .unwrap();
    let (hdr, payload) = ch.recv_frame().unwrap().unwrap();
    assert_eq!(hdr.op, WireOp::AgentRpc);
    AgentControlRsp::decode(payload).unwrap()
}

#[test]
fn abi_layout_and_reexports_and_validation_guards() {
    use std::mem::{align_of, offset_of, size_of};

    assert_eq!(acrd_cabi_version(), ACRD_CABI_VERSION);
    assert_eq!(offset_of!(AccordIosEngineVtable, abi_version), 0);
    assert_eq!(offset_of!(AccordIosEngineVtable, struct_size), 4);
    assert_eq!(offset_of!(AccordIosEngineVtable, plugin_name), 8);
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(offset_of!(AccordIosEngineVtable, get_capabilities_json), 16);
        assert_eq!(offset_of!(AccordIosEngineVtable, get_probe_json), 24);
        assert_eq!(offset_of!(AccordIosEngineVtable, run_worker), 32);
        assert_eq!(offset_of!(AccordIosEngineVtable, user_ctx), 40);
        assert_eq!(size_of::<AccordIosEngineVtable>(), 48);
        assert_eq!(align_of::<AccordIosEngineVtable>(), 8);
    }

    // Null engine must fail cleanly with error string, never panic.
    let mut err = [0i8; 256];
    // SAFETY: Testing explicit null engine pointer handling with valid error buffer.
    let h_null = unsafe {
        accord_ios_agent_start(
            std::ptr::null(),
            std::ptr::null(),
            0,
            0,
            std::ptr::null(),
            None,
            None,
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    assert!(h_null.is_null());
    assert!(c_buf_to_str(&err).contains("null"));

    // Wrong abi_version and wrong struct_size must be rejected before dereferencing fields.
    let bad_ver = AccordIosEngineVtable {
        abi_version: 99,
        struct_size: size_of::<AccordIosEngineVtable>() as u32,
        plugin_name: std::ptr::null(),
        get_capabilities_json: None,
        get_probe_json: None,
        run_worker: None,
        user_ctx: std::ptr::null_mut(),
    };
    // SAFETY: `bad_ver` is valid on stack; error buffer is valid.
    let h_ver = unsafe {
        accord_ios_agent_start(
            std::ptr::null(),
            std::ptr::null(),
            0,
            0,
            &bad_ver,
            None,
            None,
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    assert!(h_ver.is_null());
    assert!(c_buf_to_str(&err).contains("abi_version"));

    let bad_size = AccordIosEngineVtable {
        abi_version: ACCORD_IOS_AGENT_ABI_VERSION,
        struct_size: 8,
        plugin_name: std::ptr::null(),
        get_capabilities_json: None,
        get_probe_json: None,
        run_worker: None,
        user_ctx: std::ptr::null_mut(),
    };
    // SAFETY: `bad_size` is valid on stack; error buffer is valid.
    let h_sz = unsafe {
        accord_ios_agent_start(
            std::ptr::null(),
            std::ptr::null(),
            0,
            0,
            &bad_size,
            None,
            None,
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    assert!(h_sz.is_null());
    assert!(c_buf_to_str(&err).contains("struct_size"));

    // Stopping a null handle is a safe no-op.
    // SAFETY: Null handle is explicitly documented as a safe no-op.
    unsafe { accord_ios_agent_stop(std::ptr::null_mut()) };
}

#[test]
fn memory_diag_clear_cache_and_unlink_all_work_cleanly() {
    let home = TempIosHome::new("diag_cache");

    // 1. Memory diag reports required length on undersized buffer, then succeeds on retry.
    let mut small = [0i8; 8];
    let mut out_len: usize = 0;
    // SAFETY: Valid stack buffer and `out_len`.
    let rc_small = unsafe {
        accord_ios_memory_diag_json(small.as_mut_ptr(), small.len(), &mut out_len)
    };
    assert_eq!(rc_small, -1);
    assert!(out_len > 20);

    let mut big = vec![0i8; out_len + 1];
    // SAFETY: `big` has `out_len + 1` writable bytes.
    let rc_ok = unsafe { accord_ios_memory_diag_json(big.as_mut_ptr(), big.len(), &mut out_len) };
    assert_eq!(rc_ok, 0);
    let diag_val: serde_json::Value = serde_json::from_str(&c_buf_to_str(&big)).unwrap();
    assert!(diag_val["physical_bytes"].as_u64().unwrap() > 0);
    assert!(diag_val["safe_budget_bytes"].as_u64().unwrap() > 0);
    assert!(diag_val["entitlement_suspected_missing"].is_boolean());

    // 2. Cache clear removes 64-hex slice and reports freed bytes.
    let cache_dir = home.dir.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();
    let sha_name = format!("{}.gguf", "ab".repeat(32));
    fs::write(cache_dir.join(&sha_name), vec![7u8; 4096]).unwrap();
    let mut freed: u64 = 0;
    let mut err = [0i8; 256];
    // SAFETY: Valid pointers for `freed` and `err`.
    let rc_clear = unsafe { accord_ios_clear_cache(&mut freed, err.as_mut_ptr(), err.len()) };
    assert_eq!(rc_clear, 0, "clear_cache err: {}", c_buf_to_str(&err));
    assert_eq!(freed, 4096);
    assert!(!cache_dir.join(&sha_name).exists());

    // 3. Unlink removes agent_state.json and .part.* temp files while keeping .gguf slices.
    fs::write(cache_dir.join(&sha_name), vec![7u8; 4096]).unwrap();
    let part_file = cache_dir.join(".part.upload-123");
    fs::write(&part_file, vec![9u8; 64]).unwrap();
    let st = AgentState::from_host_entry(AgentHostEntry {
        host_id: "host_main".into(),
        island_id: "ipad_1".into(),
        secret_hex: "aa".repeat(32),
        cache_dir: cache_dir.to_string_lossy().into_owned(),
    });
    st.save().unwrap();
    assert!(AgentState::file_path().unwrap().exists());
    // SAFETY: Valid error buffer.
    assert_eq!(unsafe { accord_ios_unlink_all(err.as_mut_ptr(), err.len()) }, 0);
    assert!(!AgentState::file_path().unwrap().exists());
    assert!(!part_file.exists(), "unlink_all must clean .part.* temp files");
    assert!(cache_dir.join(&sha_name).exists(), "unlink_all must preserve .gguf slices");
    // SAFETY: Calling unlink again when already unpaired succeeds idempotently.
    assert_eq!(unsafe { accord_ios_unlink_all(err.as_mut_ptr(), err.len()) }, 0);
}

#[test]
fn loopback_end_to_end_probe_start_worker_hello_stop_and_agent_shutdown() {
    let home = TempIosHome::new("e2e");
    let cache_dir = home.dir.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();

    let island_secret = [0x33u8; 32];
    let st = AgentState::from_host_entry(AgentHostEntry {
        host_id: "host_main".into(),
        island_id: "ipad_m3".into(),
        secret_hex: hex_encode_32(&island_secret),
        cache_dir: cache_dir.to_string_lossy().into_owned(),
    });
    st.save().unwrap();

    let mock_ctx = Box::new(MockEngineCtx {
        starts: AtomicUsize::new(0),
        exits: AtomicUsize::new(0),
        seen_argv0_matches: AtomicBool::new(false),
    });
    let plugin_name = CString::new("mock-metal-engine").unwrap();
    let vtable = AccordIosEngineVtable {
        abi_version: ACCORD_IOS_AGENT_ABI_VERSION,
        struct_size: std::mem::size_of::<AccordIosEngineVtable>() as u32,
        plugin_name: plugin_name.as_ptr(),
        get_capabilities_json: Some(mock_get_capabilities),
        get_probe_json: Some(mock_get_probe),
        run_worker: Some(mock_run_worker),
        user_ctx: (&*mock_ctx as *const MockEngineCtx) as *mut c_void,
    };
    let bind = CString::new("127.0.0.1:0").unwrap();
    let mut err = [0i8; 512];

    let logs = Box::new(Mutex::new(Vec::<String>::new()));
    unsafe extern "C" fn capture_log(ctx: *mut c_void, _level: c_int, msg: *const c_char) {
        // SAFETY: `ctx` points to `Mutex<Vec<String>>` alive until `accord_ios_agent_stop` returns.
        let sink = unsafe { &*(ctx as *const Mutex<Vec<String>>) };
        let line = unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned();
        sink.lock().unwrap_or_else(|e| e.into_inner()).push(line);
    }

    // SAFETY: `bind`, `vtable`, `logs`, and `err` are valid; `mock_ctx`/`logs` outlive `accord_ios_agent_stop`.
    let handle = unsafe {
        accord_ios_agent_start(
            bind.as_ptr(),
            std::ptr::null(),
            0,
            0,
            &vtable,
            Some(capture_log),
            None,
            (&*logs as *const Mutex<Vec<String>>) as *mut c_void,
            err.as_mut_ptr(),
            err.len(),
        )
    };
    assert!(
        !handle.is_null(),
        "accord_ios_agent_start failed: {}",
        c_buf_to_str(&err)
    );

    let read_status = |h: *const AccordIosAgentHandle| -> serde_json::Value {
        let mut buf = [0i8; 4096];
        let mut len: usize = 0;
        // SAFETY: `h` is live and `buf`/`len` are valid.
        let rc = unsafe { accord_ios_agent_status_json(h, buf.as_mut_ptr(), buf.len(), &mut len) };
        assert_eq!(rc, 0);
        serde_json::from_str(&c_buf_to_str(&buf)).unwrap()
    };

    let st0 = read_status(handle);
    assert_eq!(st0["running"], true);
    assert_eq!(st0["island_id"], "ipad_m3");
    assert_eq!(st0["worker_busy"], false);
    assert!(st0["active_worker_role"].is_null());
    assert!(st0["stage_port"].is_null());
    assert!(st0["expert_port"].is_null());
    let listen_addr: SocketAddr = st0["listen_addr"].as_str().unwrap().parse().unwrap();

    // Connect as authenticated Host to the running iOS Island Agent.
    let sock = TcpStream::connect(listen_addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    sock.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut ch = AuthenticatedChannel::connect_initiator(
        sock,
        &island_secret,
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        "host_main",
        "ipad_m3",
        FrameBounds::new(8192, 4, 4096, 16, 64).unwrap(),
    )
    .unwrap();

    // 1. Authenticated Probe returns in-process plugin & merged mock Metal GPU without subprocesses.
    let probe_rsp = rpc_roundtrip(&mut ch, &AgentControlReq::Probe);
    match probe_rsp {
        AgentControlRsp::Probe {
            has_engine_bin,
            plugins_json,
            hardware_json,
            worker_busy,
            ..
        } => {
            assert!(has_engine_bin);
            assert!(!worker_busy);
            let pjson = plugins_json.expect("plugins_json present");
            assert!(pjson.contains("inprocess://mock-metal-engine"), "got: {pjson}");
            assert!(
                hardware_json.contains("Mock Apple M3 GPU"),
                "merged extra_raw_probes missing: {hardware_json}"
            );
        }
        other => panic!("expected Probe response, got {other:?}"),
    }

    // 2. Upload a small dummy slice via BeginSliceUpload / SliceChunk / CommitSliceUpload.
    let slice_bytes = b"mock-gguf-slice-payload-for-ios-loopback";
    let slice_sha = hex_encode_32(&sha256(slice_bytes));
    assert_eq!(
        rpc_roundtrip(
            &mut ch,
            &AgentControlReq::BeginSliceUpload {
                slice_sha256: slice_sha.clone(),
                expected_bytes: slice_bytes.len() as u64,
            }
        ),
        AgentControlRsp::UploadAck
    );
    ch.send_frame(WireOp::SliceChunk, 0, &encode_slice_chunk(0, slice_bytes))
        .unwrap();
    assert_eq!(
        rpc_roundtrip(
            &mut ch,
            &AgentControlReq::CommitSliceUpload {
                slice_sha256: slice_sha.clone(),
            }
        ),
        AgentControlRsp::UploadAck
    );

    // 3. StartWorker spawns in-process thread, verifies Ping readiness, and responds to HelloReady.
    let start_req = AgentControlReq::StartWorker {
        stage_id: 1,
        role: StageRole::Stage,
        first_layer: 0,
        end_layer: 8,
        manifest_id_hex: "11".repeat(32),
        slice_sha256_hex: slice_sha.clone(),
        local_model_override: None,
        plan_epoch: 1,
        backend: "metal".into(),
        device: 0,
        devices: vec![],
        device_vram_budgets: vec![],
        device_splits: vec![],
        wire_quant: "q8_0".into(),
        ctx_len: 2048,
        tap_layers: vec![],
        drafter: None,
        draft_slice_sha256: None,
        adapter_id: None,
        kv_cache: None,
        resource_box: ResourceBox::default(),
        engine_args: vec![],
        trace_stage: None,
        engine: None,
        group: None,
    };
    let (stage_addr, responder_id, edge_nonce_hex) = match rpc_roundtrip(&mut ch, &start_req) {
        AgentControlRsp::WorkerStarted {
            stage_addr,
            responder_id,
            edge_nonce_hex,
        } => (stage_addr, responder_id, edge_nonce_hex),
        other => panic!("expected WorkerStarted, got {other:?}"),
    };
    assert!(mock_ctx.seen_argv0_matches.load(Ordering::SeqCst));
    assert_eq!(mock_ctx.starts.load(Ordering::SeqCst), 1);

    let st1 = read_status(handle);
    assert_eq!(st1["worker_busy"], true);
    assert_eq!(st1["active_host"], "host_main");
    assert_eq!(st1["active_worker_role"], "stage");
    assert!(st1["cache_bytes"].as_u64().unwrap() >= slice_bytes.len() as u64);
    assert!(
        logs.lock()
            .unwrap()
            .iter()
            .any(|l| l.contains("Starting in-process stage worker")),
        "expected stage worker start log, got: {:?}",
        *logs.lock().unwrap()
    );

    // Connect directly as Host to the started in-process worker stage endpoint.
    let edge_nonce = hex_decode_32(&edge_nonce_hex).unwrap();
    let edge_secret = derive_edge_secret(&island_secret, &edge_nonce, 1);
    let wsock = TcpStream::connect(&stage_addr).unwrap();
    let mut wch = AuthenticatedChannel::connect_initiator(
        wsock,
        &edge_secret,
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        "host_main",
        &responder_id,
        FrameBounds::new(64, 1, 64, 8, 1).unwrap(),
    )
    .unwrap();
    wch.send_frame(WireOp::HelloReady, 0, &[]).unwrap();
    let (fh, body) = wch.recv_frame().unwrap().unwrap();
    assert_eq!(fh.op, WireOp::HelloReady);
    let ready = ReadyAck::decode(body).unwrap();
    assert_eq!(ready.stage_id, 1);
    assert_eq!(ready.first_layer, 0);
    assert_eq!(ready.end_layer, 8);
    drop(wch);

    // 4. StopWorker cooperatively stops and joins the in-process worker thread.
    assert_eq!(
        rpc_roundtrip(&mut ch, &AgentControlReq::StopWorker),
        AgentControlRsp::WorkerStopped
    );
    assert_eq!(mock_ctx.exits.load(Ordering::SeqCst), 1);
    let st2 = read_status(handle);
    assert_eq!(st2["worker_busy"], false);
    assert!(st2["active_worker_role"].is_null());

    // 5. Start a second worker and call accord_ios_agent_stop while it is active -> clean join!
    assert!(matches!(
        rpc_roundtrip(&mut ch, &start_req),
        AgentControlRsp::WorkerStarted { .. }
    ));
    assert_eq!(mock_ctx.starts.load(Ordering::SeqCst), 2);
    drop(ch);

    // SAFETY: `handle` is live and transferred for final stop and deallocation.
    unsafe { accord_ios_agent_stop(handle) };
    assert_eq!(
        mock_ctx.exits.load(Ordering::SeqCst),
        2,
        "accord_ios_agent_stop must cooperatively stop and join active worker thread"
    );
}

#[test]
fn join_host_c_abi_pairs_over_loopback_and_persists_state() {
    use accord_wire::{
        PairAcceptPayload, PairInitPayload, generate_nonce_32, recv_unauth_pair_frame,
        send_unauth_pair_frame,
    };
    use std::net::TcpListener;

    let _home = TempIosHome::new("join_host");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let host_addr = listener.local_addr().unwrap();
    let join_code = "ABCD-2345";
    let code_bg = join_code.to_string();

    let host_thread = std::thread::spawn(move || {
        let (mut sock, _) = listener.accept().unwrap();
        let (op, payload) = recv_unauth_pair_frame(&mut sock, true).unwrap().unwrap();
        assert_eq!(op, WireOp::PairInit);
        let init = PairInitPayload::decode(&payload).unwrap();
        assert!(init.verify_code(&code_bg));
        assert_eq!(init.desired_island_id.as_deref(), Some("ipad_air"));
        assert_eq!(init.agent_listen_port, Some(30550));
        let server_nonce = generate_nonce_32().unwrap();
        let island_secret = [0x77u8; 32];
        let accept = PairAcceptPayload::build(
            &code_bg,
            &init.client_nonce,
            server_nonce,
            "host_studio",
            "ipad_air",
            "/tmp/cache",
            "{}",
            &island_secret,
        );
        send_unauth_pair_frame(&mut sock, false, WireOp::PairAccept, &accept.encode().unwrap())
            .unwrap();
    });

    let c_host = CString::new(host_addr.to_string()).unwrap();
    let c_code = CString::new(join_code).unwrap();
    let c_island = CString::new("ipad_air").unwrap();
    let mut out_json = [0i8; 1024];
    let mut err = [0i8; 256];

    // SAFETY: All C string and buffer pointers are valid and NUL-terminated.
    let rc = unsafe {
        accord_ios_join_host(
            c_host.as_ptr(),
            c_code.as_ptr(),
            c_island.as_ptr(),
            0,
            out_json.as_mut_ptr(),
            out_json.len(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    host_thread.join().unwrap();
    assert_eq!(rc, 0, "accord_ios_join_host failed: {}", c_buf_to_str(&err));

    let res: serde_json::Value = serde_json::from_str(&c_buf_to_str(&out_json)).unwrap();
    assert_eq!(res["island_id"], "ipad_air");
    assert_eq!(res["host_id"], "host_studio");
    assert_eq!(res["paired_hosts"], serde_json::json!(["host_studio"]));

    let saved = AgentState::load().unwrap().expect("agent_state persisted");
    assert_eq!(saved.island_id, "ipad_air");
    assert!(saved.hosts.contains_key("host_studio"));
}

#[test]
fn resolve_ios_stage_port_pins_bind_plus_one_by_default() {
    assert_eq!(resolve_ios_stage_port(30550, 0), Some(30551));
    assert_eq!(resolve_ios_stage_port(30550, 30600), Some(30600));
    assert_eq!(resolve_ios_stage_port(0, 0), None);
    assert_eq!(resolve_ios_stage_port(u16::MAX, 0), None);
}

#[test]
fn exports_and_retains_all_nine_acrd_cabi_v4_symbols() {
    use std::collections::HashSet;

    assert_eq!(acrd_cabi_version(), 4);
    assert_eq!(acrd_cabi_version(), ACRD_CABI_VERSION);

    let exported: [(&str, *const (), *const ()); 9] = [
        (
            "acrd_cabi_version",
            acrd_cabi_version as *const (),
            _KEEP_ACRD_CABI_VERSION as *const (),
        ),
        (
            "acrd_serve_stage_tcp",
            acrd_serve_stage_tcp as *const (),
            _KEEP_ACRD_SERVE_STAGE_TCP as *const (),
        ),
        (
            "acrd_serve_expert_tcp",
            acrd_serve_expert_tcp as *const (),
            _KEEP_ACRD_SERVE_EXPERT_TCP as *const (),
        ),
        (
            "acrd_expert_client_connect",
            acrd_expert_client_connect as *const (),
            _KEEP_ACRD_EXPERT_CLIENT_CONNECT as *const (),
        ),
        (
            "acrd_expert_client_destroy",
            acrd_expert_client_destroy as *const (),
            _KEEP_ACRD_EXPERT_CLIENT_DESTROY as *const (),
        ),
        (
            "acrd_expert_client_assign",
            acrd_expert_client_assign as *const (),
            _KEEP_ACRD_EXPERT_CLIENT_ASSIGN as *const (),
        ),
        (
            "acrd_expert_client_load",
            acrd_expert_client_load as *const (),
            _KEEP_ACRD_EXPERT_CLIENT_LOAD as *const (),
        ),
        (
            "acrd_expert_client_eval_begin",
            acrd_expert_client_eval_begin as *const (),
            _KEEP_ACRD_EXPERT_CLIENT_EVAL_BEGIN as *const (),
        ),
        (
            "acrd_expert_client_eval_finish",
            acrd_expert_client_eval_finish as *const (),
            _KEEP_ACRD_EXPERT_CLIENT_EVAL_FINISH as *const (),
        ),
    ];

    let mut unique_addrs = HashSet::new();
    for (name, reexport_ptr, keep_ptr) in exported {
        assert!(!reexport_ptr.is_null(), "{name} function pointer must be non-null");
        assert_eq!(
            reexport_ptr, keep_ptr,
            "{name} #[used] retention static must reference the exact re-exported symbol"
        );
        assert!(
            unique_addrs.insert(reexport_ptr as usize),
            "{name} collided with another exported symbol address"
        );
    }
    assert_eq!(unique_addrs.len(), 9);
}

#[test]
fn detect_worker_role_from_argv_distinguishes_stage_and_expert() {
    use crate::engine_bridge::detect_worker_role_from_argv;

    assert_eq!(detect_worker_role_from_argv(&[]), "stage");
    assert_eq!(
        detect_worker_role_from_argv(&["--accord-stage".into(), "--listen".into()]),
        "stage"
    );
    assert_eq!(
        detect_worker_role_from_argv(&[
            "--accord-expert-worker".into(),
            "--listen".into(),
            "tcp://127.0.0.1:30552".into(),
        ]),
        "expert"
    );
}

#[test]
fn expert_port_override_status_fields_and_start_expert_worker_inprocess_role() {
    use std::net::TcpListener;

    let home = TempIosHome::new("expert_role");
    let cache_dir = home.dir.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();

    let island_secret = [0x55u8; 32];
    let st = AgentState::from_host_entry(AgentHostEntry {
        host_id: "host_main".into(),
        island_id: "ipad_ep".into(),
        secret_hex: hex_encode_32(&island_secret),
        cache_dir: cache_dir.to_string_lossy().into_owned(),
    });
    st.save().unwrap();

    let read_status = |h: *const AccordIosAgentHandle| -> serde_json::Value {
        let mut buf = [0i8; 4096];
        let mut len: usize = 0;
        // SAFETY: `h` is live and `buf`/`len` are valid.
        let rc = unsafe { accord_ios_agent_status_json(h, buf.as_mut_ptr(), buf.len(), &mut len) };
        assert_eq!(rc, 0);
        serde_json::from_str(&c_buf_to_str(&buf)).unwrap()
    };

    let mock_ctx = Box::new(MockEngineCtx {
        starts: AtomicUsize::new(0),
        exits: AtomicUsize::new(0),
        seen_argv0_matches: AtomicBool::new(false),
    });
    let plugin_name = CString::new("mock-metal-engine").unwrap();
    let vtable = AccordIosEngineVtable {
        abi_version: ACCORD_IOS_AGENT_ABI_VERSION,
        struct_size: std::mem::size_of::<AccordIosEngineVtable>() as u32,
        plugin_name: plugin_name.as_ptr(),
        get_capabilities_json: Some(mock_get_capabilities),
        get_probe_json: Some(mock_get_probe),
        run_worker: Some(mock_run_worker),
        user_ctx: (&*mock_ctx as *const MockEngineCtx) as *mut c_void,
    };
    let bind = CString::new("127.0.0.1:0").unwrap();
    let mut err = [0i8; 512];

    // 1. Verify expert_port_override == 0 leaves `expert_port` null, while non-zero (30552) sets it.
    // SAFETY: `bind`, `vtable`, and `err` are valid.
    let h_zero = unsafe {
        accord_ios_agent_start(
            bind.as_ptr(),
            std::ptr::null(),
            30551,
            0,
            &vtable,
            None,
            None,
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    assert!(!h_zero.is_null(), "start(expert_port=0) failed: {}", c_buf_to_str(&err));
    let st_zero = read_status(h_zero);
    assert_eq!(st_zero["stage_port"], 30551);
    assert!(st_zero["expert_port"].is_null());
    assert!(st_zero["active_worker_role"].is_null());
    // SAFETY: `h_zero` is live and transferred for stop/free.
    unsafe { accord_ios_agent_stop(h_zero) };

    // SAFETY: `bind`, `vtable`, and `err` are valid.
    let h_pin = unsafe {
        accord_ios_agent_start(
            bind.as_ptr(),
            std::ptr::null(),
            30551,
            30552,
            &vtable,
            None,
            None,
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    assert!(!h_pin.is_null(), "start(expert_port=30552) failed: {}", c_buf_to_str(&err));
    let st_pin = read_status(h_pin);
    assert_eq!(st_pin["stage_port"], 30551);
    assert_eq!(st_pin["expert_port"], 30552);
    assert!(st_pin["active_worker_role"].is_null());
    // SAFETY: `h_pin` is live and transferred for stop/free.
    unsafe { accord_ios_agent_stop(h_pin) };

    // 2. End-to-end StartExpertWorker via in-process C-ABI with explicit free expert_port_override.
    let ep_port = {
        let tmp = TcpListener::bind("127.0.0.1:0").unwrap();
        tmp.local_addr().unwrap().port()
    };
    let stage_port = if ep_port == 30551 { 30553 } else { 30551 };
    let logs = Box::new(Mutex::new(Vec::<String>::new()));
    unsafe extern "C" fn capture_ep_log(ctx: *mut c_void, _level: c_int, msg: *const c_char) {
        // SAFETY: `ctx` points to `Mutex<Vec<String>>` alive until `accord_ios_agent_stop` returns.
        let sink = unsafe { &*(ctx as *const Mutex<Vec<String>>) };
        let line = unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned();
        sink.lock().unwrap_or_else(|e| e.into_inner()).push(line);
    }

    // SAFETY: `bind`, `vtable`, `logs`, and `err` are valid and outlive `accord_ios_agent_stop`.
    let handle = unsafe {
        accord_ios_agent_start(
            bind.as_ptr(),
            std::ptr::null(),
            stage_port,
            ep_port,
            &vtable,
            Some(capture_ep_log),
            None,
            (&*logs as *const Mutex<Vec<String>>) as *mut c_void,
            err.as_mut_ptr(),
            err.len(),
        )
    };
    assert!(!handle.is_null(), "start(ep_port) failed: {}", c_buf_to_str(&err));

    let st_idle = read_status(handle);
    assert_eq!(st_idle["worker_busy"], false);
    assert!(st_idle["active_worker_role"].is_null());
    assert_eq!(st_idle["stage_port"], stage_port);
    assert_eq!(st_idle["expert_port"], ep_port);
    let listen_addr: SocketAddr = st_idle["listen_addr"].as_str().unwrap().parse().unwrap();

    let sock = TcpStream::connect(listen_addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    sock.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut ch = AuthenticatedChannel::connect_initiator(
        sock,
        &island_secret,
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        "host_main",
        "ipad_ep",
        FrameBounds::new(8192, 4, 4096, 16, 64).unwrap(),
    )
    .unwrap();

    let start_ep_req = AgentControlReq::StartExpertWorker {
        backend: "metal".into(),
        device: 0,
        threads: Some(4),
        max_ram_bytes: Some(4 * 1024 * 1024 * 1024),
        io_timeout_secs: Some(60),
        engine: None,
        engine_args: vec![],
        group: None,
    };
    match rpc_roundtrip(&mut ch, &start_ep_req) {
        AgentControlRsp::WorkerStarted {
            stage_addr,
            responder_id,
            ..
        } => {
            assert_eq!(stage_addr, format!("127.0.0.1:{ep_port}"));
            assert_eq!(responder_id, "accord-expert-worker");
        }
        other => panic!("expected WorkerStarted for expert worker, got {other:?}"),
    }

    let st_active = read_status(handle);
    assert_eq!(st_active["worker_busy"], true);
    assert_eq!(st_active["active_host"], "host_main");
    assert_eq!(st_active["active_worker_role"], "expert");
    assert_eq!(st_active["stage_port"], stage_port);
    assert_eq!(st_active["expert_port"], ep_port);
    assert!(
        logs.lock()
            .unwrap()
            .iter()
            .any(|l| l.contains("Starting in-process expert worker")),
        "expected expert worker start log, got: {:?}",
        *logs.lock().unwrap()
    );

    assert_eq!(
        rpc_roundtrip(&mut ch, &AgentControlReq::StopWorker),
        AgentControlRsp::WorkerStopped
    );
    assert_eq!(mock_ctx.exits.load(Ordering::SeqCst), 1);
    let st_after = read_status(handle);
    assert_eq!(st_after["worker_busy"], false);
    assert!(st_after["active_worker_role"].is_null());

    // While agent is active, destructive maintenance C-ABI calls must fail cleanly.
    let mut freed_while_running: u64 = 99;
    let mut maint_err = [0i8; 256];
    // SAFETY: Valid pointers while `handle` is active.
    assert_eq!(
        unsafe { accord_ios_clear_cache(&mut freed_while_running, maint_err.as_mut_ptr(), maint_err.len()) },
        -1
    );
    assert!(c_buf_to_str(&maint_err).contains("running"));
    // SAFETY: Valid error buffer while `handle` is active.
    assert_eq!(unsafe { accord_ios_unlink_all(maint_err.as_mut_ptr(), maint_err.len()) }, -1);
    assert!(c_buf_to_str(&maint_err).contains("running"));

    drop(ch);
    // SAFETY: `handle` is live and transferred for final stop and deallocation.
    unsafe { accord_ios_agent_stop(handle) };
}

#[test]
fn effective_stage_port_conflict_rejected_before_bind() {
    let _home = TempIosHome::new("port_conflict");
    let mock_ctx = Box::new(MockEngineCtx {
        starts: AtomicUsize::new(0),
        exits: AtomicUsize::new(0),
        seen_argv0_matches: AtomicBool::new(false),
    });
    let plugin_name = CString::new("mock-metal-engine").unwrap();
    let vtable = AccordIosEngineVtable {
        abi_version: ACCORD_IOS_AGENT_ABI_VERSION,
        struct_size: std::mem::size_of::<AccordIosEngineVtable>() as u32,
        plugin_name: plugin_name.as_ptr(),
        get_capabilities_json: Some(mock_get_capabilities),
        get_probe_json: Some(mock_get_probe),
        run_worker: Some(mock_run_worker),
        user_ctx: (&*mock_ctx as *const MockEngineCtx) as *mut c_void,
    };
    let bind = CString::new("127.0.0.1:30550").unwrap();
    let mut err = [0i8; 512];

    // stage_port_override == 0 resolves to bind+1 (30551), which conflicts with expert_port == 30551.
    // SAFETY: `bind`, `vtable`, and `err` are valid.
    let h_auto_conflict = unsafe {
        accord_ios_agent_start(
            bind.as_ptr(),
            std::ptr::null(),
            0,
            30551,
            &vtable,
            None,
            None,
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    assert!(h_auto_conflict.is_null());
    assert!(c_buf_to_str(&err).contains("stage_port"));

    // Explicit stage_port == expert_port must also be rejected.
    // SAFETY: `bind`, `vtable`, and `err` are valid.
    let h_explicit_conflict = unsafe {
        accord_ios_agent_start(
            bind.as_ptr(),
            std::ptr::null(),
            30560,
            30560,
            &vtable,
            None,
            None,
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    assert!(h_explicit_conflict.is_null());
    assert!(c_buf_to_str(&err).contains("stage_port"));
}

#[test]
fn push_log_ffi_null_safety_utf8_lossy_role_mapping_and_ring_query() {
    let _home = TempIosHome::new("push_log_ffi");

    // Null line must be a safe no-op.
    // SAFETY: Null pointers are explicitly accepted by `accord_ios_agent_push_log`.
    unsafe {
        accord_ios_agent_push_log(ACCORD_IOS_LOG_ROLE_AGENT, std::ptr::null(), std::ptr::null());
    }
    assert!(telemetry::shared_log_ring().is_empty());

    // Role 0 (all/agent) with null source falls back to default source "agent".
    let line0 = CString::new("booting ios agent\r\n").unwrap();
    // SAFETY: `line0` is NUL-terminated; `source_utf8` may be null.
    unsafe {
        accord_ios_agent_push_log(ACCORD_IOS_LOG_ROLE_ALL, std::ptr::null(), line0.as_ptr());
    }

    // Role 2 (stage) and Role 3 (expert) with explicit sources, plus invalid UTF-8 lossy safety.
    let src_stage = CString::new("stage-stderr").unwrap();
    let line_stage = CString::new("stage forward ready").unwrap();
    let src_expert = CString::new("metal-ep").unwrap();
    let line_expert = CString::new("expert batch ok").unwrap();
    let invalid_utf8: [u8; 9] = [b'b', b'a', b'd', 0xFF, b'u', b't', b'f', b'8', 0];
    // SAFETY: All pointers are NUL-terminated C strings for the duration of each call.
    unsafe {
        accord_ios_agent_push_log(ACCORD_IOS_LOG_ROLE_STAGE, src_stage.as_ptr(), line_stage.as_ptr());
        accord_ios_agent_push_log(ACCORD_IOS_LOG_ROLE_EXPERT, src_expert.as_ptr(), line_expert.as_ptr());
        accord_ios_agent_push_log(
            ACCORD_IOS_LOG_ROLE_AGENT,
            std::ptr::null(),
            invalid_utf8.as_ptr().cast::<c_char>(),
        );
    }

    let ring = telemetry::shared_log_ring();
    let all = telemetry::handle_get_logs(
        &ring,
        &AgentLogsReq {
            role: AgentLogRole::All,
            tail_lines: 50,
            since_seq: None,
        },
    );
    assert_eq!(all.lines.len(), 4);
    assert!(!all.truncated);
    assert_eq!(all.lines[0].source, "agent");
    assert_eq!(all.lines[0].text, "booting ios agent");
    assert_eq!(all.lines[1].source, "stage-stderr");
    assert_eq!(all.lines[1].text, "stage forward ready");
    assert_eq!(all.lines[2].source, "metal-ep");
    assert_eq!(all.lines[2].text, "expert batch ok");
    assert!(all.lines[3].text.contains("bad"));
    assert!(all.lines[3].text.contains("utf8"));

    let stage_only = telemetry::handle_get_logs(
        &ring,
        &AgentLogsReq {
            role: AgentLogRole::Stage,
            tail_lines: 50,
            since_seq: None,
        },
    );
    assert_eq!(stage_only.lines.len(), 1);
    assert_eq!(stage_only.lines[0].text, "stage forward ready");

    let expert_only = telemetry::handle_get_logs(
        &ring,
        &AgentLogsReq {
            role: AgentLogRole::Expert,
            tail_lines: 50,
            since_seq: None,
        },
    );
    assert_eq!(expert_only.lines.len(), 1);
    assert_eq!(expert_only.lines[0].text, "expert batch ok");

    let agent_only = telemetry::handle_get_logs(
        &ring,
        &AgentLogsReq {
            role: AgentLogRole::Agent,
            tail_lines: 50,
            since_seq: None,
        },
    );
    assert_eq!(agent_only.lines.len(), 2);

    // Truncation when tail_lines < matching count.
    let trimmed = telemetry::handle_get_logs(
        &ring,
        &AgentLogsReq {
            role: AgentLogRole::All,
            tail_lines: 2,
            since_seq: None,
        },
    );
    assert_eq!(trimmed.lines.len(), 2);
    assert!(trimmed.truncated);
    assert_eq!(trimmed.lines[0].text, "expert batch ok");
}

#[test]
fn set_device_telemetry_ffi_handles_none_sentinels_valid_values_and_perf_summary() {
    let _home = TempIosHome::new("device_telemetry_ffi");

    // Negative sentinels / null / zero map cleanly to None.
    // SAFETY: Null thermal string is explicitly allowed.
    unsafe {
        accord_ios_agent_set_device_telemetry(std::ptr::null(), -1, -1, 0);
    }
    let snap0 = telemetry::snapshot_device_telemetry();
    assert_eq!(snap0.thermal_state, None);
    assert_eq!(snap0.battery_pct, None);
    assert_eq!(snap0.charging, None);
    assert_eq!(snap0.metal_working_set_bytes, None);

    // Valid values normalize thermal state to lowercase and clamp battery_pct <= 100.
    let thermal = CString::new("Serious").unwrap();
    let ws_bytes: u64 = 12 * 1024 * 1024 * 1024;
    // SAFETY: `thermal` is a valid NUL-terminated C string.
    unsafe {
        accord_ios_agent_set_device_telemetry(thermal.as_ptr(), 120, 1, ws_bytes);
    }
    let snap1 = telemetry::snapshot_device_telemetry();
    assert_eq!(snap1.thermal_state.as_deref(), Some("serious"));
    assert_eq!(snap1.battery_pct, Some(100));
    assert_eq!(snap1.charging, Some(true));
    assert_eq!(snap1.metal_working_set_bytes, Some(ws_bytes));

    // Charging == 0 maps to Some(false).
    let thermal_nom = CString::new("nominal").unwrap();
    // SAFETY: `thermal_nom` is a valid NUL-terminated C string.
    unsafe {
        accord_ios_agent_set_device_telemetry(thermal_nom.as_ptr(), 64, 0, ws_bytes);
    }
    let snap2 = telemetry::snapshot_device_telemetry();
    assert_eq!(snap2.thermal_state.as_deref(), Some("nominal"));
    assert_eq!(snap2.battery_pct, Some(64));
    assert_eq!(snap2.charging, Some(false));

    // Push a `--selftest-perf` line and verify `collect_ios_telemetry` extracts it cleanly.
    let src = CString::new("expert").unwrap();
    let perf_line = CString::new(
        "[SELFTEST-PERF] decode-1T-k4       T=  1 P=   4 uniqE= 4 it=32 | total=412.5/450.0 us | eff_bw=42.50 GB/s (comp_bw=46.12 GB/s)",
    )
    .unwrap();
    // SAFETY: Both C strings are valid and NUL-terminated.
    unsafe {
        accord_ios_agent_push_log(ACCORD_IOS_LOG_ROLE_EXPERT, src.as_ptr(), perf_line.as_ptr());
    }

    let rsp = telemetry::collect_ios_telemetry(&AgentTelemetryReq::default());
    assert_eq!(rsp.os, "ios");
    assert_eq!(rsp.thermal_state.as_deref(), Some("nominal"));
    assert_eq!(rsp.battery_pct, Some(64));
    assert_eq!(rsp.charging, Some(false));
    assert_eq!(rsp.metal_working_set_bytes, Some(ws_bytes));
    assert_eq!(rsp.cpu_freq_mhz, None);
    assert_eq!(rsp.gpu_freq_mhz, None);
    assert_eq!(rsp.ring_samples, None);
    assert!(rsp.mem_total_bytes.unwrap_or(0) > 0);
    assert!(rsp.mem_avail_bytes.is_some());
    let perf = rsp.last_perf_summary.expect("last_perf_summary parsed");
    assert_eq!(perf.label, "decode-1T-k4");
    assert_eq!(perf.eff_bw_gbs, Some(42.5));
    assert_eq!(perf.median_us, Some(412.5));
    assert!(perf.ts_ms.is_some());
}

#[test]
fn loopback_get_logs_and_get_telemetry_end_to_end() {
    let home = TempIosHome::new("loopback_logs_tel");
    let cache_dir = home.dir.join("cache");
    fs::create_dir_all(&cache_dir).unwrap();

    let island_secret = [0x66u8; 32];
    let st = AgentState::from_host_entry(AgentHostEntry {
        host_id: "host_main".into(),
        island_id: "ipad_obs".into(),
        secret_hex: hex_encode_32(&island_secret),
        cache_dir: cache_dir.to_string_lossy().into_owned(),
    });
    st.save().unwrap();

    // Pre-start log and startup device telemetry (mirrors WorkerViewModel.bootstrapIfNeeded()).
    let pre_src = CString::new("stderr").unwrap();
    let pre_line = CString::new("pre-start bootstrap diagnostic").unwrap();
    let thermal = CString::new("fair").unwrap();
    let ws_bytes: u64 = 10 * 1024 * 1024 * 1024;
    // SAFETY: All C strings are valid and NUL-terminated.
    unsafe {
        accord_ios_agent_push_log(ACCORD_IOS_LOG_ROLE_AGENT, pre_src.as_ptr(), pre_line.as_ptr());
        accord_ios_agent_set_device_telemetry(thermal.as_ptr(), 78, 1, ws_bytes);
    }

    let mock_ctx = Box::new(MockEngineCtx {
        starts: AtomicUsize::new(0),
        exits: AtomicUsize::new(0),
        seen_argv0_matches: AtomicBool::new(false),
    });
    let plugin_name = CString::new("mock-metal-engine").unwrap();
    let vtable = AccordIosEngineVtable {
        abi_version: ACCORD_IOS_AGENT_ABI_VERSION,
        struct_size: std::mem::size_of::<AccordIosEngineVtable>() as u32,
        plugin_name: plugin_name.as_ptr(),
        get_capabilities_json: Some(mock_get_capabilities),
        get_probe_json: Some(mock_get_probe),
        run_worker: Some(mock_run_worker),
        user_ctx: (&*mock_ctx as *const MockEngineCtx) as *mut c_void,
    };
    let bind = CString::new("127.0.0.1:0").unwrap();
    let mut err = [0i8; 512];

    // SAFETY: `bind`, `vtable`, and `err` are valid; `mock_ctx` outlives `accord_ios_agent_stop`.
    let handle = unsafe {
        accord_ios_agent_start(
            bind.as_ptr(),
            std::ptr::null(),
            0,
            0,
            &vtable,
            None,
            None,
            std::ptr::null_mut(),
            err.as_mut_ptr(),
            err.len(),
        )
    };
    assert!(!handle.is_null(), "accord_ios_agent_start failed: {}", c_buf_to_str(&err));

    let mut st_buf = [0i8; 4096];
    let mut st_len: usize = 0;
    // SAFETY: `handle` is live and `st_buf`/`st_len` are valid.
    assert_eq!(
        unsafe { accord_ios_agent_status_json(handle, st_buf.as_mut_ptr(), st_buf.len(), &mut st_len) },
        0
    );
    let st_json: serde_json::Value = serde_json::from_str(&c_buf_to_str(&st_buf)).unwrap();
    let listen_addr: SocketAddr = st_json["listen_addr"].as_str().unwrap().parse().unwrap();

    // Push stage, expert, and selftest-perf lines after start.
    let stage_src = CString::new("stage").unwrap();
    let stage_line = CString::new("stage-layer-0-7 active").unwrap();
    let ep_src = CString::new("expert").unwrap();
    let perf_line = CString::new(
        "[SELFTEST-PERF] decode-1T-k4 T=1 P=4 uniqE=4 it=32 | total=315.0/340.0 us | eff_bw=58.25 GB/s",
    )
    .unwrap();
    // SAFETY: All C strings are valid and NUL-terminated.
    unsafe {
        accord_ios_agent_push_log(ACCORD_IOS_LOG_ROLE_STAGE, stage_src.as_ptr(), stage_line.as_ptr());
        accord_ios_agent_push_log(ACCORD_IOS_LOG_ROLE_EXPERT, ep_src.as_ptr(), perf_line.as_ptr());
    }

    let sock = TcpStream::connect(listen_addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    sock.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut ch = AuthenticatedChannel::connect_initiator(
        sock,
        &island_secret,
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        "host_main",
        "ipad_obs",
        FrameBounds::new(8192, 4, 4096, 16, 64).unwrap(),
    )
    .unwrap();

    // 1. Authenticated GetLogs (role=all) returns pre-start, agent listen, stage, and expert lines.
    let rsp_all = match rpc_roundtrip(
        &mut ch,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::All,
            tail_lines: 100,
            since_seq: None,
        }),
    ) {
        AgentControlRsp::Logs(r) => r,
        other => panic!("expected Logs response, got {other:?}"),
    };
    assert!(!rsp_all.truncated);
    assert!(
        rsp_all.lines.iter().any(|l| l.text.contains("pre-start bootstrap diagnostic")),
        "missing pre-start log: {:?}",
        rsp_all.lines
    );
    assert!(
        rsp_all.lines.iter().any(|l| l.text.contains("Accord iOS Agent listening")),
        "missing agent startup log: {:?}",
        rsp_all.lines
    );
    assert!(
        rsp_all.lines.iter().any(|l| l.text == "stage-layer-0-7 active"),
        "missing stage log: {:?}",
        rsp_all.lines
    );
    assert!(
        rsp_all.lines.iter().any(|l| l.text.contains("[SELFTEST-PERF]")),
        "missing expert perf log: {:?}",
        rsp_all.lines
    );

    // 2. Role filter (Stage / Expert) and incremental since_seq polling.
    let rsp_stage = match rpc_roundtrip(
        &mut ch,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::Stage,
            tail_lines: 100,
            since_seq: None,
        }),
    ) {
        AgentControlRsp::Logs(r) => r,
        other => panic!("expected Logs response, got {other:?}"),
    };
    assert_eq!(rsp_stage.lines.len(), 1);
    assert_eq!(rsp_stage.lines[0].text, "stage-layer-0-7 active");

    let rsp_empty = match rpc_roundtrip(
        &mut ch,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::All,
            tail_lines: 100,
            since_seq: Some(rsp_all.next_seq),
        }),
    ) {
        AgentControlRsp::Logs(r) => r,
        other => panic!("expected Logs response, got {other:?}"),
    };
    assert!(rsp_empty.lines.is_empty());
    assert!(!rsp_empty.truncated);

    let follow_line = CString::new("expert follow delta line").unwrap();
    // SAFETY: Valid NUL-terminated C strings.
    unsafe {
        accord_ios_agent_push_log(ACCORD_IOS_LOG_ROLE_EXPERT, ep_src.as_ptr(), follow_line.as_ptr());
    }
    let rsp_delta = match rpc_roundtrip(
        &mut ch,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::Expert,
            tail_lines: 100,
            since_seq: Some(rsp_all.next_seq),
        }),
    ) {
        AgentControlRsp::Logs(r) => r,
        other => panic!("expected Logs response, got {other:?}"),
    };
    assert_eq!(rsp_delta.lines.len(), 1);
    assert_eq!(rsp_delta.lines[0].text, "expert follow delta line");

    // 3. Truncated flag when tail_lines limits output.
    let rsp_trunc = match rpc_roundtrip(
        &mut ch,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::All,
            tail_lines: 1,
            since_seq: None,
        }),
    ) {
        AgentControlRsp::Logs(r) => r,
        other => panic!("expected Logs response, got {other:?}"),
    };
    assert_eq!(rsp_trunc.lines.len(), 1);
    assert!(rsp_trunc.truncated);

    // 4. Authenticated GetTelemetry over loopback TCP dispatches via CAbiEngineBackend::collect_telemetry
    //    and returns the full iOS snapshot (os=="ios", thermal_state, metal_working_set_bytes,
    //    cpu_freq_mhz==None, gpu_freq_mhz==None, last_perf_summary).
    let tel_rpc = match rpc_roundtrip(
        &mut ch,
        &AgentControlReq::GetTelemetry(AgentTelemetryReq::default()),
    ) {
        AgentControlRsp::Telemetry(t) => t,
        other => panic!("expected Telemetry response, got {other:?}"),
    };
    assert_eq!(tel_rpc.os, "ios");
    assert_eq!(tel_rpc.thermal_state.as_deref(), Some("fair"));
    assert_eq!(tel_rpc.battery_pct, Some(78));
    assert_eq!(tel_rpc.charging, Some(true));
    assert_eq!(tel_rpc.metal_working_set_bytes, Some(ws_bytes));
    assert_eq!(tel_rpc.cpu_freq_mhz, None);
    assert_eq!(tel_rpc.gpu_freq_mhz, None);
    assert_eq!(tel_rpc.ring_samples, None);
    assert!(tel_rpc.mem_total_bytes.unwrap_or(0) > 0);
    assert!(tel_rpc.mem_avail_bytes.is_some());
    let rpc_perf = tel_rpc.last_perf_summary.expect("RPC telemetry should carry last_perf_summary");
    assert_eq!(rpc_perf.label, "decode-1T-k4");
    assert_eq!(rpc_perf.eff_bw_gbs, Some(58.25));
    assert_eq!(rpc_perf.median_us, Some(315.0));

    // While agent is active, destructive maintenance C-ABI calls must fail cleanly.
    let mut freed_while_running: u64 = 99;
    let mut maint_err = [0i8; 256];
    // SAFETY: Valid pointers while `handle` is active.
    assert_eq!(
        unsafe { accord_ios_clear_cache(&mut freed_while_running, maint_err.as_mut_ptr(), maint_err.len()) },
        -1
    );
    assert!(c_buf_to_str(&maint_err).contains("running"));
    // SAFETY: Valid error buffer while `handle` is active.
    assert_eq!(unsafe { accord_ios_unlink_all(maint_err.as_mut_ptr(), maint_err.len()) }, -1);
    assert!(c_buf_to_str(&maint_err).contains("running"));

    drop(ch);
    // SAFETY: `handle` is live and transferred for final stop and deallocation.
    unsafe { accord_ios_agent_stop(handle) };
}
