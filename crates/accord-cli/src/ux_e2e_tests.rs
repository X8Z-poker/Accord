//! End-to-end integration tests for Zero-Hassle UX:
//! 1. Pairing (`PairInit`/`PairAccept`) + `HostKeystore` + `AgentState` + `acrd1:` enroll roundtrip
//! 2. `AgentRpc` (`Probe`, `HasSlice`, multi-chunk `SliceChunk` 8B `offset` upload, out-of-order & tamper rejection)
//! 3. Live `GatewayServer` + `LiveClusterBackend` + 3-stage `ReferenceStageBackend` serving `GET /`,
//!    `GET /v1/models`, and streaming `POST /v1/chat/completions` (`LeaderChatPrepare` + `TailOutput` `StageOutputStep`).

use crate::agent_daemon::{ManagedAgentArgs, ManagedAgentServer};
use crate::auto_up_prep::{
    SliceUploadPacing, agent_rpc_call, ensure_remote_slice_cached,
    ensure_remote_slice_cached_with_pacing,
};
use crate::gateway::{GatewayConfig, GatewayServer};
use crate::keystore::{AgentState, HostKeystore, encode_enroll_token};
use crate::live_chat::LiveClusterBackend;
use crate::pair_cmd::{EnrollArgs, run_enroll};
use accord_config::ClusterConfig;
use accord_engine::{
    ClusterCoordinator, ClusterManifest, ManifestBody, ManifestStageSpec, PipelineRoutingMode,
    ReferenceStageBackend, StageBackend, StageConnectTarget, StageWorkerConfig, StageWorkerSession,
};
use accord_wire::{
    ACRD_VERSION, ActivationQuant, AgentControlReq, AgentControlRsp, AuthenticatedChannel,
    EdgeKind, FrameBounds, OpHeader, PeerCredentialPolicy, ReplayGuard, ShutdownReq, StageRole,
    WireOp, encode_slice_chunk, hex_encode_32, sha256,
};
use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

pub(crate) static ACCORD_HOME_LOCK: Mutex<()> = Mutex::new(());

fn make_temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "accord_ux_e2e_{tag}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn http_get(addr: SocketAddr, path: &str) -> (String, String) {
    let req = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    let mut sock = TcpStream::connect(addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    sock.write_all(req.as_bytes()).unwrap();
    sock.flush().unwrap();
    let mut raw = String::new();
    sock.read_to_string(&mut raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").unwrap();
    (head.to_string(), body.to_string())
}

pub(crate) fn http_post_json(addr: SocketAddr, path: &str, body: &str) -> (String, String) {
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut sock = TcpStream::connect(addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    sock.write_all(req.as_bytes()).unwrap();
    sock.flush().unwrap();
    let mut raw = String::new();
    sock.read_to_string(&mut raw).unwrap();
    let (head, body_out) = raw.split_once("\r\n\r\n").unwrap();
    (head.to_string(), body_out.to_string())
}

#[test]
fn base32_pairing_enroll_roundtrip_and_streaming_slice_upload_with_sha256_verification() {
    let _env_guard = ACCORD_HOME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = make_temp_dir("pair_and_slice");
    let agent_home = root.join("agent_home");
    let enroll_home = root.join("enroll_home");
    fs::create_dir_all(&agent_home).unwrap();
    fs::create_dir_all(&enroll_home).unwrap();

    let prev_home = std::env::var_os("ACCORD_HOME");

    // 1. Start ManagedAgentServer unpaired in `agent_home` and confirm legacy inbound PairInit
    //    is dropped fail-closed (pairing is unified on `accord link open` / `accord link into`).
    unsafe {
        std::env::set_var("ACCORD_HOME", &agent_home);
    }
    let unpaired_agent = Arc::new(
        ManagedAgentServer::bind(ManagedAgentArgs {
            island: None,
            bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            engine_bin: None,
            cache_dir: Some(agent_home.join("slices")),
            secret_file: None,
            secret_env: None,
            secret_stdin: false,
            join: None,
            join_code: None,
            join_code_stdin: false,
        })
        .expect("bind unpaired managed agent"),
    );
    let unpaired_addr = unpaired_agent.local_addr();
    let unpaired_srv = Arc::clone(&unpaired_agent);
    let unpaired_thread = thread::spawn(move || unpaired_srv.serve_until_shutdown());
    {
        let mut sock = TcpStream::connect(unpaired_addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        sock.set_write_timeout(Some(Duration::from_secs(3))).unwrap();
        let legacy_init = accord_wire::PairInitPayload::build(
            "ABCD-EFGH",
            "host_main",
            Some("worker_box".to_string()),
            None,
            None,
            accord_wire::generate_nonce_32().unwrap(),
        );
        accord_wire::send_unauth_pair_frame(
            &mut sock,
            true,
            WireOp::PairInit,
            &legacy_init.encode().unwrap(),
        )
        .unwrap();
        match accord_wire::recv_unauth_pair_frame(&mut sock, false) {
            Ok(None) | Err(_) => {}
            Ok(Some((op, _))) => panic!("unpaired agent must reject legacy PairInit, got {op:?}"),
        }
    }
    unpaired_agent.request_shutdown();
    unpaired_thread.join().unwrap().unwrap();

    // 2. Pair via unified `accord link open` (`accept_link_loop`) + `join_host_from_worker_inprocess`:
    //    test wrong code rejection first, then valid Base32 pair code!
    let shared_home = root.join("shared_home");
    fs::create_dir_all(&shared_home).unwrap();
    unsafe {
        std::env::set_var("ACCORD_HOME", &shared_home);
    }
    let cfg_shared = shared_home.join("cluster.toml");
    fs::write(
        &cfg_shared,
        "[cluster]\nhost = \"host_main\"\nleader = \"host_main.gpu1\"\n\
         [islands.host_main]\naddress = \"127.0.0.1:30550\"\n\
         [islands.host_main.units]\ngpu1_vram = { use = true, budget = \"8GiB\" }\n",
    )
    .unwrap();
    let link_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    link_listener.set_nonblocking(true).unwrap();
    let link_addr = link_listener.local_addr().unwrap();
    let code = crate::link_cmd::generate_pair_code().unwrap();
    assert_eq!(code.len(), 9);
    let stop_link = Arc::new(AtomicBool::new(false));
    let stop_link_bg = Arc::clone(&stop_link);
    let cfg_link_bg = cfg_shared.clone();
    let code_bg = code.clone();
    let link_thread = thread::spawn(move || -> anyhow::Result<()> {
        let mut ks = HostKeystore::load_or_init("host_main")?;
        crate::link_cmd::accept_link_loop(
            &link_listener,
            &code_bg,
            "host_main",
            true,
            Some(1),
            Some(Duration::from_secs(15)),
            Duration::ZERO,
            &cfg_link_bg,
            &mut ks,
            &stop_link_bg,
        )
    });

    let bad_res = crate::link_cmd::join_host_from_worker_inprocess(
        &link_addr.to_string(),
        "0000-0000",
        Some("worker_box"),
        30550,
        &agent_home.join("slices"),
    );
    assert!(bad_res.is_err(), "wrong pairing code must be rejected");

    crate::link_cmd::join_host_from_worker_inprocess(
        &link_addr.to_string(),
        &code,
        Some("worker_box"),
        30550,
        &agent_home.join("slices"),
    )
    .expect("valid pairing must succeed");
    link_thread.join().unwrap().expect("link open loop");

    // Verify HostKeystore, AgentState, and generated `cluster.toml`!
    let ks = HostKeystore::load_or_init("host_main").unwrap();
    let saved_agent = AgentState::load().unwrap().expect("agent_state.json written");
    assert_eq!(saved_agent.island_id, "worker_box");
    assert_eq!(saved_agent.host_id, ks.host_id);
    assert_eq!(
        ks.islands["worker_box"].secret_hex,
        saved_agent.secret_hex,
        "masked pad exchange must provision identical 256-bit secret on Host and Agent"
    );
    let norm = ClusterConfig::load_path(&cfg_shared)
        .unwrap()
        .validate()
        .unwrap();
    assert!(norm.islands.contains_key("worker_box"));

    // Start the paired ManagedAgentServer and verify inbound legacy PairInit is still rejected.
    let agent = Arc::new(
        ManagedAgentServer::bind(ManagedAgentArgs {
            island: None,
            bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            engine_bin: None,
            cache_dir: Some(agent_home.join("slices")),
            secret_file: None,
            secret_env: None,
            secret_stdin: false,
            join: None,
            join_code: None,
            join_code_stdin: false,
        })
        .expect("bind paired managed agent"),
    );
    let agent_addr = agent.local_addr();
    let shutdown = agent.shutdown_flag();
    let agent_srv = Arc::clone(&agent);
    let agent_thread = thread::spawn(move || agent_srv.serve_until_shutdown());
    {
        let mut sock = TcpStream::connect(agent_addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        sock.set_write_timeout(Some(Duration::from_secs(3))).unwrap();
        let legacy_init = accord_wire::PairInitPayload::build(
            &code,
            "host_main",
            Some("worker_2".to_string()),
            None,
            None,
            accord_wire::generate_nonce_32().unwrap(),
        );
        accord_wire::send_unauth_pair_frame(
            &mut sock,
            true,
            WireOp::PairInit,
            &legacy_init.encode().unwrap(),
        )
        .unwrap();
        match accord_wire::recv_unauth_pair_frame(&mut sock, false) {
            Ok(None) | Err(_) => {}
            Ok(Some((op, _))) => panic!("paired agent must reject legacy PairInit, got {op:?}"),
        }
    }

    // 3. Dial authenticated AgentRpc channel using paired secret: test Probe + SliceChunk upload + HasSlice!
    let secret_bytes = ks.islands["worker_box"].secret_bytes().unwrap();
    let sock = TcpStream::connect(agent_addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    sock.set_write_timeout(Some(Duration::from_secs(10))).unwrap();
    let mut ch = AuthenticatedChannel::connect_initiator(
        sock,
        &secret_bytes,
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        &ks.host_id,
        "worker_box",
        FrameBounds::new(8192, 4, 4096, 16, 64).unwrap(),
    )
    .expect("authenticated AgentRpc connect");

    let probe_rsp = agent_rpc_call(&mut ch, &AgentControlReq::Probe).unwrap();
    match probe_rsp {
        AgentControlRsp::Probe {
            island_id,
            hardware_json,
            ..
        } => {
            assert_eq!(island_id, "worker_box");
            let rep: crate::probe::LocalProbeReport = serde_json::from_str(&hardware_json).unwrap();
            assert!(rep.ram_total_bytes > 0);
        }
        other => panic!("expected Probe response, got {other:?}"),
    }

    // Create a 5.2 MiB test slice (forces > 1 `MAX_SLICE_CHUNK_BYTES` 4 MiB frame!) and stream it.
    let slice_bytes: Vec<u8> = (0..(5 * 1024 * 1024 + 200_000))
        .map(|i| ((i * 31 + 7) & 0xFF) as u8)
        .collect();
    let slice_sha = sha256(&slice_bytes);
    let slice_hex = hex_encode_32(&slice_sha);
    let local_slice = root.join("stage_test.gguf");
    fs::write(&local_slice, &slice_bytes).unwrap();

    // Initially uncached -> streams 2 chunks with 8-byte LE offsets -> commits atomically!
    ensure_remote_slice_cached(
        &mut ch,
        "worker_box",
        &local_slice,
        &slice_hex,
        slice_bytes.len() as u64,
    )
    .expect("streaming multi-chunk slice upload must succeed");
    assert_eq!(
        fs::read(agent_home.join("slices").join(format!("{slice_hex}.gguf"))).unwrap(),
        slice_bytes
    );

    // Paced upload with 256 KiB chunks, 64 KiB SO_SNDBUF, and 512 KiB Ping barriers exercises
    // mid-upload Ping echo + SO_SNDBUF save/restore + zero-copy SliceChunk receiver + BufWriter!
    let paced_bytes: Vec<u8> = (0..(1_300_000usize))
        .map(|i| ((i * 19 + 3) & 0xFF) as u8)
        .collect();
    let paced_sha = sha256(&paced_bytes);
    let paced_hex = hex_encode_32(&paced_sha);
    let paced_slice = root.join("paced_test.gguf");
    fs::write(&paced_slice, &paced_bytes).unwrap();
    let test_pacing = SliceUploadPacing {
        chunk_bytes: 256 * 1024,
        sndbuf_bytes: Some(64 * 1024),
        max_bytes_per_sec: None,
        ping_barrier_bytes: Some(512 * 1024),
    };
    ensure_remote_slice_cached_with_pacing(
        &mut ch,
        "worker_box",
        &paced_slice,
        &paced_hex,
        paced_bytes.len() as u64,
        test_pacing,
    )
    .expect("paced multi-barrier slice upload must succeed");
    assert_eq!(
        fs::read(agent_home.join("slices").join(format!("{paced_hex}.gguf"))).unwrap(),
        paced_bytes
    );

    // Subsequent HasSlice MUST report `cached: true`!
    let hit = agent_rpc_call(
        &mut ch,
        &AgentControlReq::HasSlice {
            slice_sha256: slice_hex,
            expected_bytes: slice_bytes.len() as u64,
        },
    )
    .unwrap();
    assert_eq!(hit, AgentControlRsp::SliceStatus { cached: true });

    // Tampered upload with wrong SHA-256 MUST fail on CommitSliceUpload and leave no `.part` file!
    let wrong_sha_hex = "aa".repeat(32);
    let ack = agent_rpc_call(
        &mut ch,
        &AgentControlReq::BeginSliceUpload {
            slice_sha256: wrong_sha_hex.clone(),
            expected_bytes: 16,
        },
    )
    .unwrap();
    assert_eq!(ack, AgentControlRsp::UploadAck);
    ch.send_frame(WireOp::SliceChunk, 0, &encode_slice_chunk(0, &[0x42u8; 16]))
        .unwrap();
    let bad_commit = agent_rpc_call(
        &mut ch,
        &AgentControlReq::CommitSliceUpload {
            slice_sha256: wrong_sha_hex.clone(),
        },
    );
    assert!(bad_commit.is_err(), "corrupted slice digest must fail commit");
    assert!(!agent_home.join("slices").join(format!("{wrong_sha_hex}.gguf")).exists());

    // Out-of-order 8-byte offset MUST be rejected on CommitSliceUpload!
    let ooo_hex = hex_encode_32(&sha256(&[0x11u8; 16]));
    assert_eq!(
        agent_rpc_call(
            &mut ch,
            &AgentControlReq::BeginSliceUpload {
                slice_sha256: ooo_hex.clone(),
                expected_bytes: 16,
            },
        )
        .unwrap(),
        AgentControlRsp::UploadAck
    );
    ch.send_frame(WireOp::SliceChunk, 0, &encode_slice_chunk(8, &[0x11u8; 8]))
        .unwrap();
    let ooo_err = agent_rpc_call(
        &mut ch,
        &AgentControlReq::CommitSliceUpload {
            slice_sha256: ooo_hex.clone(),
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        ooo_err.contains("out-of-order SliceChunk offset"),
        "expected out-of-order offset rejection, got: {ooo_err}"
    );
    assert!(!agent_home.join("slices").join(format!("{ooo_hex}.gguf")).exists());

    let shut = ShutdownReq {
        hdr: OpHeader::control(0, 0, 0, 0, 0),
    }
    .encode()
    .unwrap();
    ch.send_frame(WireOp::Shutdown, 0, &shut).unwrap();
    drop(ch);
    shutdown.store(true, Ordering::Relaxed);
    agent_thread.join().unwrap().unwrap();

    // 4. Test `acrd1:` enrollment token roundtrip (`encode_enroll_token` -> `run_enroll` via env var)!
    unsafe {
        std::env::set_var("ACCORD_HOME", &enroll_home);
    }
    let tok_secret = [0x7Cu8; 32];
    let enroll_tok = encode_enroll_token("fw_worker", "host_main", &tok_secret).unwrap();
    unsafe {
        std::env::set_var("ACCORD_TEST_ENROLL_VAR", &enroll_tok);
    }
    run_enroll(EnrollArgs {
        token_env: Some("ACCORD_TEST_ENROLL_VAR".to_string()),
        cache_dir: Some(enroll_home.join("custom_cache")),
    })
    .expect("run_enroll from env var");
    unsafe {
        std::env::remove_var("ACCORD_TEST_ENROLL_VAR");
    }
    let enrolled = AgentState::load().unwrap().expect("enrolled state");
    assert_eq!(enrolled.island_id, "fw_worker");
    assert_eq!(enrolled.host_id, "host_main");
    assert_eq!(enrolled.secret_bytes().unwrap(), tok_secret);

    unsafe {
        match prev_home {
            Some(v) => std::env::set_var("ACCORD_HOME", v),
            None => std::env::remove_var("ACCORD_HOME"),
        }
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn listen_join_and_worker_join_flow_provisions_keystore_and_appends_config() {
    let _env_guard = ACCORD_HOME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = make_temp_dir("listen_join");
    let shared_home = root.join("shared_home");
    fs::create_dir_all(&shared_home).unwrap();
    let prev_home = std::env::var_os("ACCORD_HOME");
    unsafe {
        std::env::set_var("ACCORD_HOME", &shared_home);
    }

    let cfg_path = shared_home.join("cluster.accord");
    let mock_hw = crate::probe::LocalProbeReport {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_threads: 8,
        os_page_bytes: 4096,
        cpu: None,
        ram_total_bytes: 32 * 1024 * 1024 * 1024,
        ram_free_bytes: 24 * 1024 * 1024 * 1024,
        disks: vec![],
        gpus: vec![crate::probe::GpuDeviceReport {
            id: "gpu1".into(),
            name: "Mock Test GPU".into(),
            vram_total_bytes: 16 * 1024 * 1024 * 1024,
            vram_free_bytes: 14 * 1024 * 1024 * 1024,
            adapter_id: "mock:0".into(),
            backend: "cuda".into(),
            device_index: 0,
            vendor: crate::probe::GpuVendor::Nvidia,
            gen_id: crate::probe::GpuGenId::NvidiaAda,
            is_unified_memory: false,
            est_bw_bps: 672_000_000_000,
            ..Default::default()
        }],
        peers: vec![],
    };
    let base_doc = crate::pair_cmd::synthesize_host_config_toml(
        "host_main",
        SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), crate::pair_cmd::DEFAULT_AGENT_PORT),
        &mock_hw,
        &shared_home.join("slices"),
    )
    .expect("synthesize base host config");
    fs::write(&cfg_path, base_doc).unwrap();
    let mut init_ks = HostKeystore::load_or_init("host_main").unwrap();
    init_ks.host_id = "host_main".to_string();
    init_ks.save().unwrap();

    let join_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    join_listener.set_nonblocking(true).unwrap();
    let join_addr = join_listener.local_addr().unwrap();
    let join_token = hex_encode_32(&[0x55u8; 32]);

    let cfg_for_host = cfg_path.clone();
    let tok_for_host = join_token.clone();
    let host_join_thread = thread::spawn(move || -> anyhow::Result<()> {
        let mut ks = HostKeystore::load_or_init("host_main")?;
        crate::pair_cmd::accept_incoming_joins(
            &join_listener,
            &tok_for_host,
            1,
            &cfg_for_host,
            &mut ks,
            Duration::from_secs(10),
        )
    });

    let worker_srv = ManagedAgentServer::bind(ManagedAgentArgs {
        island: Some("joined_worker".to_string()),
        bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        engine_bin: None,
        cache_dir: Some(shared_home.join("worker_slices")),
        secret_file: None,
        secret_env: None,
        secret_stdin: false,
        join: Some(join_addr.to_string()),
        join_code: Some(join_token),
        join_code_stdin: false,
    })
    .expect("worker --join handshake must succeed");
    let worker_port = worker_srv.local_addr().port();

    host_join_thread.join().unwrap().expect("host accept_incoming_joins");

    let ks = HostKeystore::load_or_init("host_main").unwrap();
    let agent_st = AgentState::load().unwrap().expect("joined agent_state.json");
    assert_eq!(agent_st.island_id, "joined_worker");
    assert_eq!(ks.islands["joined_worker"].address.port(), worker_port);
    assert_eq!(ks.islands["joined_worker"].secret_hex, agent_st.secret_hex);

    let norm = ClusterConfig::load_path(&cfg_path)
        .unwrap()
        .validate()
        .unwrap();
    assert!(norm.islands.contains_key("joined_worker"));

    unsafe {
        match prev_home {
            Some(v) => std::env::set_var("ACCORD_HOME", v),
            None => std::env::remove_var("ACCORD_HOME"),
        }
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn live_gateway_3_stage_pipeline_serves_web_ui_models_and_streaming_chat_completions() {
    let s0 = b"edge-secret-stage-0-head-32bytes".to_vec();
    let s1 = b"edge-secret-stage-1-mid--32bytes".to_vec();
    let s2 = b"edge-secret-stage-2-tail-32bytes".to_vec();
    let sha0 = sha256(b"slice-0");
    let sha1 = sha256(b"slice-1");
    let sha2 = sha256(b"slice-2");

    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "qwen3.8-live-3stage".to_string(),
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
                island_id: "worker_1".to_string(),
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
                island_id: "worker_2".to_string(),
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
    let (addr0, h0) = spawn_spec_stage(
        mid, 0, "host_main.s0", StageRole::Head, 0, 2, sha0, vec![], 512, s0.clone(), ReferenceStageBackend::new(0, 0, 2, 32),
    );
    let (addr1, h1) = spawn_spec_stage(
        mid, 1, "worker_1.s1", StageRole::Stage, 2, 4, sha1, vec![], 512, s1.clone(), ReferenceStageBackend::new(1, 2, 4, 32),
    );
    let (addr2, h2) = spawn_spec_stage(
        mid, 2, "worker_2.s2", StageRole::Tail, 4, 6, sha2, vec![], 512, s2.clone(), ReferenceStageBackend::new(2, 4, 6, 32),
    );

    let targets = vec![
        StageConnectTarget::tcp(0, "host_main", "host_main.s0", StageRole::Head, addr0, s0),
        StageConnectTarget::tcp(1, "worker_1", "worker_1.s1", StageRole::Stage, addr1, s1),
        StageConnectTarget::tcp(2, "worker_2", "worker_2.s2", StageRole::Tail, addr2, s2),
    ];

    let coord = ClusterCoordinator::connect(
        "host_main",
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        512,
        4,
        Duration::from_secs(5),
    )
    .expect("connect 3-stage pipeline");

    let live_backend = Arc::new(
        LiveClusterBackend::new(coord, ActivationQuant::Q8_0, 2 * 1024 * 1024, 2 * 1024 * 1024)
            .unwrap(),
    );
    let coord_handle = live_backend.coordinator_handle();

    let mut gw_cfg = GatewayConfig::default();
    gw_cfg.bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    gw_cfg.default_model = "qwen3.8-live-3stage".to_string();

    let server = GatewayServer::bind(gw_cfg, live_backend.clone()).unwrap();
    let gw_addr = server.local_addr();
    let shutdown = server.shutdown_flag();
    let srv_thread = thread::spawn(move || {
        let _ = server.serve_until_shutdown();
    });

    // 1. `GET /` serves the embedded zero-CDN HTML Chat UI!
    let (ui_head, ui_body) = http_get(gw_addr, "/");
    assert!(ui_head.starts_with("HTTP/1.1 200 OK"));
    assert!(ui_head.to_ascii_lowercase().contains("text/html"));
    assert!(ui_body.contains("<!doctype html>") && ui_body.contains("/v1/chat/completions"));

    // 2. `GET /v1/models` returns OpenAI model list!
    let (mod_head, mod_body) = http_get(gw_addr, "/v1/models");
    assert!(mod_head.starts_with("HTTP/1.1 200 OK"));
    let mod_json: serde_json::Value = serde_json::from_str(&mod_body).unwrap();
    assert_eq!(mod_json["object"], "list");
    assert_eq!(mod_json["data"][0]["id"], "qwen3.8-live-3stage");

    // 3. Unknown route still returns 404!
    let (not_found_head, _) = http_get(gw_addr, "/unknown");
    assert!(not_found_head.starts_with("HTTP/1.1 404 Not Found"));

    // 4. `POST /v1/chat/completions` (`stream: true` SSE) runs LeaderChatPrepare +
    //    3-stage PrefillChunk + TailOutput StageOutputStep + ForwardWindow + FinalizeTurn!
    let sse_req = r#"{"messages":[{"role":"user","content":"Hello 3-stage Accord!"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
    let (sse_head, sse_body) = http_post_json(gw_addr, "/v1/chat/completions", sse_req);
    assert!(sse_head.starts_with("HTTP/1.1 200 OK"), "SSE head: {sse_head}");
    assert!(sse_body.contains("data: [DONE]\n\n"), "SSE body: {sse_body}");
    assert!(sse_body.contains("\"finish_reason\":\"length\""));

    // 5. `POST /v1/chat/completions` (`stream: false` buffered) multi-turn follow-up hits parked prefix!
    let buf_req = r#"{"messages":[{"role":"user","content":"Hello 3-stage Accord!"},{"role":"assistant","content":"abcd"},{"role":"user","content":"Follow up"}],"max_tokens":3,"temperature":0.0,"stream":false}"#;
    let (buf_head, buf_body) = http_post_json(gw_addr, "/v1/chat/completions", buf_req);
    assert!(buf_head.starts_with("HTTP/1.1 200 OK"), "buffered head: {buf_head} / {buf_body}");
    let parsed: serde_json::Value = serde_json::from_str(&buf_body).unwrap();
    assert_eq!(parsed["choices"][0]["finish_reason"], "length");
    assert_eq!(parsed["choices"][0]["message"]["content"].as_str().unwrap().len(), 3);
    assert_eq!(parsed["usage"]["completion_tokens"], 3);

    {
        let c = coord_handle.lock().unwrap();
        assert!(!c.is_tainted(), "coordinator must remain untainted after multi-turn completions");
        assert!(c.pending_token().is_none());
    }

    shutdown.store(true, Ordering::Relaxed);
    srv_thread.join().unwrap();
    drop(live_backend);
    drop(coord_handle);
    h0.join().unwrap().unwrap();
    h1.join().unwrap().unwrap();
    h2.join().unwrap().unwrap();
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_spec_stage<B: StageBackend + 'static>(
    manifest_id: [u8; 32],
    stage_id: u16,
    responder_id: &'static str,
    role: StageRole,
    first: u32,
    end: u32,
    slice_sha: [u8; 32],
    taps: Vec<u32>,
    max_chunk: u32,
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
            max_chunk,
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
