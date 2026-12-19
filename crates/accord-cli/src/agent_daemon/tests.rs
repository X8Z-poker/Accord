//! Unit and loopback integration tests for `ManagedAgentServer`.
//!
//! Role: verifies cache directory precedence, streaming `SliceChunk` offsets, pre-auth deadline
//! enforcement, busy-session rejection, and multi-host revocation and isolation semantics.

use super::*;
use crate::auto_up_prep::agent_rpc_call;
use crate::keystore::AgentHostEntry;
use accord_wire::{
    AgentControlReq, AgentControlRsp, AuthenticatedChannel, EdgeKind, FrameBounds, OpHeader,
    ShutdownReq, StageRole, encode_slice_chunk, hex_encode_32, sha256,
};
use std::io::Write;

#[test]
fn explicit_cli_cache_dir_overrides_saved_state_while_none_preserves_saved() {
    let default_dir = Path::new("/default/cache");
    assert_eq!(
        resolve_effective_agent_cache_dir(
            Some(Path::new("/override/cache")),
            Some("/saved/cache"),
            default_dir
        ),
        PathBuf::from("/override/cache")
    );
    assert_eq!(
        resolve_effective_agent_cache_dir(None, Some("/saved/cache"), default_dir),
        PathBuf::from("/saved/cache")
    );
    assert_eq!(
        resolve_effective_agent_cache_dir(None, Some("   "), default_dir),
        PathBuf::from("/default/cache")
    );
    assert_eq!(
        resolve_effective_agent_cache_dir(None, None, default_dir),
        PathBuf::from("/default/cache")
    );
}

#[test]
fn slice_chunk_8b_offset_multi_chunk_out_of_order_rejection_and_shutdown_req() {
    let root = std::env::temp_dir().join(format!(
        "accord_agent_daemon_slice_off_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let slices_dir = root.join("slices");
    fs::create_dir_all(&slices_dir).unwrap();
    let secret_path = root.join("cluster.key");
    let secret_raw = b"locked-agent-test-secret-32bytes";
    crate::secrets::write_test_secret_file(&secret_path, secret_raw);

    let srv = Arc::new(
        ManagedAgentServer::bind(ManagedAgentArgs {
            island: Some("test_isl".to_string()),
            bind: "127.0.0.1:0".parse().unwrap(),
            engine_bin: None,
            cache_dir: Some(slices_dir.clone()),
            secret_file: Some(secret_path),
            secret_env: None,
            secret_stdin: false,
            join: None,
            join_code: None,
            join_code_stdin: false,
        })
        .unwrap(),
    );
    let addr = srv.local_addr();
    let stop = srv.shutdown_flag();
    let srv_bg = Arc::clone(&srv);
    let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown());

    let sock = TcpStream::connect(addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    sock.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut ch = AuthenticatedChannel::connect_initiator(
        sock,
        secret_raw,
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        "host_main",
        "test_isl",
        FrameBounds::new(8192, 4, 4096, 16, 64).unwrap(),
    )
    .unwrap();

    // 1. Valid 3-chunk upload with exact 8-byte LE offsets -> exact bytes written to disk.
    let c0 = b"chunk-zero-";
    let c1 = b"chunk-one--";
    let c2 = b"chunk-two!";
    let mut full = Vec::new();
    full.extend_from_slice(c0);
    full.extend_from_slice(c1);
    full.extend_from_slice(c2);
    let ok_hex = hex_encode_32(&sha256(&full));

    assert_eq!(
        agent_rpc_call(
            &mut ch,
            &AgentControlReq::BeginSliceUpload {
                slice_sha256: ok_hex.clone(),
                expected_bytes: full.len() as u64,
            }
        )
        .unwrap(),
        AgentControlRsp::UploadAck
    );
    ch.send_frame(WireOp::SliceChunk, 0, &encode_slice_chunk(0, c0)).unwrap();
    ch.send_frame(WireOp::SliceChunk, 0, &encode_slice_chunk(c0.len() as u64, c1))
        .unwrap();
    ch.send_frame(
        WireOp::SliceChunk,
        0,
        &encode_slice_chunk((c0.len() + c1.len()) as u64, c2),
    )
    .unwrap();
    assert_eq!(
        agent_rpc_call(
            &mut ch,
            &AgentControlReq::CommitSliceUpload {
                slice_sha256: ok_hex.clone(),
            }
        )
        .unwrap(),
        AgentControlRsp::UploadAck
    );
    assert_eq!(fs::read(slices_dir.join(format!("{ok_hex}.gguf"))).unwrap(), full);

    // 2. Out-of-order 8-byte offset MUST be rejected and clean up temporary `.part` file.
    let bad_off_hex = hex_encode_32(&sha256(&[0x55u8; 16]));
    assert_eq!(
        agent_rpc_call(
            &mut ch,
            &AgentControlReq::BeginSliceUpload {
                slice_sha256: bad_off_hex.clone(),
                expected_bytes: 16,
            }
        )
        .unwrap(),
        AgentControlRsp::UploadAck
    );
    ch.send_frame(WireOp::SliceChunk, 0, &encode_slice_chunk(0, &[0x55u8; 8]))
        .unwrap();
    ch.send_frame(WireOp::SliceChunk, 0, &encode_slice_chunk(4, &[0x55u8; 8]))
        .unwrap();
    let err_msg = agent_rpc_call(
        &mut ch,
        &AgentControlReq::CommitSliceUpload {
            slice_sha256: bad_off_hex.clone(),
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        err_msg.contains("out-of-order SliceChunk offset"),
        "expected out-of-order offset error, got: {err_msg}"
    );
    assert!(!slices_dir.join(format!("{bad_off_hex}.gguf")).exists());

    // 3. Truncated (< 8B) SliceChunk header MUST be rejected.
    let short_hex = "bb".repeat(32);
    let _ = agent_rpc_call(
        &mut ch,
        &AgentControlReq::BeginSliceUpload {
            slice_sha256: short_hex.clone(),
            expected_bytes: 7,
        },
    )
    .unwrap();
    ch.send_frame(WireOp::SliceChunk, 0, &[0xAAu8; 7]).unwrap();
    assert!(
        agent_rpc_call(
            &mut ch,
            &AgentControlReq::CommitSliceUpload {
                slice_sha256: short_hex,
            }
        )
        .is_err()
    );

    // 4. Canonical 32-byte `ShutdownReq` receives `ShutdownRsp` then clean EOF.
    let shut = ShutdownReq {
        hdr: OpHeader::control(0, 0, 0, 0, 0),
    }
    .encode()
    .unwrap();
    ch.send_frame(WireOp::Shutdown, 0, &shut).unwrap();
    let (shut_hdr, shut_pay) = ch.recv_frame().unwrap().expect("expected ShutdownRsp");
    assert_eq!(shut_hdr.op, WireOp::Shutdown);
    let _ = accord_wire::ShutdownRsp::decode(shut_pay).unwrap();
    assert!(ch.recv_frame().unwrap().is_none());

    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap().unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn silent_unauth_tcp_peers_do_not_block_legitimate_host_and_close_promptly() {
    use std::io::Read;

    let root = std::env::temp_dir().join(format!(
        "accord_agent_preauth_nonblock_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let slices_dir = root.join("slices");
    fs::create_dir_all(&slices_dir).unwrap();
    let secret_path = root.join("cluster.key");
    let secret_raw = b"preauth-test-cluster-secret-32b!";
    crate::secrets::write_test_secret_file(&secret_path, secret_raw);

    let preauth_timeout = Duration::from_millis(180);
    let srv = Arc::new(
        ManagedAgentServer::bind(ManagedAgentArgs {
            island: Some("test_isl".to_string()),
            bind: "127.0.0.1:0".parse().unwrap(),
            engine_bin: None,
            cache_dir: Some(slices_dir),
            secret_file: Some(secret_path),
            secret_env: None,
            secret_stdin: false,
            join: None,
            join_code: None,
            join_code_stdin: false,
        })
        .unwrap()
        .with_preauth_limits(preauth_timeout, 4),
    );
    let addr = srv.local_addr();
    let stop = srv.shutdown_flag();
    let srv_bg = Arc::clone(&srv);
    let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown());

    // Open 3 silent unauthenticated peers (below max_preauth_conns = 4):
    // 2 completely silent + 1 stalled right after sending a valid 24B AuthInit header.
    let mut silent_peers = Vec::new();
    for _ in 0..2 {
        let s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        silent_peers.push(s);
    }
    let mut partial_auth = TcpStream::connect(addr).unwrap();
    partial_auth
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let fake_auth_hdr = accord_wire::FrameHeader {
        magic: accord_wire::ACRD_REQ_MAGIC,
        version: accord_wire::ACRD_VERSION,
        op: WireOp::AuthInit,
        flags: 0,
        payload_len: 128,
        frame_seq: 0,
    }
    .encode();
    partial_auth.write_all(&fake_auth_hdr).unwrap();
    silent_peers.push(partial_auth);

    // Give accept loop a brief moment to accept the 3 silent peers into pre-auth workers.
    std::thread::sleep(Duration::from_millis(25));

    // Legitimate host MUST authenticate and complete an RPC immediately without waiting
    // for any silent peer's deadline (well under preauth_timeout).
    let t_legit = Instant::now();
    let sock = TcpStream::connect(addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    sock.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
    let mut ch = AuthenticatedChannel::connect_initiator(
        sock,
        secret_raw,
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        "host_main",
        "test_isl",
        FrameBounds::new(8192, 4, 4096, 16, 64).unwrap(),
    )
    .expect("legitimate host must authenticate despite open silent peers");

    let rsp = agent_rpc_call(
        &mut ch,
        &AgentControlReq::HasSlice {
            slice_sha256: "00".repeat(32),
            expected_bytes: 16,
        },
    )
    .expect("RPC on legitimate host must succeed");
    assert_eq!(rsp, AgentControlRsp::SliceStatus { cached: false });
    let legit_elapsed = t_legit.elapsed();
    assert!(
        legit_elapsed < Duration::from_secs(1),
        "legitimate host was blocked for {legit_elapsed:?}"
    );

    // All silent/stalled unauthenticated peers MUST be closed promptly after preauth_timeout.
    let t_close = Instant::now();
    let mut buf = [0u8; 8];
    for (idx, peer) in silent_peers.iter_mut().enumerate() {
        match peer.read(&mut buf) {
            Ok(0) => {}
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::ConnectionReset
                        | ErrorKind::ConnectionAborted
                        | ErrorKind::BrokenPipe
                ) => {}
            other => panic!("silent peer {idx} was not closed after pre-auth timeout: {other:?}"),
        }
    }
    assert!(
        t_close.elapsed() < Duration::from_secs(2),
        "silent peers took too long to close: {:?}",
        t_close.elapsed()
    );

    // Verify server shuts down cleanly without hanging.
    drop(ch);
    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap().unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn concurrent_authenticated_session_is_rejected_immediately_and_recovers_after_release() {
    let root = std::env::temp_dir().join(format!(
        "accord_agent_busy_reject_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let slices_dir = root.join("slices");
    fs::create_dir_all(&slices_dir).unwrap();
    let secret_path = root.join("cluster.key");
    let secret_raw = b"busy-reject-test-secret-32-bytes";
    crate::secrets::write_test_secret_file(&secret_path, secret_raw);

    let srv = Arc::new(
        ManagedAgentServer::bind(ManagedAgentArgs {
            island: Some("test_isl".to_string()),
            bind: "127.0.0.1:0".parse().unwrap(),
            engine_bin: None,
            cache_dir: Some(slices_dir),
            secret_file: Some(secret_path),
            secret_env: None,
            secret_stdin: false,
            join: None,
            join_code: None,
            join_code_stdin: false,
        })
        .unwrap(),
    );
    let addr = srv.local_addr();
    let stop = srv.shutdown_flag();
    let srv_bg = Arc::clone(&srv);
    let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown());

    let connect_host = || -> AuthenticatedChannel<TcpStream> {
        let sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        sock.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
        AuthenticatedChannel::connect_initiator(
            sock,
            secret_raw,
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Stage,
            "host_main",
            "test_isl",
            FrameBounds::new(8192, 4, 4096, 16, 64).unwrap(),
        )
        .unwrap()
    };

    // 1. First authenticated host acquires active_session and executes an RPC.
    let mut ch1 = connect_host();
    assert_eq!(
        agent_rpc_call(
            &mut ch1,
            &AgentControlReq::HasSlice {
                slice_sha256: "11".repeat(32),
                expected_bytes: 16,
            }
        )
        .unwrap(),
        AgentControlRsp::SliceStatus { cached: false }
    );

    // 2. While ch1 is open, a second authenticated host MUST be rejected promptly with busy.
    let t_busy = Instant::now();
    let mut ch2 = connect_host();
    let busy_err = agent_rpc_call(
        &mut ch2,
        &AgentControlReq::HasSlice {
            slice_sha256: "22".repeat(32),
            expected_bytes: 16,
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        t_busy.elapsed() < Duration::from_secs(2),
        "second host blocked too long: {:?}",
        t_busy.elapsed()
    );
    assert!(
        busy_err.contains("agent busy"),
        "expected agent busy error, got: {busy_err}"
    );
    drop(ch2);

    // 3. Close ch1 cleanly via Shutdown; a subsequent host MUST connect and succeed normally.
    let shut = ShutdownReq {
        hdr: OpHeader::control(0, 0, 0, 0, 0),
    }
    .encode()
    .unwrap();
    ch1.send_frame(WireOp::Shutdown, 0, &shut).unwrap();
    let _ = ch1.recv_frame().unwrap();
    drop(ch1);

    // Give the closed session thread a brief moment to drop its active_session guard.
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut recovered = false;
    while Instant::now() < deadline {
        let mut ch3 = connect_host();
        if let Ok(AgentControlRsp::SliceStatus { cached: false }) = agent_rpc_call(
            &mut ch3,
            &AgentControlReq::HasSlice {
                slice_sha256: "33".repeat(32),
                expected_bytes: 16,
            },
        ) {
            recovered = true;
            drop(ch3);
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(recovered, "subsequent host should succeed after first session closes");

    stop.store(true, Ordering::Relaxed);
    handle.join().unwrap().unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn multihost_daemon_authenticates_all_hosts_enforces_cross_host_busy_and_revoke_isolation() {
    let _env_guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let root = std::env::temp_dir().join(format!(
        "accord_agent_multihost_e2e_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let cache_home = root.join("cache_home");
    let cache_work = root.join("cache_work");
    fs::create_dir_all(&cache_home).unwrap();
    fs::create_dir_all(&cache_work).unwrap();

    let prev_home = std::env::var_os("ACCORD_HOME");
    // SAFETY: serialized by ACCORD_HOME_LOCK.
    unsafe { std::env::set_var("ACCORD_HOME", &root) };

    let sec_home = [0x11u8; 32];
    let sec_work = [0x22u8; 32];
    let mut st = AgentState::from_host_entry(AgentHostEntry {
        host_id: "host_home".into(),
        island_id: "worker_1".into(),
        secret_hex: hex_encode_32(&sec_home),
        cache_dir: cache_home.to_string_lossy().into_owned(),
    });
    st.upsert_host(AgentHostEntry {
        host_id: "host_work".into(),
        island_id: "worker_1".into(),
        secret_hex: hex_encode_32(&sec_work),
        cache_dir: cache_work.to_string_lossy().into_owned(),
    });
    st.save().unwrap();

    let srv = Arc::new(
        ManagedAgentServer::bind(ManagedAgentArgs {
            island: None,
            bind: "127.0.0.1:0".parse().unwrap(),
            engine_bin: None,
            cache_dir: None,
            secret_file: None,
            secret_env: None,
            secret_stdin: false,
            join: None,
            join_code: None,
            join_code_stdin: false,
        })
        .unwrap(),
    );
    assert_eq!(srv.paired_host_names(), vec!["host_home", "host_work"]);
    let addr = srv.local_addr();
    let srv_bg = Arc::clone(&srv);
    let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown());

    let connect_with =
        |host_id: &str, sec: &[u8; 32]| -> anyhow::Result<AuthenticatedChannel<TcpStream>> {
            let sock = TcpStream::connect(addr)?;
            sock.set_read_timeout(Some(Duration::from_secs(15)))?;
            sock.set_write_timeout(Some(Duration::from_secs(15)))?;
            AuthenticatedChannel::connect_initiator(
                sock,
                sec,
                accord_wire::EdgeKind::HostToWorker,
                accord_wire::StageRole::Host,
                accord_wire::StageRole::Stage,
                host_id,
                "worker_1",
                accord_wire::FrameBounds::new(8192, 4, 4096, 16, 64)?,
            )
        };

    // 1. Both "host_home" and "host_work" authenticate on the SAME standby daemon & get Probe.
    let mut ch_home = connect_with("host_home", &sec_home).expect("host_home auth");
    match agent_rpc_call(&mut ch_home, &AgentControlReq::Probe).unwrap() {
        AgentControlRsp::Probe {
            island_id,
            protocol_version,
            accord_version,
            worker_busy,
            active_group,
            ..
        } => {
            assert_eq!(island_id, "worker_1");
            assert_eq!(protocol_version.as_deref(), Some("0.6.0"));
            assert_eq!(accord_version.as_deref(), Some(env!("CARGO_PKG_VERSION")));
            assert!(!worker_busy);
            assert_eq!(active_group, None);
        }
        other => panic!("unexpected Probe reply: {other:?}"),
    }

    // Probe from "host_work" succeeds even while ch_home is open.
    let mut ch_work = connect_with("host_work", &sec_work).expect("host_work auth");
    assert!(matches!(
        agent_rpc_call(&mut ch_work, &AgentControlReq::Probe).unwrap(),
        AgentControlRsp::Probe { .. }
    ));

    // 1b. While "host_home" holds a live worker, "host_work" calling HasSlice or StopWorker
    //     MUST receive clear `BUSY` naming host 'host_home'!
    assert_eq!(
        agent_rpc_call(
            &mut ch_home,
            &AgentControlReq::HasSlice {
                slice_sha256: "11".repeat(32),
                expected_bytes: 16,
            }
        )
        .unwrap(),
        AgentControlRsp::SliceStatus { cached: false }
    );
    {
        #[cfg(windows)]
        let dummy_spec = {
            let comspec = std::env::var("COMSPEC")
                .unwrap_or_else(|_| r"C:\Windows\System32\cmd.exe".into());
            accord_engine::ChildSpawnSpec::new(
                comspec,
                vec!["/c".into(), "for /L %i in (1,1,50000000) do @rem".into()],
            )
        };
        #[cfg(unix)]
        let dummy_spec = accord_engine::ChildSpawnSpec::new("sleep", vec!["60".into()]);
        let dummy_child = accord_engine::SupervisedProcess::spawn(&dummy_spec).unwrap();
        let dummy_handoff = crate::agent_cmd::HandoffSecretFile::create(
            &crate::secrets::SecretString::new("busy-test-edge-secret".into()).unwrap(),
        )
        .unwrap();
        *srv.worker_slot.lock().unwrap() = Some(SupervisedWorkerSlot::subprocess(
            dummy_child,
            "host_home".into(),
            99,
            dummy_handoff,
        ));
    }
    let cross_has_slice_err = agent_rpc_call(
        &mut ch_work,
        &AgentControlReq::HasSlice {
            slice_sha256: "22".repeat(32),
            expected_bytes: 16,
        },
    )
    .unwrap_err()
    .to_string();
    assert!(
        cross_has_slice_err.contains("BUSY") && cross_has_slice_err.contains("host_home"),
        "expected cross-host BUSY error naming 'host_home', got: {cross_has_slice_err}"
    );
    let cross_stop_err = agent_rpc_call(&mut ch_work, &AgentControlReq::StopWorker)
        .unwrap_err()
        .to_string();
    assert!(
        cross_stop_err.contains("BUSY") && cross_stop_err.contains("host_home"),
        "expected cross-host StopWorker BUSY error, got: {cross_stop_err}"
    );
    // Cross-host ShutdownAgent MUST also fail with BUSY and leave host_home's worker & daemon alive!
    let cross_shut_err = agent_rpc_call(&mut ch_work, &AgentControlReq::ShutdownAgent)
        .unwrap_err()
        .to_string();
    assert!(
        cross_shut_err.contains("BUSY") && cross_shut_err.contains("host_home"),
        "expected cross-host ShutdownAgent BUSY error, got: {cross_shut_err}"
    );
    assert!(
        !srv.shutdown_flag().load(Ordering::Relaxed),
        "cross-host ShutdownAgent must not shut down daemon while another host is active"
    );
    // Cross-host GetLogs and GetTelemetry MUST also be rejected with BUSY while host_home owns the worker.
    srv.rpc_state().push_agent_log("host_home active log line");
    let logs_req = accord_wire::AgentLogsReq {
        role: accord_wire::AgentLogRole::All,
        tail_lines: 10,
        since_seq: None,
    };
    let tel_req = accord_wire::AgentTelemetryReq {
        include_clocks: false,
        include_ring_samples: false,
    };
    let cross_logs_err = agent_rpc_call(&mut ch_work, &AgentControlReq::GetLogs(logs_req.clone()))
        .unwrap_err()
        .to_string();
    assert!(
        cross_logs_err.contains("BUSY") && cross_logs_err.contains("host_home"),
        "expected cross-host GetLogs BUSY error naming 'host_home', got: {cross_logs_err}"
    );
    let cross_tel_err =
        agent_rpc_call(&mut ch_work, &AgentControlReq::GetTelemetry(tel_req.clone()))
            .unwrap_err()
            .to_string();
    assert!(
        cross_tel_err.contains("BUSY") && cross_tel_err.contains("host_home"),
        "expected cross-host GetTelemetry BUSY error naming 'host_home', got: {cross_tel_err}"
    );
    // Owner host_home can still read logs and telemetry while holding its worker.
    assert!(matches!(
        agent_rpc_call(&mut ch_home, &AgentControlReq::GetLogs(logs_req.clone())).unwrap(),
        AgentControlRsp::Logs(_)
    ));
    assert!(matches!(
        agent_rpc_call(&mut ch_home, &AgentControlReq::GetTelemetry(tel_req.clone())).unwrap(),
        AgentControlRsp::Telemetry(_)
    ));
    // Stop "host_home"'s dummy worker via StopWorker before continuing.
    assert_eq!(
        agent_rpc_call(&mut ch_home, &AgentControlReq::StopWorker).unwrap(),
        AgentControlRsp::WorkerStopped
    );
    // Once idle, host_work can query GetLogs and GetTelemetry normally.
    assert!(matches!(
        agent_rpc_call(&mut ch_work, &AgentControlReq::GetLogs(logs_req)).unwrap(),
        AgentControlRsp::Logs(_)
    ));
    assert!(matches!(
        agent_rpc_call(&mut ch_work, &AgentControlReq::GetTelemetry(tel_req)).unwrap(),
        AgentControlRsp::Telemetry(_)
    ));

    // 1c. Local `accord link out host_work` while daemon is live & host_work owns a worker_slot:
    //     immediately revokes host_work auth and clears host_work's worker_slot so host_home is never wedged!
    {
        #[cfg(windows)]
        let dummy_spec = {
            let comspec = std::env::var("COMSPEC")
                .unwrap_or_else(|_| r"C:\Windows\System32\cmd.exe".into());
            accord_engine::ChildSpawnSpec::new(
                comspec,
                vec!["/c".into(), "for /L %i in (1,1,50000000) do @rem".into()],
            )
        };
        #[cfg(unix)]
        let dummy_spec = accord_engine::ChildSpawnSpec::new("sleep", vec!["60".into()]);
        let dummy_child = accord_engine::SupervisedProcess::spawn(&dummy_spec).unwrap();
        let dummy_handoff = crate::agent_cmd::HandoffSecretFile::create(
            &crate::secrets::SecretString::new("revoked-host-edge-secret".into()).unwrap(),
        )
        .unwrap();
        *srv.worker_slot.lock().unwrap() = Some(SupervisedWorkerSlot::subprocess(
            dummy_child,
            "host_work".into(),
            100,
            dummy_handoff,
        ));
    }
    drop(ch_work);
    crate::link_manage::run_link_out(crate::link_manage::LinkOutArgs {
        island: Some("host_work".into()),
        group: None,
        all: false,
        timeout_ms: 500,
        json: true,
    })
    .unwrap();

    // host_work is rejected immediately on the live daemon (no restart needed).
    assert!(
        connect_with("host_work", &sec_work).is_err(),
        "host removed via local `link out` must be rejected immediately by live daemon"
    );
    // host_home still authenticates and is NOT wedged with BUSY from host_work's old slot!
    let mut ch_home_recheck = connect_with("host_home", &sec_home)
        .expect("remaining host_home must still authenticate after host_work left");
    match agent_rpc_call(&mut ch_home_recheck, &AgentControlReq::Probe).unwrap() {
        AgentControlRsp::Probe {
            worker_busy,
            active_group,
            ..
        } => {
            assert!(!worker_busy, "revoked host_work worker_slot must be stopped & cleared");
            assert_eq!(active_group, None);
        }
        other => panic!("unexpected Probe reply: {other:?}"),
    }
    drop(ch_home_recheck);

    // Re-pair host_work on disk and sync to exercise RevokeLink wire isolation as well.
    {
        let mut st_re = AgentState::load().unwrap().unwrap();
        st_re.upsert_host(AgentHostEntry {
            host_id: "host_work".into(),
            island_id: "worker_1".into(),
            secret_hex: hex_encode_32(&sec_work),
            cache_dir: cache_work.to_string_lossy().into_owned(),
        });
        st_re.save().unwrap();
    }
    let mut ch_work = connect_with("host_work", &sec_work).expect("re-paired host_work auth");

    // 2. Cross-host RevokeLink MUST be rejected ("host_work" cannot revoke "host_home"!).
    let cross_revoke = agent_rpc_call(
        &mut ch_work,
        &AgentControlReq::RevokeLink {
            group: Some("host_home".into()),
        },
    );
    assert!(cross_revoke.is_err(), "cross-host revoke must fail");
    assert!(
        AgentState::load()
            .unwrap()
            .unwrap()
            .hosts
            .contains_key("host_home")
    );

    // 3. Same-host RevokeLink removes ONLY "host_work"; "host_work" can no longer auth, "host_home" stays alive.
    let ok_revoke = agent_rpc_call(
        &mut ch_work,
        &AgentControlReq::RevokeLink { group: None },
    )
    .unwrap();
    assert_eq!(ok_revoke, AgentControlRsp::LinkRevoked);
    drop(ch_work);

    let after_revoke = AgentState::load().unwrap().expect("host_home remains");
    assert!(after_revoke.hosts.contains_key("host_home"));
    assert!(!after_revoke.hosts.contains_key("host_work"));
    assert!(
        connect_with("host_work", &sec_work).is_err(),
        "revoked host must fail auth"
    );

    // 4. ShutdownAgent cleanly stops the standby daemon without external shutdown flag!
    let shut_rsp = agent_rpc_call(&mut ch_home, &AgentControlReq::ShutdownAgent).unwrap();
    assert_eq!(shut_rsp, AgentControlRsp::AgentShuttingDown);
    drop(ch_home);

    handle.join().unwrap().unwrap();

    match prev_home {
        Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
        None => unsafe { std::env::remove_var("ACCORD_HOME") },
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn with_stage_port_accepts_distinct_port_and_rejects_zero_or_bind_collision() {
    let root = std::env::temp_dir().join(format!(
        "accord_agent_stage_port_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let slices_dir = root.join("slices");
    fs::create_dir_all(&slices_dir).unwrap();
    let secret_path = root.join("cluster.key");
    crate::secrets::write_test_secret_file(&secret_path, b"stage-port-test-secret-32-bytes!");

    let make_args = || ManagedAgentArgs {
        island: Some("test_isl".to_string()),
        bind: "127.0.0.1:0".parse().unwrap(),
        engine_bin: None,
        cache_dir: Some(slices_dir.clone()),
        secret_file: Some(secret_path.clone()),
        secret_env: None,
        secret_stdin: false,
        join: None,
        join_code: None,
        join_code_stdin: false,
    };

    let srv_zero = ManagedAgentServer::bind(make_args()).unwrap();
    assert!(srv_zero.with_stage_port(Some(0)).is_err());

    let srv_collide = ManagedAgentServer::bind(make_args()).unwrap();
    let bound_port = srv_collide.local_addr().port();
    assert!(srv_collide.with_stage_port(Some(bound_port)).is_err());

    let srv_ok = ManagedAgentServer::bind(make_args()).unwrap();
    let distinct_port = if srv_ok.local_addr().port() == 30561 {
        30562
    } else {
        30561
    };
    assert!(srv_ok.with_stage_port(Some(distinct_port)).is_ok());

    let srv_ep_zero = ManagedAgentServer::bind(make_args()).unwrap();
    assert!(srv_ep_zero.with_expert_port(Some(0)).is_err());

    let srv_ep_collide = ManagedAgentServer::bind(make_args()).unwrap();
    let ep_bound = srv_ep_collide.local_addr().port();
    assert!(srv_ep_collide.with_expert_port(Some(ep_bound)).is_err());

    let srv_ep_ok = ManagedAgentServer::bind(make_args()).unwrap();
    let ep_distinct = if srv_ep_ok.local_addr().port() == 30562 {
        30563
    } else {
        30562
    };
    assert!(srv_ep_ok.with_expert_port(Some(ep_distinct)).is_ok());

    let srv_same_1 = ManagedAgentServer::bind(make_args()).unwrap();
    let shared_port = if srv_same_1.local_addr().port() == 30564 {
        30565
    } else {
        30564
    };
    let srv_same_1 = srv_same_1.with_stage_port(Some(shared_port)).unwrap();
    assert!(srv_same_1.with_expert_port(Some(shared_port)).is_err());

    let srv_same_2 = ManagedAgentServer::bind(make_args()).unwrap();
    let shared_port_2 = if srv_same_2.local_addr().port() == 30566 {
        30567
    } else {
        30566
    };
    let srv_same_2 = srv_same_2.with_expert_port(Some(shared_port_2)).unwrap();
    assert!(srv_same_2.with_stage_port(Some(shared_port_2)).is_err());

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn loopback_agent_daemon_handles_get_logs_and_get_telemetry_idle_and_active() {
    use crate::agent_rpc::{SupervisedWorkerRole, SupervisedWorkerSlot};
    use crate::inprocess_worker::InProcessWorkerHandle;
    use accord_wire::{AgentLogRole, AgentLogsReq, AgentTelemetryReq};
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8};

    let root = std::env::temp_dir().join(format!(
        "accord_agent_daemon_logs_tel_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let slices_dir = root.join("slices");
    fs::create_dir_all(&slices_dir).unwrap();
    let secret_path = root.join("cluster.key");
    let secret_raw = b"logs-telemetry-test-secret-32byt";
    crate::secrets::write_test_secret_file(&secret_path, secret_raw);

    let srv = Arc::new(
        ManagedAgentServer::bind(ManagedAgentArgs {
            island: Some("obs_isl".to_string()),
            bind: "127.0.0.1:0".parse().unwrap(),
            engine_bin: None,
            cache_dir: Some(slices_dir),
            secret_file: Some(secret_path),
            secret_env: None,
            secret_stdin: false,
            join: None,
            join_code: None,
            join_code_stdin: false,
        })
        .unwrap(),
    );
    let addr = srv.local_addr();
    let stop = srv.shutdown_flag();
    let srv_bg = Arc::clone(&srv);
    let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown());

    let connect = || {
        let sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        sock.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
        AuthenticatedChannel::connect_initiator(
            sock,
            secret_raw,
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Stage,
            "host_main",
            "obs_isl",
            FrameBounds::new(8192, 4, 4096, 16, 64).unwrap(),
        )
        .unwrap()
    };

    // Seed mixed-role logs plus a perf summary line via rpc_state.
    srv.rpc_state().push_agent_log("daemon ready");
    srv.rpc_state()
        .push_worker_line(AgentLogRole::Stage, "stage.stderr", "stage init ok");
    srv.rpc_state().push_worker_line(
        AgentLogRole::Expert,
        "expert.stderr",
        "[SELFTEST-PERF] Decode-1T T= 1 P= 8 uniqE= 8 it=10 | total=910.0/950.0 us | eff_bw=48.50 GB/s",
    );

    let mut ch1 = connect();

    // 1. Role filtering + monotonic next_seq + since_seq follow + truncation over authenticated TCP.
    let AgentControlRsp::Logs(all_logs) = agent_rpc_call(
        &mut ch1,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::All,
            tail_lines: 100,
            since_seq: None,
        }),
    )
    .unwrap() else {
        panic!("expected AgentControlRsp::Logs");
    };
    assert_eq!(all_logs.lines.len(), 3);
    assert!(!all_logs.truncated);
    assert_eq!(all_logs.next_seq, 4);

    let AgentControlRsp::Logs(stage_logs) = agent_rpc_call(
        &mut ch1,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::Stage,
            tail_lines: 100,
            since_seq: None,
        }),
    )
    .unwrap() else {
        panic!("expected stage Logs");
    };
    assert_eq!(stage_logs.lines.len(), 1);
    assert_eq!(stage_logs.lines[0].text, "stage init ok");

    let AgentControlRsp::Logs(expert_logs) = agent_rpc_call(
        &mut ch1,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::Expert,
            tail_lines: 100,
            since_seq: None,
        }),
    )
    .unwrap() else {
        panic!("expected expert Logs");
    };
    assert_eq!(expert_logs.lines.len(), 1);
    assert!(expert_logs.lines[0].text.contains("[SELFTEST-PERF]"));

    // Caught-up since_seq poll returns 0 lines.
    let AgentControlRsp::Logs(caught_up) = agent_rpc_call(
        &mut ch1,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::All,
            tail_lines: 100,
            since_seq: Some(all_logs.next_seq),
        }),
    )
    .unwrap() else {
        panic!("expected caught-up Logs");
    };
    assert!(caught_up.lines.is_empty());
    assert!(!caught_up.truncated);
    assert_eq!(caught_up.next_seq, all_logs.next_seq);

    // Push 2 new lines and verify incremental follow returns strictly the 2 new lines.
    srv.rpc_state()
        .push_worker_line(AgentLogRole::Stage, "stage.stderr", "step-1");
    srv.rpc_state()
        .push_worker_line(AgentLogRole::Stage, "stage.stderr", "step-2");
    let AgentControlRsp::Logs(delta) = agent_rpc_call(
        &mut ch1,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::All,
            tail_lines: 100,
            since_seq: Some(all_logs.next_seq),
        }),
    )
    .unwrap() else {
        panic!("expected delta Logs");
    };
    assert_eq!(delta.lines.len(), 2);
    assert_eq!(delta.lines[0].text, "step-1");
    assert_eq!(delta.lines[1].text, "step-2");
    assert!(!delta.truncated);

    // Tail limit smaller than available lines flags truncated = true.
    let AgentControlRsp::Logs(trimmed) = agent_rpc_call(
        &mut ch1,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::All,
            tail_lines: 1,
            since_seq: None,
        }),
    )
    .unwrap() else {
        panic!("expected trimmed Logs");
    };
    assert_eq!(trimmed.lines.len(), 1);
    assert_eq!(trimmed.lines[0].text, "step-2");
    assert!(trimmed.truncated);

    // 2. Idle GetTelemetry returns OS memory + cached perf summary and worker_rss_bytes = None.
    let AgentControlRsp::Telemetry(idle_tel) = agent_rpc_call(
        &mut ch1,
        &AgentControlReq::GetTelemetry(AgentTelemetryReq {
            include_clocks: true,
            include_ring_samples: false,
        }),
    )
    .unwrap() else {
        panic!("expected idle Telemetry");
    };
    assert!(!idle_tel.os.is_empty());
    assert!(idle_tel.mem_total_bytes.is_some_and(|v| v > 0));
    assert!(idle_tel.mem_avail_bytes.is_some());
    assert!(idle_tel.worker_rss_bytes.is_none());
    assert!(idle_tel.ring_samples.is_none());
    let perf = idle_tel
        .last_perf_summary
        .as_ref()
        .expect("perf summary should surface in telemetry");
    assert_eq!(perf.label, "selftest-perf:Decode-1T");
    assert_eq!(perf.eff_bw_gbs, Some(48.5));
    assert_eq!(perf.median_us, Some(910.0));

    // 3. While a worker is active (and ch1 holds the session lease via BeginSliceUpload), a second
    //    concurrent connection ch2 can STILL query GetLogs and GetTelemetry without BUSY!
    let dummy_sha = hex_encode_32(&sha256(b"lease-holder"));
    assert_eq!(
        agent_rpc_call(
            &mut ch1,
            &AgentControlReq::BeginSliceUpload {
                slice_sha256: dummy_sha,
                expected_bytes: 12,
            }
        )
        .unwrap(),
        AgentControlRsp::UploadAck
    );
    let stop_flag = Arc::new(AtomicU8::new(0));
    let exited = Arc::new(AtomicBool::new(false));
    let exit_code = Arc::new(AtomicI32::new(0));
    let stop_bg = Arc::clone(&stop_flag);
    let exited_bg = Arc::clone(&exited);
    let join = std::thread::spawn(move || {
        while stop_bg.load(Ordering::Acquire) == 0 {
            std::thread::sleep(Duration::from_millis(5));
        }
        exited_bg.store(true, Ordering::Release);
    });
    let active_handle = InProcessWorkerHandle {
        stop_flag,
        exited,
        exit_code,
        last_error: Arc::new(Mutex::new(None)),
        join: Some(join),
    };
    *srv.worker_slot.lock().unwrap() = Some(
        SupervisedWorkerSlot::in_process(active_handle, "host_main".into(), 99)
            .with_worker_role(SupervisedWorkerRole::Expert),
    );

    let mut ch2 = connect();
    let AgentControlRsp::Telemetry(active_tel) = agent_rpc_call(
        &mut ch2,
        &AgentControlReq::GetTelemetry(AgentTelemetryReq {
            include_clocks: false,
            include_ring_samples: false,
        }),
    )
    .unwrap() else {
        panic!("expected active Telemetry from concurrent session");
    };
    assert!(active_tel.cpu_freq_mhz.is_none());
    assert!(
        active_tel.worker_rss_bytes.is_some_and(|v| v > 0),
        "active worker RSS must be reported: {active_tel:?}"
    );
    let AgentControlRsp::Logs(concurrent_logs) = agent_rpc_call(
        &mut ch2,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::Agent,
            tail_lines: 20,
            since_seq: None,
        }),
    )
    .unwrap() else {
        panic!("expected concurrent agent Logs");
    };
    assert!(
        concurrent_logs
            .lines
            .iter()
            .any(|l| l.text.contains("daemon ready"))
    );

    // 4. StopWorker logs lifecycle event and clears active worker RSS.
    assert_eq!(
        agent_rpc_call(&mut ch1, &AgentControlReq::StopWorker).unwrap(),
        AgentControlRsp::WorkerStopped
    );
    let AgentControlRsp::Logs(after_stop_logs) = agent_rpc_call(
        &mut ch2,
        &AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::Agent,
            tail_lines: 20,
            since_seq: None,
        }),
    )
    .unwrap() else {
        panic!("expected post-stop agent Logs");
    };
    assert!(
        after_stop_logs
            .lines
            .iter()
            .any(|l| l.text.contains("stopped expert worker"))
    );

    drop(ch2);
    drop(ch1);
    stop.store(true, Ordering::SeqCst);
    srv.request_shutdown();
    handle.join().unwrap().unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn authenticated_connection_limit_rejects_excess_and_recovers_on_drop() {
    let root = std::env::temp_dir().join(format!(
        "accord_agent_auth_limit_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    let slices_dir = root.join("slices");
    fs::create_dir_all(&slices_dir).unwrap();
    let secret_path = root.join("cluster.key");
    let secret_raw = b"auth-limit-test-secret-32-bytes!";
    crate::secrets::write_test_secret_file(&secret_path, secret_raw);

    let srv = Arc::new(
        ManagedAgentServer::bind(ManagedAgentArgs {
            island: Some("cap_isl".to_string()),
            bind: "127.0.0.1:0".parse().unwrap(),
            engine_bin: None,
            cache_dir: Some(slices_dir),
            secret_file: Some(secret_path),
            secret_env: None,
            secret_stdin: false,
            join: None,
            join_code: None,
            join_code_stdin: false,
        })
        .unwrap()
        .with_auth_conn_limit(2),
    );
    let addr = srv.local_addr();
    let srv_bg = Arc::clone(&srv);
    let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown());

    let try_connect = || -> anyhow::Result<AuthenticatedChannel<TcpStream>> {
        let sock = TcpStream::connect(addr)?;
        sock.set_read_timeout(Some(Duration::from_secs(15)))?;
        sock.set_write_timeout(Some(Duration::from_secs(15)))?;
        AuthenticatedChannel::connect_initiator(
            sock,
            secret_raw,
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Stage,
            "host_main",
            "cap_isl",
            FrameBounds::new(8192, 4, 4096, 16, 64).unwrap(),
        )
    };
    let connect = || try_connect().unwrap();

    // 1. Two concurrent authenticated sessions succeed up to max_auth_conns = 2.
    let mut ch1 = connect();
    assert!(matches!(
        agent_rpc_call(&mut ch1, &AgentControlReq::Probe).unwrap(),
        AgentControlRsp::Probe { .. }
    ));
    let mut ch2 = connect();
    assert!(matches!(
        agent_rpc_call(&mut ch2, &AgentControlReq::Probe).unwrap(),
        AgentControlRsp::Probe { .. }
    ));

    // 2. A third concurrent authenticated session is rejected immediately with busy ErrorRsp.
    let mut ch3 = connect();
    let (hdr, pay) = ch3
        .recv_frame()
        .expect("recv busy frame")
        .expect("expected busy ErrorRsp on 3rd auth conn");
    assert_eq!(hdr.op, WireOp::ErrorRsp);
    let err = accord_wire::ErrorRspPayload::decode(pay).unwrap();
    assert!(
        err.message.contains("agent busy"),
        "expected agent busy rejection on 3rd auth conn, got: {}",
        err.message
    );
    drop(ch3);

    // 3. Closing ch1 releases its RAII permit so a new authenticated connection succeeds.
    drop(ch1);
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut recovered = false;
    while Instant::now() < deadline {
        if let Ok(mut ch4) = try_connect()
            && let Ok(AgentControlRsp::Probe { .. }) =
                agent_rpc_call(&mut ch4, &AgentControlReq::Probe)
        {
            recovered = true;
            drop(ch4);
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(recovered, "auth conn permit must be released on disconnect");

    drop(ch2);
    srv.request_shutdown();
    handle.join().unwrap().unwrap();
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn standby_agent_rejects_legacy_inbound_pair_init() {
    use accord_wire::{
        PairInitPayload, generate_nonce_32, recv_unauth_pair_frame, send_unauth_pair_frame,
    };

    let _env_guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let root = std::env::temp_dir().join(format!(
        "accord_agent_no_legacy_pair_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    let prev_home = std::env::var_os("ACCORD_HOME");
    // SAFETY: serialized by ACCORD_HOME_LOCK.
    unsafe { std::env::set_var("ACCORD_HOME", &root) };

    let srv = Arc::new(
        ManagedAgentServer::bind(ManagedAgentArgs {
            island: None,
            bind: "127.0.0.1:0".parse().unwrap(),
            engine_bin: None,
            cache_dir: Some(root.join("slices")),
            secret_file: None,
            secret_env: None,
            secret_stdin: false,
            join: None,
            join_code: None,
            join_code_stdin: false,
        })
        .unwrap(),
    );
    let addr = srv.local_addr();
    let srv_bg = Arc::clone(&srv);
    let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown());

    let mut sock = TcpStream::connect(addr).unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    sock.set_write_timeout(Some(Duration::from_secs(3))).unwrap();
    let init = PairInitPayload::build(
        "ABCD-EFGH",
        "host_main",
        Some("worker_1".into()),
        None,
        None,
        generate_nonce_32().unwrap(),
    );
    send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init.encode().unwrap()).unwrap();
    match recv_unauth_pair_frame(&mut sock, false) {
        Ok(None) | Err(_) => {}
        Ok(Some((op, _))) => panic!("standby agent must drop legacy PairInit without replying, got {op:?}"),
    }

    srv.request_shutdown();
    handle.join().unwrap().unwrap();
    match prev_home {
        Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
        None => unsafe { std::env::remove_var("ACCORD_HOME") },
    }
    let _ = fs::remove_dir_all(&root);
}
