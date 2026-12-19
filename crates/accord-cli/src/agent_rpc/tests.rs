//! Unit tests for Island Agent RPC dispatch, sidecar cache checks, and worker supervision.
//!
//! Role: verifies sidecar hit/tamper invalidation, trace-log paths, readiness `Ping` echo checks,
//! `StartWorker` validation preservation, stale slice reclamation, and cross-host `BUSY` locking.

use super::supervision::slice_sidecar_path;
use super::*;
use std::path::PathBuf;
use crate::agent_cmd::HandoffSecretFile;
use crate::secrets::SecretString;
use accord_engine::{ChildSpawnSpec, SupervisedProcess};
use accord_wire::{AuthenticatedChannel, FrameBounds, StageRole, WireOp, sha256};
use std::net::{SocketAddr, TcpListener};

fn make_tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "accord_agent_rpc_{tag}_{}_{}",
        std::process::id(),
        UPLOAD_NONCE.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn has_slice_option_b_sidecar_fast_hit_atomic_write_and_tamper_invalidation() {
    let dir = make_tmp_dir("sidecar_optb");
    let payload = b"cached-stage-slice-payload-bytes-for-option-b-test";
    let digest = sha256(payload);
    let hex = hex_encode_32(&digest);
    let gguf_path = dir.join(format!("{hex}.gguf"));
    fs::write(&gguf_path, payload).unwrap();

    // 1. Legacy slice without sidecar: verifies streaming SHA-256 and atomically backfills sidecar.
    assert!(check_slice_cached_fast(&dir, &hex, &digest, payload.len() as u64));
    let sidecar = slice_sidecar_path(&dir, &hex);
    assert!(sidecar.is_file(), "sidecar must be created atomically on backfill");
    let (orig_len, orig_mtime) = file_stamp(&gguf_path).unwrap();
    assert_eq!(orig_len, payload.len() as u64);

    // 2. Fast sidecar hit when (len, mtime) matches.
    assert!(check_slice_cached_fast(&dir, &hex, &digest, orig_len));

    // 3. Atomic overwrite of sidecar succeeds on Windows & Unix without leaving `.sidecar.*` temp files.
    write_slice_sidecar_atomic(&dir, &hex, orig_len, orig_mtime).unwrap();
    assert!(check_slice_cached_fast(&dir, &hex, &digest, orig_len));
    let leftover_temps = fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(".sidecar."))
        .count();
    assert_eq!(leftover_temps, 0);

    // 4. Stale sidecar + tampered file content -> falls back to SHA-256, rejects, and removes sidecar!
    let mut tampered = payload.to_vec();
    tampered[0] ^= 0xFF;
    // Overwrite with stale mtime in sidecar so fast path cannot match.
    write_slice_sidecar_atomic(&dir, &hex, orig_len, orig_mtime.saturating_sub(1)).unwrap();
    fs::write(&gguf_path, &tampered).unwrap();
    assert!(!check_slice_cached_fast(&dir, &hex, &digest, orig_len));
    assert!(!sidecar.exists(), "invalidated sidecar must be removed");

    // 5. Wrong expected_bytes returns false immediately.
    assert!(!check_slice_cached_fast(&dir, &hex, &digest, orig_len + 1));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn worker_args_ext_emits_resource_box_and_per_stage_trace_log_paths() {
    let addr: SocketAddr = "127.0.0.1:30552".parse().unwrap();
    let log_path = Path::new("logs/xray.log");
    assert_eq!(stage_trace_log_path(log_path, 0, 1), PathBuf::from("logs/xray.log"));
    assert_eq!(stage_trace_log_path(log_path, 0, 2), PathBuf::from("logs/xray.s0.log"));
    assert_eq!(stage_trace_log_path(log_path, 1, 2), PathBuf::from("logs/xray.s1.log"));
    assert_eq!(
        stage_trace_log_path(Path::new("xray"), 2, 3),
        PathBuf::from("xray.s2")
    );

    let rb = accord_wire::ResourceBox {
        vram_reserve_mib: Some(1024),
        ram_budget_bytes: Some(10 * 1024 * 1024 * 1024),
        cpu_cores: Some("0-17".into()),
        max_chunk: Some(1024),
        max_window: Some(8),
        ..Default::default()
    };
    let raw_args = vec![
        "--adapt-every".to_string(),
        "32".to_string(),
        "--dflash-block".to_string(),
        "8".to_string(),
    ];
    let argv = crate::worker_launch::build_worker_argv(
        &crate::worker_launch::WorkerLaunchSpec {
            stage_addr: addr,
            responder_id: "host.stage_0",
            model_path: Path::new("head.gguf"),
            stage_id: 0,
            role: StageRole::Head,
            head_output: false,
            first_layer: 0,
            end_layer: 24,
            manifest_id_hex: &"11".repeat(32),
            slice_sha256_hex: &"22".repeat(32),
            plan_epoch: 1,
            backend: "cuda",
            device: 0,
            devices: &[],
            device_vram_budgets: &[],
            device_splits: &[],
            wire_quant: "q8_0",
            ctx_len: 8192,
            kv_cache: Some("q8"),
            tap_layers: &[],
            drafter: Some("dflash2"),
            draft_model: None,
            resource_box: &rb,
            engine_args: &raw_args,
            trace_stage: true,
            trace_stage_log: Some(Path::new("logs/xray.s0.log")),
            io_timeout_secs: None,
        },
    )
    .unwrap();
    assert!(argv.windows(2).any(|w| w == ["--kv", "q8"]));
    assert!(argv.windows(2).any(|w| w == ["--vram-reserve-mib", "1024"]));
    assert!(
        argv.windows(2)
            .any(|w| w == ["--ram-budget-bytes", &(10u64 * 1024 * 1024 * 1024).to_string()])
    );
    assert!(argv.windows(2).any(|w| w == ["--cpu-cores", "0-17"]));
    assert!(argv.contains(&"--trace-stage".to_string()));
    assert!(argv.windows(2).any(|w| w == ["--trace-stage-log", "logs/xray.s0.log"]));
    let sep = argv.iter().position(|a| a == "--").unwrap();
    assert_eq!(&argv[sep + 1..], &["--adapt-every", "32", "--dflash-block", "8"]);

    // Explicit ram_budget_bytes == Some(0) emits --ram-budget-bytes 0 (pure VRAM mode).
    let zero_rb = accord_wire::ResourceBox {
        ram_budget_bytes: Some(0),
        ..Default::default()
    };
    let argv_zero = crate::worker_launch::build_worker_argv(
        &crate::worker_launch::WorkerLaunchSpec {
            stage_addr: addr,
            responder_id: "host.stage_0",
            model_path: Path::new("head.gguf"),
            stage_id: 0,
            role: StageRole::Head,
            head_output: false,
            first_layer: 0,
            end_layer: 24,
            manifest_id_hex: &"11".repeat(32),
            slice_sha256_hex: &"22".repeat(32),
            plan_epoch: 1,
            backend: "cuda",
            device: 0,
            devices: &[],
            device_vram_budgets: &[],
            device_splits: &[],
            wire_quant: "q8_0",
            ctx_len: 8192,
            kv_cache: None,
            tap_layers: &[],
            drafter: None,
            draft_model: None,
            resource_box: &zero_rb,
            engine_args: &[],
            trace_stage: false,
            trace_stage_log: None,
            io_timeout_secs: None,
        },
    )
    .unwrap();
    assert!(argv_zero.windows(2).any(|w| w == ["--ram-budget-bytes", "0"]));
    assert!(!argv_zero.contains(&"--max-chunk".to_string()));
    assert!(!argv_zero.contains(&"--trace-stage".to_string()));
    assert!(!argv_zero.contains(&"--".to_string()));
}

fn spawn_dummy_long_lived_child() -> SupervisedProcess {
    #[cfg(windows)]
    let spec = {
        let comspec = std::env::var("COMSPEC")
            .unwrap_or_else(|_| r"C:\Windows\System32\cmd.exe".into());
        ChildSpawnSpec::new(
            comspec,
            vec!["/c".into(), "for /L %i in (1,1,50000000) do @rem".into()],
        )
    };
    #[cfg(unix)]
    let spec = ChildSpawnSpec::new("sleep", vec!["60".into()]);
    SupervisedProcess::spawn(&spec).expect("spawn dummy long-lived child")
}

#[test]
fn wait_for_worker_ready_requires_exact_ping_echo() {
    use accord_wire::{PeerCredentialPolicy, ReplayGuard};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    #[derive(Clone, Copy)]
    enum Mode {
        CloseAfterAuth,
        WrongPingPayload,
        EchoPingOk,
    }

    let run_case = |mode: Mode, timeout: Duration| -> (Result<()>, usize) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();

        let secret = b"0123456789abcdef0123456789abcdef".to_vec();
        let host_id = "host_main";
        let responder_id = "island_test.stage_0";
        let done = Arc::new(AtomicBool::new(false));
        let handled = Arc::new(AtomicUsize::new(0));
        let done_srv = Arc::clone(&done);
        let handled_srv = Arc::clone(&handled);
        let secret_srv = secret.clone();

        let srv = std::thread::spawn(move || {
            let policy = PeerCredentialPolicy::host_to_stage(
                host_id,
                responder_id,
                StageRole::Stage,
            );
            let mut replay_guard = ReplayGuard::new(64);
            while !done_srv.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((sock, _)) => {
                        let _ = sock.set_nonblocking(false);
                        let _ = sock.set_read_timeout(Some(Duration::from_millis(500)));
                        let _ = sock.set_write_timeout(Some(Duration::from_millis(500)));
                        let Ok(mut ch) = AuthenticatedChannel::accept_responder(
                            sock,
                            &secret_srv,
                            &policy,
                            FrameBounds::handshake_only(),
                            &mut replay_guard,
                        ) else {
                            continue;
                        };
                        // Drain the Ping request first so closing on EOF sends a clean FIN
                        // (`Ok(None)` on initiator) rather than a TCP RST.
                        let ping = ch.recv_frame();
                        handled_srv.fetch_add(1, Ordering::Relaxed);
                        match mode {
                            Mode::CloseAfterAuth => {
                                drop(ch);
                            }
                            Mode::WrongPingPayload => {
                                let _ = ch.send_frame(WireOp::Ping, 0, b"nope");
                            }
                            Mode::EchoPingOk => {
                                if let Ok(Some((hdr, body))) = ping {
                                    let payload = body.to_vec();
                                    let _ = ch.send_frame(hdr.op, 0, &payload);
                                }
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let mut child = spawn_dummy_long_lived_child();
        let res = wait_for_worker_ready(
            &mut child,
            addr,
            &secret,
            host_id,
            responder_id,
            StageRole::Stage,
            SupervisedWorkerRole::Stage,
            timeout,
        );
        done.store(true, Ordering::Relaxed);
        let _ = srv.join();
        let _ = child.terminate_and_wait();
        (res, handled.load(Ordering::Relaxed))
    };

    // 1. Peer authenticates and immediately closes cleanly (EOF -> Ok(None)) -> MUST fail.
    let (eof_res, eof_handled) = run_case(Mode::CloseAfterAuth, Duration::from_millis(350));
    assert!(
        eof_res.is_err(),
        "EOF after auth without Ping echo must NOT be treated as ready"
    );
    assert!(
        eof_handled >= 1,
        "peer must have completed auth at least once before closing"
    );

    // 2. Peer replies to Ping with wrong payload -> MUST fail.
    let (wrong_res, wrong_handled) =
        run_case(Mode::WrongPingPayload, Duration::from_millis(350));
    assert!(
        wrong_res.is_err(),
        "Ping reply with mismatched payload must NOT be treated as ready"
    );
    assert!(wrong_handled >= 1);

    // 3. Peer echoes WireOp::Ping with b"ok" -> MUST succeed.
    let (ok_res, ok_handled) = run_case(Mode::EchoPingOk, Duration::from_secs(2));
    assert!(ok_res.is_ok(), "valid Ping echo must succeed: {ok_res:?}");
    assert_eq!(ok_handled, 1);
}

#[test]
fn start_worker_validation_failure_preserves_existing_worker() {
    let dir = make_tmp_dir("start_worker_preserve");
    let valid_sha = "11".repeat(32);
    let dummy_engine = std::env::current_exe().unwrap();
    let missing_engine = dir.join("nonexistent-engine-bin");

    let child = spawn_dummy_long_lived_child();
    let original_pid = child.pid();
    let handoff =
        HandoffSecretFile::create(&SecretString::new("existing-edge-secret".into()).unwrap())
            .unwrap();
    let worker_slot = Mutex::new(Some(SupervisedWorkerSlot::subprocess(
        child,
        "host_main".into(),
        1,
        handoff,
    )));
    let mut active_upload: Option<ActiveSliceUpload> = None;

    let make_req = |slice_sha: String, role: StageRole| AgentControlReq::StartWorker {
        stage_id: 0,
        role,
        first_layer: 0,
        end_layer: 4,
        manifest_id_hex: valid_sha.clone(),
        slice_sha256_hex: slice_sha,
        local_model_override: None,
        plan_epoch: 1,
        backend: "cpu".into(),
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
        resource_box: accord_wire::ResourceBox::default(),
        engine_args: vec![],
        trace_stage: None,
        engine: None,
        group: None,
    };

    let assert_original_alive = |label: &str| {
        let mut guard = worker_slot.lock().unwrap();
        let slot = guard
            .as_mut()
            .unwrap_or_else(|| panic!("{label}: existing worker was removed from slot"));
        let SupervisedWorkerKind::Subprocess { child, .. } = &mut slot.kind else {
            panic!("{label}: expected subprocess worker");
        };
        assert_eq!(child.pid(), original_pid, "{label}: worker PID changed");
        assert!(
            child.wait_timeout_ms(0).unwrap().is_none(),
            "{label}: existing worker was terminated despite StartWorker validation error"
        );
    };

    // 1. Engine binary resolution failure.
    let r1 = dispatch_agent_rpc(
        make_req(valid_sha.clone(), StageRole::Stage),
        "island_test",
        "host_main",
        b"island-secret-bytes",
        &dir,
        "127.0.0.1".parse().unwrap(),
        Some(&missing_engine),
        None,
        &worker_slot,
        &mut active_upload,
    );
    assert!(r1.is_err(), "missing engine binary must fail");
    assert_original_alive("missing engine");

    // 2. Invalid slice_sha256_hex.
    let r2 = dispatch_agent_rpc(
        make_req("not-valid-hex".into(), StageRole::Stage),
        "island_test",
        "host_main",
        b"island-secret-bytes",
        &dir,
        "127.0.0.1".parse().unwrap(),
        Some(&dummy_engine),
        None,
        &worker_slot,
        &mut active_upload,
    );
    assert!(r2.is_err(), "invalid sha256 must fail");
    assert_original_alive("invalid sha256");

    // 3. Valid sha256, but slice .gguf file is missing from cache_dir.
    let r3 = dispatch_agent_rpc(
        make_req(valid_sha.clone(), StageRole::Stage),
        "island_test",
        "host_main",
        b"island-secret-bytes",
        &dir,
        "127.0.0.1".parse().unwrap(),
        Some(&dummy_engine),
        None,
        &worker_slot,
        &mut active_upload,
    );
    assert!(r3.is_err(), "missing slice file must fail");
    assert_original_alive("missing slice");

    // 4. Slice file exists, but arg building fails (StageRole::Host is invalid for worker).
    fs::write(dir.join(format!("{valid_sha}.gguf")), b"dummy-slice").unwrap();
    let r4 = dispatch_agent_rpc(
        make_req(valid_sha.clone(), StageRole::Host),
        "island_test",
        "host_main",
        b"island-secret-bytes",
        &dir,
        "127.0.0.1".parse().unwrap(),
        Some(&dummy_engine),
        None,
        &worker_slot,
        &mut active_upload,
    );
    assert!(r4.is_err(), "invalid StageRole::Host must fail");
    assert_original_alive("invalid worker args");

    if let Some(mut s) = worker_slot.lock().unwrap().take() {
        s.stop();
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn reclaim_stale_slices_evicts_oldest_and_worker_backend_respects_compute_class() {
    let dir = make_tmp_dir("reclaim_and_backend");
    let old_sha = "11".repeat(32);
    let mid_sha = "22".repeat(32);
    let keep_sha = "33".repeat(32);
    let user_model = dir.join("user-model.gguf");
    fs::write(&user_model, vec![0u8; 8192]).unwrap();
    let host_slice = dir.join("slice_abcd_stage_L0_4.gguf");
    fs::write(&host_slice, vec![0u8; 2048]).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    fs::write(dir.join(format!("{old_sha}.gguf")), vec![0u8; 4096]).unwrap();
    fs::write(slice_sidecar_path(&dir, &old_sha), "sidecar").unwrap();
    std::thread::sleep(Duration::from_millis(20));
    fs::write(dir.join(format!("{mid_sha}.gguf")), vec![0u8; 4096]).unwrap();
    std::thread::sleep(Duration::from_millis(20));
    fs::write(dir.join(format!("{keep_sha}.gguf")), vec![0u8; 4096]).unwrap();

    // Worker Probe reclaimable bytes must match exact 64-hex regular files (excluding user-model & host slice).
    assert_eq!(
        crate::auto_up_prep::dir_existing_gguf_bytes(&dir),
        3 * 4096
    );
    // Host CacheStorage accounting includes host `slice_*.gguf` + 64-hex slices, never `user-model.gguf`.
    assert_eq!(
        crate::auto_up_prep::dir_existing_host_slice_bytes(&dir),
        3 * 4096 + 2048
    );

    let new_free =
        crate::auto_up_prep::reclaim_stale_slices_until_fit(&dir, 4000, 500, &keep_sha);
    assert!(new_free >= 4000);
    assert!(user_model.exists(), "non-hex user source model must NEVER be evicted");
    assert!(host_slice.exists(), "host slice_ prefix file must not be evicted by worker reclaim");
    assert!(!dir.join(format!("{old_sha}.gguf")).exists(), "oldest stale slice must be evicted");
    assert!(!slice_sidecar_path(&dir, &old_sha).exists(), "evicted slice sidecar must be removed");
    assert!(dir.join(format!("{mid_sha}.gguf")).exists(), "stop evicting once space fits");
    assert!(dir.join(format!("{keep_sha}.gguf")).exists(), "target keep_sha must never be evicted");
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(resolve_worker_effective_backend("vulkan", "cpu"), "cpu");
    assert_eq!(resolve_worker_effective_backend("cpu", "cuda"), "cuda");
    assert_eq!(resolve_worker_effective_backend("vulkan", "cuda"), "vulkan");
    assert_eq!(resolve_worker_effective_backend("cpu", "auto"), "cpu");
    assert_eq!(resolve_worker_effective_backend("auto", "cpu"), "cpu");
}

fn spawn_dummy_exiting_child() -> SupervisedProcess {
    #[cfg(windows)]
    let spec = {
        let comspec = std::env::var("COMSPEC")
            .unwrap_or_else(|_| r"C:\Windows\System32\cmd.exe".into());
        ChildSpawnSpec::new(comspec, vec!["/c".into(), "exit".into(), "1".into()])
    };
    #[cfg(unix)]
    let spec = ChildSpawnSpec::new("sh", vec!["-c".into(), "exit 1".into()]);
    SupervisedProcess::spawn(&spec).expect("spawn dummy exiting child")
}

#[test]
fn worker_slot_reaps_crashed_child_automatically_and_enforces_cross_host_busy_lock() {
    let dir = make_tmp_dir("busy_reap");
    let handoff1 =
        HandoffSecretFile::create(&SecretString::new("crashed-edge-secret".into()).unwrap())
            .unwrap();
    let mut crashed_child = spawn_dummy_exiting_child();
    let _ = crashed_child.wait_timeout_ms(3000).unwrap();
    let worker_slot = Mutex::new(Some(SupervisedWorkerSlot::subprocess(
        crashed_child,
        "host_home".into(),
        1,
        handoff1,
    )));

    // 1. Crashed child is automatically reaped on status/busy check; other Host is NOT blocked.
    assert_eq!(active_worker_status(&worker_slot), (false, None));
    assert!(check_worker_slot_busy_for_host(&worker_slot, "host_work").is_ok());

    // 2. Live worker owned by "host_home" blocks "host_work" with clear BUSY error, allows "host_home".
    let live_child = spawn_dummy_long_lived_child();
    let handoff2 =
        HandoffSecretFile::create(&SecretString::new("live-edge-secret".into()).unwrap())
            .unwrap();
    *worker_slot.lock().unwrap() = Some(SupervisedWorkerSlot::subprocess(
        live_child,
        "host_home".into(),
        2,
        handoff2,
    ));
    assert_eq!(
        active_worker_status(&worker_slot),
        (true, Some("host_home".to_string()))
    );
    let busy_err = check_worker_slot_busy_for_host(&worker_slot, "host_work")
        .unwrap_err()
        .to_string();
    assert!(busy_err.contains("BUSY"), "got: {busy_err}");
    assert!(busy_err.contains("host_home"), "got: {busy_err}");
    assert!(check_worker_slot_busy_for_host(&worker_slot, "host_home").is_ok());

    // 3. Cross-host HasSlice & StopWorker fail with BUSY and leave "host_home"'s worker alive;
    //    same-host StopWorker stops it cleanly.
    let mut active_upload: Option<ActiveSliceUpload> = None;
    let has_slice_other = dispatch_agent_rpc(
        AgentControlReq::HasSlice {
            slice_sha256: "11".repeat(32),
            expected_bytes: 16,
        },
        "worker_1",
        "host_work",
        b"secret",
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        &worker_slot,
        &mut active_upload,
    );
    assert!(has_slice_other.unwrap_err().to_string().contains("BUSY"));

    let stop_other = dispatch_agent_rpc(
        AgentControlReq::StopWorker,
        "worker_1",
        "host_work",
        b"secret",
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        &worker_slot,
        &mut active_upload,
    );
    assert!(stop_other.is_err());
    assert!(stop_other.unwrap_err().to_string().contains("BUSY"));
    assert_eq!(
        active_worker_status(&worker_slot),
        (true, Some("host_home".to_string()))
    );

    let stop_owner = dispatch_agent_rpc(
        AgentControlReq::StopWorker,
        "worker_1",
        "host_home",
        b"secret",
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        &worker_slot,
        &mut active_upload,
    )
    .unwrap();
    assert_eq!(stop_owner, AgentControlRsp::WorkerStopped);
    assert_eq!(active_worker_status(&worker_slot), (false, None));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn worker_security_guards_enforce_remote_engine_args_and_allowed_model_dirs() {
    let base = make_tmp_dir("sec_guards");
    let cache_dir = base.join("cache");
    let allowed_dir = base.join("models_ok");
    let outside_dir = base.join("outside");
    fs::create_dir_all(&cache_dir).unwrap();
    fs::create_dir_all(&allowed_dir).unwrap();
    fs::create_dir_all(&outside_dir).unwrap();

    let ok_model = allowed_dir.join("ok.gguf");
    let cache_model = cache_dir.join("cached.gguf");
    let bad_model = outside_dir.join("secret.gguf");
    fs::write(&ok_model, b"GGUF").unwrap();
    fs::write(&cache_model, b"GGUF").unwrap();
    fs::write(&bad_model, b"GGUF").unwrap();

    // 1. Remote engine_args guard: default (true) permits; false rejects non-empty remote args.
    guard_remote_engine_args(true, &["--flag".into()], "host_a").unwrap();
    guard_remote_engine_args(false, &[], "host_a").unwrap();
    let err = guard_remote_engine_args(false, &["--flag".into()], "host_a")
        .unwrap_err()
        .to_string();
    assert!(err.contains("accept_remote_engine_args = false"), "err={err}");

    // 2. allowed_model_dirs empty (default) permits any readable local_model_override.
    let p_default = resolve_worker_model_path(
        Some(bad_model.to_str().unwrap()),
        &cache_dir,
        &"aa".repeat(32),
        &[],
    )
    .unwrap();
    assert_eq!(p_default, bad_model);

    // 3. Non-empty allowed_model_dirs accepts files inside allowed_dir or cache_dir, rejects outside & traversal.
    let roots = vec![allowed_dir.to_string_lossy().into_owned()];
    assert!(
        resolve_worker_model_path(
            Some(ok_model.to_str().unwrap()),
            &cache_dir,
            &"aa".repeat(32),
            &roots,
        )
        .is_ok()
    );
    assert!(
        resolve_worker_model_path(
            Some(cache_model.to_str().unwrap()),
            &cache_dir,
            &"aa".repeat(32),
            &roots,
        )
        .is_ok()
    );
    let outside_err = resolve_worker_model_path(
        Some(bad_model.to_str().unwrap()),
        &cache_dir,
        &"aa".repeat(32),
        &roots,
    )
    .unwrap_err()
    .to_string();
    assert!(outside_err.contains("allowed_model_dirs"), "err={outside_err}");

    let traversal = allowed_dir.join("..").join("outside").join("secret.gguf");
    assert!(
        resolve_worker_model_path(
            Some(traversal.to_str().unwrap()),
            &cache_dir,
            &"aa".repeat(32),
            &roots,
        )
        .is_err()
    );

    let _ = fs::remove_dir_all(&base);
}

struct MockInProcessExpertBackend {
    last_argv: Arc<Mutex<Vec<String>>>,
}

impl crate::inprocess_worker::InProcessWorkerBackend for MockInProcessExpertBackend {
    fn plugin_name(&self) -> &str {
        "accord-engine-mock-ep"
    }

    fn capabilities_json(&self) -> Result<String> {
        Ok(r#"{"plugin":"accord-engine-mock-ep","protocol":"acrd-0.6","backends":["cpu","vulkan"],"roles":["head","stage","tail","expert"],"architectures":[],"drafters":["none"],"modalities":["text"]}"#.into())
    }

    fn probe_json(&self) -> Result<String> {
        Ok("{}".into())
    }

    fn start_worker(
        &self,
        argv: Vec<String>,
        edge_secret_hex: String,
        stop_flag: Arc<std::sync::atomic::AtomicU8>,
    ) -> Result<crate::inprocess_worker::InProcessWorkerHandle> {
        *self.last_argv.lock().unwrap() = argv.clone();
        let listen_val = argv
            .windows(2)
            .find_map(|w| (w[0] == "--listen").then_some(w[1].as_str()))
            .context("missing --listen")?;
        let bind_str = listen_val.strip_prefix("tcp://").unwrap_or(listen_val);
        let worker_id = argv
            .windows(2)
            .find_map(|w| (w[0] == "--worker-id").then_some(w[1].clone()))
            .unwrap_or_else(|| EXPERT_RESPONDER_ID.to_string());
        let secret = accord_wire::hex_decode_32(&edge_secret_hex)?;
        let listener = TcpListener::bind(bind_str)?;
        listener.set_nonblocking(true)?;
        let exited = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let exit_code = Arc::new(std::sync::atomic::AtomicI32::new(0));
        let last_error = Arc::new(Mutex::new(None));
        let stop_bg = Arc::clone(&stop_flag);
        let exited_bg = Arc::clone(&exited);
        let join = std::thread::spawn(move || {
            let mut guard = accord_wire::ReplayGuard::default();
            let policy = accord_wire::PeerCredentialPolicy {
                expected_responder_id: worker_id,
                expected_responder_role: StageRole::Stage,
                expected_edge_kind: accord_wire::EdgeKind::HostToWorker,
                allowed_initiator_id: None,
                allowed_initiator_roles: vec![
                    StageRole::Host,
                    StageRole::Head,
                    StageRole::Stage,
                    StageRole::Tail,
                ],
                min_security_profile: accord_wire::SecurityProfile::TrustedBus,
            };
            while stop_bg.load(Ordering::Acquire) == 0 {
                match listener.accept() {
                    Ok((sock, _)) => {
                        let _ = sock.set_nonblocking(false);
                        let _ = sock.set_read_timeout(Some(Duration::from_millis(200)));
                        if let Ok(mut ch) = AuthenticatedChannel::accept_responder(
                            sock,
                            &secret,
                            &policy,
                            FrameBounds::handshake_only(),
                            &mut guard,
                        ) {
                            while stop_bg.load(Ordering::Acquire) == 0 {
                                match ch.recv_frame() {
                                    Ok(Some((fh, body))) if fh.op == WireOp::Ping => {
                                        let payload = body.to_vec();
                                        let _ = ch.send_frame(WireOp::Ping, 0, &payload);
                                    }
                                    _ => break,
                                }
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
            exited_bg.store(true, Ordering::Release);
        });
        Ok(crate::inprocess_worker::InProcessWorkerHandle {
            stop_flag,
            exited,
            exit_code,
            last_error,
            join: Some(join),
        })
    }
}

#[test]
fn start_expert_worker_argv_builder_and_inprocess_dispatch_busy_guard_and_stop() {
    // 1. format_ram_gib_arg & build_expert_worker_argv contracts.
    assert!(format_ram_gib_arg(0).is_err());
    assert_eq!(format_ram_gib_arg(20 * 1024 * 1024 * 1024).unwrap(), "20");
    assert_eq!(
        format_ram_gib_arg(1536 * 1024 * 1024).unwrap(),
        "1.5"
    );

    let addr: SocketAddr = "127.0.0.1:30562".parse().unwrap();
    let cpu_argv = build_expert_worker_argv(
        addr,
        EXPERT_RESPONDER_ID,
        "cpu",
        0,
        Some(8),
        Some(20 * 1024 * 1024 * 1024),
        Some(300),
        expert::LocalExpertCache::default(),
        &["--custom".into()],
    )
    .unwrap();
    assert_eq!(
        cpu_argv,
        vec![
            "--accord-expert-worker",
            "--listen",
            "tcp://127.0.0.1:30562",
            "--backend",
            "cpu",
            "--worker-id",
            "accord-expert-worker",
            "--threads",
            "8",
            "--max-ram-gib",
            "20",
            "--io-timeout-secs",
            "300",
            "--custom",
        ]
    );
    assert!(!cpu_argv.iter().any(|a| a == "--gpu"));
    assert!(!cpu_argv.iter().any(|a| a == "--allowed-initiator-id"));

    let gpu_argv = build_expert_worker_argv(
        addr,
        EXPERT_RESPONDER_ID,
        "vulkan",
        1,
        None,
        None,
        None,
        expert::LocalExpertCache::default(),
        &[],
    )
    .unwrap();
    assert!(gpu_argv.windows(2).any(|w| w == ["--gpu", "1"]));
    assert!(!gpu_argv.iter().any(|a| a == "--allowed-initiator-id"));

    // 2. End-to-end StartExpertWorker dispatch via in-process backend with BUSY,
    //    accept_remote_engine_args guard, and StopWorker.
    let _home_lock = crate::ux_e2e_tests::ACCORD_HOME_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dir = make_tmp_dir("start_expert_dispatch");
    let prev_home = std::env::var_os("ACCORD_HOME");
    // SAFETY: serialized by ACCORD_HOME_LOCK.
    unsafe { std::env::set_var("ACCORD_HOME", &dir) };

    // Configure accept_remote_engine_args = false in local.toml and verify fail-closed rejection.
    fs::write(
        dir.join("local.toml"),
        "[local]\naccept_remote_engine_args = false\n",
    )
    .unwrap();

    let captured_argv = Arc::new(Mutex::new(Vec::new()));
    let backend: Arc<dyn crate::inprocess_worker::InProcessWorkerBackend> =
        Arc::new(MockInProcessExpertBackend {
            last_argv: Arc::clone(&captured_argv),
        });
    let worker_slot = Mutex::new(None);
    let mut active_upload = None;
    let island_secret = b"expert-dispatch-test-secret-32b!";

    let rejected_args = dispatch_agent_rpc_with_ports(
        AgentControlReq::StartExpertWorker {
            backend: "cpu".into(),
            device: 0,
            threads: Some(4),
            max_ram_bytes: Some(8 * 1024 * 1024 * 1024),
            io_timeout_secs: Some(120),
            engine: None,
            engine_args: vec!["--forbidden".into()],
            group: None,
        },
        "ep_box",
        "host_a",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap_err()
    .to_string();
    assert!(
        rejected_args.contains("accept_remote_engine_args = false"),
        "err={rejected_args}"
    );
    assert_eq!(active_worker_status(&worker_slot), (false, None));

    // Succeed with empty engine_args and explicit expert_port_override.
    let free_ep_port = pick_free_port("127.0.0.1".parse().unwrap()).unwrap().port();
    let rsp = dispatch_agent_rpc_with_ports(
        AgentControlReq::StartExpertWorker {
            backend: "cpu".into(),
            device: 0,
            threads: Some(6),
            max_ram_bytes: Some(12 * 1024 * 1024 * 1024),
            io_timeout_secs: Some(240),
            engine: None,
            engine_args: vec![],
            group: Some("home".into()),
        },
        "ep_box",
        "host_a",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        Some(free_ep_port),
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap();
    let AgentControlRsp::WorkerStarted {
        stage_addr,
        responder_id,
        edge_nonce_hex,
    } = rsp
    else {
        panic!("expected WorkerStarted, got {rsp:?}");
    };
    assert_eq!(stage_addr, format!("127.0.0.1:{free_ep_port}"));
    assert_eq!(responder_id, EXPERT_RESPONDER_ID);
    let nonce = accord_wire::hex_decode_32(&edge_nonce_hex).unwrap();
    let _derived = accord_wire::derive_edge_secret(island_secret, &nonce, 0);
    let seen_argv = captured_argv.lock().unwrap().clone();
    assert_eq!(seen_argv[0], "--accord-expert-worker");
    assert!(seen_argv.windows(2).any(|w| w == ["--threads", "6"]));
    assert!(seen_argv.windows(2).any(|w| w == ["--max-ram-gib", "12"]));
    assert!(seen_argv.windows(2).any(|w| w == ["--io-timeout-secs", "240"]));
    assert!(!seen_argv.iter().any(|a| a == "--allowed-initiator-id"));
    assert_eq!(active_worker_status(&worker_slot), (true, Some("host_a".into())));
    assert_eq!(active_worker_role(&worker_slot), Some("expert"));

    // Cross-host BUSY enforcement rejects host_b on both StartExpertWorker and StopWorker!
    let busy_start = dispatch_agent_rpc_with_ports(
        AgentControlReq::StartExpertWorker {
            backend: "cpu".into(),
            device: 0,
            threads: None,
            max_ram_bytes: None,
            io_timeout_secs: None,
            engine: None,
            engine_args: vec![],
            group: None,
        },
        "ep_box",
        "host_b",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap_err()
    .to_string();
    assert!(busy_start.contains("BUSY"), "err={busy_start}");

    let busy_stop = dispatch_agent_rpc_with_ports(
        AgentControlReq::StopWorker,
        "ep_box",
        "host_b",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap_err()
    .to_string();
    assert!(busy_stop.contains("BUSY"), "err={busy_stop}");

    // Owner host_a stops the expert worker cleanly.
    let stopped = dispatch_agent_rpc_with_ports(
        AgentControlReq::StopWorker,
        "ep_box",
        "host_a",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap();
    assert_eq!(stopped, AgentControlRsp::WorkerStopped);
    assert_eq!(active_worker_status(&worker_slot), (false, None));
    assert_eq!(active_worker_role(&worker_slot), None);

    // When accept_remote_engine_args = true, stage-only `[local].engine_args` MUST NOT be
    // forwarded into `--accord-expert-worker`, while remote `StartExpertWorker.engine_args` ARE.
    fs::write(
        dir.join("local.toml"),
        "[local]\naccept_remote_engine_args = true\nengine_args = [\"--flash-attn\", \"--batch-size\", \"2048\"]\n",
    )
    .unwrap();
    let rsp2 = dispatch_agent_rpc_with_ports(
        AgentControlReq::StartExpertWorker {
            backend: "cpu".into(),
            device: 0,
            threads: Some(4),
            max_ram_bytes: None,
            io_timeout_secs: None,
            engine: None,
            engine_args: vec!["--custom-ep-flag".into()],
            group: None,
        },
        "ep_box",
        "host_a",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap();
    assert!(matches!(rsp2, AgentControlRsp::WorkerStarted { .. }));
    let seen_argv2 = captured_argv.lock().unwrap().clone();
    assert!(
        seen_argv2.iter().any(|a| a == "--custom-ep-flag"),
        "remote StartExpertWorker.engine_args must be forwarded: {seen_argv2:?}"
    );
    for stage_only in ["--flash-attn", "--batch-size", "2048"] {
        assert!(
            !seen_argv2.iter().any(|a| a == stage_only),
            "stage-only [local].engine_args token {stage_only:?} must NOT leak into expert worker argv: {seen_argv2:?}"
        );
    }
    let _ = dispatch_agent_rpc_with_ports(
        AgentControlReq::StopWorker,
        "ep_box",
        "host_a",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap();

    match prev_home {
        Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
        None => unsafe { std::env::remove_var("ACCORD_HOME") },
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn expert_worker_default_backend_uses_metal_on_ios_and_cpu_elsewhere() {
    assert_eq!(default_expert_backend_for_os(true), "metal");
    assert_eq!(default_expert_backend_for_os(false), "cpu");
    let expected_host = if cfg!(target_os = "ios") { "metal" } else { "cpu" };
    assert_eq!(default_expert_backend_for_os(cfg!(target_os = "ios")), expected_host);

    // Empty / "auto" request + empty / "auto" local.toml uses OS default.
    assert_eq!(resolve_expert_worker_backend("auto", "", true), "metal");
    assert_eq!(resolve_expert_worker_backend("", "auto", true), "metal");
    assert_eq!(resolve_expert_worker_backend("auto", "AUTO", false), "cpu");
    assert_eq!(resolve_expert_worker_backend("", "", false), "cpu");

    // Explicit local.toml backend overrides default when request is empty/"auto".
    assert_eq!(resolve_expert_worker_backend("cpu", "auto", true), "cpu");
    assert_eq!(resolve_expert_worker_backend("vulkan", "", false), "vulkan");

    // Explicit request backend is honored (preserving compute-class separation).
    assert_eq!(resolve_expert_worker_backend("auto", "cpu", true), "cpu");
    assert_eq!(resolve_expert_worker_backend("auto", "metal", false), "metal");
    assert_eq!(resolve_expert_worker_backend("vulkan", "cpu", false), "cpu");
}

#[test]
fn start_expert_worker_honors_local_ep_threads_and_ssd_cache_settings() {
    use expert::{LocalExpertCache, format_cache_max_gib_arg};

    // 1. format_cache_max_gib_arg formatting & invalid rejection.
    assert_eq!(format_cache_max_gib_arg(16.0).unwrap(), "16");
    assert_eq!(format_cache_max_gib_arg(12.5).unwrap(), "12.5");
    assert_eq!(format_cache_max_gib_arg(1.25).unwrap(), "1.25");
    assert_eq!(format_cache_max_gib_arg(0.0001).unwrap(), "0.001");
    for bad in [0.0, -0.0, -4.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(format_cache_max_gib_arg(bad).is_err(), "bad={bad:?}");
    }

    // 2. build_expert_worker_argv cache handling, deduplication, and invalid rejections.
    let addr: SocketAddr = "127.0.0.1:30562".parse().unwrap();
    let argv_both = build_expert_worker_argv(
        addr,
        EXPERT_RESPONDER_ID,
        "cpu",
        0,
        Some(6),
        None,
        None,
        LocalExpertCache {
            cache_dir: Some("  /var/cache/accord-ep  "),
            cache_max_gib: Some(12.5),
        },
        &[],
    )
    .unwrap();
    assert!(argv_both.windows(2).any(|w| w == ["--threads", "6"]));
    assert!(
        argv_both
            .windows(2)
            .any(|w| w == ["--cache-dir", "/var/cache/accord-ep"])
    );
    assert!(argv_both.windows(2).any(|w| w == ["--cache-max-gib", "12.5"]));

    // Without cache_dir, cache_max_gib alone is not emitted.
    let argv_cap_only = build_expert_worker_argv(
        addr,
        EXPERT_RESPONDER_ID,
        "cpu",
        0,
        None,
        None,
        None,
        LocalExpertCache {
            cache_dir: None,
            cache_max_gib: Some(16.0),
        },
        &[],
    )
    .unwrap();
    assert!(!argv_cap_only.iter().any(|a| a == "--cache-dir"));
    assert!(!argv_cap_only.iter().any(|a| a == "--cache-max-gib"));

    // Remote engine_args MUST NOT pass --cache-dir or --cache-dir=... (strictly worker-local).
    for forbidden in [
        vec!["--cache-dir".into(), "/override/cache".into()],
        vec!["--cache-dir=/override/cache".into()],
        vec![" --cache-dir=/override/cache ".into()],
    ] {
        let err = build_expert_worker_argv(
            addr,
            EXPERT_RESPONDER_ID,
            "cpu",
            0,
            None,
            None,
            None,
            LocalExpertCache {
                cache_dir: Some("/local/cache"),
                cache_max_gib: Some(16.0),
            },
            &forbidden,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("--cache-dir") && err.contains("expert_cache_dir"),
            "unexpected error for {forbidden:?}: {err}"
        );
    }

    // Explicit engine_args --cache-max-gib keeps local --cache-dir without duplicating cap.
    let argv_override_cap = build_expert_worker_argv(
        addr,
        EXPERT_RESPONDER_ID,
        "cpu",
        0,
        None,
        None,
        None,
        LocalExpertCache {
            cache_dir: Some("/local/cache"),
            cache_max_gib: Some(16.0),
        },
        &["--cache-max-gib".into(), "4".into()],
    )
    .unwrap();
    assert!(
        argv_override_cap
            .windows(2)
            .any(|w| w == ["--cache-dir", "/local/cache"])
    );
    assert_eq!(
        argv_override_cap
            .iter()
            .filter(|a| a.as_str() == "--cache-max-gib")
            .count(),
        1
    );
    assert!(argv_override_cap.windows(2).any(|w| w == ["--cache-max-gib", "4"]));

    // Invalid inputs rejected cleanly.
    assert!(
        build_expert_worker_argv(
            addr,
            EXPERT_RESPONDER_ID,
            "cpu",
            0,
            Some(0),
            None,
            None,
            LocalExpertCache::default(),
            &[],
        )
        .is_err()
    );
    for bad_dir in ["", "   ", "/tmp/bad\0dir"] {
        assert!(
            build_expert_worker_argv(
                addr,
                EXPERT_RESPONDER_ID,
                "cpu",
                0,
                None,
                None,
                None,
                LocalExpertCache {
                    cache_dir: Some(bad_dir),
                    cache_max_gib: None,
                },
                &[],
            )
            .is_err(),
            "bad_dir={bad_dir:?}"
        );
    }
    assert!(
        build_expert_worker_argv(
            addr,
            EXPERT_RESPONDER_ID,
            "cpu",
            0,
            None,
            None,
            None,
            LocalExpertCache {
                cache_dir: Some("/var/cache/ep"),
                cache_max_gib: Some(0.0),
            },
            &[],
        )
        .is_err()
    );

    // 3. End-to-end StartExpertWorker dispatch honors local.toml expert_threads,
    //    expert_cache_dir, and expert_cache_max_gib even when accept_remote_engine_args = false.
    let _home_lock = crate::ux_e2e_tests::ACCORD_HOME_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dir = make_tmp_dir("start_expert_local_cfg");
    let prev_home = std::env::var_os("ACCORD_HOME");
    // SAFETY: serialized by ACCORD_HOME_LOCK.
    unsafe { std::env::set_var("ACCORD_HOME", &dir) };

    fs::write(
        dir.join("local.toml"),
        "[local]\naccept_remote_engine_args = false\nexpert_threads = 6\nexpert_cache_dir = \"/var/cache/ep\"\nexpert_cache_max_gib = 12.5\n",
    )
    .unwrap();

    let captured_argv = Arc::new(Mutex::new(Vec::new()));
    let backend: Arc<dyn crate::inprocess_worker::InProcessWorkerBackend> =
        Arc::new(MockInProcessExpertBackend {
            last_argv: Arc::clone(&captured_argv),
        });
    let worker_slot = Mutex::new(None);
    let mut active_upload = None;
    let island_secret = b"expert-local-cfg-test-secret-32!";

    // 3a. Host sends threads: None -> uses local.toml expert_threads = 6 + local SSD cache flags.
    let rsp1 = dispatch_agent_rpc_with_ports(
        AgentControlReq::StartExpertWorker {
            backend: "auto".into(),
            device: 0,
            threads: None,
            max_ram_bytes: None,
            io_timeout_secs: None,
            engine: None,
            engine_args: vec![],
            group: None,
        },
        "ep_box",
        "host_a",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap();
    assert!(matches!(rsp1, AgentControlRsp::WorkerStarted { .. }));
    let seen1 = captured_argv.lock().unwrap().clone();
    assert!(seen1.windows(2).any(|w| w == ["--threads", "6"]), "argv={seen1:?}");
    assert!(
        seen1.windows(2).any(|w| w == ["--cache-dir", "/var/cache/ep"]),
        "argv={seen1:?}"
    );
    assert!(
        seen1.windows(2).any(|w| w == ["--cache-max-gib", "12.5"]),
        "argv={seen1:?}"
    );

    // 3b. Host sends explicit threads: Some(4) -> RPC threads overrides local default,
    //     while local SSD cache settings still apply.
    let rsp2 = dispatch_agent_rpc_with_ports(
        AgentControlReq::StartExpertWorker {
            backend: "cpu".into(),
            device: 0,
            threads: Some(4),
            max_ram_bytes: None,
            io_timeout_secs: None,
            engine: None,
            engine_args: vec![],
            group: None,
        },
        "ep_box",
        "host_a",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap();
    assert!(matches!(rsp2, AgentControlRsp::WorkerStarted { .. }));
    let seen2 = captured_argv.lock().unwrap().clone();
    assert!(seen2.windows(2).any(|w| w == ["--threads", "4"]), "argv={seen2:?}");
    assert!(
        seen2.windows(2).any(|w| w == ["--cache-dir", "/var/cache/ep"]),
        "argv={seen2:?}"
    );
    assert!(
        seen2.windows(2).any(|w| w == ["--cache-max-gib", "12.5"]),
        "argv={seen2:?}"
    );

    let _ = dispatch_agent_rpc_with_ports(
        AgentControlReq::StopWorker,
        "ep_box",
        "host_a",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap();

    // 3c. Even when accept_remote_engine_args = true, remote --cache-dir / --cache-dir=...
    //     is rejected while local expert_cache_dir still works cleanly.
    fs::write(
        dir.join("local.toml"),
        "[local]\naccept_remote_engine_args = true\nexpert_threads = 6\nexpert_cache_dir = \"/var/cache/ep\"\nexpert_cache_max_gib = 12.5\n",
    )
    .unwrap();
    for bad_args in [
        vec!["--cache-dir".into(), "/tmp/remote-injected".into()],
        vec!["--cache-dir=/tmp/remote-injected".into()],
    ] {
        let rej = dispatch_agent_rpc_with_ports(
            AgentControlReq::StartExpertWorker {
                backend: "cpu".into(),
                device: 0,
                threads: None,
                max_ram_bytes: None,
                io_timeout_secs: None,
                engine: None,
                engine_args: bad_args.clone(),
                group: None,
            },
            "ep_box",
            "host_a",
            island_secret,
            &dir,
            "127.0.0.1".parse().unwrap(),
            None,
            None,
            None,
            None,
            &worker_slot,
            &mut active_upload,
            Some(&backend),
        )
        .unwrap_err()
        .to_string();
        assert!(
            rej.contains("--cache-dir"),
            "remote --cache-dir {bad_args:?} must be rejected: {rej}"
        );
        assert_eq!(active_worker_status(&worker_slot), (false, None));
    }

    let rsp3 = dispatch_agent_rpc_with_ports(
        AgentControlReq::StartExpertWorker {
            backend: "cpu".into(),
            device: 0,
            threads: None,
            max_ram_bytes: None,
            io_timeout_secs: None,
            engine: None,
            engine_args: vec!["--custom-ep-flag".into()],
            group: None,
        },
        "ep_box",
        "host_a",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap();
    assert!(matches!(rsp3, AgentControlRsp::WorkerStarted { .. }));
    let seen3 = captured_argv.lock().unwrap().clone();
    assert!(
        seen3.windows(2).any(|w| w == ["--cache-dir", "/var/cache/ep"]),
        "argv={seen3:?}"
    );
    assert!(
        seen3.windows(2).any(|w| w == ["--cache-max-gib", "12.5"]),
        "argv={seen3:?}"
    );
    assert!(seen3.iter().any(|a| a == "--custom-ep-flag"), "argv={seen3:?}");

    let _ = dispatch_agent_rpc_with_ports(
        AgentControlReq::StopWorker,
        "ep_box",
        "host_a",
        island_secret,
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
    )
    .unwrap();

    match prev_home {
        Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
        None => unsafe { std::env::remove_var("ACCORD_HOME") },
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn ios_metal_expert_worker_defaults_mmap_slabs_on_ios_only_and_rejects_remote_slab_dir() {
    let addr: SocketAddr = "127.0.0.1:30562".parse().unwrap();
    let slab_dir = Path::new("/var/mobile/Accord/ep-mmap-slabs");

    // 1. iOS + metal appends --mmap-slabs and --mmap-slab-dir by default.
    let mut ios_metal_argv = build_expert_worker_argv(
        addr,
        EXPERT_RESPONDER_ID,
        "metal",
        0,
        None,
        Some(4821 * 1024 * 1024),
        None,
        expert::LocalExpertCache::default(),
        &[],
    )
    .unwrap();
    append_ios_default_mmap_args(&mut ios_metal_argv, true, "metal", Some(slab_dir), &[]).unwrap();
    assert!(ios_metal_argv.iter().any(|a| a == "--mmap-slabs"));
    assert!(
        ios_metal_argv
            .windows(2)
            .any(|w| w == ["--mmap-slab-dir", "/var/mobile/Accord/ep-mmap-slabs"])
    );

    // 2. Non-iOS (macOS/Linux/Windows/Android) + metal does NOT append --mmap-slabs.
    let mut desktop_argv = build_expert_worker_argv(
        addr,
        EXPERT_RESPONDER_ID,
        "metal",
        0,
        None,
        None,
        None,
        expert::LocalExpertCache::default(),
        &[],
    )
    .unwrap();
    append_ios_default_mmap_args(&mut desktop_argv, false, "metal", Some(slab_dir), &[]).unwrap();
    assert!(!desktop_argv.iter().any(|a| a == "--mmap-slabs"));
    assert!(!desktop_argv.iter().any(|a| a == "--mmap-slab-dir"));

    // 3. iOS + cpu does NOT append --mmap-slabs.
    let mut ios_cpu_argv = build_expert_worker_argv(
        addr,
        EXPERT_RESPONDER_ID,
        "cpu",
        0,
        None,
        None,
        None,
        expert::LocalExpertCache::default(),
        &[],
    )
    .unwrap();
    append_ios_default_mmap_args(&mut ios_cpu_argv, true, "cpu", Some(slab_dir), &[]).unwrap();
    assert!(!ios_cpu_argv.iter().any(|a| a == "--mmap-slabs"));

    // 4. Explicit opt-out (--no-mmap-slabs, --mmap-slabs=false, --mmap-slabs=0) suppresses both
    //    flags so --mmap-slab-dir never re-enables mmap slabs; explicit opt-in (--mmap-slabs,
    //    --mmap-slabs=true, or last-wins ["--no-mmap-slabs", "--mmap-slabs"]) attaches only
    //    the backup-excluded --mmap-slab-dir without duplicating --mmap-slabs.
    for opt_out in [
        vec!["--no-mmap-slabs".into()],
        vec!["--mmap-slabs=false".into()],
        vec!["--mmap-slabs=0".into()],
    ] {
        let mut out_argv = Vec::new();
        append_ios_default_mmap_args(&mut out_argv, true, "metal", Some(slab_dir), &opt_out)
            .unwrap();
        assert!(out_argv.is_empty(), "opt_out={opt_out:?} got {out_argv:?}");
    }

    for opt_in in [
        vec!["--mmap-slabs".into()],
        vec!["--mmap-slabs=true".into()],
        vec!["--no-mmap-slabs".into(), "--mmap-slabs".into()],
    ] {
        let mut in_argv = Vec::new();
        append_ios_default_mmap_args(&mut in_argv, true, "metal", Some(slab_dir), &opt_in)
            .unwrap();
        assert!(
            !in_argv.iter().any(|a| a == "--mmap-slabs"),
            "opt_in={opt_in:?} must not duplicate --mmap-slabs: {in_argv:?}"
        );
        assert_eq!(
            in_argv,
            vec![
                "--mmap-slab-dir".to_string(),
                "/var/mobile/Accord/ep-mmap-slabs".to_string()
            ],
            "opt_in={opt_in:?}"
        );
    }

    // 5. Remote engine_args passing --mmap-slab-dir is rejected just like --cache-dir.
    for bad in [
        vec!["--mmap-slab-dir".into(), "/tmp/injected".into()],
        vec!["--mmap-slab-dir=/tmp/injected".into()],
    ] {
        let err = build_expert_worker_argv(
            addr,
            EXPERT_RESPONDER_ID,
            "metal",
            0,
            None,
            None,
            None,
            expert::LocalExpertCache::default(),
            &bad,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("--mmap-slab-dir"), "err={err}");
    }
}

#[test]
fn collect_local_telemetry_reports_host_memory_rss_and_respects_include_clocks() {
    use accord_wire::{AgentTelemetryReq, PerfSummary};

    let pid = std::process::id();
    let perf = PerfSummary {
        label: "selftest-perf:Decode-1T".into(),
        eff_bw_gbs: Some(41.25),
        median_us: Some(980.5),
        ts_ms: Some(1_700_000_000_001),
    };

    let full = collect_local_telemetry(
        &AgentTelemetryReq {
            include_clocks: true,
            include_ring_samples: true,
        },
        &[pid, pid, 0],
        Some(perf.clone()),
    );
    assert!(!full.os.is_empty());
    assert!(full.mem_total_bytes.is_some_and(|v| v > 0));
    assert!(full.mem_avail_bytes.is_some());
    assert!(
        full.worker_rss_bytes.is_some_and(|v| v > 0),
        "current PID RSS should be readable: {full:?}"
    );
    assert_eq!(full.last_perf_summary, Some(perf));
    assert!(full.ring_samples.is_none(), "ring_samples reserved for opt-in");
    #[cfg(target_os = "windows")]
    {
        assert_eq!(full.os, "windows");
        let clusters = full
            .cpu_freq_mhz
            .as_ref()
            .expect("Windows CallNtPowerInformation should report CPU frequency clusters");
        assert!(!clusters.is_empty());
        assert!(clusters.iter().any(|c| c.cur_mhz > 0 || c.max_mhz.is_some()));
    }

    let light = collect_local_telemetry(
        &AgentTelemetryReq {
            include_clocks: false,
            include_ring_samples: false,
        },
        &[],
        None,
    );
    assert!(!light.os.is_empty());
    assert!(light.mem_total_bytes.is_some_and(|v| v > 0));
    assert!(light.cpu_freq_mhz.is_none());
    assert!(light.gpu_freq_mhz.is_none());
    assert!(light.gpu_power_w.is_none());
    assert!(light.gpu_util_pct.is_none());
    assert!(light.worker_rss_bytes.is_none());
    assert!(light.last_perf_summary.is_none());
}

#[test]
fn telemetry_pure_parsers_handle_linux_proc_cpufreq_nvidia_battery_and_perf_lines() {
    use super::log_pump::parse_perf_summary_line;
    use super::telemetry::{
        classify_thermal_state_c, group_cpu_cluster_freqs, parse_linux_battery_charging,
        parse_linux_battery_temp_c, parse_linux_meminfo_telemetry, parse_nvidia_smi_telemetry_csv,
        parse_proc_status_vm_rss_bytes,
    };

    // 1. /proc/meminfo with swap
    let meminfo = "\
MemTotal:       32874108 kB\n\
MemFree:         2048000 kB\n\
MemAvailable:   24576000 kB\n\
SwapTotal:       8388608 kB\n\
SwapFree:        6291456 kB\n";
    let mem = parse_linux_meminfo_telemetry(meminfo);
    assert_eq!(mem.mem_total_bytes, Some(32_874_108 * 1024));
    assert_eq!(mem.mem_avail_bytes, Some(24_576_000 * 1024));
    assert_eq!(mem.swap_used_bytes, Some((8_388_608 - 6_291_456) * 1024));

    // Missing swap fields -> swap_used_bytes = None; malformed text -> all None.
    let no_swap = parse_linux_meminfo_telemetry("MemTotal: 1024 kB\nMemAvailable: 512 kB\n");
    assert_eq!(no_swap.mem_total_bytes, Some(1024 * 1024));
    assert_eq!(no_swap.mem_avail_bytes, Some(512 * 1024));
    assert_eq!(no_swap.swap_used_bytes, None);
    let empty_mem = parse_linux_meminfo_telemetry("");
    assert_eq!(empty_mem.mem_total_bytes, None);
    assert_eq!(empty_mem.mem_avail_bytes, None);
    assert_eq!(empty_mem.swap_used_bytes, None);

    // 2. /proc/<pid>/status VmRSS
    let proc_status = "Name:\taccord-worker\nState:\tS (sleeping)\nVmPeak:\t 900000 kB\nVmRSS:\t 524288 kB\nThreads:\t8\n";
    assert_eq!(
        parse_proc_status_vm_rss_bytes(proc_status),
        Some(524_288 * 1024)
    );
    assert_eq!(parse_proc_status_vm_rss_bytes("Name:\tidle\n"), None);

    // 3. cpufreq cluster grouping (sorted descending by max_mhz, rounded mean cur_mhz)
    let hybrid = group_cpu_cluster_freqs(&[
        (3_800, Some(4_000)),
        (4_000, Some(4_000)),
        (4_800, Some(5_300)),
        (5_000, Some(5_300)),
        (0, None),
    ])
    .expect("two clusters");
    assert_eq!(hybrid.len(), 2);
    assert_eq!(hybrid[0].label, "cluster0");
    assert_eq!(hybrid[0].max_mhz, Some(5_300));
    assert_eq!(hybrid[0].cur_mhz, 4_900);
    assert_eq!(hybrid[1].label, "cluster1");
    assert_eq!(hybrid[1].max_mhz, Some(4_000));
    assert_eq!(hybrid[1].cur_mhz, 3_900);
    assert!(group_cpu_cluster_freqs(&[(0, None), (0, Some(0))]).is_none());

    // 4. nvidia-smi CSV parser
    let gpu = parse_nvidia_smi_telemetry_csv("2610, 54, 142.25, 88\n").unwrap();
    assert_eq!(gpu.freq_mhz, Some(2_610));
    assert_eq!(gpu.temp_c, Some(54.0));
    assert_eq!(gpu.power_w, Some(142.25));
    assert_eq!(gpu.util_pct, Some(88.0));

    let partial = parse_nvidia_smi_telemetry_csv("1800, 49, [N/A], 12\n").unwrap();
    assert_eq!(partial.freq_mhz, Some(1_800));
    assert_eq!(partial.temp_c, Some(49.0));
    assert_eq!(partial.power_w, None);
    assert_eq!(partial.util_pct, Some(12.0));
    assert!(parse_nvidia_smi_telemetry_csv("[N/A], [N/A], [N/A], [N/A]\n").is_none());

    // 5. Linux/Android battery & thermal classifiers
    assert_eq!(parse_linux_battery_temp_c("312\n"), Some(31.2));
    assert_eq!(parse_linux_battery_temp_c("31500\n"), Some(31.5));
    assert_eq!(parse_linux_battery_charging("Charging\n"), Some(true));
    assert_eq!(parse_linux_battery_charging("Discharging\n"), Some(false));
    assert_eq!(parse_linux_battery_charging("Unknown\n"), None);
    assert_eq!(classify_thermal_state_c(45.0), "nominal");
    assert_eq!(classify_thermal_state_c(70.0), "fair");
    assert_eq!(classify_thermal_state_c(85.0), "serious");
    assert_eq!(classify_thermal_state_c(96.0), "critical");

    // 6. Performance summary line parser
    let st_line = "[SELFTEST-PERF] Decode-1T          T=  1 P=   8 uniqE= 8 it=20 | total=1234.5/1300.0 us | eff_bw=42.50 GB/s (comp_bw=50.00 GB/s)";
    let parsed_st = parse_perf_summary_line(st_line, 999).expect("selftest-perf summary");
    assert_eq!(parsed_st.label, "selftest-perf:Decode-1T");
    assert_eq!(parsed_st.median_us, Some(1_234.5));
    assert_eq!(parsed_st.eff_bw_gbs, Some(42.5));
    assert_eq!(parsed_st.ts_ms, Some(999));

    let rem_line = "[accord-remote] eval summary median_us=850.0 eff_bw=38.25 GB/s";
    let parsed_rem = parse_perf_summary_line(rem_line, 1000).expect("accord-remote summary");
    assert_eq!(parsed_rem.label, "accord-remote");
    assert_eq!(parsed_rem.median_us, Some(850.0));
    assert_eq!(parsed_rem.eff_bw_gbs, Some(38.25));

    let wrap_line = "[accord-wrapper] prefill 64.5 GB/s p50_ms=2.5";
    let parsed_wrap = parse_perf_summary_line(wrap_line, 1001).expect("accord-wrapper summary");
    assert_eq!(parsed_wrap.label, "accord-wrapper");
    assert_eq!(parsed_wrap.eff_bw_gbs, Some(64.5));
    assert_eq!(parsed_wrap.median_us, Some(2_500.0));

    assert!(
        parse_perf_summary_line("[accord-wrapper] listening on tcp://127.0.0.1:30552", 1002)
            .is_none()
    );
}

#[test]
fn worker_log_pump_streams_file_lines_into_ring_and_captures_perf_summary() {
    use super::log_pump::WorkerLogPump;
    use accord_wire::{AgentLogRole, AgentLogsReq};
    use std::io::Write;

    let dir = make_tmp_dir("log_pump");
    let log_path = dir.join("worker_stderr.log");
    let mut file = fs::File::create(&log_path).unwrap();

    let state = AgentRpcState::new();
    let mut pump = WorkerLogPump::start(
        log_path.clone(),
        AgentLogRole::Expert,
        "expert.stderr".to_string(),
        state.clone(),
        true,
    );

    writeln!(file, "expert worker booting on cpu").unwrap();
    writeln!(
        file,
        "[SELFTEST-PERF] Prefill-32T T= 32 P= 256 uniqE=32 it=10 | total=4200.0/4500.0 us | eff_bw=55.25 GB/s"
    )
    .unwrap();
    file.flush().unwrap();
    drop(file);

    pump.stop_and_drain();
    assert!(!log_path.exists(), "temp stderr log must be cleaned up on drain");

    let expert_logs = state.log_ring().query(&AgentLogsReq {
        role: AgentLogRole::Expert,
        tail_lines: 50,
        since_seq: None,
    });
    assert_eq!(expert_logs.lines.len(), 2);
    assert_eq!(expert_logs.lines[0].source, "expert.stderr");
    assert_eq!(expert_logs.lines[0].text, "expert worker booting on cpu");
    assert!(expert_logs.lines[1].text.contains("[SELFTEST-PERF]"));

    let perf = state.last_perf_summary().expect("perf summary parsed from pump");
    assert_eq!(perf.label, "selftest-perf:Prefill-32T");
    assert_eq!(perf.eff_bw_gbs, Some(55.25));
    assert_eq!(perf.median_us, Some(4_200.0));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn inprocess_backend_collect_telemetry_hook_overrides_local_telemetry() {
    use crate::inprocess_worker::{InProcessWorkerBackend, InProcessWorkerHandle};
    use accord_wire::{AgentTelemetryReq, AgentTelemetryRsp, PerfSummary};
    use std::sync::atomic::AtomicU8;

    struct CustomTelemetryBackend;
    impl InProcessWorkerBackend for CustomTelemetryBackend {
        fn plugin_name(&self) -> &str {
            "mock-ios"
        }
        fn capabilities_json(&self) -> Result<String> {
            Ok("{}".into())
        }
        fn probe_json(&self) -> Result<String> {
            Ok("{}".into())
        }
        fn start_worker(
            &self,
            _argv: Vec<String>,
            _edge_secret_hex: String,
            _stop_flag: Arc<AtomicU8>,
        ) -> Result<InProcessWorkerHandle> {
            anyhow::bail!("unused")
        }
        fn collect_telemetry(&self, _req: &AgentTelemetryReq) -> Option<AgentTelemetryRsp> {
            Some(AgentTelemetryRsp {
                os: "ios".into(),
                thermal_state: Some("nominal".into()),
                battery_pct: Some(87),
                metal_working_set_bytes: Some(5_726_273_536),
                worker_rss_bytes: Some(1_073_741_824),
                ..AgentTelemetryRsp::default()
            })
        }
    }

    let dir = make_tmp_dir("inproc_tel");
    let worker_slot = Mutex::new(None);
    let mut active_upload = None;
    let state = AgentRpcState::new();
    state.set_perf_summary(PerfSummary {
        label: "selftest-perf:Decode-1T".into(),
        eff_bw_gbs: Some(61.5),
        median_us: Some(640.0),
        ts_ms: Some(42),
    });
    let backend: Arc<dyn InProcessWorkerBackend> = Arc::new(CustomTelemetryBackend);

    let AgentControlRsp::Telemetry(tel) = dispatch_agent_rpc_with_state(
        AgentControlReq::GetTelemetry(AgentTelemetryReq::default()),
        "ipad_1",
        "host_main",
        &[7u8; 32],
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        None,
        None,
        &worker_slot,
        &mut active_upload,
        Some(&backend),
        Some(&state),
    )
    .unwrap() else {
        panic!("expected Telemetry response");
    };
    assert_eq!(tel.os, "ios");
    assert_eq!(tel.thermal_state.as_deref(), Some("nominal"));
    assert_eq!(tel.battery_pct, Some(87));
    assert_eq!(tel.metal_working_set_bytes, Some(5_726_273_536));
    assert_eq!(tel.worker_rss_bytes, Some(1_073_741_824));
    assert_eq!(
        tel.last_perf_summary.as_ref().and_then(|p| p.eff_bw_gbs),
        Some(61.5)
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn start_worker_and_expert_fail_closed_on_invalid_local_toml() {
    struct HomeGuard(Option<std::ffi::OsString>, PathBuf);
    impl Drop for HomeGuard {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
                None => unsafe { std::env::remove_var("ACCORD_HOME") },
            }
            let _ = fs::remove_dir_all(&self.1);
        }
    }

    let _home_lock = crate::ux_e2e_tests::ACCORD_HOME_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dir = make_tmp_dir("invalid_local_toml");
    let _guard = HomeGuard(std::env::var_os("ACCORD_HOME"), dir.clone());
    // SAFETY: serialized by ACCORD_HOME_LOCK.
    unsafe { std::env::set_var("ACCORD_HOME", &dir) };

    let worker_slot = Mutex::new(None);
    let mut active_upload = None;
    let valid_sha = "22".repeat(32);
    let missing_engine = dir.join("missing-engine");
    let local_toml = dir.join("local.toml");

    let make_stage_req = || AgentControlReq::StartWorker {
        stage_id: 0,
        role: StageRole::Stage,
        first_layer: 0,
        end_layer: 4,
        manifest_id_hex: valid_sha.clone(),
        slice_sha256_hex: valid_sha.clone(),
        local_model_override: None,
        plan_epoch: 1,
        backend: "cpu".into(),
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
        resource_box: accord_wire::ResourceBox::default(),
        engine_args: vec!["--threads".into(), "4".into()],
        trace_stage: None,
        engine: None,
        group: None,
    };
    let make_expert_req = || AgentControlReq::StartExpertWorker {
        backend: "invalid-backend-name!".into(),
        device: 0,
        threads: None,
        max_ram_bytes: None,
        io_timeout_secs: None,
        engine: None,
        engine_args: vec!["--threads".into(), "4".into()],
        group: None,
    };
    let mut dispatch_err = |req: AgentControlReq| {
        dispatch_agent_rpc(
            req,
            "island_test",
            "host_main",
            b"island-secret-bytes",
            &dir,
            "127.0.0.1".parse().unwrap(),
            Some(&missing_engine),
            None,
            &worker_slot,
            &mut active_upload,
        )
        .unwrap_err()
        .to_string()
    };

    // 1. Missing local.toml falls back to defaults and proceeds to later validation.
    let err = dispatch_err(make_stage_req());
    assert!(!err.contains("local.toml"), "missing local.toml must not fail: {err}");
    let err = dispatch_err(make_expert_req());
    assert!(!err.contains("local.toml"), "missing local.toml must not fail: {err}");

    // 2. Malformed local.toml fails closed (does not silently drop accept_remote_engine_args).
    fs::write(
        &local_toml,
        "[local]\naccept_remote_engine_args = false\nbroken = [unterminated\n",
    )
    .unwrap();
    for (label, req) in [("StartWorker", make_stage_req()), ("StartExpertWorker", make_expert_req())]
    {
        let err = dispatch_err(req);
        assert!(
            err.contains("failed to load worker local.toml"),
            "{label} must fail closed on malformed local.toml: {err}"
        );
    }

    // 3. Unknown [local.tune] key fails closed for both StartWorker and StartExpertWorker.
    fs::write(&local_toml, "[local.tune]\nbogus_tune_key = \"1\"\n").unwrap();
    for (label, req) in [("StartWorker", make_stage_req()), ("StartExpertWorker", make_expert_req())]
    {
        let err = dispatch_err(req);
        assert!(
            err.contains("invalid worker local.toml [local.tune]"),
            "{label} must fail closed on unknown [local.tune] key: {err}"
        );
    }
}

#[test]
fn owner_host_exclusivity_applies_to_shutdown_and_slice_uploads() {
    let dir = std::env::temp_dir().join(format!(
        "accord_rpc_owner_excl_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let child = spawn_dummy_long_lived_child();
    let handoff = crate::agent_cmd::HandoffSecretFile::create(
        &crate::secrets::SecretString::new("aa".repeat(32)).unwrap(),
    )
    .unwrap();
    let slot = Mutex::new(Some(SupervisedWorkerSlot::subprocess(
        child,
        "host_alpha".into(),
        1,
        handoff,
    )));
    let mut active_upload = None;
    let sha = "22".repeat(32);

    for (label, req) in [
        ("ShutdownAgent", AgentControlReq::ShutdownAgent),
        (
            "BeginSliceUpload",
            AgentControlReq::BeginSliceUpload {
                slice_sha256: sha.clone(),
                expected_bytes: 16,
            },
        ),
        (
            "CommitSliceUpload",
            AgentControlReq::CommitSliceUpload { slice_sha256: sha },
        ),
    ] {
        let err = dispatch_agent_rpc(
            req,
            "island_1",
            "host_beta",
            b"secret-32-bytes-for-test-only!!!",
            &dir,
            "127.0.0.1".parse().unwrap(),
            None,
            None,
            &slot,
            &mut active_upload,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("BUSY"),
            "{label} from non-owner host must return BUSY, got: {err}"
        );
    }

    // Active worker owned by host_alpha must remain intact after rejected cross-host ShutdownAgent.
    assert!(slot.lock().unwrap().is_some());
    if let Some(mut s) = slot.lock().unwrap().take() {
        s.stop();
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn begin_slice_upload_rejects_zero_bytes_and_concurrent_overwrite() {
    let dir = std::env::temp_dir().join(format!(
        "accord_rpc_upload_guard_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();

    let slot = Mutex::new(None);
    let mut active_upload = None;
    let sha1 = "33".repeat(32);
    let sha2 = "44".repeat(32);

    let err_zero = dispatch_agent_rpc(
        AgentControlReq::BeginSliceUpload {
            slice_sha256: sha1.clone(),
            expected_bytes: 0,
        },
        "island_1",
        "host_alpha",
        b"secret-32-bytes-for-test-only!!!",
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        &slot,
        &mut active_upload,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err_zero.contains("expected_bytes"),
        "expected_bytes == 0 must be rejected, got: {err_zero}"
    );
    assert!(active_upload.is_none());

    dispatch_agent_rpc(
        AgentControlReq::BeginSliceUpload {
            slice_sha256: sha1.clone(),
            expected_bytes: 64,
        },
        "island_1",
        "host_alpha",
        b"secret-32-bytes-for-test-only!!!",
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        &slot,
        &mut active_upload,
    )
    .unwrap();
    assert_eq!(active_upload.as_ref().unwrap().slice_sha256, sha1);

    let err_dup = dispatch_agent_rpc(
        AgentControlReq::BeginSliceUpload {
            slice_sha256: sha2,
            expected_bytes: 64,
        },
        "island_1",
        "host_alpha",
        b"secret-32-bytes-for-test-only!!!",
        &dir,
        "127.0.0.1".parse().unwrap(),
        None,
        None,
        &slot,
        &mut active_upload,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err_dup.contains("already in progress"),
        "second BeginSliceUpload must fail without overwriting active upload, got: {err_dup}"
    );
    assert_eq!(active_upload.as_ref().unwrap().slice_sha256, sha1);

    drop(active_upload);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn pp_start_worker_rejects_remote_cache_dir_and_mmap_slab_dir_args() {
    let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!(
        "accord_rpc_pp_cache_guard_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let prev_home = std::env::var_os("ACCORD_HOME");
    // SAFETY: serialized by ACCORD_HOME_LOCK.
    unsafe { std::env::set_var("ACCORD_HOME", &dir) };
    struct RestoreHome(Option<std::ffi::OsString>, std::path::PathBuf);
    impl Drop for RestoreHome {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
                None => unsafe { std::env::remove_var("ACCORD_HOME") },
            }
            let _ = fs::remove_dir_all(&self.1);
        }
    }
    let _restore = RestoreHome(prev_home, dir.clone());

    let slot = Mutex::new(None);
    let mut active_upload = None;
    for (needle, args) in [
        ("--cache-dir", vec!["--cache-dir".into(), "/tmp/bad".into()]),
        ("--cache-dir", vec!["--cache-dir=/tmp/bad".into()]),
        ("--mmap-slab-dir", vec!["--mmap-slab-dir=/tmp/slabs".into()]),
    ] {
        let req = AgentControlReq::StartWorker {
            stage_id: 0,
            role: StageRole::Stage,
            first_layer: 0,
            end_layer: 2,
            manifest_id_hex: "11".repeat(32),
            slice_sha256_hex: "22".repeat(32),
            local_model_override: None,
            plan_epoch: 1,
            backend: "cpu".into(),
            device: 0,
            devices: vec![],
            device_vram_budgets: vec![],
            device_splits: vec![],
            wire_quant: "q8_0".into(),
            ctx_len: 1024,
            tap_layers: vec![],
            drafter: None,
            draft_slice_sha256: None,
            adapter_id: None,
            kv_cache: None,
            resource_box: accord_wire::ResourceBox::default(),
            engine_args: args,
            trace_stage: None,
            engine: None,
            group: None,
        };
        let err = dispatch_agent_rpc(
            req,
            "island_1",
            "host_alpha",
            b"secret-32-bytes-for-test-only!!!",
            &dir,
            "127.0.0.1".parse().unwrap(),
            None,
            None,
            &slot,
            &mut active_upload,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains(needle),
            "PP StartWorker must reject {needle}, got: {err}"
        );
    }
}

#[test]
fn clamp_worker_resource_box_never_raises_max_window_above_host() {
    let host_box = accord_wire::ResourceBox {
        max_window: Some(4),
        max_chunk: Some(512),
        ..Default::default()
    };
    let larger_worker = accord_wire::ResourceBox {
        max_window: Some(16),
        max_chunk: Some(256),
        ..Default::default()
    };
    let eff = clamp_worker_resource_box(&host_box, &larger_worker);
    assert_eq!(eff.max_window, Some(4));
    assert_eq!(eff.max_chunk, Some(256));

    let smaller_worker = accord_wire::ResourceBox {
        max_window: Some(2),
        ..Default::default()
    };
    assert_eq!(
        clamp_worker_resource_box(&host_box, &smaller_worker).max_window,
        Some(2)
    );

    let host_none = accord_wire::ResourceBox::default();
    assert_eq!(
        clamp_worker_resource_box(&host_none, &larger_worker).max_window,
        Some(16)
    );
}
