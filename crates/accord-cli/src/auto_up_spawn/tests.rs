//! Unit tests for parallel worker spawning, heartbeat fault isolation, and override precedence.

use super::*;
use crate::probe::LocalProbeReport;
use accord_wire::{AuthenticatedChannel, ResourceBox, StageRole, WireOp};
use std::net::TcpStream;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[test]
fn parallel_island_spawn_overlaps_independent_islands_and_preserves_order() {
    // Stage 0: host (local), Stage 1: remote_a, Stage 2: remote_b, Stage 3: remote_a
    let stages = [
        ("host_main", true),
        ("remote_a", false),
        ("remote_b", false),
        ("remote_a", false),
    ];
    let active = AtomicUsize::new(0);
    let max_concurrent = AtomicUsize::new(0);
    let remote_a_order = Mutex::new(Vec::<usize>::new());

    let start = Instant::now();
    let out = run_grouped_island_tasks(&stages, |idx| {
        let now_active = active.fetch_add(1, Ordering::SeqCst) + 1;
        max_concurrent.fetch_max(now_active, Ordering::SeqCst);
        let sleep_ms = match idx {
            0 => 90,
            1 => 45,
            2 => 100,
            3 => 45,
            _ => 10,
        };
        std::thread::sleep(Duration::from_millis(sleep_ms));
        if idx == 1 || idx == 3 {
            remote_a_order.lock().unwrap().push(idx);
        }
        active.fetch_sub(1, Ordering::SeqCst);
        Ok(format!("stage-{idx}"))
    })
    .unwrap();
    let elapsed = start.elapsed();

    assert_eq!(out, vec!["stage-0", "stage-1", "stage-2", "stage-3"]);
    assert_eq!(
        *remote_a_order.lock().unwrap(),
        vec![1, 3],
        "same-island remote stages MUST run sequentially in stage order"
    );
    assert!(
        max_concurrent.load(Ordering::SeqCst) >= 2,
        "independent islands MUST overlap concurrently"
    );
    // Sequential sum is 280ms; parallel max(90, 45+45, 100) ~ 100ms.
    assert!(
        elapsed < Duration::from_millis(240),
        "parallel spawn took {:?}, expected < 240ms",
        elapsed
    );
}

#[test]
fn parallel_island_spawn_returns_first_error_deterministically() {
    let stages = [("host_main", true), ("remote_a", false), ("remote_b", false)];
    let res: Result<Vec<usize>> = run_grouped_island_tasks(&stages, |idx| {
        if idx == 2 {
            bail!("remote_b failed");
        }
        std::thread::sleep(Duration::from_millis(20));
        Ok(idx)
    });
    let msg = res.unwrap_err().to_string();
    assert!(msg.contains("remote_b failed"), "unexpected error: {msg}");
}

#[test]
fn remote_tail_passes_draft_slice_sha256_in_start_worker() {
    use accord_engine::{ManifestBody, ManifestStageSpec};
    use accord_planner::{ComputeBacking, FourPoolUsage, StageRole as PlannerStageRole};
    use accord_wire::{ACRD_VERSION, ActivationQuant};

    let sha = "11".repeat(32);
    let draft_sha = "22".repeat(32);
    let secret = b"remote-tail-draft-secret-32bytes";
    let (peer_addr, client_ch, srv_handle) = spawn_authenticated_pair(secret);
    let mock_agent = std::thread::spawn(move || -> AgentControlReq {
        let mut server_ch = srv_handle.join().unwrap();
        let (hdr, pay) = server_ch.recv_frame().unwrap().unwrap();
        assert_eq!(hdr.op, accord_wire::WireOp::AgentRpc);
        let req = AgentControlReq::decode(pay).unwrap();
        let rsp = AgentControlRsp::WorkerStarted {
            stage_addr: "127.0.0.1:30599".into(),
            responder_id: "remote_a.stage_0".into(),
            edge_nonce_hex: hex_encode_32(&[0x55; 32]),
        };
        server_ch
            .send_frame(accord_wire::WireOp::AgentRpc, 0, &rsp.encode().unwrap())
            .unwrap();
        // Drain StopWorker/Shutdown on drop.
        let _ = server_ch.recv_frame();
        req
    });

    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "m".into(),
        arch: "qwen3moe".into(),
        source_shard_digests: vec![sha.clone()],
        auxiliary_digests: BTreeMap::from([("draft_model".into(), draft_sha.clone())]),
        hidden_dim: 64,
        hc_n: 1,
        wire_quant: ActivationQuant::Q8_0,
        stages: vec![ManifestStageSpec {
            stage_id: 0,
            island_id: "remote_a".into(),
            unit_id: "gpu1".into(),
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 4,
            slice_sha256: sha.clone(),
            owned_tap_layers: vec![],
            disk_spill: false,
        }],
    })
    .unwrap();
    let planned_stages = vec![StageAssignment {
        stage_id: "remote_a.gpu1".into(),
        island_id: "remote_a".into(),
        compute_id: "gpu1".into(),
        address: peer_addr.to_string(),
        role: PlannerStageRole::Leader,
        backing: ComputeBacking::DiscreteVram,
        tier: 1,
        is_uma: false,
        device_id: None,
        adapter_id: Some("cuda:0".into()),
        backend: Some("cuda".into()),
        device_index: 0,
        est_bw_bps: 400_000_000_000,
        first_layer: 0,
        end_layer: 4,
        pools: FourPoolUsage::default(),
        vram_used_bytes: 0,
        ram_used_bytes: 0,
        vram_cap_bytes: 0,
        ram_cap_bytes: 0,
        cache_cap_bytes: None,
        compute_work: 1,
    }];
    let manifest_id_hex = hex_encode_32(&manifest.manifest_id);
    let mut fleet = LiveWorkerFleet::new(BTreeMap::from([(
        "remote_a".to_string(),
        RemoteAgentSession {
            peer_addr,
            channel: client_ch,
            probe: dummy_probe_report(),
            plugins: vec![],
            island_secret: secret.to_vec(),
            broken_reason: None,
        },
    )]));
    let local_slices = BTreeMap::new();
    let island_engines = BTreeMap::new();
    let islands = BTreeMap::new();
    let ctx = ParallelSpawnContext {
        host_island: "host_main",
        group: Some("default"),
        islands: &islands,
        manifest: &manifest,
        manifest_id_hex: &manifest_id_hex,
        planned_stages: &planned_stages,
        coalesced_stages: &[],
        local_slice_paths: &local_slices,
        island_engines: &island_engines,
        engine_bin_override: None,
        local_engine_default: None,
        backend_override: None,
        secret_env: None,
        wire_quant_str: "q8_0",
        head_output: false,
        ctx_len: 4096,
        required_max_window: Some(8),
        owner_drafter_str: Some("dflash2"),
        other_drafter_str: Some("auto"),
        draft_info: Some((Path::new("draft.gguf"), &draft_sha)),
        kv_cache: None,
        trace_stage_log: None,
    };
    let targets = spawn_cluster_workers_parallel(&ctx, &mut fleet).unwrap();
    assert_eq!(targets.len(), 1);
    drop(fleet);
    let seen = mock_agent.join().unwrap();
    let AgentControlReq::StartWorker {
        drafter,
        draft_slice_sha256,
        ..
    } = seen
    else {
        panic!("expected StartWorker, got {seen:?}");
    };
    assert_eq!(drafter.as_deref(), Some("dflash2"));
    assert_eq!(draft_slice_sha256.as_deref(), Some(draft_sha.as_str()));
}

fn dummy_probe_report() -> LocalProbeReport {
    LocalProbeReport {
        os: "linux".into(),
        arch: "x86_64".into(),
        cpu_threads: 8,
        os_page_bytes: 4096,
        cpu: None,
        ram_total_bytes: 16 * 1024 * 1024 * 1024,
        ram_free_bytes: 8 * 1024 * 1024 * 1024,
        disks: vec![],
        gpus: vec![],
        peers: vec![],
    }
}

fn spawn_authenticated_pair(
    secret: &[u8],
) -> (
    SocketAddr,
    AuthenticatedChannel<TcpStream>,
    std::thread::JoinHandle<AuthenticatedChannel<TcpStream>>,
) {
    use accord_wire::{EdgeKind, FrameBounds, PeerCredentialPolicy, ReplayGuard};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let bounds = FrameBounds::new(8192, 4, 4096, 16, 64).unwrap();
    let srv_secret = secret.to_vec();
    let srv_handle = std::thread::spawn(move || {
        let (sock, _) = listener.accept().unwrap();
        let _ = sock.set_read_timeout(Some(Duration::from_secs(2)));
        let _ = sock.set_write_timeout(Some(Duration::from_secs(2)));
        let mut rg = ReplayGuard::default();
        let pol = PeerCredentialPolicy::host_to_stage("host_main", "remote_a", StageRole::Stage);
        AuthenticatedChannel::accept_responder(sock, &srv_secret, &pol, bounds, &mut rg).unwrap()
    });
    let cli_sock = TcpStream::connect(addr).unwrap();
    cli_sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    cli_sock.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
    let cli = AuthenticatedChannel::connect_initiator(
        cli_sock,
        secret,
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        "host_main",
        "remote_a",
        bounds,
    )
    .unwrap();
    (addr, cli, srv_handle)
}

#[test]
fn heartbeat_timeout_marks_session_broken_shuts_down_socket_and_blocks_reuse() {
    let secret = b"hb-timeout-test-secret-32-bytes!";
    let (addr, cli, srv_handle) = spawn_authenticated_pair(secret);
    let mut srv_ch = srv_handle.join().unwrap();

    let mut agents = BTreeMap::new();
    agents.insert(
        "remote_a".to_string(),
        RemoteAgentSession {
            peer_addr: addr,
            channel: cli,
            probe: dummy_probe_report(),
            plugins: vec![],
            island_secret: secret.to_vec(),
            broken_reason: None,
        },
    );
    let mut fleet = LiveWorkerFleet::new(agents);
    fleet.start_heartbeat_with_interval(Duration::from_millis(30), Duration::from_millis(80));

    // Server receives the Ping frame, stays silent (no Ping reply) so host heartbeat times out.
    let (hdr, _) = srv_ch.recv_frame().unwrap().expect("expected heartbeat Ping");
    assert_eq!(hdr.op, WireOp::Ping);

    // Wait until the heartbeat thread marks the session broken.
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let broken = fleet.remote_agents["remote_a"]
            .lock()
            .unwrap()
            .is_broken();
        if broken {
            break;
        }
        assert!(Instant::now() < deadline, "heartbeat did not mark silent session broken");
        std::thread::sleep(Duration::from_millis(15));
    }

    // Subsequent health check and RPC reuse MUST fail explicitly, and remote side must observe
    // clean socket shutdown (no StopWorker written on drop).
    {
        let mut rem = fleet.remote_agents["remote_a"].lock().unwrap();
        assert!(rem.is_broken());
        let health_err = rem.ensure_healthy().unwrap_err().to_string();
        assert!(
            health_err.contains("broken"),
            "expected broken health error, got: {health_err}"
        );
        let reuse_err = rem
            .channel
            .send_frame(WireOp::Ping, 0, b"reuse")
            .unwrap_err()
            .to_string();
        assert!(
            reuse_err.contains("poisoned"),
            "expected poisoned channel rejection, got: {reuse_err}"
        );
    }

    // Dropping fleet must NOT send StopWorker on the broken channel.
    drop(fleet);

    // Remote agent must observe EOF/disconnect (never a StopWorker frame).
    match srv_ch.recv_frame() {
        Ok(None) => {}
        Err(_) => {}
        Ok(Some((hdr, _))) => panic!("unexpected frame received after broken shutdown: {:?}", hdr.op),
    }
}

#[test]
fn heartbeat_eof_and_unexpected_reply_mark_session_broken() {
    let secret = b"hb-eof-op-test-secret-32-bytes!!";

    // 1. Clean EOF during heartbeat reply marks session broken.
    let (addr1, cli1, srv_handle1) = spawn_authenticated_pair(secret);
    let srv_ch1 = srv_handle1.join().unwrap();
    drop(srv_ch1);
    let mut sess1 = RemoteAgentSession {
        peer_addr: addr1,
        channel: cli1,
        probe: dummy_probe_report(),
        plugins: vec![],
        island_secret: secret.to_vec(),
        broken_reason: None,
    };
    probe_session_heartbeat("remote_eof", &mut sess1, Duration::from_millis(200));
    assert!(sess1.is_broken());
    assert!(sess1.ensure_healthy().is_err());

    // 2. Unexpected opcode in heartbeat reply marks session broken and shuts down socket.
    let (addr2, cli2, srv_handle2) = spawn_authenticated_pair(secret);
    let mut srv_ch2 = srv_handle2.join().unwrap();
    let responder = std::thread::spawn(move || {
        let (hdr, _) = srv_ch2.recv_frame().unwrap().unwrap();
        assert_eq!(hdr.op, WireOp::Ping);
        // Send wrong opcode (AgentRpc instead of Ping).
        let bogus = AgentControlRsp::UploadAck.encode().unwrap();
        srv_ch2.send_frame(WireOp::AgentRpc, 0, &bogus).unwrap();
        // After host marks broken and shuts down socket, next recv sees EOF/error.
        assert!(matches!(srv_ch2.recv_frame(), Ok(None) | Err(_)));
    });
    let mut sess2 = RemoteAgentSession {
        peer_addr: addr2,
        channel: cli2,
        probe: dummy_probe_report(),
        plugins: vec![],
        island_secret: secret.to_vec(),
        broken_reason: None,
    };
    probe_session_heartbeat("remote_bad_op", &mut sess2, Duration::from_millis(500));
    assert!(sess2.is_broken());
    let err_msg = sess2.ensure_healthy().unwrap_err().to_string();
    assert!(
        err_msg.contains("expected Ping reply"),
        "unexpected broken reason: {err_msg}"
    );
    responder.join().unwrap();
}

#[test]
fn resolve_remote_stage_addr_pins_peer_ip_and_rejects_port_zero() {
    let peer_ip: IpAddr = "192.0.2.10".parse().unwrap();

    // Different reported IP MUST be ignored and pinned to authenticated peer_ip.
    assert_eq!(
        resolve_remote_stage_addr(peer_ip, "198.51.100.9:31000").unwrap(),
        "192.0.2.10:31000".parse::<SocketAddr>().unwrap()
    );
    // Unspecified wildcard address uses authenticated peer_ip + reported port.
    assert_eq!(
        resolve_remote_stage_addr(peer_ip, "0.0.0.0:31000").unwrap(),
        "192.0.2.10:31000".parse::<SocketAddr>().unwrap()
    );
    // Port 0 MUST be rejected.
    assert!(resolve_remote_stage_addr(peer_ip, "192.0.2.10:0").is_err());
    assert!(resolve_remote_stage_addr(peer_ip, "0.0.0.0:0").is_err());
}

#[test]
fn resolves_per_island_max_chunk_and_engine_args_with_precedence() {
    let doc = r#"
        [cluster]
        host = "gpu_box"
        leader = "gpu_box.gpu1"

        [local]
        engine = "auto"
        engine_args = ["--cluster-local-host-only"]
        [local.tune]
        max_chunk = 512
        vram_reserve_mib = 1728
        cpu_cores = "18"

        [islands.gpu_box]
        address = "192.0.2.10:30550"
        [islands.gpu_box.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        [islands.gpu_box.tune]
        max_chunk = 1024

        [islands.edge_box]
        address = "192.0.2.11:30550"
        engine_args = ["--remote-explicit"]
        [islands.edge_box.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }
        [islands.edge_box.tune]
        max_chunk = 256
        "#;
    let cluster = accord_config::ClusterConfig::parse_accord_toml(doc)
        .unwrap()
        .validate()
        .unwrap();
    let host_local = accord_config::LocalConfig::parse_toml(
        r#"
            [local]
            engine = "auto"
            engine_args = ["--host-local-toml"]
            [local.tune]
            max_chunk = 384
            "#,
    )
    .unwrap();

    let overrides = resolve_cluster_island_overrides(
        &cluster,
        &host_local,
        &[],
        &ResourceBox::default(),
        &["--cli-only".into()],
    )
    .unwrap();
    // [islands.gpu_box.tune] max_chunk=1024 beats host local.toml 384 and cluster [local.tune] 512.
    assert_eq!(resolve_island_max_chunk("gpu_box", 512, &overrides), 1024);
    assert_eq!(overrides["gpu_box"].resource_box.vram_reserve_mib, Some(1728));
    assert_eq!(overrides["gpu_box"].resource_box.cpu_cores.as_deref(), Some("18"));
    // [islands.edge_box.tune] max_chunk=256 is preserved and Host-local cluster [local.tune]
    // / [local].engine_args NEVER leak onto remote islands.
    assert_eq!(resolve_island_max_chunk("edge_box", 512, &overrides), 256);
    assert_eq!(overrides["edge_box"].resource_box.vram_reserve_mib, None);
    assert_eq!(overrides["edge_box"].resource_box.cpu_cores, None);
    // Unknown island falls back to default_max_chunk.
    assert_eq!(resolve_island_max_chunk("unknown", 512, &overrides), 512);

    assert_eq!(
        overrides["gpu_box"].engine_args,
        vec!["--cluster-local-host-only", "--host-local-toml", "--cli-only"]
    );
    assert_eq!(overrides["edge_box"].engine_args, vec!["--remote-explicit"]);

    // CLI --tune max_chunk overrides only the Host island and does NOT leak onto remote islands.
    let cli_overrides = resolve_cluster_island_overrides(
        &cluster,
        &host_local,
        &["max_chunk=768".into(), "ram_keep_mib=8192".into()],
        &ResourceBox::default(),
        &[],
    )
    .unwrap();
    assert_eq!(resolve_island_max_chunk("gpu_box", 512, &cli_overrides), 768);
    assert_eq!(cli_overrides["gpu_box"].resource_box.ram_keep_mib, Some(8192));
    assert_eq!(resolve_island_max_chunk("edge_box", 512, &cli_overrides), 256);
    assert_eq!(cli_overrides["edge_box"].resource_box.ram_keep_mib, None);
}

#[test]
fn resolves_per_stage_heterogeneous_engine_precedence_for_local_and_remote_stages() {
    use accord_engine::{ManifestBody, ManifestStageSpec};
    use accord_planner::{ComputeBacking, FourPoolUsage, StageRole as PlannerStageRole};
    use accord_wire::{ACRD_VERSION, ActivationQuant};

    let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dir = std::env::temp_dir().join(format!(
        "accord_per_stage_eng_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let plugins_dir = dir.join("plugins");
    std::fs::create_dir_all(&plugins_dir).unwrap();

    #[cfg(windows)]
    let (exp_name, strata_name, def_name) = (
        "accord-engine-example.exe",
        "accord-engine-strata.exe",
        "accord-engine-default.exe",
    );
    #[cfg(not(windows))]
    let (exp_name, strata_name, def_name) = (
        "accord-engine-example",
        "accord-engine-strata",
        "accord-engine-default",
    );

    let cli_bin = dir.join("custom-cli-engine");
    let exp_bin = plugins_dir.join(exp_name);
    let strata_bin = plugins_dir.join(strata_name);
    let def_bin = plugins_dir.join(def_name);
    std::fs::write(&cli_bin, b"cli").unwrap();
    std::fs::write(&exp_bin, b"exp").unwrap();
    std::fs::write(&strata_bin, b"strata").unwrap();
    std::fs::write(&def_bin, b"def").unwrap();

    let prev_home = std::env::var_os("ACCORD_HOME");
    // SAFETY: serialized by ACCORD_HOME_LOCK.
    unsafe { std::env::set_var("ACCORD_HOME", &dir) };

    let doc = r#"
        [cluster]
        host = "dual_host"
        leader = "dual_host.gpu1"

        [islands.dual_host]
        address = "192.0.2.10:30550"
        engine = "accord-engine-example"
        [islands.dual_host.units]
        gpu1_vram = { use = true, budget = "14GiB" }
        gpu2_vram = { use = true, budget = "10GiB", engine = "accord-engine-strata" }

        [islands.auto_host]
        address = "192.0.2.11:30550"
        [islands.auto_host.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.remote_box]
        address = "192.0.2.12:30550"
        engine = "accord-engine-example"
        [islands.remote_box.units]
        gpu1_vram = { use = true, budget = "10GiB", engine = "accord-engine-strata" }
        gpu2_vram = { use = true, budget = "10GiB" }
        "#;
    let cluster = accord_config::ClusterConfig::parse_accord_toml(doc)
        .unwrap()
        .validate()
        .unwrap();
    let island_engines: BTreeMap<String, String> = cluster
        .islands
        .iter()
        .filter_map(|(id, isl)| isl.engine.clone().map(|e| (id.clone(), e)))
        .collect();

    let sha = "22".repeat(32);
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "m".into(),
        arch: "qwen3moe".into(),
        source_shard_digests: vec![sha.clone()],
        auxiliary_digests: BTreeMap::new(),
        hidden_dim: 64,
        hc_n: 1,
        wire_quant: ActivationQuant::Q8_0,
        stages: vec![
            ManifestStageSpec {
                stage_id: 0,
                island_id: "remote_box".into(),
                unit_id: "gpu1".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: sha.clone(),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1,
                island_id: "remote_box".into(),
                unit_id: "gpu2".into(),
                role: StageRole::Tail,
                first_layer: 2,
                end_layer: 4,
                slice_sha256: sha.clone(),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
        ],
    })
    .unwrap();
    let manifest_id_hex = hex_encode_32(&manifest.manifest_id);
    let local_slices = BTreeMap::new();

    // 1. Local precedence without CLI override: unit.engine > island.engine > local_engine_default.
    let ctx_no_cli = ParallelSpawnContext {
        host_island: "dual_host",
        group: Some("default"),
        islands: &cluster.islands,
        manifest: &manifest,
        manifest_id_hex: &manifest_id_hex,
        planned_stages: &[],
        coalesced_stages: &[],
        local_slice_paths: &local_slices,
        island_engines: &island_engines,
        engine_bin_override: None,
        local_engine_default: Some("accord-engine-default"),
        backend_override: None,
        secret_env: None,
        wire_quant_str: "q8_0",
        head_output: false,
        ctx_len: 4096,
        required_max_window: None,
        owner_drafter_str: None,
        other_drafter_str: None,
        draft_info: None,
        kv_cache: None,
        trace_stage_log: None,
    };
    assert_eq!(
        resolve_local_stage_engine_bin(&ctx_no_cli, "dual_host", "gpu1").unwrap(),
        exp_bin,
        "gpu1 inherits island.engine when unit.engine is unset"
    );
    assert_eq!(
        resolve_local_stage_engine_bin(&ctx_no_cli, "dual_host", "gpu2").unwrap(),
        strata_bin,
        "gpu2 unit.engine must override island.engine"
    );
    assert_eq!(
        resolve_local_stage_engine_bin(&ctx_no_cli, "auto_host", "gpu1").unwrap(),
        def_bin,
        "auto_host falls back to local_engine_default when both unit & island engine are unset"
    );

    // 2. CLI --engine override beats unit.engine, island.engine, and local_engine_default.
    let ctx_with_cli = ParallelSpawnContext {
        engine_bin_override: Some(&cli_bin),
        ..ctx_no_cli
    };
    assert_eq!(
        resolve_local_stage_engine_bin(&ctx_with_cli, "dual_host", "gpu1").unwrap(),
        cli_bin
    );
    assert_eq!(
        resolve_local_stage_engine_bin(&ctx_with_cli, "dual_host", "gpu2").unwrap(),
        cli_bin
    );

    // 3. Remote StartWorker RPC sends unit.engine.or(island.engine) per stage.
    let secret = b"remote-per-stage-engine-secret!!";
    let (addr, cli, srv_handle) = spawn_authenticated_pair(secret);
    let mut srv_ch = srv_handle.join().unwrap();
    let mock_agent = std::thread::spawn(move || -> Vec<Option<String>> {
        let mut seen_engines = Vec::new();
        for stage_idx in 0..2u16 {
            let (hdr, payload) = srv_ch.recv_frame().unwrap().unwrap();
            assert_eq!(hdr.op, WireOp::AgentRpc);
            let req = AgentControlReq::decode(payload).unwrap();
            let AgentControlReq::StartWorker { engine, stage_id, .. } = req else {
                panic!("expected StartWorker, got {req:?}");
            };
            assert_eq!(stage_id, stage_idx);
            seen_engines.push(engine);
            let rsp = AgentControlRsp::WorkerStarted {
                stage_addr: format!("127.0.0.1:{}", 31200 + stage_idx),
                responder_id: format!("remote_box.stage_{stage_idx}"),
                edge_nonce_hex: "aa".repeat(32),
            }
            .encode()
            .unwrap();
            srv_ch.send_frame(WireOp::AgentRpc, 0, &rsp).unwrap();
        }
        // Handle StopWorker on fleet drop cleanly.
        let _ = srv_ch.recv_frame();
        seen_engines
    });

    let mut agents = BTreeMap::new();
    agents.insert(
        "remote_box".to_string(),
        RemoteAgentSession {
            peer_addr: addr,
            channel: cli,
            probe: dummy_probe_report(),
            plugins: vec![],
            island_secret: secret.to_vec(),
            broken_reason: None,
        },
    );
    let mut fleet = LiveWorkerFleet::new(agents);
    let mk_stage = |cid: &str, idx: usize, first: usize, end: usize| StageAssignment {
        stage_id: format!("remote_box.{cid}"),
        island_id: "remote_box".into(),
        compute_id: cid.into(),
        address: "192.0.2.12:30550".into(),
        role: if idx == 0 {
            PlannerStageRole::Leader
        } else {
            PlannerStageRole::Worker
        },
        backing: ComputeBacking::DiscreteVram,
        tier: 1,
        is_uma: false,
        device_id: None,
        adapter_id: Some(format!("cuda:{idx}")),
        backend: Some("cuda".into()),
        device_index: idx,
        est_bw_bps: 400_000_000_000,
        first_layer: first,
        end_layer: end,
        pools: FourPoolUsage::default(),
        vram_used_bytes: 0,
        ram_used_bytes: 0,
        vram_cap_bytes: 10 * 1024 * 1024 * 1024,
        ram_cap_bytes: 0,
        cache_cap_bytes: None,
        compute_work: 1,
    };
    let planned = vec![mk_stage("gpu1", 0, 0, 2), mk_stage("gpu2", 1, 2, 4)];
    let ctx_remote = ParallelSpawnContext {
        planned_stages: &planned,
        ..ctx_no_cli
    };
    let targets = spawn_cluster_workers_parallel(&ctx_remote, &mut fleet).unwrap();
    assert_eq!(targets.len(), 2);
    assert_eq!(targets[0].edge_secret.len(), 32);
    assert_eq!(
        targets[0].edge_secret,
        derive_edge_secret(secret, &[0xaa; 32], 0).to_vec()
    );
    assert_eq!(targets[1].edge_secret.len(), 32);
    assert_eq!(
        targets[1].edge_secret,
        derive_edge_secret(secret, &[0xaa; 32], 1).to_vec()
    );
    drop(fleet);
    let seen = mock_agent.join().unwrap();
    assert_eq!(
        seen,
        vec![
            Some("accord-engine-strata".to_string()),
            Some("accord-engine-example".to_string()),
        ]
    );

    if let Some(prev) = prev_home {
        unsafe { std::env::set_var("ACCORD_HOME", prev) };
    } else {
        unsafe { std::env::remove_var("ACCORD_HOME") };
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn remote_start_worker_propagates_coalesced_devices_budgets_splits_and_unit_backend() {
    use crate::stage_coalesce::ResolvedStageEngine;
    use accord_engine::{ManifestBody, ManifestStageSpec};
    use accord_planner::{ComputeBacking, FourPoolUsage, StageRole as PlannerStageRole};
    use accord_wire::{ACRD_VERSION, ActivationQuant};

    const GIB: u64 = 1024 * 1024 * 1024;
    let doc = r#"
        [cluster]
        host = "host_pc"
        leader = "host_pc.gpu1"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.remote_box]
        address = "192.0.2.12:30550"
        engine = "accord-engine-strata"
        backend = "cuda"
        [islands.remote_box.units]
        gpu1_vram = { use = true, budget = "10GiB", layers = "0..18" }
        gpu2_vram = { use = true, budget = "14GiB", layers = "18..48" }
        "#;
    let cluster = accord_config::ClusterConfig::parse_accord_toml(doc)
        .unwrap()
        .validate()
        .unwrap();
    let island_engines: BTreeMap<String, String> = cluster
        .islands
        .iter()
        .filter_map(|(id, isl)| isl.engine.clone().map(|e| (id.clone(), e)))
        .collect();
    let sha = "33".repeat(32);
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "m".into(),
        arch: "qwen4exp".into(),
        source_shard_digests: vec![sha.clone()],
        auxiliary_digests: BTreeMap::new(),
        hidden_dim: 64,
        hc_n: 1,
        wire_quant: ActivationQuant::Q8_0,
        stages: vec![ManifestStageSpec {
            stage_id: 0,
            island_id: "remote_box".into(),
            unit_id: "gpu1+gpu2".into(),
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 48,
            slice_sha256: sha,
            owned_tap_layers: vec![],
            disk_spill: false,
        }],
    })
    .unwrap();
    let manifest_id_hex = hex_encode_32(&manifest.manifest_id);

    let mk_stage = |cid: &str, idx: usize, first: usize, end: usize, vram_gib: u64| StageAssignment {
        stage_id: format!("remote_box.{cid}"),
        island_id: "remote_box".into(),
        compute_id: cid.into(),
        address: "192.0.2.12:30550".into(),
        role: PlannerStageRole::Leader,
        backing: ComputeBacking::DiscreteVram,
        tier: 1,
        is_uma: false,
        device_id: None,
        adapter_id: Some(format!("cuda:{idx}")),
        backend: Some("cuda".into()),
        device_index: idx,
        est_bw_bps: 500_000_000_000,
        first_layer: first,
        end_layer: end,
        pools: FourPoolUsage::default(),
        vram_used_bytes: 0,
        ram_used_bytes: 0,
        vram_cap_bytes: vram_gib * GIB,
        ram_cap_bytes: 0,
        cache_cap_bytes: None,
        compute_work: 1,
    };
    let s0 = mk_stage("gpu1", 0, 0, 18, 10);
    let s1 = mk_stage("gpu2", 1, 18, 48, 14);
    let merged = mk_stage("gpu1+gpu2", 0, 0, 48, 24);
    let coalesced = vec![CoalescedStageLaunch {
        stage: merged.clone(),
        constituent_stages: vec![s0, s1],
        resolved_backend: "cuda".into(),
        devices: vec![0, 1],
        device_vram_budgets: vec![10 * GIB, 14 * GIB],
        device_splits: vec![18],
        manual_device_ranges: vec![(0, 18), (18, 48)],
        engine: ResolvedStageEngine {
            engine_identity: "remote:remote_box:named:accord-engine-strata".into(),
            engine_label: "accord-engine-strata".into(),
            local_bin: None,
            capabilities: None,
        },
    }];

    let secret = b"remote-coalesced-stage-secret!!!";
    let (addr, cli, srv_handle) = spawn_authenticated_pair(secret);
    let mut srv_ch = srv_handle.join().unwrap();
    let mock_agent = std::thread::spawn(move || -> AgentControlReq {
        let (hdr, payload) = srv_ch.recv_frame().unwrap().unwrap();
        assert_eq!(hdr.op, WireOp::AgentRpc);
        let req = AgentControlReq::decode(payload).unwrap();
        let rsp = AgentControlRsp::WorkerStarted {
            stage_addr: "127.0.0.1:31300".into(),
            responder_id: "remote_box.stage_0".into(),
            edge_nonce_hex: "aa".repeat(32),
        }
        .encode()
        .unwrap();
        srv_ch.send_frame(WireOp::AgentRpc, 0, &rsp).unwrap();
        let _ = srv_ch.recv_frame();
        req
    });

    let mut agents = BTreeMap::new();
    agents.insert(
        "remote_box".to_string(),
        RemoteAgentSession {
            peer_addr: addr,
            channel: cli,
            probe: dummy_probe_report(),
            plugins: vec![],
            island_secret: secret.to_vec(),
            broken_reason: None,
        },
    );
    let mut fleet = LiveWorkerFleet::new(agents);
    let local_slices = BTreeMap::new();
    let planned = vec![merged];
    let ctx = ParallelSpawnContext {
        host_island: "host_pc",
        group: Some("default"),
        islands: &cluster.islands,
        manifest: &manifest,
        manifest_id_hex: &manifest_id_hex,
        planned_stages: &planned,
        coalesced_stages: &coalesced,
        local_slice_paths: &local_slices,
        island_engines: &island_engines,
        engine_bin_override: None,
        local_engine_default: None,
        backend_override: None,
        secret_env: None,
        wire_quant_str: "q8_0",
        head_output: false,
        ctx_len: 8192,
        required_max_window: None,
        owner_drafter_str: None,
        other_drafter_str: None,
        draft_info: None,
        kv_cache: None,
        trace_stage_log: None,
    };
    let targets = spawn_cluster_workers_parallel(&ctx, &mut fleet).unwrap();
    assert_eq!(targets.len(), 1);
    assert_eq!(targets[0].edge_secret.len(), 32);
    assert_eq!(
        targets[0].edge_secret,
        derive_edge_secret(secret, &[0xaa; 32], 0).to_vec()
    );
    drop(fleet);
    let seen = mock_agent.join().unwrap();
    let AgentControlReq::StartWorker {
        backend,
        device,
        devices,
        device_vram_budgets,
        device_splits,
        engine,
        resource_box,
        ..
    } = seen
    else {
        panic!("expected StartWorker, got {seen:?}");
    };
    assert_eq!(backend, "cuda");
    assert_eq!(device, 0);
    assert_eq!(devices, vec![0, 1]);
    assert_eq!(device_vram_budgets, vec![10 * GIB, 14 * GIB]);
    assert_eq!(device_splits, vec![18]);
    assert_eq!(engine.as_deref(), Some("accord-engine-strata"));
    assert_eq!(resource_box.vram_budget_bytes, Some(24 * GIB));
    assert_eq!(resource_box.ram_budget_bytes, Some(0));
}

#[test]
fn remote_expert_workers_launch_write_multiline_keyfile_and_stop_on_fleet_drop() {
    use accord_config::ClusterConfig;
    use accord_engine::{ManifestBody, ManifestStageSpec};
    use accord_wire::{ACRD_VERSION, ActivationQuant};

    const GIB: u64 = 1024 * 1024 * 1024;
    let toml = r#"
        [cluster]
        host = "host_pc"
        leader = "host_pc.gpu1"
        wire_quant = "q8_0"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.ep_a]
        address = "192.0.2.11:30550"
        role = "expert"
        engine = "accord-engine-ep"
        engine_args = ["--extra-flag", "1"]
        [islands.ep_a.units]
        sys_ram = { use = true, by = "cpu", budget = "20GiB" }
        [islands.ep_a.tune]
        threads = "8"
        io_timeout_secs = "180"

        [islands.ep_b]
        address = "192.0.2.12:30550"
        role = "expert"
        backend = "vulkan"
        [islands.ep_b.units]
        gpu2_vram = { use = true, budget = "10GiB" }
        [islands.ep_b.tune]
        cpu_cores = "0-3"
    "#;
    let cluster = ClusterConfig::parse_accord_toml(toml)
        .unwrap()
        .validate()
        .unwrap();
    let overrides = resolve_cluster_island_overrides(
        &cluster,
        &accord_config::LocalConfig::default(),
        &[],
        &ResourceBox::default(),
        &[],
    )
    .unwrap();

    let sec_a = b"expert-island-a-secret-32-bytes!";
    let sec_b = b"expert-island-b-secret-32-bytes!";
    let nonce_a = [0x12u8; 32];
    let nonce_b = [0x34u8; 32];

    let (addr_a, cli_a, srv_a_h) = spawn_authenticated_pair(sec_a);
    let (addr_b, cli_b, srv_b_h) = spawn_authenticated_pair(sec_b);
    let srv_a = srv_a_h.join().unwrap();
    let srv_b = srv_b_h.join().unwrap();

    let spawn_mock_ep = |mut srv: AuthenticatedChannel<TcpStream>, port: u16, nonce: [u8; 32]| {
        std::thread::spawn(move || -> (AgentControlReq, bool) {
            let (hdr, payload) = srv.recv_frame().unwrap().unwrap();
            assert_eq!(hdr.op, WireOp::AgentRpc);
            let req = AgentControlReq::decode(payload).unwrap();
            let rsp = AgentControlRsp::WorkerStarted {
                stage_addr: format!("127.0.0.1:{port}"),
                responder_id: "accord-expert-worker".into(),
                edge_nonce_hex: hex_encode_32(&nonce),
            }
            .encode()
            .unwrap();
            srv.send_frame(WireOp::AgentRpc, 0, &rsp).unwrap();
            // Expect StopWorker when LiveWorkerFleet drops.
            let mut got_stop = false;
            if let Ok(Some((fh, pay))) = srv.recv_frame()
                && fh.op == WireOp::AgentRpc
                && matches!(AgentControlReq::decode(pay), Ok(AgentControlReq::StopWorker))
            {
                got_stop = true;
                let _ = srv.send_frame(
                    WireOp::AgentRpc,
                    0,
                    &AgentControlRsp::WorkerStopped.encode().unwrap(),
                );
            }
            (req, got_stop)
        })
    };

    let mock_a = spawn_mock_ep(srv_a, 31401, nonce_a);
    let mock_b = spawn_mock_ep(srv_b, 31402, nonce_b);

    let mut agents = BTreeMap::new();
    agents.insert(
        "ep_a".to_string(),
        RemoteAgentSession {
            peer_addr: addr_a,
            channel: cli_a,
            probe: dummy_probe_report(),
            plugins: vec![],
            island_secret: sec_a.to_vec(),
            broken_reason: None,
        },
    );
    agents.insert(
        "ep_b".to_string(),
        RemoteAgentSession {
            peer_addr: addr_b,
            channel: cli_b,
            probe: dummy_probe_report(),
            plugins: vec![],
            island_secret: sec_b.to_vec(),
            broken_reason: None,
        },
    );
    let mut fleet = LiveWorkerFleet::new(agents);
    let sha = "11".repeat(32);
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "m".into(),
        arch: "qwen3moe".into(),
        source_shard_digests: vec![sha.clone()],
        auxiliary_digests: BTreeMap::new(),
        hidden_dim: 64,
        hc_n: 1,
        wire_quant: ActivationQuant::Q8_0,
        stages: vec![ManifestStageSpec {
            stage_id: 0,
            island_id: "host_pc".into(),
            unit_id: "gpu1".into(),
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 4,
            slice_sha256: sha,
            owned_tap_layers: vec![],
            disk_spill: false,
        }],
    })
    .unwrap();
    let manifest_id_hex = hex_encode_32(&manifest.manifest_id);
    let local_slices = BTreeMap::new();
    let island_engines = BTreeMap::new();
    let ctx = ParallelSpawnContext {
        host_island: "host_pc",
        group: Some("home"),
        islands: &cluster.islands,
        manifest: &manifest,
        manifest_id_hex: &manifest_id_hex,
        planned_stages: &[],
        coalesced_stages: &[],
        local_slice_paths: &local_slices,
        island_engines: &island_engines,
        engine_bin_override: None,
        local_engine_default: None,
        backend_override: None,
        secret_env: None,
        wire_quant_str: "q8_0",
        head_output: false,
        ctx_len: 4096,
        required_max_window: None,
        owner_drafter_str: None,
        other_drafter_str: None,
        draft_info: None,
        kv_cache: None,
        trace_stage_log: None,
    };

    let ep_env = expert::launch_and_attach_expert_workers(&ctx, 1, &overrides, &mut fleet)
        .unwrap()
        .expect("should launch both remote expert islands");
    assert_eq!(ep_env.addrs_csv, "127.0.0.1:31401,127.0.0.1:31402");
    assert_eq!(ep_env.wire_quant, "q8_0");
    assert!(ep_env.secret_file_path.is_file());

    let expected_k_a = hex_encode_32(&derive_edge_secret(sec_a, &nonce_a, 0));
    let expected_k_b = hex_encode_32(&derive_edge_secret(sec_b, &nonce_b, 0));
    let key_lines: Vec<String> = std::fs::read_to_string(&ep_env.secret_file_path)
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(key_lines, vec![expected_k_a, expected_k_b]);

    let keyfile_path = ep_env.secret_file_path.clone();
    drop(fleet);
    assert!(
        !keyfile_path.exists(),
        "expert secret handoff file must be unlinked when LiveWorkerFleet drops"
    );

    let (req_a, stop_a) = mock_a.join().unwrap();
    let (req_b, stop_b) = mock_b.join().unwrap();
    assert!(stop_a, "ep_a must receive StopWorker on LiveWorkerFleet::drop");
    assert!(stop_b, "ep_b must receive StopWorker on LiveWorkerFleet::drop");
    assert_eq!(
        req_a,
        AgentControlReq::StartExpertWorker {
            backend: "cpu".into(),
            device: 0,
            threads: Some(8),
            max_ram_bytes: Some(20 * GIB),
            io_timeout_secs: Some(180),
            engine: Some("accord-engine-ep".into()),
            engine_args: vec!["--extra-flag".into(), "1".into()],
            group: Some("home".into()),
        }
    );
    assert_eq!(
        req_b,
        AgentControlReq::StartExpertWorker {
            backend: "vulkan".into(),
            device: 1,
            threads: Some(4),
            max_ram_bytes: Some(10 * GIB),
            io_timeout_secs: None,
            engine: None,
            engine_args: vec![],
            group: Some("home".into()),
        }
    );
}

#[test]
fn remote_expert_workers_reject_multi_local_stages_and_skip_zero_local_stages() {
    use accord_config::ClusterConfig;
    use accord_engine::{ManifestBody, ManifestStageSpec};
    use accord_wire::{ACRD_VERSION, ActivationQuant};

    let toml = r#"
        [cluster]
        host = "host_pc"
        leader = "host_pc.gpu1"

        [islands.host_pc]
        address = "192.0.2.10:30550"
        [islands.host_pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        gpu2_vram = { use = true, budget = "12GiB" }

        [islands.ep_a]
        address = "192.0.2.11:30550"
        role = "expert"
        [islands.ep_a.units]
        sys_ram = { use = true, by = "cpu", budget = "20GiB" }
    "#;
    let cluster = ClusterConfig::parse_accord_toml(toml)
        .unwrap()
        .validate()
        .unwrap();
    let sec_a = b"expert-guard-test-secret-32bytes";
    let (addr_a, cli_a, srv_a_h) = spawn_authenticated_pair(sec_a);
    let mut srv_a = srv_a_h.join().unwrap();

    // Server expects NO StartExpertWorker RPC (only StopWorker on fleet drop).
    let mock_ep = std::thread::spawn(move || -> bool {
        let mut saw_start_expert = false;
        while let Ok(Some((fh, pay))) = srv_a.recv_frame() {
            if fh.op == WireOp::AgentRpc {
                match AgentControlReq::decode(pay) {
                    Ok(AgentControlReq::StartExpertWorker { .. }) => {
                        saw_start_expert = true;
                        break;
                    }
                    Ok(AgentControlReq::StopWorker) => {
                        let _ = srv_a.send_frame(
                            WireOp::AgentRpc,
                            0,
                            &AgentControlRsp::WorkerStopped.encode().unwrap(),
                        );
                        break;
                    }
                    _ => break,
                }
            }
        }
        saw_start_expert
    });

    let mut agents = BTreeMap::new();
    agents.insert(
        "ep_a".to_string(),
        RemoteAgentSession {
            peer_addr: addr_a,
            channel: cli_a,
            probe: dummy_probe_report(),
            plugins: vec![],
            island_secret: sec_a.to_vec(),
            broken_reason: None,
        },
    );
    let mut fleet = LiveWorkerFleet::new(agents);
    let sha = "22".repeat(32);
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: ACRD_VERSION,
        model_id: "m".into(),
        arch: "qwen3moe".into(),
        source_shard_digests: vec![sha.clone()],
        auxiliary_digests: BTreeMap::new(),
        hidden_dim: 64,
        hc_n: 1,
        wire_quant: ActivationQuant::Q8_0,
        stages: vec![
            ManifestStageSpec {
                stage_id: 0,
                island_id: "host_pc".into(),
                unit_id: "gpu1".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: sha.clone(),
                owned_tap_layers: vec![],
                disk_spill: false,
            },
            ManifestStageSpec {
                stage_id: 1,
                island_id: "host_pc".into(),
                unit_id: "gpu2".into(),
                role: StageRole::Tail,
                first_layer: 2,
                end_layer: 4,
                slice_sha256: sha,
                owned_tap_layers: vec![],
                disk_spill: false,
            },
        ],
    })
    .unwrap();
    let manifest_id_hex = hex_encode_32(&manifest.manifest_id);
    let local_slices = BTreeMap::new();
    let island_engines = BTreeMap::new();
    let ctx = ParallelSpawnContext {
        host_island: "host_pc",
        group: Some("default"),
        islands: &cluster.islands,
        manifest: &manifest,
        manifest_id_hex: &manifest_id_hex,
        planned_stages: &[],
        coalesced_stages: &[],
        local_slice_paths: &local_slices,
        island_engines: &island_engines,
        engine_bin_override: None,
        local_engine_default: None,
        backend_override: None,
        secret_env: None,
        wire_quant_str: "q8_0",
        head_output: false,
        ctx_len: 4096,
        required_max_window: None,
        owner_drafter_str: None,
        other_drafter_str: None,
        draft_info: None,
        kv_cache: None,
        trace_stage_log: None,
    };

    // 1. local_stage_count > 1 fails closed with clear actionable error without launching EP workers.
    let err = expert::launch_and_attach_expert_workers(&ctx, 2, &BTreeMap::new(), &mut fleet)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("single local Host stage") && err.contains("2 local stages"),
        "unexpected error: {err}"
    );
    assert!(fleet.extra_handoff_files.is_empty());

    // 2. local_stage_count == 0 skips launching unused remote expert workers cleanly (returns Ok(None)).
    let skipped =
        expert::launch_and_attach_expert_workers(&ctx, 0, &BTreeMap::new(), &mut fleet).unwrap();
    assert!(skipped.is_none());
    assert!(fleet.extra_handoff_files.is_empty());

    drop(fleet);
    assert!(
        !mock_ep.join().unwrap(),
        "no StartExpertWorker RPC may be sent for local_stage_count == 0 or > 1"
    );
}

#[test]
fn extract_expert_launch_plan_applies_ios_metal_640mib_headroom_without_double_subtraction() {
    use crate::probe::{GpuDeviceReport, GpuGenId, GpuVendor, LocalProbeReport};
    use accord_config::ClusterConfig;

    const MIB: u64 = 1024 * 1024;
    let ipad_probe = LocalProbeReport {
        os: "ios".into(),
        arch: "aarch64".into(),
        cpu_threads: 8,
        os_page_bytes: 16384,
        cpu: None,
        ram_total_bytes: 8192 * MIB,
        ram_free_bytes: 4980 * MIB,
        disks: vec![],
        gpus: vec![GpuDeviceReport {
            id: "metal".into(),
            uuid: "metal:0".into(),
            pci_bus_id: String::new(),
            name: "Apple M3 GPU".into(),
            vram_total_bytes: 5461 * MIB,
            vram_free_bytes: 5461 * MIB,
            adapter_id: "metal:0".into(),
            backend: "metal".into(),
            device_index: 0,
            vendor: GpuVendor::Apple,
            gen_id: GpuGenId::AppleMetal,
            is_unified_memory: true,
            est_bw_bps: 100_000_000_000,
            has_dp4: true,
            subgroup_size: 32,
        }],
        peers: vec![],
    };

    let toml_margin = r#"
    [cluster]
    host = "pc"
    leader = "pc.gpu1"
    [islands.pc]
    address = "192.0.2.10:30550"
    [islands.pc.units]
    gpu1_vram = { use = true, budget = "14GiB" }
    [islands.ipad_ep]
    address = "192.0.2.55:30550"
    role = "expert"
    [islands.ipad_ep.units]
    metal_vram = { use = true, budget = "-640MiB" }
    "#;
    let norm_margin = ClusterConfig::parse_accord_toml(toml_margin)
        .unwrap()
        .validate()
        .unwrap();
    let plan_margin = expert::extract_expert_launch_plan(
        "ipad_ep",
        &norm_margin.islands["ipad_ep"],
        Some(&ipad_probe),
        &BTreeMap::new(),
        None,
    );
    assert_eq!(plan_margin.backend, "metal");
    assert_eq!(
        plan_margin.max_ram_bytes,
        Some(4821 * MIB),
        "iOS metal_vram -640MiB must resolve to 4,821 MiB with no double subtraction"
    );

    // free:100% is also capped at working_set - 640 MiB (4,821 MiB) on iOS and iPadOS Metal.
    let toml_100 = toml_margin.replace("budget = \"-640MiB\"", "budget = \"free:100%\"");
    let norm_100 = ClusterConfig::parse_accord_toml(&toml_100)
        .unwrap()
        .validate()
        .unwrap();
    let plan_100 = expert::extract_expert_launch_plan(
        "ipad_ep",
        &norm_100.islands["ipad_ep"],
        Some(&ipad_probe),
        &BTreeMap::new(),
        None,
    );
    assert_eq!(plan_100.backend, "metal");
    assert_eq!(plan_100.max_ram_bytes, Some(4821 * MIB));

    let mut ipados_probe = ipad_probe.clone();
    ipados_probe.os = "iPadOS".into();
    let plan_ipados_100 = expert::extract_expert_launch_plan(
        "ipad_ep",
        &norm_100.islands["ipad_ep"],
        Some(&ipados_probe),
        &BTreeMap::new(),
        None,
    );
    assert_eq!(plan_ipados_100.backend, "metal");
    assert_eq!(plan_ipados_100.max_ram_bytes, Some(4821 * MIB));

    // Explicit LeaveMargin(-256MiB) override is honored verbatim (5,461 - 256 = 5,205 MiB).
    let toml_override = toml_margin.replace("budget = \"-640MiB\"", "budget = \"-256MiB\"");
    let norm_override = ClusterConfig::parse_accord_toml(&toml_override)
        .unwrap()
        .validate()
        .unwrap();
    let plan_override = expert::extract_expert_launch_plan(
        "ipad_ep",
        &norm_override.islands["ipad_ep"],
        Some(&ipad_probe),
        &BTreeMap::new(),
        None,
    );
    assert_eq!(plan_override.backend, "metal");
    assert_eq!(plan_override.max_ram_bytes, Some((5461 - 256) * MIB));

    // macOS Metal is NOT capped by iOS 640 MiB rule (keeps full 5,461 MiB under free:100%).
    let mut mac_probe = ipad_probe;
    mac_probe.os = "macos".into();
    let plan_mac = expert::extract_expert_launch_plan(
        "ipad_ep",
        &norm_100.islands["ipad_ep"],
        Some(&mac_probe),
        &BTreeMap::new(),
        None,
    );
    assert_eq!(plan_mac.backend, "metal");
    assert_eq!(plan_mac.max_ram_bytes, Some(5461 * MIB));
}

#[test]
fn expert_wire_quant_normalizes_and_multi_expert_fails_closed_for_single_expert_host() {
    use crate::plugin_caps::PluginCapabilities;
    use accord_config::ClusterConfig;

    assert_eq!(expert::normalize_ep_wire_quant("Q8").unwrap(), "q8_0");
    assert_eq!(expert::normalize_ep_wire_quant("q8_0").unwrap(), "q8_0");
    assert_eq!(expert::normalize_ep_wire_quant("FP16").unwrap(), "f16");
    assert_eq!(expert::normalize_ep_wire_quant("BF16").unwrap(), "bf16");
    assert_eq!(expert::normalize_ep_wire_quant("fp32").unwrap(), "f32");
    assert!(expert::normalize_ep_wire_quant("int4").is_err());

    let unified_single = PluginCapabilities {
        plugin: "accord-engine-unified".into(),
        roles: vec!["head".into(), "stage".into(), "tail".into(), "expert".into()],
        ..Default::default()
    };
    expert::validate_host_engine_multi_expert(1, Some(&unified_single), "accord-engine-unified")
        .unwrap();
    let err = expert::validate_host_engine_multi_expert(
        2,
        Some(&unified_single),
        "accord-engine-unified",
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("at most 1"), "got: {err}");

    let capped_three = PluginCapabilities {
        plugin: "accord-engine-multi".into(),
        roles: vec!["head".into(), "stage".into(), "tail".into()],
        max_remote_experts: Some(3),
        ..Default::default()
    };
    expert::validate_host_engine_multi_expert(2, Some(&capped_three), "accord-engine-multi")
        .unwrap();
    assert!(
        expert::validate_host_engine_multi_expert(4, Some(&capped_three), "accord-engine-multi")
            .is_err()
    );

    // `cpu_cores` takes precedence over `threads` in extract_expert_launch_plan.
    let toml = r#"
[cluster]
host = "host_pc"
leader = "host_pc.gpu1"

[islands.host_pc]
address = "192.0.2.10:30550"
[islands.host_pc.units]
gpu1_vram = { use = true, budget = "12GiB" }

[islands.ep_a]
address = "192.0.2.11:30550"
role = "expert"
[islands.ep_a.units]
sys_ram = { use = true, by = "cpu", budget = "16GiB" }
[islands.ep_a.tune]
threads = "12"
cpu_cores = "0-5"
"#;
    let norm = ClusterConfig::parse_accord_toml(toml)
        .unwrap()
        .validate()
        .unwrap();
    let plan = expert::extract_expert_launch_plan(
        "ep_a",
        &norm.islands["ep_a"],
        None,
        &BTreeMap::new(),
        None,
    );
    assert_eq!(plan.threads, Some(6));
}

#[test]
fn non_owner_stage_receives_auto_or_none_drafter_and_max_window_args() {
    use crate::worker_launch::{WorkerLaunchSpec, build_worker_argv};
    use accord_engine::{ManifestBody, ManifestStageSpec};
    use accord_planner::{ComputeBacking, FourPoolUsage, StageRole as PlannerStageRole};
    use accord_wire::{ACRD_VERSION, ActivationQuant};

    let sha = "11".repeat(32);
    let draft_sha = "22".repeat(32);
    let secret = b"non-owner-drafter-secret-32bytes";

    // Exercise actual `spawn_cluster_workers_parallel` with 2 remote stages (TailOutput):
    // Stage 0 (non-owner) and Stage 1 (Tail owner) both on `remote_a` sequential RPC channel.
    let spawn_two_remote_and_collect =
        |required_max_window: Option<u32>,
         owner_drafter_str: Option<&str>,
         other_drafter_str: Option<&str>| {
            let (peer_addr, client_ch, srv_handle) = spawn_authenticated_pair(secret);
            let mock_agent = std::thread::spawn(move || -> Vec<AgentControlReq> {
                let mut server_ch = srv_handle.join().unwrap();
                let mut seen = Vec::new();
                for stage_id in 0..2u16 {
                    let (hdr, pay) = server_ch.recv_frame().unwrap().unwrap();
                    assert_eq!(hdr.op, accord_wire::WireOp::AgentRpc);
                    seen.push(AgentControlReq::decode(pay).unwrap());
                    let rsp = AgentControlRsp::WorkerStarted {
                        stage_addr: format!("127.0.0.1:{}", 30610 + stage_id),
                        responder_id: format!("remote_a.stage_{stage_id}"),
                        edge_nonce_hex: hex_encode_32(&[0x66 + stage_id as u8; 32]),
                    };
                    server_ch
                        .send_frame(accord_wire::WireOp::AgentRpc, 0, &rsp.encode().unwrap())
                        .unwrap();
                }
                let _ = server_ch.recv_frame();
                seen
            });

            let manifest = ClusterManifest::from_body(ManifestBody {
                protocol_version: ACRD_VERSION,
                model_id: "m".into(),
                arch: "qwen35moe".into(),
                source_shard_digests: vec![sha.clone()],
                auxiliary_digests: BTreeMap::from([("draft_model".into(), draft_sha.clone())]),
                hidden_dim: 64,
                hc_n: 1,
                wire_quant: ActivationQuant::Q8_0,
                stages: vec![
                    ManifestStageSpec {
                        stage_id: 0,
                        island_id: "remote_a".into(),
                        unit_id: "gpu0".into(),
                        role: StageRole::Head,
                        first_layer: 0,
                        end_layer: 24,
                        slice_sha256: sha.clone(),
                        owned_tap_layers: vec![],
                        disk_spill: false,
                    },
                    ManifestStageSpec {
                        stage_id: 1,
                        island_id: "remote_a".into(),
                        unit_id: "gpu1".into(),
                        role: StageRole::Tail,
                        first_layer: 24,
                        end_layer: 48,
                        slice_sha256: sha.clone(),
                        owned_tap_layers: vec![],
                        disk_spill: false,
                    },
                ],
            })
            .unwrap();
            let mk_planned = |unit: &str, role: PlannerStageRole, first: usize, end: usize| {
                StageAssignment {
                    stage_id: format!("remote_a.{unit}"),
                    island_id: "remote_a".into(),
                    compute_id: unit.into(),
                    address: peer_addr.to_string(),
                    role,
                    backing: ComputeBacking::DiscreteVram,
                    tier: 1,
                    is_uma: false,
                    device_id: None,
                    adapter_id: Some("cuda:0".into()),
                    backend: Some("cuda".into()),
                    device_index: 0,
                    est_bw_bps: 400_000_000_000,
                    first_layer: first,
                    end_layer: end,
                    pools: FourPoolUsage::default(),
                    vram_used_bytes: 0,
                    ram_used_bytes: 0,
                    vram_cap_bytes: 0,
                    ram_cap_bytes: 0,
                    cache_cap_bytes: None,
                    compute_work: 1,
                }
            };
            let planned_stages = vec![
                mk_planned("gpu0", PlannerStageRole::Leader, 0, 24),
                mk_planned("gpu1", PlannerStageRole::Worker, 24, 48),
            ];
            let manifest_id_hex = hex_encode_32(&manifest.manifest_id);
            let mut fleet = LiveWorkerFleet::new(BTreeMap::from([(
                "remote_a".to_string(),
                RemoteAgentSession {
                    peer_addr,
                    channel: client_ch,
                    probe: dummy_probe_report(),
                    plugins: vec![],
                    island_secret: secret.to_vec(),
                    broken_reason: None,
                },
            )]));
            let local_slices = BTreeMap::new();
            let island_engines = BTreeMap::new();
            let islands = BTreeMap::new();
            let ctx = ParallelSpawnContext {
                host_island: "host_main",
                group: Some("default"),
                islands: &islands,
                manifest: &manifest,
                manifest_id_hex: &manifest_id_hex,
                planned_stages: &planned_stages,
                coalesced_stages: &[],
                local_slice_paths: &local_slices,
                island_engines: &island_engines,
                engine_bin_override: None,
                local_engine_default: None,
                backend_override: None,
                secret_env: None,
                wire_quant_str: "q8_0",
                head_output: false,
                ctx_len: 4096,
                required_max_window,
                owner_drafter_str,
                other_drafter_str,
                draft_info: owner_drafter_str
                    .filter(|&d| d != "none")
                    .map(|_| (Path::new("draft.gguf"), draft_sha.as_str())),
                kv_cache: None,
                trace_stage_log: None,
            };
            let targets = spawn_cluster_workers_parallel(&ctx, &mut fleet).unwrap();
            assert_eq!(targets.len(), 2);
            drop(fleet);
            mock_agent.join().unwrap()
        };

    // 1. DFlash2 active: non-owner Stage 0 receives `drafter = Some("auto")` + `max_window = Some(8)`.
    let df2_reqs = spawn_two_remote_and_collect(Some(8), Some("dflash2"), Some("auto"));
    let AgentControlReq::StartWorker {
        drafter: df2_non_owner_drafter,
        resource_box: df2_non_owner_rb,
        draft_slice_sha256: df2_non_owner_draft_sha,
        ..
    } = &df2_reqs[0]
    else {
        panic!("expected StartWorker for stage 0");
    };
    assert_eq!(df2_non_owner_drafter.as_deref(), Some("auto"));
    assert_eq!(df2_non_owner_rb.max_window, Some(8));
    assert_eq!(*df2_non_owner_draft_sha, None);

    let df2_argv = build_worker_argv(&WorkerLaunchSpec {
        stage_addr: "127.0.0.1:30610".parse().unwrap(),
        responder_id: "remote_a.stage_0",
        model_path: Path::new("slice_0.gguf"),
        stage_id: 0,
        role: StageRole::Head,
        head_output: false,
        first_layer: 0,
        end_layer: 24,
        manifest_id_hex: &"aa".repeat(32),
        slice_sha256_hex: &sha,
        plan_epoch: 1,
        backend: "cuda",
        device: 0,
        devices: &[],
        device_vram_budgets: &[],
        device_splits: &[],
        wire_quant: "q8_0",
        ctx_len: 4096,
        kv_cache: None,
        tap_layers: &[],
        drafter: df2_non_owner_drafter.as_deref(),
        draft_model: None,
        resource_box: df2_non_owner_rb,
        engine_args: &[],
        trace_stage: false,
        trace_stage_log: None,
        io_timeout_secs: None,
    })
    .unwrap();
    assert!(df2_argv.windows(2).any(|w| w == ["--drafter", "auto"]));
    assert!(df2_argv.windows(2).any(|w| w == ["--max-window", "8"]));

    // 2. MTP active: non-owner Stage 0 receives `drafter = Some("auto")` + `max_window = Some(5)`.
    let mtp_reqs = spawn_two_remote_and_collect(Some(5), Some("mtp"), Some("auto"));
    let AgentControlReq::StartWorker {
        drafter: mtp_non_owner_drafter,
        resource_box: mtp_non_owner_rb,
        ..
    } = &mtp_reqs[0]
    else {
        panic!("expected StartWorker for stage 0");
    };
    assert_eq!(mtp_non_owner_drafter.as_deref(), Some("auto"));
    assert_eq!(mtp_non_owner_rb.max_window, Some(5));

    // 3. Drafting disabled (`--drafter none` / `auto` without drafter):
    //    non-owner Stage 0 receives `drafter = Some("none")` AND `max_window = Some(1)`
    //    (even if `required_max_window` was omitted as `None`).
    for req_win in [Some(1), None] {
        let none_reqs = spawn_two_remote_and_collect(req_win, Some("none"), Some("none"));
        let AgentControlReq::StartWorker {
            drafter: none_non_owner_drafter,
            resource_box: none_non_owner_rb,
            ..
        } = &none_reqs[0]
        else {
            panic!("expected StartWorker for stage 0");
        };
        assert_eq!(none_non_owner_drafter.as_deref(), Some("none"));
        assert_eq!(none_non_owner_rb.max_window, Some(1));

        let none_argv = build_worker_argv(&WorkerLaunchSpec {
            stage_addr: "127.0.0.1:30610".parse().unwrap(),
            responder_id: "remote_a.stage_0",
            model_path: Path::new("slice_0.gguf"),
            stage_id: 0,
            role: StageRole::Head,
            head_output: false,
            first_layer: 0,
            end_layer: 24,
            manifest_id_hex: &"aa".repeat(32),
            slice_sha256_hex: &sha,
            plan_epoch: 1,
            backend: "cuda",
            device: 0,
            devices: &[],
            device_vram_budgets: &[],
            device_splits: &[],
            wire_quant: "q8_0",
            ctx_len: 4096,
            kv_cache: None,
            tap_layers: &[],
            drafter: none_non_owner_drafter.as_deref(),
            draft_model: None,
            resource_box: none_non_owner_rb,
            engine_args: &[],
            trace_stage: false,
            trace_stage_log: None,
            io_timeout_secs: None,
        })
        .unwrap();
        assert!(none_argv.windows(2).any(|w| w == ["--drafter", "none"]));
        assert!(none_argv.windows(2).any(|w| w == ["--max-window", "1"]));
    }
}
