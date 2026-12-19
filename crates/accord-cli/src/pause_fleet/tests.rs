//! Unit and loopback tests for `SwappablePauseRuntime` and remote agent probe/reconnect.
//!
//! Role: verifies backend-before-fleet drop ordering, gateway 503/200 pause-resume transitions,
//! failed-resume recovery, idle-unload teardown, lock-free blocking drops, and remote probe checks.

use super::*;
use crate::gateway::{ChatMessage, GatewayConfig, GatewayServer, TurnStep};
use crate::probe::LocalProbeReport;
use crate::up_cluster_filter::LOCAL_ACRD_PROTOCOL_VERSION;
use accord_wire::{
    AgentControlReq, AgentControlRsp, AuthenticatedChannel, FrameBounds, StageRole,
};
use anyhow::bail;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

struct MockSession {
    epoch: usize,
    emitted: bool,
}

impl CompletionSession for MockSession {
    fn next_step(&mut self, _cancel: &AtomicBool) -> Result<TurnStep> {
        if !self.emitted {
            self.emitted = true;
            return Ok(TurnStep::Token(format!("gen-{}", self.epoch)));
        }
        Ok(TurnStep::Finished {
            finish_reason: "stop".to_string(),
        })
    }

    fn finalize_turn(&mut self) -> Result<()> {
        Ok(())
    }
}

struct TrackingBackend {
    epoch: usize,
    events: Arc<Mutex<Vec<String>>>,
    backend_drops: Arc<AtomicUsize>,
}

impl Drop for TrackingBackend {
    fn drop(&mut self) {
        self.backend_drops.fetch_add(1, Ordering::SeqCst);
        lock_or_recover(&self.events).push(format!("backend_drop:{}", self.epoch));
    }
}

impl CompletionBackend for TrackingBackend {
    fn count_prompt_tokens(&self, _req: &ChatCompletionRequest) -> Result<usize> {
        Ok(4)
    }

    fn start_turn(
        &self,
        _req: &ChatCompletionRequest,
        _owner_id: &str,
        _max_output_tokens: usize,
        _cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn CompletionSession>> {
        Ok(Box::new(MockSession {
            epoch: self.epoch,
            emitted: false,
        }))
    }
}

struct TrackingFleet {
    epoch: usize,
    events: Arc<Mutex<Vec<String>>>,
    fleet_drops: Arc<AtomicUsize>,
    block_on_drop: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
}

impl Drop for TrackingFleet {
    fn drop(&mut self) {
        if let Some((entered_tx, release_rx)) = self.block_on_drop.take() {
            let _ = entered_tx.send(());
            let _ = release_rx.recv_timeout(Duration::from_secs(5));
        }
        self.fleet_drops.fetch_add(1, Ordering::SeqCst);
        lock_or_recover(&self.events).push(format!("fleet_drop:{}", self.epoch));
    }
}

struct TestHarness {
    events: Arc<Mutex<Vec<String>>>,
    backend_drops: Arc<AtomicUsize>,
    fleet_drops: Arc<AtomicUsize>,
    respawn_calls: Arc<AtomicUsize>,
    next_gen: Arc<AtomicUsize>,
}

impl TestHarness {
    fn new() -> Self {
        Self {
            events: Arc::new(Mutex::new(Vec::new())),
            backend_drops: Arc::new(AtomicUsize::new(0)),
            fleet_drops: Arc::new(AtomicUsize::new(0)),
            respawn_calls: Arc::new(AtomicUsize::new(0)),
            next_gen: Arc::new(AtomicUsize::new(1)),
        }
    }

    fn make_bundle(&self) -> ActiveFleetBundle {
        let epoch = self.next_gen.fetch_add(1, Ordering::SeqCst);
        let backend = Arc::new(TrackingBackend {
            epoch,
            events: Arc::clone(&self.events),
            backend_drops: Arc::clone(&self.backend_drops),
        });
        let fleet = Box::new(TrackingFleet {
            epoch,
            events: Arc::clone(&self.events),
            fleet_drops: Arc::clone(&self.fleet_drops),
            block_on_drop: None,
        });
        ActiveFleetBundle::new(backend, fleet)
    }

    fn events_snapshot(&self) -> Vec<String> {
        lock_or_recover(&self.events).clone()
    }
}

fn simple_chat_req() -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: None,
        messages: vec![ChatMessage {
            role: "user".to_string(),
            content: "hello".to_string(),
            ..Default::default()
        }],
        max_tokens: Some(8),
        max_completion_tokens: None,
        stream: Some(false),
        temperature: Some(0.0),
        top_p: None,
        seed: None,
        ..Default::default()
    }
}

fn post_simple_chat(addr: SocketAddr) -> String {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    out
}

#[test]
fn on_pause_drops_backend_strictly_before_fleet_and_is_idempotent() {
    let h = TestHarness::new();
    let initial = h.make_bundle();
    let events = Arc::clone(&h.events);
    let backend_drops = Arc::clone(&h.backend_drops);
    let fleet_drops = Arc::clone(&h.fleet_drops);
    let next_gen = Arc::clone(&h.next_gen);
    let runtime = Arc::new(SwappablePauseRuntime::new(initial, move || {
        let epoch = next_gen.fetch_add(1, Ordering::SeqCst);
        Ok(ActiveFleetBundle::new(
            Arc::new(TrackingBackend {
                epoch,
                events: Arc::clone(&events),
                backend_drops: Arc::clone(&backend_drops),
            }),
            Box::new(TrackingFleet {
                epoch,
                events: Arc::clone(&events),
                fleet_drops: Arc::clone(&fleet_drops),
                block_on_drop: None,
            }),
        ))
    }));

    assert!(runtime.is_loaded());
    runtime.on_pause("manual").unwrap();
    assert!(!runtime.is_loaded());
    assert_eq!(h.events_snapshot(), vec!["backend_drop:1", "fleet_drop:1"]);

    // Second pause is an idempotent no-op.
    runtime.on_pause("manual").unwrap();
    assert_eq!(h.events_snapshot(), vec!["backend_drop:1", "fleet_drop:1"]);

    // Direct CompletionBackend calls while unloaded return an actionable `accord resume` error.
    let err = runtime
        .count_prompt_tokens(&simple_chat_req())
        .unwrap_err()
        .to_string();
    assert!(err.contains("accord resume"), "err={err}");
    let start_err = runtime
        .start_turn(&simple_chat_req(), "local", 8, Arc::new(AtomicBool::new(false)))
        .err()
        .expect("start_turn must fail while unloaded")
        .to_string();
    assert!(start_err.contains("accord resume"), "start_err={start_err}");
}

#[test]
fn gateway_returns_503_with_resume_hint_while_paused_and_200_after_resume() {
    let h = TestHarness::new();
    let initial = h.make_bundle();
    let events = Arc::clone(&h.events);
    let backend_drops = Arc::clone(&h.backend_drops);
    let fleet_drops = Arc::clone(&h.fleet_drops);
    let respawn_calls = Arc::clone(&h.respawn_calls);
    let next_gen = Arc::clone(&h.next_gen);

    let runtime = Arc::new(SwappablePauseRuntime::new(initial, move || {
        respawn_calls.fetch_add(1, Ordering::SeqCst);
        let epoch = next_gen.fetch_add(1, Ordering::SeqCst);
        Ok(ActiveFleetBundle::new(
            Arc::new(TrackingBackend {
                epoch,
                events: Arc::clone(&events),
                backend_drops: Arc::clone(&backend_drops),
            }),
            Box::new(TrackingFleet {
                epoch,
                events: Arc::clone(&events),
                fleet_drops: Arc::clone(&fleet_drops),
                block_on_drop: None,
            }),
        ))
    }));

    let cfg = GatewayConfig {
        bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        ..GatewayConfig::default()
    };
    let srv = Arc::new(
        GatewayServer::bind_with_pause_controller(
            cfg,
            Arc::clone(&runtime) as Arc<dyn CompletionBackend>,
            Some(Arc::clone(&runtime) as Arc<dyn PauseController>),
        )
        .unwrap(),
    );
    let addr = srv.local_addr();
    let hooks = srv.control_hooks();
    let shutdown = srv.shutdown_flag();
    let srv_bg = Arc::clone(&srv);
    let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown().unwrap());

    let r1 = post_simple_chat(addr);
    assert!(r1.starts_with("HTTP/1.1 200 OK"), "r1={r1}");
    assert!(r1.contains("gen-1"), "r1={r1}");

    hooks.on_pause().unwrap();
    assert!(srv.is_paused());
    assert!(!runtime.is_loaded());
    assert_eq!(h.events_snapshot(), vec!["backend_drop:1", "fleet_drop:1"]);

    let paused_rsp = post_simple_chat(addr);
    assert!(
        paused_rsp.starts_with("HTTP/1.1 503 Service Unavailable"),
        "paused_rsp={paused_rsp}"
    );
    assert!(
        paused_rsp.contains("accord resume"),
        "paused_rsp={paused_rsp}"
    );

    hooks.on_resume().unwrap();
    assert!(!srv.is_paused());
    assert!(runtime.is_loaded());
    assert_eq!(h.respawn_calls.load(Ordering::SeqCst), 1);

    // Calling on_resume again while already loaded is idempotent and does not respawn.
    runtime.on_resume().unwrap();
    assert_eq!(h.respawn_calls.load(Ordering::SeqCst), 1);

    let r2 = post_simple_chat(addr);
    assert!(r2.starts_with("HTTP/1.1 200 OK"), "r2={r2}");
    assert!(r2.contains("gen-2"), "r2={r2}");

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
    drop(srv);
    runtime.shutdown();
    assert_eq!(
        h.events_snapshot(),
        vec![
            "backend_drop:1",
            "fleet_drop:1",
            "backend_drop:2",
            "fleet_drop:2"
        ]
    );
}

#[test]
fn failed_on_resume_keeps_gateway_paused_and_recovers_on_retry() {
    let h = TestHarness::new();
    let initial = h.make_bundle();
    let events = Arc::clone(&h.events);
    let backend_drops = Arc::clone(&h.backend_drops);
    let fleet_drops = Arc::clone(&h.fleet_drops);
    let respawn_calls = Arc::clone(&h.respawn_calls);
    let next_gen = Arc::clone(&h.next_gen);

    let runtime = Arc::new(SwappablePauseRuntime::new(initial, move || {
        let attempt = respawn_calls.fetch_add(1, Ordering::SeqCst) + 1;
        if attempt == 1 {
            bail!("remote worker offline during first resume attempt");
        }
        let epoch = next_gen.fetch_add(1, Ordering::SeqCst);
        Ok(ActiveFleetBundle::new(
            Arc::new(TrackingBackend {
                epoch,
                events: Arc::clone(&events),
                backend_drops: Arc::clone(&backend_drops),
            }),
            Box::new(TrackingFleet {
                epoch,
                events: Arc::clone(&events),
                fleet_drops: Arc::clone(&fleet_drops),
                block_on_drop: None,
            }),
        ))
    }));

    let cfg = GatewayConfig {
        bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        ..GatewayConfig::default()
    };
    let srv = Arc::new(
        GatewayServer::bind_with_pause_controller(
            cfg,
            Arc::clone(&runtime) as Arc<dyn CompletionBackend>,
            Some(Arc::clone(&runtime) as Arc<dyn PauseController>),
        )
        .unwrap(),
    );
    let addr = srv.local_addr();
    let hooks = srv.control_hooks();
    let shutdown = srv.shutdown_flag();
    let srv_bg = Arc::clone(&srv);
    let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown().unwrap());

    hooks.on_pause().unwrap();
    assert!(srv.is_paused());
    assert!(!runtime.is_loaded());

    // First resume fails: gateway MUST remain paused and slot MUST remain None.
    let err = hooks.on_resume().unwrap_err().to_string();
    assert!(err.contains("remote worker offline"), "err={err}");
    assert!(srv.is_paused());
    assert!(!runtime.is_loaded());

    let still_paused = post_simple_chat(addr);
    assert!(
        still_paused.starts_with("HTTP/1.1 503 Service Unavailable"),
        "still_paused={still_paused}"
    );
    assert!(
        still_paused.contains("accord resume"),
        "still_paused={still_paused}"
    );

    // Second resume succeeds and restores 200 OK serving.
    hooks.on_resume().unwrap();
    assert!(!srv.is_paused());
    assert!(runtime.is_loaded());
    assert_eq!(h.respawn_calls.load(Ordering::SeqCst), 2);

    let recovered = post_simple_chat(addr);
    assert!(recovered.starts_with("HTTP/1.1 200 OK"), "rsp={recovered}");
    assert!(recovered.contains("gen-2"), "rsp={recovered}");

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn idle_unload_triggers_real_teardown_and_resume_respawns_cleanly() {
    let h = TestHarness::new();
    let initial = h.make_bundle();
    let events = Arc::clone(&h.events);
    let backend_drops = Arc::clone(&h.backend_drops);
    let fleet_drops = Arc::clone(&h.fleet_drops);
    let respawn_calls = Arc::clone(&h.respawn_calls);
    let next_gen = Arc::clone(&h.next_gen);

    let runtime = Arc::new(SwappablePauseRuntime::new(initial, move || {
        respawn_calls.fetch_add(1, Ordering::SeqCst);
        let epoch = next_gen.fetch_add(1, Ordering::SeqCst);
        Ok(ActiveFleetBundle::new(
            Arc::new(TrackingBackend {
                epoch,
                events: Arc::clone(&events),
                backend_drops: Arc::clone(&backend_drops),
            }),
            Box::new(TrackingFleet {
                epoch,
                events: Arc::clone(&events),
                fleet_drops: Arc::clone(&fleet_drops),
                block_on_drop: None,
            }),
        ))
    }));

    let cfg = GatewayConfig {
        bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
        idle_unload: Some(Duration::from_millis(500)),
        ..GatewayConfig::default()
    };
    let srv = Arc::new(
        GatewayServer::bind_with_pause_controller(
            cfg,
            Arc::clone(&runtime) as Arc<dyn CompletionBackend>,
            Some(Arc::clone(&runtime) as Arc<dyn PauseController>),
        )
        .unwrap(),
    );
    let addr = srv.local_addr();
    let hooks = srv.control_hooks();
    let shutdown = srv.shutdown_flag();
    let srv_bg = Arc::clone(&srv);
    let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown().unwrap());

    let deadline = Instant::now() + Duration::from_secs(5);
    while !srv.is_paused() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(15));
    }
    assert!(srv.is_paused(), "expected idle_unload to pause server");
    assert!(!runtime.is_loaded());
    assert_eq!(h.backend_drops.load(Ordering::SeqCst), 1);
    assert_eq!(h.fleet_drops.load(Ordering::SeqCst), 1);
    assert_eq!(h.events_snapshot(), vec!["backend_drop:1", "fleet_drop:1"]);

    let paused_rsp = post_simple_chat(addr);
    assert!(
        paused_rsp.starts_with("HTTP/1.1 503 Service Unavailable"),
        "paused_rsp={paused_rsp}"
    );

    hooks.on_resume().unwrap();
    assert!(!srv.is_paused());
    assert!(runtime.is_loaded());
    assert_eq!(h.respawn_calls.load(Ordering::SeqCst), 1);

    let ok_rsp = post_simple_chat(addr);
    assert!(ok_rsp.starts_with("HTTP/1.1 200 OK"), "ok_rsp={ok_rsp}");
    assert!(ok_rsp.contains("gen-2"), "ok_rsp={ok_rsp}");

    shutdown.store(true, Ordering::SeqCst);
    handle.join().unwrap();
}

#[test]
fn shutdown_and_drop_are_idempotent_in_running_and_paused_states() {
    // 1. Running state: explicit shutdown twice + Drop => single ordered teardown.
    let h_run = TestHarness::new();
    {
        let rt = SwappablePauseRuntime::new(h_run.make_bundle(), || {
            bail!("unexpected respawn")
        });
        rt.shutdown();
        rt.shutdown();
        assert!(!rt.is_loaded());
        assert_eq!(h_run.backend_drops.load(Ordering::SeqCst), 1);
        assert_eq!(h_run.fleet_drops.load(Ordering::SeqCst), 1);
    }
    assert_eq!(
        h_run.events_snapshot(),
        vec!["backend_drop:1", "fleet_drop:1"]
    );

    // 2. Paused state: pause + explicit shutdown + Drop => single ordered teardown.
    let h_paused = TestHarness::new();
    {
        let rt = SwappablePauseRuntime::new(h_paused.make_bundle(), || {
            bail!("unexpected respawn")
        });
        rt.on_pause("manual").unwrap();
        rt.shutdown();
        assert!(!rt.is_loaded());
    }
    assert_eq!(h_paused.backend_drops.load(Ordering::SeqCst), 1);
    assert_eq!(h_paused.fleet_drops.load(Ordering::SeqCst), 1);
    assert_eq!(
        h_paused.events_snapshot(),
        vec!["backend_drop:1", "fleet_drop:1"]
    );

    // 3. Implicit Drop without explicit shutdown => ordered teardown.
    let h_drop = TestHarness::new();
    {
        let _rt = SwappablePauseRuntime::new(h_drop.make_bundle(), || {
            bail!("unexpected respawn")
        });
    }
    assert_eq!(
        h_drop.events_snapshot(),
        vec!["backend_drop:1", "fleet_drop:1"]
    );
}

#[test]
fn slot_lock_is_never_held_during_blocking_teardown_or_respawn() {
    let h = TestHarness::new();
    let (drop_entered_tx, drop_entered_rx) = mpsc::channel();
    let (drop_release_tx, drop_release_rx) = mpsc::channel();
    let initial = ActiveFleetBundle::new(
        Arc::new(TrackingBackend {
            epoch: 1,
            events: Arc::clone(&h.events),
            backend_drops: Arc::clone(&h.backend_drops),
        }),
        Box::new(TrackingFleet {
            epoch: 1,
            events: Arc::clone(&h.events),
            fleet_drops: Arc::clone(&h.fleet_drops),
            block_on_drop: Some((drop_entered_tx, drop_release_rx)),
        }),
    );

    let (respawn_entered_tx, respawn_entered_rx) = mpsc::channel();
    let (respawn_release_tx, respawn_release_rx) = mpsc::channel();
    let respawn_entered_tx = Mutex::new(Some(respawn_entered_tx));
    let respawn_release_rx = Mutex::new(Some(respawn_release_rx));
    let events = Arc::clone(&h.events);
    let backend_drops = Arc::clone(&h.backend_drops);
    let fleet_drops = Arc::clone(&h.fleet_drops);

    let runtime = Arc::new(SwappablePauseRuntime::new(initial, move || {
        if let Some(tx) = lock_or_recover(&respawn_entered_tx).take() {
            let _ = tx.send(());
        }
        if let Some(rx) = lock_or_recover(&respawn_release_rx).take() {
            let _ = rx.recv_timeout(Duration::from_secs(5));
        }
        Ok(ActiveFleetBundle::new(
            Arc::new(TrackingBackend {
                epoch: 2,
                events: Arc::clone(&events),
                backend_drops: Arc::clone(&backend_drops),
            }),
            Box::new(TrackingFleet {
                epoch: 2,
                events: Arc::clone(&events),
                fleet_drops: Arc::clone(&fleet_drops),
                block_on_drop: None,
            }),
        ))
    }));

    // Pause blocks inside fleet::drop, yet `slot` is ALREADY unlocked and returns immediately!
    let rt_pause = Arc::clone(&runtime);
    let pause_thread = std::thread::spawn(move || rt_pause.on_pause("manual").unwrap());
    drop_entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("fleet drop entered");
    assert!(!runtime.is_loaded());
    assert!(runtime.count_prompt_tokens(&simple_chat_req()).is_err());
    drop_release_tx.send(()).unwrap();
    pause_thread.join().unwrap();

    // Resume blocks inside respawn(), yet `slot` is NOT held and `is_loaded()` returns immediately!
    let rt_resume = Arc::clone(&runtime);
    let resume_thread = std::thread::spawn(move || rt_resume.on_resume().unwrap());
    respawn_entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("respawn entered");
    assert!(!runtime.is_loaded());
    assert!(runtime.count_prompt_tokens(&simple_chat_req()).is_err());
    respawn_release_tx.send(()).unwrap();
    resume_thread.join().unwrap();
    assert!(runtime.is_loaded());
}

#[test]
fn authenticate_and_probe_remote_agent_validates_probe_and_rejects_missing_engine() {
    use accord_wire::{PeerCredentialPolicy, ReplayGuard, WireOp};
    use std::net::TcpListener;

    let secret = b"pause-fleet-test-agent-secret-32".to_vec();
    let bounds = FrameBounds::new(8192, 4, 4096, 16, 64).unwrap();
    let sample_hw = serde_json::to_string(&LocalProbeReport {
        os: "linux".into(),
        arch: "x86_64".into(),
        cpu_threads: 16,
        os_page_bytes: 4096,
        cpu: None,
        ram_total_bytes: 32 * 1024 * 1024 * 1024,
        ram_free_bytes: 24 * 1024 * 1024 * 1024,
        disks: Vec::new(),
        gpus: Vec::new(),
        peers: Vec::new(),
    })
    .unwrap();

    let spawn_mock_agent = |has_engine_bin: bool, hw_json: String, sec: Vec<u8>| {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let policy =
                PeerCredentialPolicy::host_to_stage("host_main", "worker_mini", StageRole::Stage);
            let mut replay = ReplayGuard::new(16);
            let mut ch = AuthenticatedChannel::accept_responder(
                stream,
                &sec,
                &policy,
                bounds,
                &mut replay,
            )
            .unwrap();
            let (hdr, payload) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(hdr.op, WireOp::AgentRpc);
            assert_eq!(
                AgentControlReq::decode(payload).unwrap(),
                AgentControlReq::Probe
            );
            let rsp = AgentControlRsp::Probe {
                island_id: "worker_mini".into(),
                has_engine_bin,
                cache_dir: "/tmp/accord_cache".into(),
                hardware_json: hw_json,
                max_active_stages: 2,
                protocol_version: Some(LOCAL_ACRD_PROTOCOL_VERSION.into()),
                accord_version: Some(env!("CARGO_PKG_VERSION").into()),
                plugins_json: None,
                worker_busy: false,
                active_group: None,
            };
            ch.send_frame(WireOp::AgentRpc, 0, &rsp.encode().unwrap())
                .unwrap();
        });
        (addr, handle)
    };

    // 1. Valid Probe with engine plugin succeeds and preserves max_active_stages.
    let (ok_addr, ok_h) = spawn_mock_agent(true, sample_hw.clone(), secret.clone());
    let ok_sock = TcpStream::connect(ok_addr).unwrap();
    let probed = authenticate_and_probe_remote_agent(
        ok_sock,
        ok_addr,
        "host_main",
        "worker_mini",
        secret.clone(),
        bounds,
    )
    .unwrap();
    assert_eq!(probed.max_active_stages, 2);
    assert_eq!(probed.session.probe.cpu_threads, 16);
    assert!(probed.version_warning.is_none());
    ok_h.join().unwrap();

    // 2. Remote without engine plugin fails closed with clear message.
    let (no_eng_addr, no_eng_h) = spawn_mock_agent(false, sample_hw, secret.clone());
    let no_eng_sock = TcpStream::connect(no_eng_addr).unwrap();
    let err = authenticate_and_probe_remote_agent(
        no_eng_sock,
        no_eng_addr,
        "host_main",
        "worker_mini",
        secret,
        bounds,
    )
    .err()
    .expect("missing engine must fail")
    .to_string();
    assert!(err.contains("engine plugin"), "err={err}");
    no_eng_h.join().unwrap();
}
