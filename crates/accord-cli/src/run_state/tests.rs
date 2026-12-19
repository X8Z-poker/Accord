//! Unit tests for local runtime state files, PID liveness, and loopback control commands.
//!
//! Role: verifies debug redaction, stale dead-PID auto-cleanup, duplicate-up guarding,
//! `STATUS`/`PAUSE`/`RESUME`/`STOP` loopback roundtrips, legacy JSON compat, and idle timers.

use super::*;
use crate::keystore::write_secret_json_0600;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_run_dir(tag: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "accord_run_state_{tag}_{}_{}",
        std::process::id(),
        seq
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

struct MockHooks {
    paused: AtomicBool,
    idle_secs: AtomicU64,
    fail_pause: AtomicBool,
}

impl ControlHooks for MockHooks {
    fn on_pause(&self) -> Result<()> {
        if self.fail_pause.load(Ordering::Relaxed) {
            bail!("busy turn in progress");
        }
        self.paused.store(true, Ordering::SeqCst);
        Ok(())
    }
    fn on_resume(&self) -> Result<()> {
        self.paused.store(false, Ordering::SeqCst);
        Ok(())
    }
    fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }
    fn idle_secs(&self) -> u64 {
        self.idle_secs.load(Ordering::Relaxed)
    }
}

#[test]
fn pid_liveness_and_debug_redaction() {
    assert!(is_pid_alive(std::process::id()));
    assert!(!is_pid_alive(0));
    assert!(!is_pid_alive(u32::MAX - 3));

    let st = UpRunState {
        pid: 123,
        started_unix_ms: 1,
        group: "default".into(),
        gateway_bind: "127.0.0.1:8080".into(),
        model: "demo".into(),
        control_addr: "127.0.0.1:45000".into(),
        control_token_hex: "ab".repeat(32),
        paused: false,
        idle_unload_secs: Some(600),
        stages: Vec::new(),
    };
    let dbg = format!("{st:?}");
    assert!(dbg.contains("[REDACTED]"));
    assert!(!dbg.contains(&"ab".repeat(8)));

    let ag = AgentRunState {
        pid: 456,
        started_unix_ms: 2,
        bind: "0.0.0.0:30550".into(),
        groups: vec!["default".into(), "lab".into()],
        control_addr: "127.0.0.1:45001".into(),
        control_token_hex: "cd".repeat(32),
    };
    let adbg = format!("{ag:?}");
    assert!(adbg.contains("[REDACTED]"));
    assert!(!adbg.contains(&"cd".repeat(8)));
}

#[test]
fn stale_pid_files_are_auto_cleaned_and_duplicate_up_guard_enforced() {
    let dir = temp_run_dir("stale_dup");
    let stale = UpRunState {
        pid: u32::MAX - 5,
        started_unix_ms: 100,
        group: "default".into(),
        gateway_bind: "127.0.0.1:8080".into(),
        model: "old-model".into(),
        control_addr: "127.0.0.1:59999".into(),
        control_token_hex: "11".repeat(32),
        paused: false,
        idle_unload_secs: None,
        stages: Vec::new(),
    };
    write_secret_json_0600(&dir.join(UP_STATE_FILE), &stale).unwrap();
    assert!(dir.join(UP_STATE_FILE).exists());

    // Stale dead PID is cleaned automatically on load.
    assert!(load_live_up_state_in(&dir).unwrap().is_none());
    assert!(!dir.join(UP_STATE_FILE).exists());

    // Live PID triggers duplicate guard with actionable hint.
    let shutdown = Arc::new(AtomicBool::new(false));
    let srv = LocalControlServer::start_for_up_in(
        &dir,
        UpControlMeta {
            group: "default".into(),
            gateway_bind: "127.0.0.1:8080".into(),
            model: "live-model".into(),
            idle_unload_secs: Some(300),
            stages: Vec::new(),
        },
        Arc::clone(&shutdown),
        None,
    )
    .unwrap();
    let err = guard_no_duplicate_up_in(&dir, &"127.0.0.1:8080".parse().unwrap())
        .unwrap_err()
        .to_string();
    assert!(err.contains("already running"), "err={err}");
    assert!(err.contains("accord down"), "err={err}");

    // Dropping LocalControlServer removes up.json cleanly.
    drop(srv);
    assert!(!dir.join(UP_STATE_FILE).exists());
    guard_no_duplicate_up_in(&dir, &"127.0.0.1:8080".parse().unwrap()).unwrap();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn control_server_auth_pause_resume_status_stop_and_raii_cleanup() {
    let dir = temp_run_dir("ctl_roundtrip");
    let shutdown = Arc::new(AtomicBool::new(false));
    let hooks = Arc::new(MockHooks {
        paused: AtomicBool::new(false),
        idle_secs: AtomicU64::new(42),
        fail_pause: AtomicBool::new(false),
    });
    let srv = LocalControlServer::start_for_up_in(
        &dir,
        UpControlMeta {
            group: "office".into(),
            gateway_bind: "127.0.0.1:8080".into(),
            model: "qwen-test".into(),
            idle_unload_secs: Some(600),
            stages: vec![StagePlacementView {
                stage_id: 0,
                island_id: "host_main".into(),
                compute_id: "gpu1".into(),
                first_layer: 0,
                end_layer: 40,
                vram_used_bytes: 14 * 1024 * 1024 * 1024,
                ram_used_bytes: 18 * 1024 * 1024 * 1024,
            }],
        },
        Arc::clone(&shutdown),
        Some(hooks.clone()),
    )
    .unwrap();

    let loaded = load_live_up_state_in(&dir).unwrap().expect("live up.json");
    let bad_token = "00".repeat(32);
    let auth_err = send_control_command(
        &loaded.control_addr,
        &bad_token,
        "STATUS",
        Duration::from_secs(2),
    )
    .unwrap_err()
    .to_string();
    assert!(auth_err.contains("unauthorized"), "auth_err={auth_err}");

    let st1 = query_live_up_status_in(&dir, Duration::from_secs(2))
        .unwrap()
        .expect("status");
    assert_eq!(st1.state, "running");
    assert_eq!(st1.group, "office");
    assert_eq!(st1.model, "qwen-test");
    assert_eq!(st1.idle_secs, 42);
    assert_eq!(st1.idle_unload_secs, Some(600));
    assert_eq!(st1.remaining_idle_secs, Some(558));
    assert_eq!(st1.stages.len(), 1);
    assert_eq!(st1.stages[0].island_id, "host_main");

    // PAUSE hook error propagates cleanly.
    hooks.fail_pause.store(true, Ordering::Relaxed);
    let pause_err = send_control_command(
        &loaded.control_addr,
        &loaded.control_token_hex,
        "PAUSE",
        Duration::from_secs(2),
    )
    .unwrap_err()
    .to_string();
    assert!(pause_err.contains("busy turn"), "pause_err={pause_err}");

    // PAUSE succeeds when idle.
    hooks.fail_pause.store(false, Ordering::Relaxed);
    send_control_command(
        &loaded.control_addr,
        &loaded.control_token_hex,
        "PAUSE",
        Duration::from_secs(2),
    )
    .unwrap();
    let st2 = query_live_up_status_in(&dir, Duration::from_secs(2))
        .unwrap()
        .expect("paused status");
    assert_eq!(st2.state, "paused");
    assert_eq!(st2.remaining_idle_secs, None);
    assert_eq!(st2.stages.len(), 1);
    assert!(load_live_up_state_in(&dir).unwrap().unwrap().paused);

    // RESUME clears paused state.
    send_control_command(
        &loaded.control_addr,
        &loaded.control_token_hex,
        "RESUME",
        Duration::from_secs(2),
    )
    .unwrap();
    let st3 = query_live_up_status_in(&dir, Duration::from_secs(2))
        .unwrap()
        .expect("resumed status");
    assert_eq!(st3.state, "running");
    assert!(!load_live_up_state_in(&dir).unwrap().unwrap().paused);

    // STOP flips shutdown flag cleanly.
    assert!(!shutdown.load(Ordering::SeqCst));
    let stop_res = stop_local_up_in(&dir, Duration::from_secs(2)).unwrap();
    assert_eq!(
        stop_res,
        LocalStopOutcome::StoppedGracefully {
            pid: std::process::id()
        }
    );
    assert!(shutdown.load(Ordering::SeqCst));

    drop(srv);
    assert!(!dir.join(UP_STATE_FILE).exists());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn agent_control_server_stop_and_stale_cleanup() {
    let dir = temp_run_dir("agent_ctl");
    let shutdown = Arc::new(AtomicBool::new(false));
    let srv = LocalControlServer::start_for_agent_in(
        &dir,
        "0.0.0.0:30550".into(),
        vec!["default".into(), "lab".into()],
        Arc::clone(&shutdown),
    )
    .unwrap();
    let loaded = load_live_agent_state_in(&dir)
        .unwrap()
        .expect("live agent.json");
    assert_eq!(loaded.groups, vec!["default", "lab"]);

    let outcome = stop_local_agent_in(&dir, Duration::from_secs(2)).unwrap();
    assert_eq!(
        outcome,
        LocalStopOutcome::StoppedGracefully {
            pid: std::process::id()
        }
    );
    assert!(shutdown.load(Ordering::SeqCst));
    drop(srv);
    assert!(!dir.join(AGENT_STATE_FILE).exists());
    assert_eq!(
        stop_local_agent_in(&dir, Duration::from_secs(1)).unwrap(),
        LocalStopOutcome::NotRunning
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn legacy_json_deserializes_backward_compatibly_and_omits_empty_fields() {
    let tok = "ab".repeat(32);
    let legacy_up = format!(
        r#"{{"pid":42,"started_unix_ms":1000,"group":"default","gateway_bind":"127.0.0.1:8080","model":"qwen","control_addr":"127.0.0.1:45000","control_token_hex":"{tok}"}}"#
    );
    let up: UpRunState = serde_json::from_str(&legacy_up).expect("legacy UpRunState JSON");
    assert!(!up.paused);
    assert_eq!(up.idle_unload_secs, None);
    assert!(up.stages.is_empty());

    let up_json = serde_json::to_string(&up).unwrap();
    assert!(!up_json.contains("\"stages\""), "empty stages omitted: {up_json}");
    assert!(!up_json.contains("\"idle_unload_secs\""), "None idle_unload omitted: {up_json}");

    let legacy_live = r#"{"state":"running","pid":42,"group":"default","model":"qwen","gateway_bind":"127.0.0.1:8080","idle_secs":15}"#;
    let live: ServiceLiveStatus =
        serde_json::from_str(legacy_live).expect("legacy ServiceLiveStatus JSON");
    assert_eq!(live.idle_unload_secs, None);
    assert_eq!(live.remaining_idle_secs, None);
    assert!(live.stages.is_empty());

    let live_json = serde_json::to_string(&live).unwrap();
    assert!(!live_json.contains("\"stages\""), "empty stages omitted: {live_json}");
    assert!(
        !live_json.contains("\"remaining_idle_secs\""),
        "None remaining_idle_secs omitted: {live_json}"
    );

    let minimal_stage = r#"{"stage_id":1,"island_id":"worker_mini","compute_id":"cpu","first_layer":40,"end_layer":48}"#;
    let stage: StagePlacementView =
        serde_json::from_str(minimal_stage).expect("StagePlacementView defaults");
    assert_eq!(stage.vram_used_bytes, 0);
    assert_eq!(stage.ram_used_bytes, 0);
}

#[test]
fn remaining_idle_secs_handles_running_saturation_paused_and_unset() {
    assert_eq!(compute_remaining_idle_secs(false, 42, Some(600)), Some(558));
    assert_eq!(compute_remaining_idle_secs(false, 600, Some(600)), Some(0));
    assert_eq!(compute_remaining_idle_secs(false, 999, Some(600)), Some(0));
    assert_eq!(compute_remaining_idle_secs(true, 42, Some(600)), None);
    assert_eq!(compute_remaining_idle_secs(false, 42, None), None);
    assert_eq!(compute_remaining_idle_secs(true, 0, None), None);

    let dir = temp_run_dir("rem_idle_sat");
    let shutdown = Arc::new(AtomicBool::new(false));
    let hooks = Arc::new(MockHooks {
        paused: AtomicBool::new(false),
        idle_secs: AtomicU64::new(750),
        fail_pause: AtomicBool::new(false),
    });
    let srv = LocalControlServer::start_for_up_in(
        &dir,
        UpControlMeta {
            group: "default".into(),
            gateway_bind: "127.0.0.1:8080".into(),
            model: "qwen-sat".into(),
            idle_unload_secs: Some(600),
            stages: vec![
                StagePlacementView {
                    stage_id: 0,
                    island_id: "host_main".into(),
                    compute_id: "gpu1".into(),
                    first_layer: 0,
                    end_layer: 40,
                    vram_used_bytes: 15_247_133_901,
                    ram_used_bytes: 19_327_352_832,
                },
                StagePlacementView {
                    stage_id: 1,
                    island_id: "worker_mini".into(),
                    compute_id: "cpu".into(),
                    first_layer: 40,
                    end_layer: 48,
                    vram_used_bytes: 0,
                    ram_used_bytes: 10_093_173_146,
                },
            ],
        },
        Arc::clone(&shutdown),
        Some(hooks),
    )
    .unwrap();

    let status = query_live_up_status_in(&dir, Duration::from_secs(2))
        .unwrap()
        .expect("live status");
    assert_eq!(status.remaining_idle_secs, Some(0));
    assert_eq!(status.stages.len(), 2);
    assert_eq!(status.stages[1].island_id, "worker_mini");

    drop(srv);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn status_and_stop_do_not_block_behind_slow_resume() {
    use std::sync::{Mutex, mpsc};

    struct BlockingResumeHooks {
        paused: AtomicBool,
        entered_tx: Mutex<Option<mpsc::Sender<()>>>,
        release_rx: Mutex<Option<mpsc::Receiver<()>>>,
    }

    impl ControlHooks for BlockingResumeHooks {
        fn on_resume(&self) -> Result<()> {
            if let Some(tx) = self.entered_tx.lock().unwrap().take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.release_rx.lock().unwrap().take() {
                let _ = rx.recv_timeout(Duration::from_secs(5));
            }
            self.paused.store(false, Ordering::SeqCst);
            Ok(())
        }
        fn is_paused(&self) -> bool {
            self.paused.load(Ordering::SeqCst)
        }
    }

    let dir = temp_run_dir("concurrent_resume");
    let shutdown = Arc::new(AtomicBool::new(false));
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let hooks = Arc::new(BlockingResumeHooks {
        paused: AtomicBool::new(true),
        entered_tx: Mutex::new(Some(entered_tx)),
        release_rx: Mutex::new(Some(release_rx)),
    });
    let srv = LocalControlServer::start_for_up_in(
        &dir,
        UpControlMeta {
            group: "default".into(),
            gateway_bind: "127.0.0.1:8080".into(),
            model: "demo-slow-resume".into(),
            idle_unload_secs: None,
            stages: Vec::new(),
        },
        Arc::clone(&shutdown),
        Some(hooks),
    )
    .unwrap();
    let loaded = load_live_up_state_in(&dir).unwrap().expect("live up.json");
    let addr = loaded.control_addr.clone();
    let tok = loaded.control_token_hex.clone();

    let resume_handle = thread::spawn(move || {
        send_control_command(&addr, &tok, "RESUME", Duration::from_secs(5))
    });
    entered_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("on_resume entered");

    let status = query_live_up_status_in(&dir, Duration::from_secs(1))
        .expect("STATUS should not block behind RESUME")
        .expect("live status");
    assert_eq!(status.state, "paused");

    let stop_res = stop_local_up_in(&dir, Duration::from_secs(1))
        .expect("STOP should not block behind RESUME");
    assert_eq!(
        stop_res,
        LocalStopOutcome::StoppedGracefully {
            pid: std::process::id()
        }
    );
    assert!(shutdown.load(Ordering::SeqCst));

    // Drop the server while RESUME is still blocked; it must return promptly and not recreate up.json.
    drop(srv);
    assert!(!dir.join(UP_STATE_FILE).exists());

    let _ = release_tx.send(());
    let _ = resume_handle.join();
    assert!(!dir.join(UP_STATE_FILE).exists());
    let _ = fs::remove_dir_all(&dir);
}
