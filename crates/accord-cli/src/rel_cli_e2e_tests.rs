//! End-to-end CLI and loopback integration test suite for Accord lifecycle and status commands.
//!
//! Verifies the public CLI and agent-control contracts:
//! - CLI argument parsing for lifecycle commands, aliases, and composable flags
//! - Backward-compatible `ACRD` `AgentControlReq` / `AgentControlRsp` wire extensions
//! - `run_state` local control socket (`STOP`/`PAUSE`/`RESUME`/`STATUS`), stale PID cleanup,
//!   and duplicate launch guard
//! - `accord down` graceful stop, remote `StopWorker`/`ShutdownAgent`, and `--purge-cache` safety
//! - Multi-group `AgentState`/`HostKeystore` migration, `link out`/`link ls`, and cross-group `BUSY`
//! - `accord status -uvsa --json`, 2-tier version checks, `plugin add/ls/rm`, and offline filtering.

#[cfg(test)]
mod tests {
    use crate::agent_daemon::{ManagedAgentArgs, ManagedAgentServer};
    use crate::auto_up_prep::agent_rpc_call;
    use crate::cli_args::{Cli, Command, GroupAction, LinkAction};
    use crate::down_cmd::{DownArgs, run_down};
    use crate::group_cmd::{
        GroupLsArgs, GroupRmArgs, GroupSetArgs, GroupUseArgs, run_group_ls, run_group_rm,
        run_group_set, run_group_use,
    };
    use crate::keystore::{
        AgentHostEntry, AgentState, HostKeystore, PairedIslandEntry, accord_data_dir,
        accord_default_cache_dir, write_secret_json_0600,
    };
    use crate::link_cmd::{
        MAX_SEEN_NONCES, accept_link_loop, accept_link_loop_with_confirm, generate_pair_code,
    };
    use crate::link_manage::{
        LinkLsArgs, LinkOutArgs, LinkRmArgs, run_link_ls, run_link_out, run_link_rm,
    };
    use crate::local_cfg::{default_cluster_config_path, group_config_path};
    use crate::manual_plan::ManualLayerPin;
    use crate::pause_cmd::{run_pause, run_resume};
    use crate::plugin_caps::discover_trusted_plugins;
    use crate::plugin_cmd::{
        PluginAddArgs, PluginRmArgs, run_plugin_add, run_plugin_ls, run_plugin_rm,
    };
    use crate::run_state::{
        AgentRunState, UpRunState, guard_no_duplicate_up, is_pid_alive, load_live_agent_state,
        load_live_up_state, send_control_command, stop_local_agent, stop_local_up,
    };
    use crate::signal;
    use crate::status_cmd::{StatusArgs, VersionCompat, run_status};
    use crate::up_cluster_filter::{
        IslandSelectionFilter, OfflineDecision, apply_island_selection_filter,
        build_filtered_cluster_excluding, check_remote_protocol_compat,
        filter_islands_for_manual_pins, handle_offline_remote_island, plan_remote_probes,
        should_use_safe_auto_split,
    };
    use crate::ux_e2e_tests::ACCORD_HOME_LOCK;
    use accord_config::ClusterConfig;
    use accord_wire::{
        AgentControlReq, AgentControlRsp, AuthenticatedChannel, EdgeKind, ErrorRspPayload,
        FrameBounds, PairAcceptPayload, PairInitPayload, PeerCredentialPolicy, ReplayGuard,
        ResourceBox, StageRole, WireOp, ct_eq_32, generate_nonce_32, hex_decode_32, hex_encode_32,
        recv_unauth_pair_frame, send_unauth_pair_frame,
    };
    use clap::Parser;
    use std::collections::BTreeSet;
    use std::ffi::OsString;
    use std::fs;
    use std::io::{BufRead, BufReader, Write};
    use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
    use std::path::{Path, PathBuf};
    use std::process::Command as ProcessCommand;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard};
    use std::thread;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    static DIR_SEQ: AtomicU64 = AtomicU64::new(1);

    /// RAII helper isolating `ACCORD_HOME` under `ACCORD_HOME_LOCK` and cleaning up on drop.
    struct AccordHomeGuard {
        _lock: MutexGuard<'static, ()>,
        prev_home: Option<OsString>,
        root: PathBuf,
        home: PathBuf,
    }

    impl AccordHomeGuard {
        fn new(tag: &str) -> Self {
            let lock = ACCORD_HOME_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let seq = DIR_SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos();
            let root = std::env::temp_dir().join(format!(
                "accord_rel_cli_{tag}_{}_{seq}_{nanos}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&root);
            let home = root.join("accord_home");
            fs::create_dir_all(&home).unwrap();
            let prev_home = std::env::var_os("ACCORD_HOME");
            // SAFETY: serialized by ACCORD_HOME_LOCK for the lifetime of this guard.
            unsafe {
                std::env::set_var("ACCORD_HOME", &home);
            }
            Self {
                _lock: lock,
                prev_home,
                root,
                home,
            }
        }

        fn root(&self) -> &Path {
            &self.root
        }

        fn home(&self) -> &Path {
            &self.home
        }
    }

    impl Drop for AccordHomeGuard {
        fn drop(&mut self) {
            // SAFETY: serialized by ACCORD_HOME_LOCK.
            unsafe {
                match &self.prev_home {
                    Some(v) => std::env::set_var("ACCORD_HOME", v),
                    None => std::env::remove_var("ACCORD_HOME"),
                }
            }
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    /// Spawn and reap a trivial child process so its PID is guaranteed dead on all OSes.
    fn guaranteed_dead_pid() -> u32 {
        let exe = std::env::current_exe().expect("resolve current test binary");
        let mut child = ProcessCommand::new(exe)
            .arg("--list")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn short-lived helper process");
        let pid = child.id();
        let _ = child.wait();
        pid
    }

    /// Loopback server implementing the frozen `run_state` control socket protocol
    /// (`STOP`, `PAUSE`, `RESUME`, `STATUS` authenticated via constant-time `ct_eq_32`).
    struct MockControlServer {
        addr: SocketAddr,
        verbs: Arc<Mutex<Vec<String>>>,
        shutdown: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockControlServer {
        fn start(
            token_hex: String,
            group: String,
            model: String,
            gateway_bind: String,
            state_path: Option<PathBuf>,
        ) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock control socket");
            let addr = listener.local_addr().unwrap();
            listener.set_nonblocking(true).unwrap();
            let verbs = Arc::new(Mutex::new(Vec::new()));
            let paused = Arc::new(AtomicBool::new(false));
            let shutdown = Arc::new(AtomicBool::new(false));
            let verbs_bg = Arc::clone(&verbs);
            let paused_bg = Arc::clone(&paused);
            let shut_bg = Arc::clone(&shutdown);
            let expected_bytes = hex_decode_32(&token_hex).expect("valid 64-hex token");

            let handle = thread::spawn(move || {
                while !shut_bg.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((mut stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                            let mut line = String::new();
                            let mut reader = BufReader::new(stream.try_clone().unwrap());
                            if reader.read_line(&mut line).is_err() {
                                continue;
                            }
                            let mut parts = line.trim().split_whitespace();
                            let verb = parts.next().unwrap_or("");
                            let tok = parts.next().unwrap_or("");
                            let extra = parts.next();
                            let authed = extra.is_none()
                                && hex_decode_32(tok)
                                    .map(|b| ct_eq_32(&b, &expected_bytes))
                                    .unwrap_or(false);
                            if !authed {
                                let _ = stream.write_all(b"ERR unauthorized\n");
                                continue;
                            }
                            verbs_bg.lock().unwrap().push(verb.to_string());
                            match verb {
                                "STOP" => {
                                    if let Some(ref p) = state_path {
                                        let _ = fs::remove_file(p);
                                    }
                                    let _ = stream.write_all(b"OK\n");
                                    shut_bg.store(true, Ordering::Relaxed);
                                }
                                "PAUSE" => {
                                    paused_bg.store(true, Ordering::Relaxed);
                                    let _ = stream.write_all(b"OK\n");
                                }
                                "RESUME" => {
                                    paused_bg.store(false, Ordering::Relaxed);
                                    let _ = stream.write_all(b"OK\n");
                                }
                                "STATUS" => {
                                    let st = if paused_bg.load(Ordering::Relaxed) {
                                        "paused"
                                    } else {
                                        "running"
                                    };
                                    let payload = serde_json::json!({
                                        "state": st,
                                        "pid": std::process::id(),
                                        "group": group,
                                        "model": model,
                                        "gateway_bind": gateway_bind,
                                        "idle_secs": 3u64,
                                        "idle_unload_secs": 600u64,
                                    });
                                    let _ = writeln!(stream, "OK {payload}");
                                }
                                _ => {
                                    let _ = stream.write_all(b"ERR unknown verb\n");
                                }
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(10));
                        }
                        Err(_) => break,
                    }
                }
            });

            Self {
                addr,
                verbs,
                shutdown,
                handle: Some(handle),
            }
        }

        fn recorded_verbs(&self) -> Vec<String> {
            self.verbs.lock().unwrap().clone()
        }
    }

    impl Drop for MockControlServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    /// Loopback authenticated `AgentRpc` responder recording all incoming control RPCs.
    struct MockAgentRpcServer {
        addr: SocketAddr,
        requests: Arc<Mutex<Vec<AgentControlReq>>>,
        shutdown: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockAgentRpcServer {
        fn start(
            host_id: &str,
            island_id: &str,
            secret: [u8; 32],
            protocol_version: Option<&str>,
            accord_version: Option<&str>,
            worker_busy: bool,
            active_group: Option<&str>,
        ) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock agent rpc");
            let addr = listener.local_addr().unwrap();
            listener.set_nonblocking(true).unwrap();

            let requests = Arc::new(Mutex::new(Vec::new()));
            let shutdown = Arc::new(AtomicBool::new(false));
            let reqs_bg = Arc::clone(&requests);
            let shut_bg = Arc::clone(&shutdown);
            let host = host_id.to_string();
            let island = island_id.to_string();
            let proto = protocol_version.map(str::to_string);
            let cli_ver = accord_version.map(str::to_string);
            let act_grp = active_group.map(str::to_string);

            let handle = thread::spawn(move || {
                let mut replay = ReplayGuard::new(64);
                let bounds = FrameBounds::new(8192, 4, 4096, 16, 64).unwrap();
                let policy = PeerCredentialPolicy::host_to_stage(&host, &island, StageRole::Stage);
                while !shut_bg.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(3)));
                            let Ok(mut ch) = AuthenticatedChannel::accept_responder(
                                stream,
                                &secret,
                                &policy,
                                bounds,
                                &mut replay,
                            ) else {
                                continue;
                            };
                            while let Ok(Some((hdr, body))) = ch.recv_frame() {
                                if hdr.op == WireOp::Shutdown {
                                    break;
                                }
                                if hdr.op != WireOp::AgentRpc {
                                    break;
                                }
                                let Ok(req) = AgentControlReq::decode(&body) else {
                                    break;
                                };
                                reqs_bg.lock().unwrap().push(req.clone());
                                let rsp = match req {
                                    AgentControlReq::Probe => AgentControlRsp::Probe {
                                        island_id: island.clone(),
                                        cache_dir: "/var/cache/accord".to_string(),
                                        has_engine_bin: true,
                                        hardware_json: serde_json::json!({
                                            "ram_total_bytes": 32u64 * 1024 * 1024 * 1024,
                                            "ram_free_bytes": 24u64 * 1024 * 1024 * 1024,
                                            "gpus": []
                                        })
                                        .to_string(),
                                        max_active_stages: 1,
                                        protocol_version: proto.clone(),
                                        accord_version: cli_ver.clone(),
                                        plugins_json: Some(r#"["accord-engine-example"]"#.to_string()),
                                        worker_busy,
                                        active_group: act_grp.clone(),
                                    },
                                    AgentControlReq::StopWorker => AgentControlRsp::WorkerStopped,
                                    AgentControlReq::ShutdownAgent => {
                                        shut_bg.store(true, Ordering::Relaxed);
                                        AgentControlRsp::AgentShuttingDown
                                    }
                                    AgentControlReq::RevokeLink { .. } => {
                                        AgentControlRsp::LinkRevoked
                                    }
                                    AgentControlReq::StartWorker { .. } => {
                                        if worker_busy {
                                            let owner = act_grp.as_deref().unwrap_or("default");
                                            AgentControlRsp::Error {
                                                message: format!(
                                                    "BUSY: active worker owned by group '{owner}'"
                                                ),
                                            }
                                        } else {
                                            AgentControlRsp::Error {
                                                message: "mock agent does not launch subprocesses"
                                                    .to_string(),
                                            }
                                        }
                                    }
                                    _ => AgentControlRsp::UploadAck,
                                };
                                if let Ok(enc) = rsp.encode() {
                                    let _ = ch.send_frame(WireOp::AgentRpc, 0, &enc);
                                }
                                if matches!(rsp, AgentControlRsp::AgentShuttingDown) {
                                    break;
                                }
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(10));
                        }
                        Err(_) => break,
                    }
                }
            });

            Self {
                addr,
                requests,
                shutdown,
                handle: Some(handle),
            }
        }

        fn recorded_requests(&self) -> Vec<AgentControlReq> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl Drop for MockAgentRpcServer {
        fn drop(&mut self) {
            self.shutdown.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn write_two_node_group_toml(path: &Path, worker_id: &str, worker_addr: SocketAddr) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let toml = format!(
            "[cluster]\n\
             host = \"host_main\"\n\
             leader = \"host_main.gpu1\"\n\
             wire_quant = \"q8_0\"\n\n\
             [islands.host_main]\n\
             address = \"127.0.0.1:30550\"\n\
             [islands.host_main.units]\n\
             gpu1_vram = {{ use = true, budget = \"-1728MiB\" }}\n\
             sys_ram = {{ use = true, budget = \"free:65%\", by = \"gpu1\" }}\n\n\
             [islands.{worker_id}]\n\
             address = \"{worker_addr}\"\n\
             tier = 2\n\
             [islands.{worker_id}.units]\n\
             sys_ram = {{ use = true, budget = \"free:50%\", spill = \"0\", by = \"cpu\" }}\n"
        );
        fs::write(path, toml).unwrap();
    }

    #[test]
    fn cli_args_parse_all_rel_cli_commands_aliases_and_composable_flags() {
        // `up` + alias `start`, island selection flags (`--local`, `-i/--only`, `--exclude`, `-g`), `--strict`, `--idle-unload`
        let up_strict = Cli::try_parse_from([
            "accord",
            "up",
            "qwen4",
            "--strict",
            "--idle-unload",
            "10m",
        ])
        .expect("parse `accord up --strict --idle-unload`");
        assert!(matches!(up_strict.cmd, Some(Command::Up { .. })));

        for argv in [
            vec!["accord", "up", "--local"],
            vec!["accord", "up", "-i", "#1", "--exclude", "worker_2"],
            vec!["accord", "up", "--only", "worker_1,worker_2"],
            vec!["accord", "up", "-g", "duo"],
            vec!["accord", "up", "-g", "all"],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert!(matches!(parsed.cmd, Some(Command::Up { .. })));
        }

        let start_alias = Cli::try_parse_from([
            "accord",
            "start",
            "qwen4",
            "--idle-unload",
            "300s",
        ])
        .expect("parse `accord start` alias");
        assert!(matches!(start_alias.cmd, Some(Command::Up { .. })));

        let idle_zero = Cli::try_parse_from(["accord", "up", "--idle-unload", "0"])
            .expect("parse `--idle-unload 0`");
        assert!(matches!(idle_zero.cmd, Some(Command::Up { .. })));

        // `down` + alias `stop` + flags (`--purge-cache` removed)
        for argv in [
            vec!["accord", "down"],
            vec!["accord", "down", "--all", "--json"],
            vec!["accord", "down", "--local", "-g", "studio"],
            vec!["accord", "stop", "--all"],
            vec!["accord", "stop", "-c", "cluster.toml"],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert!(matches!(parsed.cmd, Some(Command::Down { .. })));
        }
        assert!(
            Cli::try_parse_from(["accord", "down", "--purge-cache"]).is_err(),
            "`accord down --purge-cache` must be removed"
        );

        // `pause` & `resume`
        for argv in [
            vec!["accord", "pause"],
            vec!["accord", "pause", "--json"],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert!(matches!(parsed.cmd, Some(Command::Pause { .. })));
        }
        for argv in [
            vec!["accord", "resume"],
            vec!["accord", "resume", "--json"],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert!(matches!(parsed.cmd, Some(Command::Resume { .. })));
        }

        // `link open`, `link out` (`leave`), `link rm` (`remove`), & `link ls` (`list`)
        for argv in [
            vec!["accord", "link", "open"],
            vec!["accord", "link", "open", "-y"],
            vec!["accord", "link", "open", "-c", "cluster.toml", "--timeout", "60"],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert!(matches!(
                parsed.cmd,
                Some(Command::Link {
                    action: Some(LinkAction::Open { .. }),
                    ..
                })
            ));
        }
        for argv in [
            vec!["accord", "link", "out"],
            vec!["accord", "link", "out", "host_main"],
            vec!["accord", "link", "out", "--all", "--json"],
            vec!["accord", "link", "leave"],
            vec!["accord", "link", "leave", "--all"],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert!(matches!(
                parsed.cmd,
                Some(Command::Link {
                    action: Some(LinkAction::Out { .. }),
                    ..
                })
            ));
        }
        for argv in [
            vec!["accord", "link", "rm", "worker_1"],
            vec!["accord", "link", "rm", "#1", "--json"],
            vec!["accord", "link", "rm", "--all", "-c", "cluster.toml"],
            vec!["accord", "link", "remove", "worker_1"],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert!(matches!(
                parsed.cmd,
                Some(Command::Link {
                    action: Some(LinkAction::Rm { .. }),
                    ..
                })
            ));
        }
        for argv in [
            vec!["accord", "link", "ls"],
            vec!["accord", "link", "ls", "-c", "cluster.toml", "--json"],
            vec!["accord", "link", "list"],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert!(matches!(
                parsed.cmd,
                Some(Command::Link {
                    action: Some(LinkAction::Ls { .. }),
                    ..
                })
            ));
        }

        // `group` (`ls`, `set`, `use`, `rm`)
        assert!(matches!(
            Cli::try_parse_from(["accord", "group"]).unwrap().cmd,
            Some(Command::Group { action: None, .. })
        ));
        assert!(matches!(
            Cli::try_parse_from(["accord", "group", "ls", "--json"])
                .unwrap()
                .cmd,
            Some(Command::Group {
                action: Some(GroupAction::Ls { .. }),
                ..
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["accord", "group", "set", "duo", "#1", "worker_2"])
                .unwrap()
                .cmd,
            Some(Command::Group {
                action: Some(GroupAction::Set { .. }),
                ..
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["accord", "group", "use", "duo"])
                .unwrap()
                .cmd,
            Some(Command::Group {
                action: Some(GroupAction::Use { .. }),
                ..
            })
        ));
        assert!(matches!(
            Cli::try_parse_from(["accord", "group", "rm", "duo"])
                .unwrap()
                .cmd,
            Some(Command::Group {
                action: Some(GroupAction::Rm { .. }),
                ..
            })
        ));

        // `status` composable short flags (`-u`, `-v`, `-s`, `-a`, `-w`, `-uvs`, `-aw`) + `--json`
        for argv in [
            vec!["accord", "status"],
            vec!["accord", "status", "-u"],
            vec!["accord", "status", "-v"],
            vec!["accord", "status", "-s"],
            vec!["accord", "status", "-a"],
            vec!["accord", "status", "-w"],
            vec!["accord", "status", "-uvs"],
            vec!["accord", "status", "-aw", "--interval-ms", "500"],
            vec!["accord", "status", "-uvsa", "--json"],
            vec![
                "accord",
                "status",
                "--units",
                "--versions",
                "--service",
                "--all",
                "--watch",
                "--local",
                "--json",
            ],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert!(matches!(parsed.cmd, Some(Command::Status { .. })));
        }

        // `plugin ls | add | rm`
        for argv in [
            vec!["accord", "plugin", "ls"],
            vec!["accord", "plugin", "ls", "--json"],
            vec!["accord", "plugin", "add", "/opt/accord-engine-demo"],
            vec![
                "accord",
                "plugin",
                "add",
                "/opt/custom-bin",
                "--name",
                "accord-engine-custom",
                "--force",
            ],
            vec!["accord", "plugin", "rm", "accord-engine-custom"],
        ] {
            let parsed = Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("failed to parse {argv:?}: {e}"));
            assert!(matches!(parsed.cmd, Some(Command::Plugin { .. })));
        }

        // Security invariant: raw secret flags on argv remain forbidden.
        assert!(Cli::try_parse_from(["accord", "up", "--api-key", "plain"]).is_err());
        assert!(Cli::try_parse_from(["accord", "down", "--secret", "plain"]).is_err());
    }

    #[test]
    fn wire_agent_ops_rel_cli_extensions_preserve_060_backward_compat() {
        // 1. Legacy 0.6.0 `Probe` JSON without new fields deserializes cleanly.
        let legacy_probe = br#"{"op":"probe","island_id":"w1","cache_dir":"/var/cache/accord","has_engine_bin":true,"hardware_json":"{}"}"#;
        let dec = AgentControlRsp::decode(legacy_probe).expect("decode legacy Probe");
        assert_eq!(
            dec,
            AgentControlRsp::Probe {
                island_id: "w1".into(),
                cache_dir: "/var/cache/accord".into(),
                has_engine_bin: true,
                hardware_json: "{}".into(),
                max_active_stages: 1,
                protocol_version: None,
                accord_version: None,
                plugins_json: None,
                worker_busy: false,
                active_group: None,
            }
        );

        // 2. Full extended `Probe` + `AgentShuttingDown` + `LinkRevoked` roundtrip.
        let full_probe = AgentControlRsp::Probe {
            island_id: "mini_pc".into(),
            cache_dir: "/var/cache/accord".into(),
            has_engine_bin: true,
            hardware_json: "{}".into(),
            max_active_stages: 1,
            protocol_version: Some("0.6.0".into()),
            accord_version: Some("0.6.0".into()),
            plugins_json: Some(r#"["accord-engine-example"]"#.into()),
            worker_busy: true,
            active_group: Some("studio".into()),
        };
        assert_eq!(
            AgentControlRsp::decode(&full_probe.encode().unwrap()).unwrap(),
            full_probe
        );
        for rsp in [
            AgentControlRsp::AgentShuttingDown,
            AgentControlRsp::LinkRevoked,
        ] {
            assert_eq!(AgentControlRsp::decode(&rsp.encode().unwrap()).unwrap(), rsp);
        }

        // 3. New `AgentControlReq` variants + `StartWorker.group` roundtrip.
        for req in [
            AgentControlReq::ShutdownAgent,
            AgentControlReq::RevokeLink { group: None },
            AgentControlReq::RevokeLink {
                group: Some("lab".into()),
            },
            AgentControlReq::StartWorker {
                stage_id: 1,
                role: StageRole::Stage,
                first_layer: 0,
                end_layer: 8,
                manifest_id_hex: "aa".repeat(32),
                slice_sha256_hex: "bb".repeat(32),
                local_model_override: None,
                plan_epoch: 1,
                backend: "cpu".into(),
                device: 0,
                devices: vec![],
                device_vram_budgets: vec![],
                device_splits: vec![],
                wire_quant: "q8_0".into(),
                ctx_len: 4096,
                tap_layers: vec![],
                drafter: None,
                draft_slice_sha256: None,
                adapter_id: None,
                kv_cache: None,
                resource_box: ResourceBox::default(),
                engine_args: vec![],
                trace_stage: None,
                engine: Some("accord-engine-example".into()),
                group: Some("studio".into()),
            },
        ] {
            let wire = req.encode().unwrap();
            assert_eq!(AgentControlReq::decode(&wire).unwrap(), req);
        }
    }

    #[test]
    fn run_state_control_server_stale_pid_cleanup_and_duplicate_guard() {
        let guard = AccordHomeGuard::new("run_state");
        signal::reset_for_test();
        assert!(!signal::is_interrupted());
        signal::ensure_not_interrupted().expect("signal clean after reset");

        let live_pid = std::process::id();
        let dead_pid = guaranteed_dead_pid();
        assert!(is_pid_alive(live_pid), "current PID must be reported alive");
        assert!(!is_pid_alive(dead_pid), "reaped child PID must be reported dead");

        let token_hex = hex_encode_32(&[0x4Du8; 32]);
        let run_dir = guard.home().join("run");
        let up_path = run_dir.join("up.json");
        let agent_path = run_dir.join("agent.json");

        // 1. Stale dead-PID `up.json` & `agent.json` MUST be auto-cleaned on load.
        let stale_up = UpRunState {
            pid: dead_pid,
            started_unix_ms: 1_700_000_000_000,
            group: "default".into(),
            gateway_bind: "127.0.0.1:8080".into(),
            model: "qwen4".into(),
            control_addr: "127.0.0.1:1".into(),
            control_token_hex: token_hex.clone(),
            paused: false,
            idle_unload_secs: Some(600),
            stages: Vec::new(),
        };
        assert!(
            !format!("{stale_up:?}").contains(&token_hex),
            "UpRunState Debug must redact control_token_hex"
        );
        write_secret_json_0600(&up_path, &stale_up).unwrap();
        assert!(up_path.is_file());
        assert!(load_live_up_state().unwrap().is_none());
        assert!(!up_path.exists(), "stale up.json must be removed automatically");

        let stale_agent = AgentRunState {
            pid: dead_pid,
            started_unix_ms: 1_700_000_000_000,
            bind: "127.0.0.1:30550".into(),
            groups: vec!["default".into()],
            control_addr: "127.0.0.1:1".into(),
            control_token_hex: token_hex.clone(),
        };
        assert!(
            !format!("{stale_agent:?}").contains(&token_hex),
            "AgentRunState Debug must redact control_token_hex"
        );
        write_secret_json_0600(&agent_path, &stale_agent).unwrap();
        assert!(load_live_agent_state().unwrap().is_none());
        assert!(
            !agent_path.exists(),
            "stale agent.json must be removed automatically"
        );

        let gw_bind: SocketAddr = "127.0.0.1:18080".parse().unwrap();
        guard_no_duplicate_up(&gw_bind).expect("no live up.json should pass duplicate guard");

        // 2. Live control server: duplicate guard, wrong-token reject, STATUS/PAUSE/RESUME/STOP.
        let ctrl = MockControlServer::start(
            token_hex.clone(),
            "default".into(),
            "qwen4".into(),
            gw_bind.to_string(),
            Some(up_path.clone()),
        );
        let live_up = UpRunState {
            pid: live_pid,
            started_unix_ms: 1_700_000_000_000,
            group: "default".into(),
            gateway_bind: gw_bind.to_string(),
            model: "qwen4".into(),
            control_addr: ctrl.addr.to_string(),
            control_token_hex: token_hex.clone(),
            paused: false,
            idle_unload_secs: Some(600),
            stages: Vec::new(),
        };
        write_secret_json_0600(&up_path, &live_up).unwrap();

        let loaded = load_live_up_state()
            .unwrap()
            .expect("live up.json must load cleanly");
        assert_eq!(loaded.pid, live_pid);
        assert_eq!(loaded.control_addr, ctrl.addr.to_string());

        let dup_err = guard_no_duplicate_up(&gw_bind)
            .expect_err("duplicate launch guard must fail when live up.json exists")
            .to_string();
        assert!(
            dup_err.contains("accord down"),
            "duplicate launch error must suggest `accord down`, got: {dup_err}"
        );

        let wrong_tok = hex_encode_32(&[0xEEu8; 32]);
        assert!(
            send_control_command(&ctrl.addr.to_string(), &wrong_tok, "STATUS", Duration::from_secs(2))
                .is_err(),
            "wrong control token must be rejected"
        );

        let st_before = send_control_command(
            &ctrl.addr.to_string(),
            &token_hex,
            "STATUS",
            Duration::from_secs(2),
        )
        .expect("STATUS with valid token");
        assert!(st_before.contains("\"running\""), "status: {st_before}");

        run_pause(false).expect("accord pause");
        let st_paused = send_control_command(
            &ctrl.addr.to_string(),
            &token_hex,
            "STATUS",
            Duration::from_secs(2),
        )
        .unwrap();
        assert!(st_paused.contains("\"paused\""), "status: {st_paused}");

        run_resume(true).expect("accord resume --json");
        let st_resumed = send_control_command(
            &ctrl.addr.to_string(),
            &token_hex,
            "STATUS",
            Duration::from_secs(2),
        )
        .unwrap();
        assert!(st_resumed.contains("\"running\""), "status: {st_resumed}");

        let _ = stop_local_up(Duration::from_secs(2)).expect("stop_local_up");
        let verbs = ctrl.recorded_verbs();
        assert!(verbs.iter().any(|v| v == "PAUSE"), "verbs: {verbs:?}");
        assert!(verbs.iter().any(|v| v == "RESUME"), "verbs: {verbs:?}");
        assert!(verbs.iter().any(|v| v == "STOP"), "verbs: {verbs:?}");

        // 3. `stop_local_agent` sends STOP to live `agent.json` control server.
        let agent_ctrl = MockControlServer::start(
            token_hex.clone(),
            "default".into(),
            "standby".into(),
            "127.0.0.1:30550".into(),
            Some(agent_path.clone()),
        );
        write_secret_json_0600(
            &agent_path,
            &AgentRunState {
                pid: live_pid,
                started_unix_ms: 1_700_000_000_000,
                bind: "127.0.0.1:30550".into(),
                groups: vec!["default".into()],
                control_addr: agent_ctrl.addr.to_string(),
                control_token_hex: token_hex,
            },
        )
        .unwrap();
        let _ = stop_local_agent(Duration::from_secs(2)).expect("stop_local_agent");
        assert!(
            agent_ctrl.recorded_verbs().iter().any(|v| v == "STOP"),
            "agent control server must receive STOP"
        );
    }

    #[test]
    fn accord_down_local_remote_stop_all_shutdown_and_purge_cache_safety() {
        let guard = AccordHomeGuard::new("down_cmd");
        let up_tok = hex_encode_32(&[0x1Au8; 32]);
        let agent_tok = hex_encode_32(&[0x2Bu8; 32]);
        let worker_sec = [0x3Cu8; 32];

        let remote = MockAgentRpcServer::start(
            "host_main",
            "worker_1",
            worker_sec,
            Some("0.6.0"),
            Some(env!("CARGO_PKG_VERSION")),
            false,
            None,
        );

        let cfg_path = group_config_path("default").unwrap();
        write_two_node_group_toml(&cfg_path, "worker_1", remote.addr);

        let mut ks = HostKeystore::load_or_init("host_main").unwrap();
        let entry = PairedIslandEntry {
            island_id: "worker_1".into(),
            address: remote.addr,
            secret_hex: hex_encode_32(&worker_sec),
            cache_dir: "/var/cache/accord".into(),
            slot_num: Some(1),
            hostname: Some("worker-box".into()),
        };
        ks.islands.insert("worker_1".into(), entry.clone());
        ks.groups
            .entry("default".into())
            .or_default()
            .insert("worker_1".into(), entry);
        ks.save().unwrap();

        // Prepare cache artifacts + separate user model directory outside ACCORD_HOME/cache.
        let cache_dir = accord_default_cache_dir().unwrap();
        let cache_gguf = cache_dir.join("abcd1234.gguf");
        let cache_sha = cache_dir.join("abcd1234.sha256");
        let cache_part = cache_dir.join(".part.99");
        let cache_tmp = cache_dir.join(".tmp.slice");
        fs::write(&cache_gguf, b"cached-slice").unwrap();
        fs::write(&cache_sha, b"deadbeef 12 1\n").unwrap();
        fs::write(&cache_part, b"partial").unwrap();
        fs::write(&cache_tmp, b"temp").unwrap();

        let user_model_dir = guard.root().join("user_models");
        fs::create_dir_all(&user_model_dir).unwrap();
        let user_model = user_model_dir.join("precious_model.gguf");
        fs::write(&user_model, b"original-user-model-weights").unwrap();

        // Phase 1: `accord down` (default `all: false`) -> local STOP + remote StopWorker,
        // leaving standby agent and cache untouched.
        let run_dir = accord_data_dir().unwrap().join("run");
        let up_state_path = run_dir.join("up.json");
        let agent_state_path = run_dir.join("agent.json");
        let up_ctrl_1 = MockControlServer::start(
            up_tok.clone(),
            "default".into(),
            "qwen4".into(),
            "127.0.0.1:8080".into(),
            Some(up_state_path.clone()),
        );
        let agent_ctrl = MockControlServer::start(
            agent_tok.clone(),
            "default".into(),
            "standby".into(),
            "127.0.0.1:30550".into(),
            Some(agent_state_path.clone()),
        );
        write_secret_json_0600(
            &up_state_path,
            &UpRunState {
                pid: std::process::id(),
                started_unix_ms: 1_700_000_000_000,
                group: "default".into(),
                gateway_bind: "127.0.0.1:8080".into(),
                model: "qwen4".into(),
                control_addr: up_ctrl_1.addr.to_string(),
                control_token_hex: up_tok.clone(),
                paused: false,
                idle_unload_secs: None,
                stages: Vec::new(),
            },
        )
        .unwrap();
        write_secret_json_0600(
            &agent_state_path,
            &AgentRunState {
                pid: std::process::id(),
                started_unix_ms: 1_700_000_000_000,
                bind: "127.0.0.1:30550".into(),
                groups: vec!["default".into()],
                control_addr: agent_ctrl.addr.to_string(),
                control_token_hex: agent_tok,
            },
        )
        .unwrap();

        run_down(DownArgs {
            group: Some("default".into()),
            config: None,
            all: false,
            local_only: false,
            timeout_ms: 2_000,
            json: false,
        })
        .expect("accord down default");

        assert!(up_ctrl_1.recorded_verbs().iter().any(|v| v == "STOP"));
        assert!(
            agent_ctrl.recorded_verbs().is_empty(),
            "default `accord down` must not stop local standby agent without --all"
        );
        assert!(
            remote
                .recorded_requests()
                .iter()
                .any(|r| matches!(r, AgentControlReq::StopWorker)),
            "remote peer must receive StopWorker"
        );
        assert!(
            !remote
                .recorded_requests()
                .iter()
                .any(|r| matches!(r, AgentControlReq::ShutdownAgent)),
            "default `accord down` must not send ShutdownAgent"
        );
        assert!(cache_gguf.is_file(), "cache must remain untouched by `accord down`");

        // Phase 2: `accord down --all --json` -> remote ShutdownAgent + local agent
        // stop while leaving cache and user model directory untouched.
        run_down(DownArgs {
            group: Some("default".into()),
            config: None,
            all: true,
            local_only: false,
            timeout_ms: 2_000,
            json: true,
        })
        .expect("accord down --all --json");

        assert!(
            remote
                .recorded_requests()
                .iter()
                .any(|r| matches!(r, AgentControlReq::ShutdownAgent)),
            "`accord down --all` must send ShutdownAgent to remote peer"
        );
        assert!(
            agent_ctrl.recorded_verbs().iter().any(|v| v == "STOP"),
            "`accord down --all` must stop local standby agent"
        );
        assert!(cache_gguf.exists(), "`accord down` must leave cached .gguf untouched (use `accord cache prune`)");
        assert!(cache_sha.exists(), "`accord down` must leave cached .sha256 untouched");
        assert!(cache_part.exists(), "`accord down` must leave cached .part.* untouched");
        assert!(cache_tmp.exists(), "`accord down` must leave cached .tmp* untouched");
        assert_eq!(
            fs::read(&user_model).unwrap(),
            b"original-user-model-weights",
            "`accord down` must NEVER touch user model directories"
        );
    }

    #[test]
    fn multigroup_migration_isolation_link_out_link_ls_and_cross_group_busy() {
        let guard = AccordHomeGuard::new("multihost_link");
        let home_sec = [0x51u8; 32];
        let lab_sec = [0x62u8; 32];
        let cache_dir = accord_default_cache_dir().unwrap();

        // 1. Legacy flat `agent_state.json` migrates cleanly into multi-Host `AgentState.hosts`.
        let legacy_agent_json = serde_json::json!({
            "island_id": "edge_mini",
            "host_id": "host_home",
            "secret_hex": hex_encode_32(&home_sec),
            "cache_dir": cache_dir.to_string_lossy(),
            "last_group": "home"
        });
        fs::write(
            AgentState::file_path().unwrap(),
            serde_json::to_vec_pretty(&legacy_agent_json).unwrap(),
        )
        .unwrap();

        let mut agent_st = AgentState::load()
            .unwrap()
            .expect("legacy flat agent_state.json must migrate cleanly");
        assert_eq!(agent_st.active_hosts().len(), 1);
        assert!(agent_st.find_by_host("host_home").is_some());

        // Add second isolated Host `"host_lab"` with distinct secret; save & reload.
        agent_st.upsert_host(AgentHostEntry {
            host_id: "host_lab".into(),
            island_id: "edge_mini".into(),
            secret_hex: hex_encode_32(&lab_sec),
            cache_dir: cache_dir.to_string_lossy().into_owned(),
        });
        agent_st.save().unwrap();
        let reloaded = AgentState::load().unwrap().unwrap();
        assert_eq!(reloaded.active_hosts().len(), 2);
        assert!(reloaded.find_by_host("host_home").is_some());
        assert!(reloaded.find_by_host("host_lab").is_some());

        // 2. Live multi-Host `ManagedAgentServer`: both `host_home` and `host_lab` authenticate,
        //    and Worker-side `accord link out host_lab` immediately revokes `host_lab` on the
        //    live running daemon while keeping `host_home` authenticated.
        let agent_srv = Arc::new(
            ManagedAgentServer::bind(ManagedAgentArgs {
                island: None,
                bind: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
                engine_bin: None,
                cache_dir: Some(cache_dir.clone()),
                secret_file: None,
                secret_env: None,
                secret_stdin: false,
                join: None,
                join_code: None,
                join_code_stdin: false,
            })
            .expect("bind multi-host ManagedAgentServer"),
        );
        let agent_addr = agent_srv.local_addr();
        let agent_shut = agent_srv.shutdown_flag();
        let srv_bg = Arc::clone(&agent_srv);
        let srv_thread = thread::spawn(move || srv_bg.serve_until_shutdown());

        let bounds = FrameBounds::new(8192, 4, 4096, 16, 64).unwrap();
        let probe_slice_req = AgentControlReq::HasSlice {
            slice_sha256: "aa".repeat(32),
            expected_bytes: 64,
        };
        for (host_id, sec) in [("host_home", &home_sec), ("host_lab", &lab_sec)] {
            let sock = TcpStream::connect(agent_addr).unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            sock.set_write_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut ch = AuthenticatedChannel::connect_initiator(
                sock,
                sec,
                EdgeKind::HostToWorker,
                StageRole::Host,
                StageRole::Stage,
                host_id,
                "edge_mini",
                bounds,
            )
            .unwrap_or_else(|e| panic!("multi-host auth failed for {host_id}: {e:#}"));
            let rsp = agent_rpc_call(&mut ch, &probe_slice_req).unwrap();
            assert!(matches!(rsp, AgentControlRsp::SliceStatus { cached: false }));
        }

        // Cross-host BUSY lock wire verification (worker busy for `host_home` rejects `host_lab`).
        let busy_mock = MockAgentRpcServer::start(
            "host_lab",
            "edge_mini",
            lab_sec,
            Some("0.6.0"),
            Some(env!("CARGO_PKG_VERSION")),
            true,
            Some("host_home"),
        );
        {
            let sock = TcpStream::connect(busy_mock.addr).unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut ch = AuthenticatedChannel::connect_initiator(
                sock,
                &lab_sec,
                EdgeKind::HostToWorker,
                StageRole::Host,
                StageRole::Stage,
                "host_lab",
                "edge_mini",
                bounds,
            )
            .unwrap();
            let probe = agent_rpc_call(&mut ch, &AgentControlReq::Probe).unwrap();
            assert!(matches!(
                probe,
                AgentControlRsp::Probe {
                    worker_busy: true,
                    active_group: Some(ref g),
                    ..
                } if g == "host_home"
            ));
            let busy_err = agent_rpc_call(
                &mut ch,
                &AgentControlReq::StartWorker {
                    stage_id: 1,
                    role: StageRole::Stage,
                    first_layer: 0,
                    end_layer: 4,
                    manifest_id_hex: "aa".repeat(32),
                    slice_sha256_hex: "bb".repeat(32),
                    local_model_override: None,
                    plan_epoch: 1,
                    backend: "cpu".into(),
                    device: 0,
                    devices: vec![],
                    device_vram_budgets: vec![],
                    device_splits: vec![],
                    wire_quant: "q8_0".into(),
                    ctx_len: 4096,
                    tap_layers: vec![],
                    drafter: None,
                    draft_slice_sha256: None,
                    adapter_id: None,
                    kv_cache: None,
                    resource_box: ResourceBox::default(),
                    engine_args: vec![],
                    trace_stage: None,
                    engine: None,
                    group: Some("lab".into()),
                },
            )
            .expect_err("cross-host StartWorker while busy must return BUSY error")
            .to_string();
            assert!(busy_err.contains("BUSY"), "expected BUSY error, got: {busy_err}");
        }

        // 3. Worker-side `accord link out host_lab`: immediately revokes `host_lab` on the
        //    live running daemon while `host_home` still authenticates; cleans `.part.*` only.
        let orphan_part = cache_dir.join(".part.orphan");
        let keep_gguf = cache_dir.join("keep_slice.gguf");
        fs::write(&orphan_part, b"partial-data").unwrap();
        fs::write(&keep_gguf, b"gguf-data").unwrap();

        run_link_out(LinkOutArgs {
            island: Some("host_lab".into()),
            group: None,
            all: false,
            timeout_ms: 1_000,
            json: false,
        })
        .expect("worker leave single host `host_lab`");
        let after_lab = AgentState::load().unwrap().expect("`host_home` must remain");
        assert_eq!(after_lab.active_hosts().len(), 1);
        assert!(after_lab.find_by_host("host_home").is_some());
        assert!(!orphan_part.exists(), "worker link out must clean .part.* files");
        assert!(keep_gguf.is_file(), "worker link out must NEVER delete .gguf slices");

        // Live daemon immediately rejects revoked `host_lab` while still accepting `host_home`.
        {
            let sock_revoked = TcpStream::connect(agent_addr).unwrap();
            sock_revoked
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            assert!(
                AuthenticatedChannel::connect_initiator(
                    sock_revoked,
                    &lab_sec,
                    EdgeKind::HostToWorker,
                    StageRole::Host,
                    StageRole::Stage,
                    "host_lab",
                    "edge_mini",
                    bounds,
                )
                .is_err(),
                "revoked host_lab must be rejected immediately by live daemon"
            );

            let sock_home = TcpStream::connect(agent_addr).unwrap();
            sock_home
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut ch_home = AuthenticatedChannel::connect_initiator(
                sock_home,
                &home_sec,
                EdgeKind::HostToWorker,
                StageRole::Host,
                StageRole::Stage,
                "host_home",
                "edge_mini",
                bounds,
            )
            .expect("remaining host_home must still authenticate on live daemon");
            assert!(matches!(
                agent_rpc_call(&mut ch_home, &probe_slice_req).unwrap(),
                AgentControlRsp::SliceStatus { cached: false }
            ));
        }

        agent_shut.store(true, Ordering::Relaxed);
        srv_thread.join().unwrap().unwrap();

        run_link_out(LinkOutArgs {
            island: None,
            group: None,
            all: true,
            timeout_ms: 1_000,
            json: true,
        })
        .expect("worker leave --all");
        assert!(
            AgentState::load().unwrap().is_none(),
            "agent_state.json must be removed once all hosts leave"
        );

        // 4. Legacy `host_keystore.json` migration + Host-only `link ls` & `link rm worker_a`
        //    (removes from keystore + TOML + `[groups.*].islands` with ZERO remote RPC!).
        let worker_a_rpc = MockAgentRpcServer::start(
            "host_main",
            "worker_a",
            home_sec,
            Some("0.6.0"),
            Some(env!("CARGO_PKG_VERSION")),
            false,
            None,
        );
        let legacy_ks_json = serde_json::json!({
            "host_id": "host_main",
            "groups": {
                "default": {
                    "worker_legacy": {
                        "island_id": "worker_legacy",
                        "address": "192.0.2.40:30550",
                        "secret_hex": hex_encode_32(&home_sec),
                        "cache_dir": "/var/cache/accord",
                        "slot_num": 3,
                        "hostname": "legacy-box"
                    }
                }
            }
        });
        fs::write(
            HostKeystore::file_path().unwrap(),
            serde_json::to_vec_pretty(&legacy_ks_json).unwrap(),
        )
        .unwrap();

        let mut ks = HostKeystore::load_or_init("host_main").unwrap();
        assert!(
            ks.all_islands().contains_key("worker_legacy"),
            "legacy grouped islands must migrate into canonical flat HostKeystore.islands"
        );

        let cluster_cfg = default_cluster_config_path().unwrap();
        let cluster_toml = format!(
            "[cluster]\n\
             host = \"host_main\"\n\
             leader = \"host_main.gpu1\"\n\
             wire_quant = \"q8_0\"\n\
             active_group = \"studio\"\n\n\
             [islands.host_main]\n\
             address = \"127.0.0.1:30550\"\n\
             [islands.host_main.units]\n\
             gpu1_vram = {{ use = true, budget = \"-1728MiB\" }}\n\n\
             [islands.worker_a]\n\
             address = \"{}\"\n\
             tier = 2\n\
             [islands.worker_a.units]\n\
             sys_ram = {{ use = true, budget = \"free:50%\", by = \"cpu\" }}\n\n\
             [islands.worker_b]\n\
             address = \"192.0.2.31:30550\"\n\
             tier = 2\n\
             [islands.worker_b.units]\n\
             sys_ram = {{ use = true, budget = \"free:50%\", by = \"cpu\" }}\n\n\
             [groups.studio]\n\
             islands = [\"worker_a\", \"worker_b\"]\n",
            worker_a_rpc.addr
        );
        fs::write(&cluster_cfg, cluster_toml).unwrap();

        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_a".into(),
            address: worker_a_rpc.addr,
            secret_hex: hex_encode_32(&home_sec),
            cache_dir: "/var/cache/accord".into(),
            slot_num: Some(1),
            hostname: Some("worker-a".into()),
        });
        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_b".into(),
            address: "192.0.2.31:30550".parse().unwrap(),
            secret_hex: hex_encode_32(&lab_sec),
            cache_dir: "/var/cache/accord".into(),
            slot_num: Some(2),
            hostname: Some("worker-b".into()),
        });
        ks.save().unwrap();

        run_link_ls(LinkLsArgs {
            group: None,
            config: None,
            json: true,
        })
        .expect("accord link ls --json");

        run_link_rm(LinkRmArgs {
            island: Some("worker_a".into()),
            config: None,
            all: false,
            json: true,
        })
        .expect("host link rm worker_a");

        // Host `link rm` MUST NEVER send remote RPC; TOML stays valid with `[groups.studio]` updated.
        assert!(
            worker_a_rpc.recorded_requests().is_empty(),
            "Host `link rm` must NEVER send remote RPC to removed worker"
        );
        let parsed_cluster = ClusterConfig::load_path(&cluster_cfg)
            .expect("cluster.toml must remain valid TOML after link rm")
            .validate()
            .expect("cluster.toml must validate after link rm");
        assert!(!parsed_cluster.islands.contains_key("worker_a"));
        assert!(parsed_cluster.islands.contains_key("host_main"));
        assert!(parsed_cluster.islands.contains_key("worker_b"));
        assert_eq!(
            parsed_cluster.groups["studio"].islands,
            vec!["worker_b".to_string()],
            "link rm must strip removed island from [groups.*.islands]"
        );

        let ks_after = HostKeystore::load_or_init("host_main").unwrap();
        assert!(!ks_after.all_islands().contains_key("worker_a"));
        assert!(ks_after.all_islands().contains_key("worker_b"));
        assert!(ks_after.all_islands().contains_key("worker_legacy"));
        let _ = guard.home();
    }

    #[test]
    fn status_composable_flags_version_compat_and_plugin_add_ls_rm() {
        let guard = AccordHomeGuard::new("status_plugin");
        let sec = [0x77u8; 32];

        // 1. Live paired peer reporting an incompatible ACRD protocol (`0.5.0` vs `0.6.0`).
        let peer_incompat = MockAgentRpcServer::start(
            "host_main",
            "worker_old",
            sec,
            Some("0.5.0"),
            Some("0.5.0"),
            false,
            None,
        );
        let cfg_path = group_config_path("default").unwrap();
        write_two_node_group_toml(&cfg_path, "worker_old", peer_incompat.addr);

        let mut ks = HostKeystore::load_or_init("host_main").unwrap();
        let entry = PairedIslandEntry {
            island_id: "worker_old".into(),
            address: peer_incompat.addr,
            secret_hex: hex_encode_32(&sec),
            cache_dir: "/var/cache/accord".into(),
            slot_num: Some(1),
            hostname: Some("old-peer".into()),
        };
        ks.islands.insert("worker_old".into(), entry.clone());
        ks.groups
            .entry("default".into())
            .or_default()
            .insert("worker_old".into(), entry);
        ks.save().unwrap();

        // Run `accord status -uvsa --json` against the live peer (must succeed and probe peer).
        run_status(StatusArgs {
            config: None,
            group: Some("default".into()),
            local_only: false,
            show_units: true,
            show_versions: true,
            show_service: true,
            show_telemetry: false,
            show_all: true,
            watch: false,
            interval_ms: 2_000,
            timeout_ms: 2_000,
            json: true,
        })
        .expect("accord status -uvsa --json");
        assert!(
            peer_incompat
                .recorded_requests()
                .iter()
                .any(|r| matches!(r, AgentControlReq::Probe)),
            "`accord status -v` must probe paired reachable peers via AgentControlReq::Probe"
        );

        // Verify VersionCompat variants exist per contract.
        let _variants = [
            VersionCompat::Compatible,
            VersionCompat::MinorWarning("cli mismatch".into()),
            VersionCompat::Incompatible("protocol mismatch".into()),
        ];

        // 2. `accord plugin add / ls / rm` lifecycle & path-traversal safety.
        let src_dir = guard.root().join("ext_plugins");
        fs::create_dir_all(&src_dir).unwrap();
        #[cfg(windows)]
        let (src_name, installed_name) = ("demo-engine.exe", "accord-engine-demo.exe");
        #[cfg(not(windows))]
        let (src_name, installed_name) = ("demo-engine", "accord-engine-demo");

        let src_bin = src_dir.join(src_name);
        fs::write(&src_bin, b"dummy-plugin-binary").unwrap();

        // Path traversal in `--name` or `rm` MUST be rejected.
        assert!(
            run_plugin_add(PluginAddArgs {
                path: src_bin.clone(),
                name: Some("../escape".into()),
                force: true,
            })
            .is_err(),
            "plugin add must reject path traversal names"
        );
        assert!(
            run_plugin_rm(PluginRmArgs {
                name: "../escape".into(),
            })
            .is_err(),
            "plugin rm must reject path traversal names"
        );

        // Install into `<ACCORD_HOME>/plugins/`, list, and remove safely.
        run_plugin_add(PluginAddArgs {
            path: src_bin.clone(),
            name: Some("accord-engine-demo".into()),
            force: true,
        })
        .expect("accord plugin add");
        let installed_path = guard.home().join("plugins").join(installed_name);
        assert!(
            installed_path.is_file(),
            "installed plugin must exist at {}",
            installed_path.display()
        );
        run_plugin_ls(true).expect("accord plugin ls --json");
        assert!(
            discover_trusted_plugins()
                .iter()
                .any(|p| p.name.eq_ignore_ascii_case("accord-engine-demo")),
            "installed plugin must be visible to trusted discovery"
        );

        run_plugin_rm(PluginRmArgs {
            name: "accord-engine-demo".into(),
        })
        .expect("accord plugin rm");
        assert!(!installed_path.exists(), "plugin rm must delete installed binary");
        assert!(
            src_bin.is_file(),
            "plugin rm must never delete binaries outside <ACCORD_HOME>/plugins/"
        );
    }

    #[test]
    fn offline_remote_island_soft_skip_strict_pinned_fail_and_unused_skip() {
        let toml = r#"
[cluster]
host = "host_main"
leader = "host_main.gpu1"
wire_quant = "q8_0"

[islands.host_main]
address = "192.0.2.20:30550"
[islands.host_main.units]
gpu1_vram = { use = true, budget = "-1728MiB" }
sys_ram = { use = true, budget = "free:65%", by = "gpu1" }

[islands.worker_online]
address = "192.0.2.30:30550"
tier = 2
[islands.worker_online.units]
sys_ram = { use = true, budget = "free:50%", by = "cpu" }

[islands.worker_offline]
address = "192.0.2.31:30550"
tier = 2
[islands.worker_offline.units]
sys_ram = { use = true, budget = "free:50%", by = "cpu" }
"#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();

        // 1. Manual pins referencing only `host_main` + `worker_online` must NEVER include unused `worker_offline`.
        let pins = vec![
            ManualLayerPin {
                island_id: "host_main".into(),
                compute_id: "gpu1".into(),
                first_layer: 0,
                end_layer: 24,
            },
            ManualLayerPin {
                island_id: "worker_online".into(),
                compute_id: "cpu".into(),
                first_layer: 24,
                end_layer: 32,
            },
        ];
        let pinned_islands = filter_islands_for_manual_pins(&norm, &pins);
        assert_eq!(
            pinned_islands,
            BTreeSet::from(["host_main".to_string(), "worker_online".to_string()])
        );
        assert!(!pinned_islands.contains("worker_offline"));
        let probe_plan = plan_remote_probes(&norm, &pins);
        assert_eq!(
            probe_plan.required_remotes,
            vec!["worker_online".to_string()]
        );
        assert!(!probe_plan.required_remotes.iter().any(|id| id == "worker_offline"));

        // 2. Non-pinned offline remote island soft-skips by default, fails under `--strict`,
        //    and fails whenever explicitly pinned.
        #[allow(unreachable_patterns)]
        match handle_offline_remote_island(
            "worker_offline",
            "192.0.2.31:30550",
            "connection refused",
            false,
            false,
        )
        .expect("non-pinned offline island must soft-skip when strict=false")
        {
            OfflineDecision::SkipWithWarning(msg) => {
                assert!(
                    msg.contains("worker_offline"),
                    "skip warning must name the skipped island: {msg}"
                );
            }
            other => panic!("expected OfflineDecision::SkipWithWarning, got {other:?}"),
        }

        let strict_err = handle_offline_remote_island(
            "worker_offline",
            "192.0.2.31:30550",
            "connection refused",
            false,
            true,
        )
        .expect_err("offline island must fail under --strict")
        .to_string();
        assert!(
            strict_err.contains("Hint:") || strict_err.contains("strict"),
            "strict error should include actionable hint: {strict_err}"
        );

        let pinned_err = handle_offline_remote_island(
            "worker_offline",
            "192.0.2.31:30550",
            "connection refused",
            true,
            false,
        )
        .expect_err("pinned offline island must fail closed")
        .to_string();
        assert!(
            pinned_err.contains("worker_offline"),
            "pinned offline error must name island: {pinned_err}"
        );

        // 3. Excluding skipped offline islands preserves `host_main` and remaining online peers.
        let excluded = BTreeSet::from(["worker_offline".to_string()]);
        let filtered = build_filtered_cluster_excluding(&norm, &excluded);
        assert!(filtered.islands.contains_key("host_main"));
        assert!(filtered.islands.contains_key("worker_online"));
        assert!(!filtered.islands.contains_key("worker_offline"));

        // 4. 2-tier protocol compatibility: fail closed on ACRD major.minor mismatch, warn on CLI drift.
        assert!(
            check_remote_protocol_compat("worker_online", "0.6.0", Some("0.6.0"), Some(env!("CARGO_PKG_VERSION")))
                .unwrap()
                .is_none()
        );
        let minor_warn = check_remote_protocol_compat(
            "worker_online",
            "0.6.0",
            Some("0.6.0"),
            Some("0.6.99-other"),
        )
        .expect("same ACRD protocol with different CLI version must stay runnable");
        assert!(
            minor_warn.is_some(),
            "CLI version difference should emit a non-fatal warning"
        );
        assert!(
            check_remote_protocol_compat("worker_old", "0.6.0", Some("0.5.0"), Some("0.5.0"))
                .is_err(),
            "ACRD protocol major.minor mismatch must fail closed"
        );

        // 5. Bare `accord up model.gguf` safely enables auto-split when manual pins are omitted.
        assert!(should_use_safe_auto_split(false, false));
        assert!(should_use_safe_auto_split(false, true));
        assert!(!should_use_safe_auto_split(true, false));
    }

    #[test]
    fn phase3_group_set_use_ls_rm_and_up_island_selection_e2e() {
        let guard = AccordHomeGuard::new("p3_group_up");
        let cfg_path = default_cluster_config_path().unwrap();
        fs::write(
            &cfg_path,
            r#"
[cluster]
host = "host_main"
leader = "host_main.gpu1"
wire_quant = "q8_0"

[islands.host_main]
address = "192.0.2.10:30550"
[islands.host_main.units]
gpu1_vram = { use = true, budget = "-1728MiB" }

[islands.worker_a]
address = "192.0.2.20:30550"
tier = 2
[islands.worker_a.units]
sys_ram = { use = true, budget = "free:50%", by = "cpu" }

[islands.worker_b]
address = "192.0.2.30:30550"
tier = 2
[islands.worker_b.units]
sys_ram = { use = true, budget = "free:50%", by = "cpu" }
"#,
        )
        .unwrap();

        let mut ks = HostKeystore::load_or_init("host_main").unwrap();
        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_a".into(),
            address: "192.0.2.20:30550".parse().unwrap(),
            secret_hex: "11".repeat(32),
            cache_dir: "/var/cache/accord".into(),
            slot_num: Some(1),
            hostname: Some("mini-a".into()),
        });
        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_b".into(),
            address: "192.0.2.30:30550".parse().unwrap(),
            secret_hex: "22".repeat(32),
            cache_dir: "/var/cache/accord".into(),
            slot_num: Some(2),
            hostname: Some("mini-b".into()),
        });
        ks.save().unwrap();

        run_group_set(GroupSetArgs {
            name: "duo".into(),
            islands: vec!["#1".into()],
            config: None,
            json: true,
        })
        .expect("group set duo #1");
        run_group_set(GroupSetArgs {
            name: "solo".into(),
            islands: vec!["local".into()],
            config: None,
            json: true,
        })
        .expect("group set solo local");
        run_group_use(GroupUseArgs {
            name: "duo".into(),
            config: None,
            json: true,
        })
        .expect("group use duo");
        run_group_ls(GroupLsArgs {
            config: None,
            json: true,
        })
        .expect("group ls --json");

        let norm = ClusterConfig::load_path(&cfg_path)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(norm.active_group.as_deref(), Some("duo"));
        assert_eq!(norm.groups["duo"].islands, vec!["worker_a".to_string()]);
        assert!(norm.groups["solo"].islands.is_empty());

        // Default selection honors `[cluster].active_group = "duo"`.
        let (duo_c, duo_out) = apply_island_selection_filter(
            &norm,
            Some(&ks),
            &IslandSelectionFilter::default(),
        )
        .unwrap();
        assert_eq!(duo_out.label, "duo");
        assert_eq!(
            duo_c.islands.keys().cloned().collect::<BTreeSet<_>>(),
            BTreeSet::from(["host_main".to_string(), "worker_a".to_string()])
        );

        // `--local` selects Host only.
        let (local_c, local_out) = apply_island_selection_filter(
            &norm,
            Some(&ks),
            &IslandSelectionFilter {
                local_only: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(local_out.label, "local");
        assert_eq!(
            local_c.islands.keys().cloned().collect::<BTreeSet<_>>(),
            BTreeSet::from(["host_main".to_string()])
        );

        // `--only #2` selects Host + worker_b.
        let (only_c, _) = apply_island_selection_filter(
            &norm,
            Some(&ks),
            &IslandSelectionFilter {
                only: vec!["#2".into()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            only_c.islands.keys().cloned().collect::<BTreeSet<_>>(),
            BTreeSet::from(["host_main".to_string(), "worker_b".to_string()])
        );

        // `-g all --exclude worker_a` overrides active_group and excludes worker_a.
        let (excl_c, _) = apply_island_selection_filter(
            &norm,
            Some(&ks),
            &IslandSelectionFilter {
                group: Some("all".into()),
                exclude: vec!["worker_a".into()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            excl_c.islands.keys().cloned().collect::<BTreeSet<_>>(),
            BTreeSet::from(["host_main".to_string(), "worker_b".to_string()])
        );

        // Conflicting flag combinations fail closed.
        assert!(
            apply_island_selection_filter(
                &norm,
                Some(&ks),
                &IslandSelectionFilter {
                    local_only: true,
                    only: vec!["#1".into()],
                    ..Default::default()
                },
            )
            .is_err()
        );
        assert!(
            apply_island_selection_filter(
                &norm,
                Some(&ks),
                &IslandSelectionFilter {
                    local_only: true,
                    group: Some("duo".into()),
                    ..Default::default()
                },
            )
            .is_err()
        );
        assert!(
            apply_island_selection_filter(
                &norm,
                Some(&ks),
                &IslandSelectionFilter {
                    only: vec!["#1".into()],
                    group: Some("duo".into()),
                    ..Default::default()
                },
            )
            .is_err()
        );

        // Removing the active group resets `[cluster].active_group` back to None (`all`).
        run_group_rm(GroupRmArgs {
            name: "duo".into(),
            config: None,
            json: true,
        })
        .expect("group rm duo");
        let after_rm = ClusterConfig::load_path(&cfg_path)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(after_rm.active_group, None);
        assert!(!after_rm.groups.contains_key("duo"));
        assert!(after_rm.groups.contains_key("solo"));
        let _ = guard.home();
    }

    #[test]
    fn phase3_link_open_fixed_session_code_and_inplace_relink_e2e() {
        let guard = AccordHomeGuard::new("p3_link_open");
        let cfg_path = default_cluster_config_path().unwrap();
        fs::write(
            &cfg_path,
            "[cluster]\n\
             host = \"host_main\"\n\
             leader = \"host_main.gpu1\"\n\
             wire_quant = \"q8_0\"\n\n\
             [islands.host_main]\n\
             address = \"127.0.0.1:30550\"\n\
             [islands.host_main.units]\n\
             gpu1_vram = { use = true, budget = \"-1728MiB\" }\n",
        )
        .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind link open listener");
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let session_code = generate_pair_code().unwrap();
        let stop = Arc::new(AtomicBool::new(false));

        let code_srv = session_code.clone();
        let cfg_srv = cfg_path.clone();
        let stop_srv = Arc::clone(&stop);
        let srv = thread::spawn(move || {
            let mut ks = HostKeystore::load_or_init("host_main").unwrap();
            accept_link_loop_with_confirm(
                &listener,
                &code_srv,
                "host_main",
                false,
                Some(3),
                Some(Duration::from_secs(10)),
                Duration::from_millis(10),
                MAX_SEEN_NONCES,
                &cfg_srv,
                &mut ks,
                &stop_srv,
                |_| true,
            )
            .unwrap();
            ks
        });

        let pair_once = |desired_id: Option<&str>, worker_port: u16, host_label: &str| {
            let nonce = generate_nonce_32().unwrap();
            let init = PairInitPayload::build(
                &session_code,
                "host_main",
                desired_id.map(str::to_string),
                Some(worker_port),
                Some(format!(r#"{{"hostname":"{host_label}"}}"#)),
                nonce,
            );
            let mut sock = TcpStream::connect(addr).unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init.encode().unwrap())
                .unwrap();
            let (op, rsp) = recv_unauth_pair_frame(&mut sock, false).unwrap().unwrap();
            assert_eq!(op, WireOp::PairAccept);
            let acc = PairAcceptPayload::decode(&rsp).unwrap();
            let secret = acc.verify_and_unmask(&session_code, &nonce).unwrap();
            (acc.island_id, secret)
        };

        // 1. Pair two distinct workers using the SAME session-fixed Pair Code.
        let (id1, sec1) = pair_once(Some("mini_one"), 30561, "mini-1");
        let (id2, sec2) = pair_once(Some("mini_two"), 30562, "mini-2");
        assert_eq!(id1, "mini_one");
        assert_eq!(id2, "mini_two");
        assert_ne!(sec1, sec2);

        // 2. Re-link `mini_one` in-place with the SAME session code -> preserves ID & slot_num,
        //    rotates secret, and replaces `[islands.mini_one]` cleanly without duplicates.
        let (id1_re, sec1_re) = pair_once(Some("mini_one"), 30561, "mini-1-renamed");
        assert_eq!(id1_re, "mini_one");
        assert_ne!(sec1, sec1_re);

        let ks = srv.join().unwrap();
        assert_eq!(ks.all_islands().len(), 2);
        assert_eq!(ks.all_islands()["mini_one"].slot_num, Some(1));
        assert_eq!(ks.all_islands()["mini_two"].slot_num, Some(2));
        assert_eq!(
            ks.all_islands()["mini_one"].hostname.as_deref(),
            Some("mini-1-renamed")
        );

        let raw_toml = fs::read_to_string(&cfg_path).unwrap();
        assert_eq!(
            raw_toml.matches("[islands.mini_one]").count(),
            1,
            "in-place re-link must not produce duplicate [islands.mini_one] sections:\n{raw_toml}"
        );
        let validated = ClusterConfig::parse_accord_toml(&raw_toml)
            .unwrap()
            .validate()
            .unwrap();
        assert!(validated.islands.contains_key("mini_one"));
        assert!(validated.islands.contains_key("mini_two"));

        // 3. Auto-accept (`-y`) mode MUST refuse silent overwrite of an existing island.
        let listener_auto = TcpListener::bind("127.0.0.1:0").expect("bind auto link open listener");
        listener_auto.set_nonblocking(true).unwrap();
        let addr_auto = listener_auto.local_addr().unwrap();
        let code_auto = generate_pair_code().unwrap();
        let code_auto_srv = code_auto.clone();
        let cfg_auto_srv = cfg_path.clone();
        let stop_auto = Arc::new(AtomicBool::new(false));
        let stop_auto_srv = Arc::clone(&stop_auto);
        let srv_auto = thread::spawn(move || {
            let mut ks_auto = HostKeystore::load_or_init("host_main").unwrap();
            accept_link_loop(
                &listener_auto,
                &code_auto_srv,
                "host_main",
                true,
                Some(1),
                Some(Duration::from_secs(10)),
                Duration::from_millis(10),
                &cfg_auto_srv,
                &mut ks_auto,
                &stop_auto_srv,
            )
            .unwrap();
        });
        let nonce_auto = generate_nonce_32().unwrap();
        let init_auto = PairInitPayload::build(
            &code_auto,
            "host_main",
            Some("mini_one".into()),
            Some(30561),
            Some(r#"{"hostname":"mini-1-auto-blocked"}"#.into()),
            nonce_auto,
        );
        let mut sock_auto = TcpStream::connect(addr_auto).unwrap();
        sock_auto
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        send_unauth_pair_frame(
            &mut sock_auto,
            true,
            WireOp::PairInit,
            &init_auto.encode().unwrap(),
        )
        .unwrap();
        let (op_auto, rsp_auto) = recv_unauth_pair_frame(&mut sock_auto, false)
            .unwrap()
            .unwrap();
        assert_eq!(op_auto, WireOp::ErrorRsp);
        let err_auto = ErrorRspPayload::decode(&rsp_auto).unwrap();
        assert!(
            err_auto.message.contains("auto-accept (-y)"),
            "unexpected ErrorRsp message: {}",
            err_auto.message
        );
        stop_auto.store(true, Ordering::Relaxed);
        srv_auto.join().unwrap();
        let _ = guard.home();
    }

    #[test]
    fn phase3_down_stops_composite_selection_labels_and_scopes_named_groups() {
        let guard = AccordHomeGuard::new("p3_down_labels");
        let run_dir = accord_data_dir().unwrap().join("run");
        let up_state_path = run_dir.join("up.json");
        let up_tok = hex_encode_32(&[0x9Au8; 32]);

        let sec_a = [0xA1u8; 32];
        let sec_b = [0xB2u8; 32];
        let worker_a = MockAgentRpcServer::start(
            "host_main",
            "worker_a",
            sec_a,
            Some("0.6.0"),
            Some(env!("CARGO_PKG_VERSION")),
            false,
            None,
        );
        let worker_b = MockAgentRpcServer::start(
            "host_main",
            "worker_b",
            sec_b,
            Some("0.6.0"),
            Some(env!("CARGO_PKG_VERSION")),
            false,
            None,
        );

        let cfg_path = default_cluster_config_path().unwrap();
        fs::write(
            &cfg_path,
            format!(
                "[cluster]\n\
                 host = \"host_main\"\n\
                 leader = \"host_main.gpu1\"\n\n\
                 [islands.host_main]\n\
                 address = \"127.0.0.1:30550\"\n\
                 [islands.host_main.units]\n\
                 gpu1_vram = {{ use = true, budget = \"-1728MiB\" }}\n\n\
                 [islands.worker_a]\n\
                 address = \"{}\"\n\
                 [islands.worker_a.units]\n\
                 sys_ram = {{ use = true, budget = \"free:50%\", by = \"cpu\" }}\n\n\
                 [islands.worker_b]\n\
                 address = \"{}\"\n\
                 [islands.worker_b.units]\n\
                 sys_ram = {{ use = true, budget = \"free:50%\", by = \"cpu\" }}\n\n\
                 [groups.duo]\n\
                 islands = [\"worker_a\"]\n",
                worker_a.addr, worker_b.addr
            ),
        )
        .unwrap();

        let mut ks = HostKeystore::load_or_init("host_main").unwrap();
        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_a".into(),
            address: worker_a.addr,
            secret_hex: hex_encode_32(&sec_a),
            cache_dir: "/var/cache/accord".into(),
            slot_num: Some(1),
            hostname: Some("mini-a".into()),
        });
        ks.upsert_island(PairedIslandEntry {
            island_id: "worker_b".into(),
            address: worker_b.addr,
            secret_hex: hex_encode_32(&sec_b),
            cache_dir: "/var/cache/accord".into(),
            slot_num: Some(2),
            hostname: Some("mini-b".into()),
        });
        ks.save().unwrap();

        // 1. Bare `accord down` stops live `up.json` with composite labels (`only:#1`, `all,-worker_b`).
        for label in ["only:#1", "all,-worker_b"] {
            let ctrl = MockControlServer::start(
                up_tok.clone(),
                label.into(),
                "qwen38".into(),
                "127.0.0.1:8080".into(),
                Some(up_state_path.clone()),
            );
            write_secret_json_0600(
                &up_state_path,
                &UpRunState {
                    pid: std::process::id(),
                    started_unix_ms: 1_700_000_000_000,
                    group: label.into(),
                    gateway_bind: "127.0.0.1:8080".into(),
                    model: "qwen38".into(),
                    control_addr: ctrl.addr.to_string(),
                    control_token_hex: up_tok.clone(),
                    paused: false,
                    idle_unload_secs: None,
                    stages: Vec::new(),
                },
            )
            .unwrap();

            run_down(DownArgs {
                group: None,
                config: None,
                all: false,
                local_only: false,
                timeout_ms: 2_000,
                json: true,
            })
            .unwrap_or_else(|e| panic!("bare `accord down` must succeed for label {label:?}: {e:#}"));
            assert!(
                ctrl.recorded_verbs().iter().any(|v| v == "STOP"),
                "live `up` with label {label:?} must receive STOP"
            );
        }

        // 2. `accord down -g duo` scopes remote sweep strictly to `[groups.duo]` (`worker_a` only).
        let before_a = worker_a.recorded_requests().len();
        let before_b = worker_b.recorded_requests().len();
        run_down(DownArgs {
            group: Some("duo".into()),
            config: None,
            all: false,
            local_only: false,
            timeout_ms: 2_000,
            json: true,
        })
        .expect("accord down -g duo");
        assert!(
            worker_a.recorded_requests().len() > before_a,
            "`down -g duo` must sweep `worker_a`"
        );
        assert_eq!(
            worker_b.recorded_requests().len(),
            before_b,
            "`down -g duo` must NOT sweep `worker_b` outside `[groups.duo]`"
        );
        let _ = guard.home();
    }
}
