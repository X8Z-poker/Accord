//! `accord down` (`stop`) — cleanly stop local `accord up`, sweep remote Island Agents
//! (`StopWorker` or `ShutdownAgent` with `--all`), and optionally stop local `accord link` agent.
//!
//! Role: gives users one reliable command to release VRAM/RAM across local and paired machines.
//! Inputs: `DownArgs` (`group`, `config`, `all`, `local_only`, `timeout_ms`, `json`).
//! Outputs: `DownReport` printed as JSON or concise human summary.
//! Invariants: remote sweep never fails the whole command when one peer is already offline;
//! `accord down` never deletes cache files (cache cleanup lives exclusively in `accord cache prune`).

use crate::auto_up_prep::agent_rpc_call;
use crate::keystore::{HostKeystore, is_safe_ident};
use crate::local_cfg::resolve_cluster_config_path;
use crate::pair_cmd::{DEFAULT_AGENT_PORT, parse_peer_socket_addr};
use crate::run_state::{
    LocalStopOutcome, load_live_up_state_in, run_state_dir, stop_local_agent_in, stop_local_up_in,
};
use accord_config::{ClusterConfig, NormalizedCluster};
use accord_wire::{
    AgentControlReq, AgentControlRsp, AuthenticatedChannel, EdgeKind, FrameBounds, OpHeader,
    ShutdownReq, StageRole, WireOp, zeroize_bytes,
};
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// CLI arguments for `accord down` (`stop`).
#[derive(Clone, Debug)]
pub struct DownArgs {
    pub group: Option<String>,
    pub config: Option<PathBuf>,
    pub all: bool,
    pub local_only: bool,
    pub timeout_ms: u64,
    pub json: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RemoteSweepResult {
    pub island_id: String,
    pub address: String,
    pub op: String,
    pub ok: bool,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DownReport {
    pub local_up: LocalStopOutcome,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_agent: Option<LocalStopOutcome>,
    pub remote_islands: Vec<RemoteSweepResult>,
}

/// Target remote Island Agent paired with this Host.
#[derive(Clone)]
pub(crate) struct RemoteSweepTarget {
    pub island_id: String,
    pub host_id: String,
    pub address: SocketAddr,
    pub secret_bytes: Vec<u8>,
}

impl Drop for RemoteSweepTarget {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.secret_bytes);
    }
}

/// Execute `accord down` using the active `<ACCORD_HOME>` state directories.
#[allow(dead_code)]
pub fn run_down(args: DownArgs) -> Result<()> {
    let cli_group = args
        .group
        .as_deref()
        .map(validate_group_name)
        .transpose()?
        .filter(|g| !g.eq_ignore_ascii_case("all"));
    let run_dir = run_state_dir()?;
    let live_up = load_live_up_state_in(&run_dir).ok().flatten();

    let targets = if args.local_only
        || (cli_group.is_none()
            && !args.all
            && live_up
                .as_ref()
                .is_some_and(|s| s.group.trim().eq_ignore_ascii_case("local")))
    {
        Vec::new()
    } else {
        let live_group = live_up
            .as_ref()
            .map(|s| s.group.trim())
            .filter(|g| {
                is_safe_ident(g)
                    && !g.eq_ignore_ascii_case("all")
                    && !g.eq_ignore_ascii_case("local")
            });
        let eff_group = cli_group.or(live_group);
        let mut collected =
            collect_remote_targets(args.config.as_deref(), eff_group, args.all)?;
        if cli_group.is_none()
            && !args.all
            && args.config.is_none()
            && live_group.is_none()
            && let Some(ref st) = live_up
            && !st.stages.is_empty()
        {
            let stage_islands: BTreeSet<&str> =
                st.stages.iter().map(|s| s.island_id.as_str()).collect();
            collected.retain(|t| stage_islands.contains(t.island_id.as_str()));
        }
        collected
    };

    let report = execute_down_in(&run_dir, &targets, &args)?;
    print_down_report(&report, args.json)
}

fn validate_group_name(group: &str) -> Result<&str> {
    let trimmed = group.trim();
    ensure!(
        is_safe_ident(trimmed),
        "invalid group name {group:?} (allowed: ASCII letters, digits, '_', '-')"
    );
    Ok(trimmed)
}

pub(crate) fn execute_down_in(
    run_dir: &Path,
    targets: &[RemoteSweepTarget],
    args: &DownArgs,
) -> Result<DownReport> {
    let timeout = Duration::from_millis(args.timeout_ms.max(500));

    let local_up = stop_local_up_in(run_dir, timeout)?;

    let mut remote_islands = Vec::new();
    if !args.local_only {
        let per_peer_timeout = timeout.min(Duration::from_secs(5));
        for target in targets {
            remote_islands.push(sweep_remote_island(target, args.all, per_peer_timeout));
        }
    }

    let local_agent = if args.all {
        Some(stop_local_agent_in(run_dir, timeout)?)
    } else {
        None
    };

    Ok(DownReport {
        local_up,
        local_agent,
        remote_islands,
    })
}

fn collect_remote_targets(
    explicit_config: Option<&Path>,
    group: Option<&str>,
    include_all_paired: bool,
) -> Result<Vec<RemoteSweepTarget>> {
    let validated_group = group
        .map(validate_group_name)
        .transpose()?
        .filter(|g| !g.eq_ignore_ascii_case("all"));
    let cfg_path = if include_all_paired && validated_group.is_none() {
        None
    } else {
        resolve_cluster_config_path(explicit_config, validated_group)?
    };
    let ks = HostKeystore::load_or_init("host_main")?;
    filter_remote_targets_from_keystore(
        &ks,
        explicit_config.is_some(),
        validated_group,
        cfg_path.as_deref(),
        include_all_paired,
    )
}

fn remote_ids_for_cluster(
    norm: &accord_config::NormalizedCluster,
    group: Option<&str>,
) -> BTreeSet<String> {
    if let Some(g) = group
        && let Some(gcfg) = norm.groups.get(g)
    {
        return gcfg
            .islands
            .iter()
            .filter(|id| *id != &norm.host_island && norm.islands.contains_key(*id))
            .cloned()
            .collect();
    }
    norm.islands
        .keys()
        .filter(|id| *id != &norm.host_island)
        .cloned()
        .collect()
}

fn cluster_island_addresses(norm: &NormalizedCluster) -> BTreeMap<String, String> {
    norm.islands
        .iter()
        .map(|(id, isl)| (id.clone(), isl.address.clone()))
        .collect()
}

fn resolve_sweep_peer_addr(
    config_address: Option<&str>,
    keystore_address: SocketAddr,
) -> SocketAddr {
    if let Some(raw) = config_address {
        let trimmed = raw.trim();
        if !trimmed.is_empty()
            && let Ok(addr) = parse_peer_socket_addr(trimmed, DEFAULT_AGENT_PORT)
        {
            return addr;
        }
    }
    keystore_address
}

fn filter_remote_targets_from_keystore(
    ks: &HostKeystore,
    explicit_config: bool,
    validated_group: Option<&str>,
    resolved_cfg_path: Option<&Path>,
    include_all_paired: bool,
) -> Result<Vec<RemoteSweepTarget>> {
    let validated_group = validated_group.filter(|g| !g.eq_ignore_ascii_case("all"));
    // Scope remote sweep strictly across cluster config / `[groups.<g>]` / keystore entries:
    // - `--all` without `-g`: sweep every paired island in `ks`.
    // - explicit `--config`: load & validate (fail closed on missing/invalid config); scope to
    //   `[groups.<g>].islands` when `-g` matches a defined group, else all non-host islands.
    // - explicit `--group <g>`: if resolved config exists, scope to `[groups.<g>].islands` when
    //   present (falling back to all non-host islands for legacy `groups/<g>.toml` files); if
    //   config is missing and `--all` is false, scope to empty.
    // - default (no flags): scope to resolved cluster config if present, else all paired islands.
    let (allowed_ids, config_addresses): (Option<BTreeSet<String>>, BTreeMap<String, String>) =
        if include_all_paired && validated_group.is_none() {
            (None, BTreeMap::new())
        } else if explicit_config {
            let p = resolved_cfg_path.context("missing explicit cluster config path")?;
            let norm = ClusterConfig::load_path(p)?.validate()?;
            (
                Some(remote_ids_for_cluster(&norm, validated_group)),
                cluster_island_addresses(&norm),
            )
        } else if validated_group.is_some() {
            match resolved_cfg_path {
                Some(p) if p.is_file() => {
                    let norm = ClusterConfig::load_path(p)?.validate()?;
                    (
                        Some(remote_ids_for_cluster(&norm, validated_group)),
                        cluster_island_addresses(&norm),
                    )
                }
                _ if include_all_paired => (None, BTreeMap::new()),
                _ => (Some(BTreeSet::new()), BTreeMap::new()),
            }
        } else if let Some(p) = resolved_cfg_path
            && p.is_file()
        {
            let norm = ClusterConfig::load_path(p)?.validate()?;
            (
                Some(remote_ids_for_cluster(&norm, None)),
                cluster_island_addresses(&norm),
            )
        } else {
            (None, BTreeMap::new())
        };

    let mut targets = Vec::new();
    for (id, entry) in ks.all_islands() {
        if let Some(ref allowed) = allowed_ids
            && !allowed.contains(id)
        {
            continue;
        }
        if let Ok(sec) = entry.secret_bytes() {
            let address = resolve_sweep_peer_addr(
                config_addresses.get(id).map(String::as_str),
                entry.address,
            );
            targets.push(RemoteSweepTarget {
                island_id: id.clone(),
                host_id: ks.host_id.clone(),
                address,
                secret_bytes: sec.to_vec(),
            });
        }
    }
    Ok(targets)
}

pub(crate) fn sweep_remote_island(
    target: &RemoteSweepTarget,
    shutdown_agent: bool,
    timeout: Duration,
) -> RemoteSweepResult {
    let op_name = if shutdown_agent {
        "shutdown_agent"
    } else {
        "stop_worker"
    };
    let req = if shutdown_agent {
        AgentControlReq::ShutdownAgent
    } else {
        AgentControlReq::StopWorker
    };

    let sock = match TcpStream::connect_timeout(&target.address, timeout) {
        Ok(s) => s,
        Err(err) => {
            return RemoteSweepResult {
                island_id: target.island_id.clone(),
                address: target.address.to_string(),
                op: op_name.to_string(),
                ok: false,
                detail: format!("unreachable ({err})"),
            };
        }
    };
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(timeout));
    let _ = sock.set_write_timeout(Some(timeout));

    let bounds = match FrameBounds::new(8192, 4, 4096, 16, 64) {
        Ok(b) => b,
        Err(err) => {
            return RemoteSweepResult {
                island_id: target.island_id.clone(),
                address: target.address.to_string(),
                op: op_name.to_string(),
                ok: false,
                detail: format!("internal frame bounds error: {err}"),
            };
        }
    };

    let mut ch = match AuthenticatedChannel::connect_initiator(
        sock,
        &target.secret_bytes,
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        &target.host_id,
        &target.island_id,
        bounds,
    ) {
        Ok(c) => c,
        Err(err) => {
            return RemoteSweepResult {
                island_id: target.island_id.clone(),
                address: target.address.to_string(),
                op: op_name.to_string(),
                ok: false,
                detail: format!("auth failed: {err:#}"),
            };
        }
    };

    let rpc_res = agent_rpc_call(&mut ch, &req);
    let shut_payload = ShutdownReq {
        hdr: OpHeader::control(0, 0, 0, 0, 0),
    }
    .encode()
    .unwrap_or_default();
    let _ = ch.send_frame(WireOp::Shutdown, 0, &shut_payload);

    match rpc_res {
        Ok(AgentControlRsp::WorkerStopped) => RemoteSweepResult {
            island_id: target.island_id.clone(),
            address: target.address.to_string(),
            op: op_name.to_string(),
            ok: true,
            detail: "worker stopped".to_string(),
        },
        Ok(AgentControlRsp::AgentShuttingDown) => RemoteSweepResult {
            island_id: target.island_id.clone(),
            address: target.address.to_string(),
            op: op_name.to_string(),
            ok: true,
            detail: "agent shutting down".to_string(),
        },
        Ok(other) => RemoteSweepResult {
            island_id: target.island_id.clone(),
            address: target.address.to_string(),
            op: op_name.to_string(),
            ok: false,
            detail: format!("unexpected reply: {other:?}"),
        },
        Err(err) => RemoteSweepResult {
            island_id: target.island_id.clone(),
            address: target.address.to_string(),
            op: op_name.to_string(),
            ok: false,
            detail: format!("RPC failed: {err:#}"),
        },
    }
}

fn format_local_outcome(label: &str, outcome: &LocalStopOutcome) -> String {
    match outcome {
        LocalStopOutcome::NotRunning => format!("{label}: not running"),
        LocalStopOutcome::CleanedStale { pid } => {
            format!("{label}: cleaned stale state (dead pid={pid})")
        }
        LocalStopOutcome::StoppedGracefully { pid } => {
            format!("{label}: stopped gracefully (pid={pid})")
        }
        LocalStopOutcome::ForceTerminated { pid } => {
            format!("{label}: force-terminated after timeout (pid={pid})")
        }
    }
}

fn print_down_report(report: &DownReport, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(report)?);
        return Ok(());
    }
    println!("Accord Down:");
    println!("  {}", format_local_outcome("Local up", &report.local_up));
    if let Some(ref ag) = report.local_agent {
        println!("  {}", format_local_outcome("Local agent", ag));
    }
    for r in &report.remote_islands {
        let tag = if r.ok { "OK" } else { "SKIP" };
        println!(
            "  Remote '{}' ({}) [{}] {}: {}",
            r.island_id, r.address, tag, r.op, r.detail
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run_state::{LocalControlServer, UpControlMeta};
    use accord_wire::{PeerCredentialPolicy, ReplayGuard};
    use std::fs;
    use std::net::{IpAddr, Ipv4Addr, TcpListener};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::thread;

    static DOWN_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_dir(tag: &str) -> PathBuf {
        let seq = DOWN_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "accord_down_cmd_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn spawn_mock_agent(
        secret: [u8; 32],
    ) -> (SocketAddr, thread::JoinHandle<Option<AgentControlReq>>) {
        let listener = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .expect("bind mock agent");
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (sock, _) = listener.accept().ok()?;
            let _ = sock.set_read_timeout(Some(Duration::from_secs(3)));
            let _ = sock.set_write_timeout(Some(Duration::from_secs(3)));
            let bounds = FrameBounds::new(8192, 4, 4096, 16, 64).ok()?;
            let mut replay = ReplayGuard::new(64);
            let policy = PeerCredentialPolicy::host_to_stage(
                "host_main",
                "mini_pc",
                StageRole::Stage,
            );
            let mut ch = AuthenticatedChannel::accept_responder(
                sock,
                &secret,
                &policy,
                bounds,
                &mut replay,
            )
            .ok()?;
            let (hdr, payload) = ch.recv_frame().ok()??;
            if hdr.op != WireOp::AgentRpc {
                return None;
            }
            let req = AgentControlReq::decode(&payload).ok()?;
            let rsp = match &req {
                AgentControlReq::StopWorker => AgentControlRsp::WorkerStopped,
                AgentControlReq::ShutdownAgent => AgentControlRsp::AgentShuttingDown,
                _ => AgentControlRsp::Error {
                    message: "unexpected".into(),
                },
            };
            let rsp_bytes = rsp.encode().ok()?;
            let _ = ch.send_frame(WireOp::AgentRpc, 0, &rsp_bytes);
            Some(req)
        });
        (addr, handle)
    }

    #[test]
    fn down_stops_local_up_sweeps_remote_stop_worker_and_respects_local_only() {
        let root = temp_dir("stop_worker");
        let run_dir = root.join("run");
        let up_shutdown = Arc::new(AtomicBool::new(false));
        let up_srv = LocalControlServer::start_for_up_in(
            &run_dir,
            UpControlMeta {
                group: "default".into(),
                gateway_bind: "127.0.0.1:8080".into(),
                model: "demo".into(),
                idle_unload_secs: None,
                stages: Vec::new(),
            },
            Arc::clone(&up_shutdown),
            None,
        )
        .unwrap();

        let secret = [0x5Au8; 32];
        let (agent_addr, agent_handle) = spawn_mock_agent(secret);
        let targets = vec![RemoteSweepTarget {
            island_id: "mini_pc".into(),
            host_id: "host_main".into(),
            address: agent_addr,
            secret_bytes: secret.to_vec(),
        }];

        let args = DownArgs {
            group: None,
            config: None,
            all: false,
            local_only: false,
            timeout_ms: 2_000,
            json: true,
        };
        let rep = execute_down_in(&run_dir, &targets, &args).unwrap();
        assert_eq!(
            rep.local_up,
            LocalStopOutcome::StoppedGracefully {
                pid: std::process::id()
            }
        );
        assert!(up_shutdown.load(Ordering::SeqCst));
        assert!(rep.local_agent.is_none());
        assert_eq!(rep.remote_islands.len(), 1);
        assert!(rep.remote_islands[0].ok);
        assert_eq!(rep.remote_islands[0].op, "stop_worker");
        assert_eq!(agent_handle.join().unwrap(), Some(AgentControlReq::StopWorker));

        // `--local` skips remote sweep completely.
        let local_args = DownArgs {
            local_only: true,
            ..args
        };
        drop(up_srv);
        let rep_local = execute_down_in(&run_dir, &targets, &local_args).unwrap();
        assert!(rep_local.remote_islands.is_empty());
        assert_eq!(rep_local.local_up, LocalStopOutcome::NotRunning);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn down_all_sends_shutdown_agent_stops_local_agent_and_never_deletes_cache() {
        let root = temp_dir("down_all");
        let run_dir = root.join("run");
        let cache_dir = root.join("cache");
        fs::create_dir_all(&cache_dir).unwrap();
        let slice = cache_dir.join("slice.gguf");
        let part = cache_dir.join(".part.123");
        fs::write(&slice, vec![9u8; 32]).unwrap();
        fs::write(&part, vec![7u8; 16]).unwrap();

        let agent_shutdown = Arc::new(AtomicBool::new(false));
        let agent_srv = LocalControlServer::start_for_agent_in(
            &run_dir,
            "0.0.0.0:30550".into(),
            vec!["default".into()],
            Arc::clone(&agent_shutdown),
        )
        .unwrap();

        let secret = [0x33u8; 32];
        let (remote_addr, remote_handle) = spawn_mock_agent(secret);
        let targets = vec![RemoteSweepTarget {
            island_id: "mini_pc".into(),
            host_id: "host_main".into(),
            address: remote_addr,
            secret_bytes: secret.to_vec(),
        }];

        // `accord down --all` stops agents and leaves cache files untouched.
        let args = DownArgs {
            group: None,
            config: None,
            all: true,
            local_only: false,
            timeout_ms: 2_000,
            json: false,
        };
        let rep = execute_down_in(&run_dir, &targets, &args).unwrap();
        assert_eq!(
            rep.local_agent,
            Some(LocalStopOutcome::StoppedGracefully {
                pid: std::process::id()
            })
        );
        assert!(agent_shutdown.load(Ordering::SeqCst));
        assert_eq!(rep.remote_islands.len(), 1);
        assert!(rep.remote_islands[0].ok);
        assert_eq!(rep.remote_islands[0].op, "shutdown_agent");
        assert_eq!(
            remote_handle.join().unwrap(),
            Some(AgentControlReq::ShutdownAgent)
        );
        assert!(slice.is_file(), "`accord down` must leave cache slices untouched");
        assert!(part.is_file(), "`accord down` must leave cache temp files untouched");

        // Verify JSON serialization works cleanly and does not include cache purge fields.
        let json_str = serde_json::to_string(&rep).unwrap();
        assert!(json_str.contains("shutdown_agent"));
        assert!(!json_str.contains("purged_cache"));

        drop(agent_srv);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn down_rejects_invalid_group_traversal_and_scopes_multigroup_targets() {
        use crate::keystore::PairedIslandEntry;

        // Path-traversal / invalid group names fail closed before sweeping any islands.
        for bad in ["../bad", "../../etc", "a/b", "bad group", ""] {
            assert!(
                collect_remote_targets(None, Some(bad), false).is_err(),
                "expected invalid group {bad:?} to be rejected"
            );
            assert!(
                collect_remote_targets(None, Some(bad), true).is_err(),
                "expected invalid group {bad:?} to be rejected even with --all"
            );
        }

        let mut ks = HostKeystore::new("host_main");
        ks.upsert_island(PairedIslandEntry {
            island_id: "mini_pc".to_string(),
            address: "192.0.2.30:30550".parse().unwrap(),
            secret_hex: "aa".repeat(32),
            cache_dir: "/var/cache/accord".to_string(),
            slot_num: Some(1),
            hostname: Some("mini".to_string()),
        });
        ks.upsert_island(PairedIslandEntry {
            island_id: "office_box".to_string(),
            address: "198.51.100.40:30550".parse().unwrap(),
            secret_hex: "bb".repeat(32),
            cache_dir: "/var/cache/accord".to_string(),
            slot_num: Some(1),
            hostname: Some("office".to_string()),
        });

        let root = temp_dir("scope");
        let missing_toml = root.join("nonexistent.toml");
        let office_toml = root.join("office.toml");
        fs::write(
            &office_toml,
            r#"
[cluster]
host = "host_main"
leader = "host_main.gpu1"

[islands.host_main]
address = "192.0.2.20:30550"

[islands.host_main.units]
gpu1_vram = { use = true, budget = "8GiB" }

[islands.office_box]
address = "198.51.100.40:30550"

[islands.office_box.units]
sys_ram = { use = true, budget = "8GiB", by = "cpu" }
"#,
        )
        .unwrap();

        // Explicit missing `--config` fails closed instead of silently sweeping all islands.
        assert!(
            filter_remote_targets_from_keystore(&ks, true, None, Some(&missing_toml), false)
                .is_err()
        );

        // Explicit `--group` whose `.toml` does not exist scopes to empty (never widens to default).
        let empty_group = filter_remote_targets_from_keystore(
            &ks,
            false,
            Some("ghost"),
            Some(&missing_toml),
            false,
        )
        .unwrap();
        assert!(empty_group.is_empty());

        // Explicit `--group office` with `office.toml` sweeps ONLY `office_box` with office secret!
        let office_targets = filter_remote_targets_from_keystore(
            &ks,
            false,
            Some("office"),
            Some(&office_toml),
            false,
        )
        .unwrap();
        assert_eq!(office_targets.len(), 1);
        assert_eq!(office_targets[0].island_id, "office_box");
        assert_eq!(office_targets[0].secret_bytes, vec![0xbb; 32]);

        // `--all` (no `-g`) sweeps islands across BOTH `default` and `office`.
        let all_targets =
            filter_remote_targets_from_keystore(&ks, false, None, None, true).unwrap();
        let all_ids: BTreeSet<String> = all_targets.iter().map(|t| t.island_id.clone()).collect();
        assert_eq!(
            all_ids,
            BTreeSet::from(["mini_pc".to_string(), "office_box".to_string()])
        );

        // `cluster.toml` with `[groups.duo]`: `-g duo` scopes strictly to `duo`'s islands,
        // while `-g all` sweeps every non-host island.
        let cluster_toml = root.join("cluster.toml");
        fs::write(
            &cluster_toml,
            r#"
[cluster]
host = "host_main"
leader = "host_main.gpu1"

[islands.host_main]
address = "192.0.2.20:30550"
[islands.host_main.units]
gpu1_vram = { use = true, budget = "8GiB" }

[islands.mini_pc]
address = "192.0.2.30:30550"
[islands.mini_pc.units]
sys_ram = { use = true, budget = "8GiB", by = "cpu" }

[islands.office_box]
address = "198.51.100.40:30550"
[islands.office_box.units]
sys_ram = { use = true, budget = "8GiB", by = "cpu" }

[groups.duo]
islands = ["mini_pc"]
"#,
        )
        .unwrap();
        let duo_targets = filter_remote_targets_from_keystore(
            &ks,
            false,
            Some("duo"),
            Some(&cluster_toml),
            false,
        )
        .unwrap();
        assert_eq!(duo_targets.len(), 1);
        assert_eq!(duo_targets[0].island_id, "mini_pc");

        let all_grp_targets = filter_remote_targets_from_keystore(
            &ks,
            false,
            Some("all"),
            Some(&cluster_toml),
            false,
        )
        .unwrap();
        let all_grp_ids: BTreeSet<String> =
            all_grp_targets.iter().map(|t| t.island_id.clone()).collect();
        assert_eq!(
            all_grp_ids,
            BTreeSet::from(["mini_pc".to_string(), "office_box".to_string()])
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn down_prefers_explicit_cluster_toml_address_and_falls_back_to_keystore() {
        use crate::keystore::PairedIslandEntry;

        let old_addr: SocketAddr = "192.0.2.30:30550".parse().unwrap();
        let override_addr: SocketAddr = "127.0.0.1:30550".parse().unwrap();

        // Pure helper prefers explicit config address and falls back on empty / missing / invalid.
        assert_eq!(resolve_sweep_peer_addr(Some("127.0.0.1:30550"), old_addr), override_addr);
        assert_eq!(resolve_sweep_peer_addr(Some("127.0.0.1"), old_addr), override_addr);
        assert_eq!(resolve_sweep_peer_addr(Some(""), old_addr), old_addr);
        assert_eq!(resolve_sweep_peer_addr(Some("   "), old_addr), old_addr);
        assert_eq!(resolve_sweep_peer_addr(None, old_addr), old_addr);

        let mut ks = HostKeystore::new("host_main");
        ks.upsert_island(PairedIslandEntry {
            island_id: "mini_pc".to_string(),
            address: old_addr,
            secret_hex: "aa".repeat(32),
            cache_dir: "/var/cache/accord".to_string(),
            slot_num: Some(1),
            hostname: Some("mini".to_string()),
        });

        let root = temp_dir("addr_override");
        let cluster_toml = root.join("cluster.toml");
        fs::write(
            &cluster_toml,
            r#"
[cluster]
host = "host_main"
leader = "host_main.gpu1"

[islands.host_main]
address = "192.0.2.20:30550"
[islands.host_main.units]
gpu1_vram = { use = true, budget = "8GiB" }

[islands.mini_pc]
address = "127.0.0.1:30550"
[islands.mini_pc.units]
sys_ram = { use = true, budget = "8GiB", by = "cpu" }
"#,
        )
        .unwrap();

        // When `cluster.toml` is loaded, explicit `127.0.0.1:30550` overrides stale keystore IP.
        let cfg_targets =
            filter_remote_targets_from_keystore(&ks, false, None, Some(&cluster_toml), false)
                .unwrap();
        assert_eq!(cfg_targets.len(), 1);
        assert_eq!(cfg_targets[0].island_id, "mini_pc");
        assert_eq!(cfg_targets[0].address, override_addr);
        assert_eq!(cfg_targets[0].secret_bytes, vec![0xaa; 32]);

        // When no cluster config is loaded (`--all`), falls back to keystore `entry.address`.
        let ks_targets =
            filter_remote_targets_from_keystore(&ks, false, None, None, true).unwrap();
        assert_eq!(ks_targets.len(), 1);
        assert_eq!(ks_targets[0].address, old_addr);

        let _ = fs::remove_dir_all(&root);
    }
}
