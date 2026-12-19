//! `accord logs` — pull bounded agent/worker logs from one paired island or all islands (`--all`)
//! over authenticated `agent-rpc` (`AgentControlReq::GetLogs`).
//!
//! Role: resolves paired island targets from `HostKeystore`, fetches role-filtered logs in
//! parallel via `std::thread::scope`, supports incremental `--follow` polling with `since_seq`,
//! and optionally dumps per-island `.log` or `.json` files under `--out <dir>`.
//! Inputs: `LogsArgs` (`island`, `all`, `role`, `tail`, `follow`, `out`, `config`, `timeout_ms`,
//! `json`), `HostKeystore`, and optional `cluster.toml` address overrides.
//! Outputs: grouped human text, JSON/NDJSON stdout, and optional per-island saved log files.
//! Invariants: rejects passing both `<island>` and `--all` or neither; caps `--tail` at
//! `MAX_AGENT_LOG_TAIL_LINES`; zeroizes target secrets on `Drop`; `--json` emits zero ANSI escapes.

mod format;

pub use format::{dump_logs_to_dir, format_logs_human_styled, format_logs_json};

use crate::keystore::{HostKeystore, is_safe_ident};
use crate::local_cfg::load_optional_cluster_config;
use crate::status_cmd::agent_rpc_call_addr;
use crate::term_style::Style;
use accord_wire::{
    AgentControlReq, AgentControlRsp, AgentLogRole, AgentLogsReq, AgentLogsRsp,
    MAX_AGENT_LOG_TAIL_LINES, zeroize_bytes,
};
use anyhow::{Result, bail, ensure};
use format::{
    append_follow_dump, format_follow_delta_styled, init_follow_dump, write_saved_summary,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Duration;

const DEFAULT_FOLLOW_POLL_MS: u64 = 500;
const FOLLOW_SLEEP_SLICE_MS: u64 = 50;

/// Parsed CLI options for `accord logs`.
#[derive(Clone, Debug)]
pub struct LogsArgs {
    pub island: Option<String>,
    pub all: bool,
    pub role: AgentLogRole,
    pub tail: u32,
    pub follow: bool,
    pub out: Option<PathBuf>,
    pub config: Option<PathBuf>,
    pub timeout_ms: u64,
    pub json: bool,
}

impl Default for LogsArgs {
    fn default() -> Self {
        Self {
            island: None,
            all: false,
            role: AgentLogRole::All,
            tail: 100,
            follow: false,
            out: None,
            config: None,
            timeout_ms: 2000,
            json: false,
        }
    }
}

/// Resolved paired remote island target with zeroized secret storage.
#[derive(Clone)]
pub struct LogTarget {
    pub slot: Option<u32>,
    pub island_id: String,
    pub host_id: String,
    pub address: String,
    pub secret: [u8; 32],
}

impl Drop for LogTarget {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.secret);
    }
}

/// Per-island `GetLogs` fetch outcome for human, JSON, and `--out` reporting.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IslandLogsResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<u32>,
    pub island_id: String,
    pub address: String,
    pub role: AgentLogRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<AgentLogsRsp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Summary of one file written by `--out <dir>`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct SavedLogFile {
    pub island_id: String,
    pub path: PathBuf,
    pub lines: usize,
}

/// Top-level JSON report for single-shot `accord logs --json`.
#[derive(Clone, Debug, Serialize)]
pub struct LogsReport {
    pub role: AgentLogRole,
    pub tail_lines: u32,
    pub islands: Vec<IslandLogsResult>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub saved_files: Vec<SavedLogFile>,
}

/// Validate mutually exclusive `<island>` vs `--all` selection.
pub fn validate_logs_args(args: &LogsArgs) -> Result<()> {
    let has_island = args
        .island
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    ensure!(
        !(has_island && args.all),
        "cannot specify both an <island> selector and --all"
    );
    ensure!(
        has_island || args.all,
        "specify a paired <island> (or #slot) or pass --all"
    );
    Ok(())
}

/// Cap `--tail` safely to `[0, MAX_AGENT_LOG_TAIL_LINES]`.
pub fn effective_tail_lines(tail: u32) -> u32 {
    tail.min(MAX_AGENT_LOG_TAIL_LINES)
}

/// Fetch one `AgentLogsRsp` from a single remote Island Agent over `AuthenticatedChannel`.
pub fn fetch_remote_logs(
    addr: &str,
    host_id: &str,
    island_id: &str,
    secret: &[u8; 32],
    req: &AgentLogsReq,
    timeout: Duration,
) -> Result<AgentLogsRsp> {
    let wire_req = AgentControlReq::GetLogs(req.clone());
    match agent_rpc_call_addr(addr, host_id, island_id, secret, &wire_req, timeout)? {
        AgentControlRsp::Logs(rsp) => Ok(rsp),
        AgentControlRsp::Error { message } => bail!("remote agent error: {message}"),
        other => bail!("unexpected remote agent reply variant to GetLogs: {other:?}"),
    }
}

/// Sort targets deterministically by `(slot, island_id)` with unslotted entries last.
pub fn sort_log_targets(targets: &mut [LogTarget]) {
    targets.sort_by(|a, b| {
        a.slot
            .unwrap_or(u32::MAX)
            .cmp(&b.slot.unwrap_or(u32::MAX))
            .then_with(|| a.island_id.cmp(&b.island_id))
    });
}

/// Fetch logs from one or more targets in parallel via `std::thread::scope`, preserving
/// deterministic `(slot, island_id)` ordering.
pub fn fetch_logs_parallel(
    targets: &[LogTarget],
    role: AgentLogRole,
    tail_lines: u32,
    since_by_island: &BTreeMap<String, u64>,
    timeout: Duration,
) -> Vec<IslandLogsResult> {
    let capped_tail = effective_tail_lines(tail_lines);
    let mut ordered: Vec<&LogTarget> = targets.iter().collect();
    ordered.sort_by(|a, b| {
        a.slot
            .unwrap_or(u32::MAX)
            .cmp(&b.slot.unwrap_or(u32::MAX))
            .then_with(|| a.island_id.cmp(&b.island_id))
    });

    std::thread::scope(|scope| {
        let handles: Vec<_> = ordered
            .into_iter()
            .map(|target| {
                let req = AgentLogsReq {
                    role,
                    tail_lines: capped_tail,
                    since_seq: since_by_island.get(&target.island_id).copied(),
                };
                scope.spawn(move || {
                    match fetch_remote_logs(
                        &target.address,
                        &target.host_id,
                        &target.island_id,
                        &target.secret,
                        &req,
                        timeout,
                    ) {
                        Ok(rsp) => IslandLogsResult {
                            slot: target.slot,
                            island_id: target.island_id.clone(),
                            address: target.address.clone(),
                            role,
                            response: Some(rsp),
                            error: None,
                        },
                        Err(e) => IslandLogsResult {
                            slot: target.slot,
                            island_id: target.island_id.clone(),
                            address: target.address.clone(),
                            role,
                            response: None,
                            error: Some(format!("{e:#}")),
                        },
                    }
                })
            })
            .collect();

        handles
            .into_iter()
            .map(|h| {
                h.join().unwrap_or_else(|_| IslandLogsResult {
                    slot: None,
                    island_id: "unknown".to_string(),
                    address: String::new(),
                    role,
                    response: None,
                    error: Some("log fetch worker thread panicked".to_string()),
                })
            })
            .collect()
    })
}

fn resolve_log_targets(args: &LogsArgs) -> Result<Vec<LogTarget>> {
    let ks = HostKeystore::load_or_init("host_main")?;
    let cfg_addrs: BTreeMap<String, String> =
        match load_optional_cluster_config(args.config.as_deref(), None)? {
            Some(norm) => norm
                .islands
                .into_iter()
                .map(|(id, isl)| (id, isl.address))
                .collect(),
            None => BTreeMap::new(),
        };

    let selected_ids: Vec<String> = if args.all {
        ks.all_islands().keys().cloned().collect()
    } else {
        let sel = args.island.as_deref().unwrap_or("").trim();
        match ks.resolve_island_selector(sel) {
            Some(id) => vec![id],
            None => {
                let available: Vec<String> = ks
                    .all_islands()
                    .values()
                    .map(|e| match e.slot_num {
                        Some(s) => format!("#{s} {}", e.island_id),
                        None => e.island_id.clone(),
                    })
                    .collect();
                if available.is_empty() {
                    bail!(
                        "island {sel:?} not found (no paired remote islands; run 'accord link open' first)"
                    );
                }
                bail!(
                    "island {sel:?} not found in paired keystore (available: {})",
                    available.join(", ")
                );
            }
        }
    };

    let mut targets = Vec::with_capacity(selected_ids.len());
    for id in selected_ids {
        let Some(entry) = ks.all_islands().get(&id) else {
            continue;
        };
        ensure!(
            is_safe_ident(&entry.island_id),
            "unsafe island_id {:?} in host keystore",
            entry.island_id
        );
        let address = cfg_addrs
            .get(&entry.island_id)
            .cloned()
            .unwrap_or_else(|| entry.address.to_string());
        targets.push(LogTarget {
            slot: entry.slot_num,
            island_id: entry.island_id.clone(),
            host_id: ks.host_id.clone(),
            address,
            secret: entry.secret_bytes()?,
        });
    }
    sort_log_targets(&mut targets);
    Ok(targets)
}

/// Run an incremental `--follow` polling loop over `targets`, writing human or NDJSON output to `out`.
///
/// Exposed for deterministic multi-poll testing via `poll_interval`, `max_polls`, and `is_stopped`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_logs_follow_with<W, C>(
    targets: &[LogTarget],
    args: &LogsArgs,
    poll_interval: Duration,
    max_polls: Option<usize>,
    mut is_stopped: C,
    out: &mut W,
    style: Style,
) -> Result<usize>
where
    W: Write,
    C: FnMut() -> bool,
{
    let timeout = Duration::from_millis(args.timeout_ms.max(100));
    let mut since_map: BTreeMap<String, u64> = BTreeMap::new();
    let mut saved_counts: BTreeMap<String, SavedLogFile> = BTreeMap::new();
    let multi = args.all || targets.len() > 1;
    let mut polls = 0usize;

    loop {
        if is_stopped() {
            break;
        }
        let req_tail = if polls == 0 {
            effective_tail_lines(args.tail)
        } else {
            MAX_AGENT_LOG_TAIL_LINES
        };
        let results = fetch_logs_parallel(targets, args.role, req_tail, &since_map, timeout);

        for item in &results {
            if let Some(ref rsp) = item.response {
                since_map.insert(item.island_id.clone(), rsp.next_seq);
            }
        }

        if let Some(ref dir) = args.out {
            if polls == 0 {
                let initial = init_follow_dump(dir, &results, args.json)?;
                for f in initial {
                    saved_counts.insert(f.island_id.clone(), f);
                }
            } else {
                append_follow_dump(dir, &results, args.json, &mut saved_counts)?;
            }
        }

        if args.json {
            let has_update = polls == 0
                || results.iter().any(|r| {
                    r.error.is_some()
                        || r.response
                            .as_ref()
                            .is_some_and(|rsp| !rsp.lines.is_empty() || rsp.truncated)
                });
            if has_update {
                let frame = LogsReport {
                    role: args.role,
                    tail_lines: req_tail,
                    islands: results,
                    saved_files: Vec::new(),
                };
                writeln!(out, "{}", serde_json::to_string(&frame)?)?;
                out.flush()?;
            }
        } else if polls == 0 {
            write!(out, "{}", format_logs_human_styled(&results, &[], style))?;
            out.flush()?;
        } else {
            let delta = format_follow_delta_styled(&results, multi, style);
            if !delta.is_empty() {
                write!(out, "{delta}")?;
                out.flush()?;
            }
        }

        polls += 1;
        if let Some(limit) = max_polls
            && polls >= limit
        {
            break;
        }

        let mut remaining = poll_interval;
        let slice = Duration::from_millis(FOLLOW_SLEEP_SLICE_MS);
        while !remaining.is_zero() {
            if is_stopped() {
                break;
            }
            let step = remaining.min(slice);
            std::thread::sleep(step);
            remaining = remaining.saturating_sub(step);
        }
    }

    if !args.json && !saved_counts.is_empty() {
        let saved: Vec<SavedLogFile> = saved_counts.into_values().collect();
        let mut summary = String::new();
        summary.push('\n');
        write_saved_summary(&mut summary, &saved, style);
        write!(out, "{summary}")?;
        out.flush()?;
    }

    Ok(polls)
}

/// Execute `accord logs` from the CLI.
pub fn run_logs(args: LogsArgs) -> Result<()> {
    validate_logs_args(&args)?;
    let targets = resolve_log_targets(&args)?;
    let style = Style::for_stdout(args.json);
    let mut stdout = io::stdout();

    if targets.is_empty() {
        if args.json {
            let report = LogsReport {
                role: args.role,
                tail_lines: effective_tail_lines(args.tail),
                islands: Vec::new(),
                saved_files: Vec::new(),
            };
            writeln!(stdout, "{}", format_logs_json(&report)?)?;
        } else {
            write!(stdout, "{}", format_logs_human_styled(&[], &[], style))?;
        }
        return Ok(());
    }

    if args.follow {
        let _ = crate::signal::install_signal_handlers();
        run_logs_follow_with(
            &targets,
            &args,
            Duration::from_millis(DEFAULT_FOLLOW_POLL_MS),
            None,
            crate::signal::is_interrupted,
            &mut stdout,
            style,
        )?;
        return Ok(());
    }

    let timeout = Duration::from_millis(args.timeout_ms.max(100));
    let tail_lines = effective_tail_lines(args.tail);
    let results = fetch_logs_parallel(&targets, args.role, tail_lines, &BTreeMap::new(), timeout);

    if !args.all
        && !args.json
        && args.out.is_none()
        && results.len() == 1
        && let Some(ref err) = results[0].error
    {
        bail!("failed to fetch logs from '{}': {err}", results[0].island_id);
    }

    let saved_files = match args.out.as_deref() {
        Some(dir) => dump_logs_to_dir(dir, &results, args.json)?,
        None => Vec::new(),
    };

    if args.json {
        let report = LogsReport {
            role: args.role,
            tail_lines,
            islands: results,
            saved_files,
        };
        writeln!(stdout, "{}", format_logs_json(&report)?)?;
    } else {
        write!(
            stdout,
            "{}",
            format_logs_human_styled(&results, &saved_files, style)
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_daemon::{ManagedAgentArgs, ManagedAgentServer};
    use std::fs;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn spawn_test_agent(
        root: &std::path::Path,
        island_id: &str,
        secret: [u8; 32],
    ) -> (Arc<ManagedAgentServer>, std::thread::JoinHandle<Result<()>>) {
        let sub = root.join(island_id);
        let cache = sub.join("cache");
        fs::create_dir_all(&cache).unwrap();
        let secret_path = sub.join("agent.key");
        crate::secrets::write_test_secret_file(&secret_path, secret);
        let srv = Arc::new(
            ManagedAgentServer::bind(ManagedAgentArgs {
                island: Some(island_id.to_string()),
                bind: "127.0.0.1:0".parse().unwrap(),
                engine_bin: None,
                cache_dir: Some(cache),
                secret_file: Some(secret_path),
                secret_env: None,
                secret_stdin: false,
                join: None,
                join_code: None,
                join_code_stdin: false,
            })
            .unwrap(),
        );
        let bg = Arc::clone(&srv);
        let handle = std::thread::spawn(move || bg.serve_until_shutdown());
        (srv, handle)
    }

    #[test]
    fn validate_logs_args_enforces_single_or_all_and_caps_tail() {
        assert!(validate_logs_args(&LogsArgs::default()).is_err());
        assert!(
            validate_logs_args(&LogsArgs {
                island: Some("mini_pc".into()),
                all: true,
                ..Default::default()
            })
            .is_err()
        );
        assert!(
            validate_logs_args(&LogsArgs {
                island: Some("mini_pc".into()),
                ..Default::default()
            })
            .is_ok()
        );
        assert!(
            validate_logs_args(&LogsArgs {
                all: true,
                ..Default::default()
            })
            .is_ok()
        );
        assert_eq!(effective_tail_lines(100), 100);
        assert_eq!(effective_tail_lines(9999), MAX_AGENT_LOG_TAIL_LINES);
    }

    #[test]
    fn loopback_e2e_fetch_remote_logs_role_filter_tail_follow_and_out_dump() {
        let root = std::env::temp_dir().join(format!(
            "accord_logs_e2e_single_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let secret = *b"logs-cmd-e2e-test-secret-32bytes";
        let (srv, handle) = spawn_test_agent(&root, "mini_pc", secret);
        let addr = srv.local_addr().to_string();

        // Push mixed Agent, Stage, and Expert logs into the live server ring.
        srv.log_ring().push(AgentLogRole::Agent, "agent", 1000, "standby started");
        srv.log_ring().push(AgentLogRole::Stage, "stage:stderr", 1001, "loaded layers 0..24");
        srv.log_ring().push(AgentLogRole::Expert, "expert:stderr", 1002, "expert pool ready");
        srv.log_ring().push(AgentLogRole::Stage, "stage:stderr", 1003, "prefill ok");

        // 1. Role filtering + tail limit.
        let all_rsp = fetch_remote_logs(
            &addr,
            "host_main",
            "mini_pc",
            &secret,
            &AgentLogsReq {
                role: AgentLogRole::All,
                tail_lines: 100,
                since_seq: None,
            },
            Duration::from_secs(3),
        )
        .unwrap();
        assert_eq!(all_rsp.lines.len(), 4);
        assert!(!all_rsp.truncated);
        let cursor = all_rsp.next_seq;

        let stage_tail1 = fetch_remote_logs(
            &addr,
            "host_main",
            "mini_pc",
            &secret,
            &AgentLogsReq {
                role: AgentLogRole::Stage,
                tail_lines: 1,
                since_seq: None,
            },
            Duration::from_secs(3),
        )
        .unwrap();
        assert_eq!(stage_tail1.lines.len(), 1);
        assert_eq!(stage_tail1.lines[0].text, "prefill ok");
        assert!(stage_tail1.truncated, "tail_lines=1 over 2 stage lines must set truncated");

        let expert_only = fetch_remote_logs(
            &addr,
            "host_main",
            "mini_pc",
            &secret,
            &AgentLogsReq {
                role: AgentLogRole::Expert,
                tail_lines: 10,
                since_seq: None,
            },
            Duration::from_secs(3),
        )
        .unwrap();
        assert_eq!(expert_only.lines.len(), 1);
        assert_eq!(expert_only.lines[0].source, "expert:stderr");

        // 2. Follow cursor: 0 new lines first, then push 2 new lines and fetch strictly those 2.
        let idle_follow = fetch_remote_logs(
            &addr,
            "host_main",
            "mini_pc",
            &secret,
            &AgentLogsReq {
                role: AgentLogRole::All,
                tail_lines: 100,
                since_seq: Some(cursor),
            },
            Duration::from_secs(3),
        )
        .unwrap();
        assert!(idle_follow.lines.is_empty());
        assert_eq!(idle_follow.next_seq, cursor);

        srv.log_ring().push(AgentLogRole::Agent, "agent", 2000, "follow line A");
        srv.log_ring().push(AgentLogRole::Expert, "expert:stderr", 2001, "follow line B");

        let next_follow = fetch_remote_logs(
            &addr,
            "host_main",
            "mini_pc",
            &secret,
            &AgentLogsReq {
                role: AgentLogRole::All,
                tail_lines: 100,
                since_seq: Some(idle_follow.next_seq),
            },
            Duration::from_secs(3),
        )
        .unwrap();
        assert_eq!(next_follow.lines.len(), 2);
        assert_eq!(next_follow.lines[0].text, "follow line A");
        assert_eq!(next_follow.lines[1].text, "follow line B");

        // 3. --out <temp_dir> dump in both plain (.log) and --json (.json) modes.
        let results = vec![IslandLogsResult {
            slot: Some(1),
            island_id: "mini_pc".into(),
            address: addr.clone(),
            role: AgentLogRole::All,
            response: Some(all_rsp),
            error: None,
        }];
        let out_log_dir = root.join("dump_log");
        let saved_log = dump_logs_to_dir(&out_log_dir, &results, false).unwrap();
        assert_eq!(saved_log.len(), 1);
        assert_eq!(saved_log[0].lines, 4);
        assert!(saved_log[0].path.ends_with("mini_pc.log"));
        let log_body = fs::read_to_string(&saved_log[0].path).unwrap();
        assert!(log_body.contains("[agent] standby started"));
        assert!(log_body.contains("[expert:stderr] expert pool ready"));
        assert!(!log_body.contains('\x1b'));

        let out_json_dir = root.join("dump_json");
        let saved_json = dump_logs_to_dir(&out_json_dir, &results, true).unwrap();
        assert!(saved_json[0].path.ends_with("mini_pc.json"));
        let json_body = fs::read_to_string(&saved_json[0].path).unwrap();
        assert!(!json_body.contains('\x1b'));
        let parsed: serde_json::Value = serde_json::from_str(&json_body).unwrap();
        assert_eq!(parsed["island_id"], "mini_pc");
        assert_eq!(parsed["response"]["lines"].as_array().unwrap().len(), 4);

        // 4. Human formatting (plain = 0 ANSI, grouped header) & follow loop with max_polls.
        let human = format_logs_human_styled(&results, &saved_log, Style::plain());
        assert!(!human.contains('\x1b'));
        assert!(human.contains("=== #1 mini_pc (next_seq=5, lines=4) ==="), "{human}");
        assert!(human.contains("[stage:stderr] prefill ok"), "{human}");
        assert!(human.contains("Saved log files:"), "{human}");

        let target = LogTarget {
            slot: Some(1),
            island_id: "mini_pc".into(),
            host_id: "host_main".into(),
            address: addr,
            secret,
        };
        let srv_push = Arc::clone(&srv);
        let poll_counter = AtomicUsize::new(0);
        let mut follow_buf = Vec::new();
        let polls = run_logs_follow_with(
            &[target],
            &LogsArgs {
                island: Some("mini_pc".into()),
                tail: 2,
                follow: true,
                ..Default::default()
            },
            Duration::from_millis(20),
            Some(2),
            || {
                let n = poll_counter.fetch_add(1, Ordering::Relaxed);
                if n == 1 {
                    srv_push
                        .log_ring()
                        .push(AgentLogRole::Stage, "stage:stderr", 3000, "live streamed line");
                }
                false
            },
            &mut follow_buf,
            Style::plain(),
        )
        .unwrap();
        assert_eq!(polls, 2);
        let follow_text = String::from_utf8(follow_buf).unwrap();
        assert!(!follow_text.contains('\x1b'));
        assert!(
            follow_text.contains("[WARN] log output truncated"),
            "initial tail=2 over 6 lines must warn about truncation:\n{follow_text}"
        );
        assert!(
            follow_text.contains("[stage:stderr] live streamed line"),
            "follow poll 2 must stream newly pushed line:\n{follow_text}"
        );

        // 5. --follow --json --out <dir> writes valid line-by-line NDJSON (<island>.jsonl)
        //    across both polls == 0 and polls >= 1 (never mixing pretty JSON with compact lines).
        let follow_jsonl_dir = root.join("follow_jsonl");
        let target_json = LogTarget {
            slot: Some(1),
            island_id: "mini_pc".into(),
            host_id: "host_main".into(),
            address: srv.local_addr().to_string(),
            secret,
        };
        let srv_push2 = Arc::clone(&srv);
        let poll_counter2 = AtomicUsize::new(0);
        let mut ndjson_stdout = Vec::new();
        let polls_json = run_logs_follow_with(
            &[target_json],
            &LogsArgs {
                island: Some("mini_pc".into()),
                tail: 2,
                follow: true,
                json: true,
                out: Some(follow_jsonl_dir.clone()),
                ..Default::default()
            },
            Duration::from_millis(20),
            Some(4),
            || {
                let n = poll_counter2.fetch_add(1, Ordering::Relaxed);
                // `is_stopped` runs once at loop top and once per 20ms sleep slice:
                // n=0 (poll 0 top), n=1 (sleep after poll 0) -> delta 1 for poll 1,
                // n=2 (poll 1 top), n=3 (sleep after poll 1) -> delta 2 for poll 2,
                // n=4 (poll 2 top), n=5 (sleep after poll 2) -> idle poll 3 (no frame).
                if n == 1 {
                    srv_push2
                        .log_ring()
                        .push(AgentLogRole::Expert, "expert:stderr", 4000, "ndjson delta 1");
                } else if n == 3 {
                    srv_push2
                        .log_ring()
                        .push(AgentLogRole::Agent, "agent", 4001, "ndjson delta 2");
                }
                false
            },
            &mut ndjson_stdout,
            Style::plain(),
        )
        .unwrap();
        assert_eq!(polls_json, 4);
        let jsonl_path = follow_jsonl_dir.join("mini_pc.jsonl");
        assert!(jsonl_path.is_file(), "follow --json --out must write .jsonl file");
        assert!(
            !follow_jsonl_dir.join("mini_pc.json").exists(),
            "follow --json --out must not write ambiguous .json file"
        );
        let jsonl_body = fs::read_to_string(&jsonl_path).unwrap();
        assert!(!jsonl_body.contains('\x1b'));
        let file_lines: Vec<&str> = jsonl_body.lines().collect();
        assert_eq!(file_lines.len(), 3, "expected 3 NDJSON frames:\n{jsonl_body}");
        let mut parsed_frames = Vec::new();
        for (idx, line) in file_lines.iter().enumerate() {
            let item: IslandLogsResult = serde_json::from_str(line)
                .unwrap_or_else(|e| panic!("NDJSON line {idx} invalid IslandLogsResult ({e}): {line}"));
            assert_eq!(item.island_id, "mini_pc");
            parsed_frames.push(item);
        }
        assert_eq!(parsed_frames[0].response.as_ref().unwrap().lines.len(), 2);
        assert_eq!(
            parsed_frames[1].response.as_ref().unwrap().lines[0].text,
            "ndjson delta 1"
        );
        assert_eq!(
            parsed_frames[2].response.as_ref().unwrap().lines[0].text,
            "ndjson delta 2"
        );

        let stdout_ndjson = String::from_utf8(ndjson_stdout).unwrap();
        assert!(!stdout_ndjson.contains('\x1b'));
        assert_eq!(stdout_ndjson.lines().count(), 3);
        for line in stdout_ndjson.lines() {
            let val: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(val["islands"][0]["island_id"], "mini_pc");
        }

        srv.request_shutdown();
        let _ = handle.join();
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn loopback_e2e_parallel_all_orders_by_slot_and_tolerates_offline_peer() {
        let root = std::env::temp_dir().join(format!(
            "accord_logs_e2e_multi_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let sec_a = *b"logs-parallel-secret-a-32bytes!!";
        let sec_b = *b"logs-parallel-secret-b-32bytes!!";
        let (srv_a, handle_a) = spawn_test_agent(&root, "alpha_box", sec_a);
        let (srv_b, handle_b) = spawn_test_agent(&root, "beta_pad", sec_b);

        srv_a.log_ring().push(AgentLogRole::Agent, "agent", 10, "hello from alpha");
        srv_b.log_ring().push(AgentLogRole::Expert, "expert", 20, "hello from beta");

        // Supply intentionally unsorted slots (#3, #1, #2).
        let targets = vec![
            LogTarget {
                slot: Some(3),
                island_id: "beta_pad".into(),
                host_id: "host_main".into(),
                address: srv_b.local_addr().to_string(),
                secret: sec_b,
            },
            LogTarget {
                slot: Some(1),
                island_id: "alpha_box".into(),
                host_id: "host_main".into(),
                address: srv_a.local_addr().to_string(),
                secret: sec_a,
            },
            LogTarget {
                slot: Some(2),
                island_id: "offline_node".into(),
                host_id: "host_main".into(),
                address: "127.0.0.1:1".into(),
                secret: sec_a,
            },
        ];

        let results = fetch_logs_parallel(
            &targets,
            AgentLogRole::All,
            50,
            &BTreeMap::new(),
            Duration::from_millis(500),
        );
        let ids: Vec<&str> = results.iter().map(|r| r.island_id.as_str()).collect();
        assert_eq!(ids, vec!["alpha_box", "offline_node", "beta_pad"]);
        assert_eq!(results[0].response.as_ref().unwrap().lines[0].text, "hello from alpha");
        assert!(results[1].error.is_some(), "offline peer must report error without failing");
        assert_eq!(results[2].response.as_ref().unwrap().lines[0].text, "hello from beta");

        let report = LogsReport {
            role: AgentLogRole::All,
            tail_lines: 50,
            islands: results,
            saved_files: Vec::new(),
        };
        let json_out = format_logs_json(&report).unwrap();
        assert!(!json_out.contains('\x1b'));
        let parsed: serde_json::Value = serde_json::from_str(&json_out).unwrap();
        assert_eq!(parsed["islands"].as_array().unwrap().len(), 3);

        srv_a.request_shutdown();
        srv_b.request_shutdown();
        let _ = handle_a.join();
        let _ = handle_b.join();
        let _ = fs::remove_dir_all(&root);
    }
}
