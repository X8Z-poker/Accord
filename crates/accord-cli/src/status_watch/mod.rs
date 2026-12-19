//! Live watch loop, local service snapshot (`-s`), `accord ps` table formatting, and
//! human-readable formatting helpers for `accord status`.
//!
//! Inputs: `StatusReport` snapshots, composable display flags (`-u`, `-v`, `-s`, `-w`, `--json`),
//! and `<ACCORD_HOME>/run/{up,agent}.json` runtime state files.
//! Outputs: Formatted single-shot text, `accord ps` tables, live clear/redraw frames, or NDJSON.
//! Invariants:
//! - Never prints human text to stdout when `--json` is active.
//! - Watch sleep slices poll the interrupt flag every <= 50 ms for prompt graceful exit.

mod format;

#[allow(unused_imports)]
pub use format::{format_probe_auth_hint, format_status_human_styled, is_probe_auth_error};
#[cfg(test)]
pub use format::format_status_human;
use crate::term_style::Style;

use crate::keystore::{AgentState, HostKeystore};
use crate::run_state::{
    StagePlacementView, compute_remaining_idle_secs, load_live_agent_state, load_live_up_state,
    query_live_up_status,
};
use crate::status_cmd::StatusReport;
use accord_config::format_bytes_human;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fmt::Write as FmtWrite;
use std::io::{self, IsTerminal, Write};
use std::time::Duration;

const MIN_WATCH_INTERVAL_MS: u64 = 250;
const MAX_WATCH_INTERVAL_MS: u64 = 60_000;
const WATCH_POLL_SLICE_MS: u64 = 50;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpServiceSummary {
    pub state: String, // "running" | "paused" | "stopped"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gateway_bind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_unload_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub remaining_idle_secs: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<StagePlacementView>,
}

/// Alias matching the Phase 2 ps-view snapshot naming convention.
#[allow(dead_code)]
pub type UpServiceSnapshot = UpServiceSummary;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentServiceSummary {
    pub state: String, // "running" | "stopped"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pid: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bind: Option<String>,
    #[serde(default)]
    pub groups: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeystoreSummary {
    pub host_paired_islands: usize,
    pub worker_paired: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_last_group: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalServiceSnapshot {
    pub up: UpServiceSummary,
    pub agent: AgentServiceSummary,
    pub keystore: KeystoreSummary,
}

/// Clamp `--interval-ms` into a safe bounded refresh duration (`250ms..=60s`).
pub fn clamp_watch_interval(interval_ms: u64) -> Duration {
    Duration::from_millis(interval_ms.clamp(MIN_WATCH_INTERVAL_MS, MAX_WATCH_INTERVAL_MS))
}

/// Collect active local `up.json` / `agent.json` service status via `run_state` (with PID
/// liveness checks and stale-file cleanup) plus keystore pairing summary across all groups.
pub fn collect_local_service_snapshot() -> LocalServiceSnapshot {
    collect_local_service_snapshot_with_timeout(Duration::from_millis(500))
}

/// Return `Some(up)` when `up` represents a live running or paused `accord up` process.
pub fn active_up_from_summary(up: &UpServiceSummary) -> Option<UpServiceSummary> {
    (up.pid.is_some() && (up.state == "running" || up.state == "paused")).then(|| up.clone())
}

/// Lightweight local-only check returning `Some(UpServiceSummary)` only when `accord up` is
/// currently running or paused (returns `None` immediately when no live `up.json` exists).
pub fn collect_active_up_summary() -> Option<UpServiceSummary> {
    let up = collect_up_service_summary(Duration::from_millis(500));
    active_up_from_summary(&up)
}

fn collect_up_service_summary(timeout: Duration) -> UpServiceSummary {
    match load_live_up_state().ok().flatten() {
        Some(st) => {
            let live = query_live_up_status(timeout).ok().flatten();
            let (state, idle_secs, idle_unload_secs, remaining_idle_secs, stages) = match live {
                Some(ref ls) => {
                    let eff_unload = ls.idle_unload_secs.or(st.idle_unload_secs);
                    let eff_rem = ls.remaining_idle_secs.or_else(|| {
                        compute_remaining_idle_secs(ls.state == "paused", ls.idle_secs, eff_unload)
                    });
                    let eff_stages = if ls.stages.is_empty() {
                        st.stages.clone()
                    } else {
                        ls.stages.clone()
                    };
                    (ls.state.clone(), Some(ls.idle_secs), eff_unload, eff_rem, eff_stages)
                }
                None => (
                    if st.paused { "paused" } else { "running" }.to_string(),
                    None,
                    st.idle_unload_secs,
                    None,
                    st.stages.clone(),
                ),
            };
            UpServiceSummary {
                state,
                pid: Some(st.pid),
                group: (!st.group.is_empty()).then(|| st.group.clone()),
                model: (!st.model.is_empty()).then(|| st.model.clone()),
                gateway_bind: (!st.gateway_bind.is_empty()).then(|| st.gateway_bind.clone()),
                idle_secs,
                idle_unload_secs,
                remaining_idle_secs,
                stages,
            }
        }
        None => UpServiceSummary {
            state: "stopped".to_string(),
            ..Default::default()
        },
    }
}

/// Collect active local service status using an explicit control-socket query timeout.
pub fn collect_local_service_snapshot_with_timeout(timeout: Duration) -> LocalServiceSnapshot {
    let up = collect_up_service_summary(timeout);

    let agent = match load_live_agent_state().ok().flatten() {
        Some(st) => AgentServiceSummary {
            state: "running".to_string(),
            pid: Some(st.pid),
            bind: (!st.bind.is_empty()).then(|| st.bind.clone()),
            groups: st.groups.clone(),
        },
        None => AgentServiceSummary {
            state: "stopped".to_string(),
            ..Default::default()
        },
    };

    let host_paired_islands = HostKeystore::load_or_init("host_main")
        .map(|ks| ks.all_islands().len())
        .unwrap_or(0);
    let agent_state = AgentState::load().ok().flatten();
    let keystore = KeystoreSummary {
        host_paired_islands,
        worker_paired: agent_state.is_some(),
        worker_last_group: agent_state.as_ref().and_then(|a| a.last_group.clone()),
    };

    LocalServiceSnapshot { up, agent, keystore }
}

/// Format seconds into a compact human-readable duration (e.g. `4m 12s`, `1h 5m`, `0s`).
pub fn format_duration_compact(secs: u64) -> String {
    if secs == 0 {
        return "0s".to_string();
    }
    let units = [
        ("d", secs / 86_400),
        ("h", (secs % 86_400) / 3_600),
        ("m", (secs % 3_600) / 60),
        ("s", secs % 60),
    ];
    units
        .into_iter()
        .filter(|(_, n)| *n > 0)
        .map(|(u, n)| format!("{n}{u}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Render one stage placement entry (e.g. `host_main.gpu1 L0..40 (14.20 GiB VRAM, 18.00 GiB RAM)`).
pub fn format_stage_placement(stage: &StagePlacementView) -> String {
    let target = if stage.compute_id.is_empty() {
        stage.island_id.clone()
    } else {
        format!("{}.{}", stage.island_id, stage.compute_id)
    };
    let mem = match (stage.vram_used_bytes > 0, stage.ram_used_bytes > 0) {
        (true, true) => format!(
            " ({} VRAM, {} RAM)",
            format_bytes_human(stage.vram_used_bytes),
            format_bytes_human(stage.ram_used_bytes)
        ),
        (true, false) => format!(" ({} VRAM)", format_bytes_human(stage.vram_used_bytes)),
        (false, true) => format!(" ({} RAM)", format_bytes_human(stage.ram_used_bytes)),
        (false, false) => String::new(),
    };
    format!("{target} L{}..{}{mem}", stage.first_layer, stage.end_layer)
}

/// Render an ordered stage chain separated by ` -> `, or `"-"` when no stage metadata is recorded.
pub fn format_stages_summary(stages: &[StagePlacementView]) -> String {
    if stages.is_empty() {
        "-".to_string()
    } else {
        stages.iter().map(format_stage_placement).collect::<Vec<_>>().join(" -> ")
    }
}

/// Render the remaining idle-unload TTL or lifecycle status for `accord ps` and `status -s`.
pub fn format_up_until(up: &UpServiceSummary) -> String {
    if up.state == "paused" {
        return "paused (workers unloaded)".to_string();
    }
    if up.state == "stopped" || up.pid.is_none() {
        return "-".to_string();
    }
    if let Some(rem) = up.remaining_idle_secs {
        return format!("unloads in {}", format_duration_compact(rem));
    }
    if let Some(lim) = up.idle_unload_secs {
        return format!("unloads after {} idle", format_duration_compact(lim));
    }
    "until stopped".to_string()
}

fn write_ps_row(out: &mut String, cols: [&str; 6], w: &[usize; 5]) {
    let _ = writeln!(
        out,
        "{:<w0$}  {:<w1$}  {:<w2$}  {:<w3$}  {:<w4$}  {}",
        cols[0], cols[1], cols[2], cols[3], cols[4], cols[5],
        w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4],
    );
}

/// Format a `LocalServiceSnapshot` as a compact Ollama-`ps`-style table for `accord ps`.
#[allow(dead_code)]
pub fn format_ps_human(snap: &LocalServiceSnapshot) -> String {
    let mut out = String::new();
    let headers = ["MODEL", "GROUP", "BIND", "PLACEMENT", "STATUS", "UNTIL"];
    if let Some(pid) = snap.up.pid {
        let model = snap.up.model.as_deref().unwrap_or("-");
        let group = snap.up.group.as_deref().unwrap_or("default");
        let bind = snap.up.gateway_bind.as_deref().unwrap_or("-");
        let placement = format_stages_summary(&snap.up.stages);
        let status = format!("{} (pid={pid})", snap.up.state);
        let until = format_up_until(&snap.up);
        let row = [model, group, bind, &placement, &status, &until];
        let widths = [
            headers[0].len().max(row[0].len()),
            headers[1].len().max(row[1].len()),
            headers[2].len().max(row[2].len()),
            headers[3].len().max(row[3].len()),
            headers[4].len().max(row[4].len()),
        ];
        write_ps_row(&mut out, headers, &widths);
        write_ps_row(&mut out, row, &widths);
    } else {
        write_ps_row(&mut out, headers, &[12, 8, 16, 10, 8]);
        let _ = writeln!(out, "(no active `accord up` service; run `accord up <model>` to start)");
    }

    if let Some(pid) = snap.agent.pid {
        let groups = if snap.agent.groups.is_empty() {
            "default".to_string()
        } else {
            snap.agent.groups.join(",")
        };
        let _ = writeln!(
            out,
            "Standby agent: {} (pid={} bind={} groups=[{}])",
            snap.agent.state,
            pid,
            snap.agent.bind.as_deref().unwrap_or("-"),
            groups
        );
    }
    out
}

/// Write `accord ps` output (pretty JSON when `json` is true, compact table otherwise) to `out`.
#[allow(dead_code)]
pub fn write_ps_output(out: &mut impl Write, snap: &LocalServiceSnapshot, json: bool) -> Result<()> {
    if json {
        writeln!(out, "{}", serde_json::to_string_pretty(snap)?)?;
    } else {
        write!(out, "{}", format_ps_human(snap))?;
    }
    out.flush()?;
    Ok(())
}

/// Execute `accord ps`: show active local serving instance, stage placement, TTL, and standby agent.
#[allow(dead_code)]
pub fn run_ps(json: bool) -> Result<()> {
    let snap = collect_local_service_snapshot_with_timeout(Duration::from_millis(1000));
    let mut stdout = io::stdout();
    write_ps_output(&mut stdout, &snap, json)
}

/// Run a live watch loop calling `on_tick(iteration)` until `is_stopped()` returns `true`
/// or `max_iters` is reached. Sleeps in short slices so Ctrl+C stops promptly.
pub fn run_watch_loop<F, C>(
    interval: Duration,
    max_iters: Option<usize>,
    mut is_stopped: C,
    mut on_tick: F,
) -> Result<usize>
where
    C: FnMut() -> bool,
    F: FnMut(usize) -> Result<()>,
{
    let mut iterations = 0usize;
    loop {
        if is_stopped() {
            break;
        }
        on_tick(iterations)?;
        iterations += 1;
        if let Some(limit) = max_iters
            && iterations >= limit
        {
            break;
        }
        let mut remaining = interval;
        let slice = Duration::from_millis(WATCH_POLL_SLICE_MS);
        while !remaining.is_zero() {
            if is_stopped() {
                return Ok(iterations);
            }
            let step = remaining.min(slice);
            std::thread::sleep(step);
            remaining = remaining.saturating_sub(step);
        }
    }
    Ok(iterations)
}

/// Emit one live watch frame to `out`: compact single-line NDJSON when `json` is true,
/// or screen-cleared human output otherwise.
pub fn emit_watch_frame(
    out: &mut impl Write,
    report: &StatusReport,
    iteration: usize,
    json: bool,
    show_units: bool,
    show_versions: bool,
    show_service: bool,
) -> Result<()> {
    if json {
        writeln!(out, "{}", serde_json::to_string(report)?)?;
    } else {
        let style = Style::for_stdout(false);
        if io::stdout().is_terminal() {
            write!(out, "\x1b[2J\x1b[H")?;
        } else if iteration > 0 {
            writeln!(out, "---")?;
        }
        write!(
            out,
            "{}",
            format_status_human_styled(report, show_units, show_versions, show_service, style)
        )?;
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::format::write_service_block;
    use crate::status_cmd::PeerStatusRow;
    use crate::status_cmd::VersionCompat;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn watch_loop_stops_cleanly_on_interrupt_and_emits_ndjson() {
        let stopped = AtomicBool::new(false);
        let mut ticks = Vec::new();
        let ran = run_watch_loop(
            Duration::from_millis(10),
            Some(5),
            || stopped.load(Ordering::Relaxed),
            |i| {
                ticks.push(i);
                if i == 1 {
                    stopped.store(true, Ordering::Relaxed);
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(ran, 2);
        assert_eq!(ticks, vec![0, 1]);

        let report = StatusReport {
            accord_version: "0.6.0".into(),
            protocol_version: "0.6.0".into(),
            local_hostname: "test-host".into(),
            local_ram_total: 64 * 1024 * 1024 * 1024,
            local_ram_free: 40 * 1024 * 1024 * 1024,
            local_gpus: vec![],
            local_engine: "auto".into(),
            local_backend: "auto".into(),
            active_group: None,
            configured_groups: vec![],
            active_up_summary: None,
            plugins: vec![],
            peers: vec![],
            service: None,
            local_telemetry: None,
        };
        let mut buf = Vec::new();
        emit_watch_frame(&mut buf, &report, 0, true, false, false, false).unwrap();
        emit_watch_frame(&mut buf, &report, 1, true, false, false, false).unwrap();
        let text = String::from_utf8(buf).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2, "NDJSON watch must emit 1 JSON object per line");
        for line in lines {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(v["local_hostname"], "test-host");
        }
    }

    #[test]
    fn clamp_watch_interval_bounds_values() {
        assert_eq!(clamp_watch_interval(0), Duration::from_millis(250));
        assert_eq!(clamp_watch_interval(2000), Duration::from_millis(2000));
        assert_eq!(clamp_watch_interval(999_999), Duration::from_millis(60_000));
    }

    #[test]
    fn collect_local_service_snapshot_reads_live_and_cleans_stale_run_states() {
        use std::fs;
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!(
            "accord_status_svc_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let run_dir = dir.join("run");
        fs::create_dir_all(&run_dir).unwrap();

        let prev = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &dir) };

        let res = std::panic::catch_unwind(|| {
            let empty = collect_local_service_snapshot();
            assert_eq!(empty.up.state, "stopped");
            assert_eq!(empty.agent.state, "stopped");
            assert_eq!(empty.keystore.host_paired_islands, 0);

            // Dead PID (u32::MAX) must be auto-cleaned and reported as stopped.
            fs::write(
                run_dir.join("up.json"),
                format!(
                    r#"{{"pid":4294967295,"started_unix_ms":1000,"group":"home","gateway_bind":"127.0.0.1:8080","model":"qwen","control_addr":"127.0.0.1:40001","control_token_hex":"{}","paused":false}}"#,
                    "ab".repeat(32)
                ),
            )
            .unwrap();
            let stale = collect_local_service_snapshot();
            assert_eq!(stale.up.state, "stopped");
            assert!(!run_dir.join("up.json").exists(), "stale up.json should be cleaned");

            // Live PID (current process) is reported accurately.
            let pid = std::process::id();
            fs::write(
                run_dir.join("up.json"),
                format!(
                    r#"{{"pid":{pid},"started_unix_ms":1000,"group":"home","gateway_bind":"127.0.0.1:8080","model":"qwen","control_addr":"127.0.0.1:40001","control_token_hex":"{}","paused":true,"idle_unload_secs":600}}"#,
                    "ab".repeat(32)
                ),
            )
            .unwrap();
            fs::write(
                run_dir.join("agent.json"),
                format!(
                    r#"{{"pid":{pid},"started_unix_ms":1000,"bind":"0.0.0.0:30550","groups":["default","work"],"control_addr":"127.0.0.1:40002","control_token_hex":"{}"}}"#,
                    "cd".repeat(32)
                ),
            )
            .unwrap();

            let active = collect_local_service_snapshot();
            assert_eq!(active.up.state, "paused");
            assert_eq!(active.up.pid, Some(pid));
            assert_eq!(active.up.group.as_deref(), Some("home"));
            assert_eq!(active.up.idle_unload_secs, Some(600));
            assert_eq!(active.agent.state, "running");
            assert_eq!(active.agent.pid, Some(pid));
            assert_eq!(active.agent.groups, vec!["default", "work"]);
        });

        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe {
            match prev {
                Some(v) => std::env::set_var("ACCORD_HOME", v),
                None => std::env::remove_var("ACCORD_HOME"),
            }
        }
        let _ = fs::remove_dir_all(&dir);
        if let Err(e) = res {
            std::panic::resume_unwind(e);
        }
    }

    #[test]
    fn format_duration_compact_and_stage_placement_display() {
        assert_eq!(format_duration_compact(0), "0s");
        assert_eq!(format_duration_compact(45), "45s");
        assert_eq!(format_duration_compact(60), "1m");
        assert_eq!(format_duration_compact(252), "4m 12s");
        assert_eq!(format_duration_compact(3600), "1h");
        assert_eq!(format_duration_compact(3665), "1h 1m 5s");
        assert_eq!(format_duration_compact(90_061), "1d 1h 1m 1s");

        const GIB: u64 = 1024 * 1024 * 1024;
        let stages = vec![
            StagePlacementView {
                stage_id: 0,
                island_id: "host_main".into(),
                compute_id: "gpu1".into(),
                first_layer: 0,
                end_layer: 40,
                vram_used_bytes: (14.2 * GIB as f64) as u64,
                ram_used_bytes: 18 * GIB,
            },
            StagePlacementView {
                stage_id: 1,
                island_id: "worker_mini".into(),
                compute_id: "cpu".into(),
                first_layer: 40,
                end_layer: 48,
                vram_used_bytes: 0,
                ram_used_bytes: (9.4 * GIB as f64) as u64,
            },
        ];
        assert_eq!(format_stages_summary(&[]), "-");
        let summary = format_stages_summary(&stages);
        assert_eq!(
            summary,
            "host_main.gpu1 L0..40 (14.20 GiB VRAM, 18.00 GiB RAM) -> worker_mini.cpu L40..48 (9.40 GiB RAM)"
        );

        let no_mem_stage = StagePlacementView {
            stage_id: 0,
            island_id: "host_main".into(),
            compute_id: "".into(),
            first_layer: 0,
            end_layer: 24,
            vram_used_bytes: 0,
            ram_used_bytes: 0,
        };
        assert_eq!(format_stage_placement(&no_mem_stage), "host_main L0..24");
    }

    #[test]
    fn write_service_block_and_ps_human_render_ttl_states_and_stages() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let stages = vec![
            StagePlacementView {
                stage_id: 0,
                island_id: "host_main".into(),
                compute_id: "gpu1".into(),
                first_layer: 0,
                end_layer: 40,
                vram_used_bytes: 14 * GIB,
                ram_used_bytes: 18 * GIB,
            },
            StagePlacementView {
                stage_id: 1,
                island_id: "worker_mini".into(),
                compute_id: "cpu".into(),
                first_layer: 40,
                end_layer: 48,
                vram_used_bytes: 0,
                ram_used_bytes: 9 * GIB,
            },
        ];

        // 1. Running with remaining TTL + multi-stage placement + standby agent.
        let running_snap = LocalServiceSnapshot {
            up: UpServiceSummary {
                state: "running".into(),
                pid: Some(4242),
                group: Some("studio".into()),
                model: Some("qwen3.8-flash".into()),
                gateway_bind: Some("127.0.0.1:8080".into()),
                idle_secs: Some(348),
                idle_unload_secs: Some(600),
                remaining_idle_secs: Some(252),
                stages: stages.clone(),
            },
            agent: AgentServiceSummary {
                state: "running".into(),
                pid: Some(5500),
                bind: Some("0.0.0.0:30550".into()),
                groups: vec!["default".into(), "studio".into()],
            },
            keystore: KeystoreSummary {
                host_paired_islands: 3,
                worker_paired: false,
                worker_last_group: None,
            },
        };

        let mut svc_txt = String::new();
        write_service_block(&mut svc_txt, &running_snap);
        assert!(svc_txt.contains("unloads in 4m 12s"), "svc:\n{svc_txt}");
        assert!(svc_txt.contains("host_main.gpu1 L0..40"), "svc:\n{svc_txt}");
        assert!(svc_txt.contains("-> worker_mini.cpu L40..48"), "svc:\n{svc_txt}");

        let ps_human = format_ps_human(&running_snap);
        assert!(ps_human.contains("MODEL"), "ps:\n{ps_human}");
        assert!(ps_human.contains("PLACEMENT"), "ps:\n{ps_human}");
        assert!(ps_human.contains("UNTIL"), "ps:\n{ps_human}");
        assert!(ps_human.contains("qwen3.8-flash"), "ps:\n{ps_human}");
        assert!(ps_human.contains("unloads in 4m 12s"), "ps:\n{ps_human}");
        assert!(ps_human.contains("Standby agent: running (pid=5500"), "ps:\n{ps_human}");

        // JSON output contains no human chatter and preserves stages + remaining_idle_secs.
        let mut json_buf = Vec::new();
        write_ps_output(&mut json_buf, &running_snap, true).unwrap();
        let json_val: serde_json::Value = serde_json::from_slice(&json_buf).unwrap();
        assert_eq!(json_val["up"]["remaining_idle_secs"], 252);
        assert_eq!(json_val["up"]["stages"].as_array().unwrap().len(), 2);
        assert_eq!(json_val["keystore"]["host_paired_islands"], 3);

        // 2. Paused state reports `paused (workers unloaded)`.
        let mut paused_snap = running_snap.clone();
        paused_snap.up.state = "paused".into();
        paused_snap.up.remaining_idle_secs = None;
        assert_eq!(format_up_until(&paused_snap.up), "paused (workers unloaded)");
        assert!(format_ps_human(&paused_snap).contains("paused (workers unloaded)"));

        // 3. Running with no idle-unload reports `until stopped`.
        let mut forever_snap = running_snap;
        forever_snap.up.idle_unload_secs = None;
        forever_snap.up.remaining_idle_secs = None;
        assert_eq!(format_up_until(&forever_snap.up), "until stopped");
        assert!(format_ps_human(&forever_snap).contains("until stopped"));

        // 4. Stopped state renders concise empty-service guidance.
        let stopped_snap = LocalServiceSnapshot {
            up: UpServiceSummary {
                state: "stopped".into(),
                pid: None,
                group: None,
                model: None,
                gateway_bind: None,
                idle_secs: None,
                idle_unload_secs: None,
                remaining_idle_secs: None,
                stages: Vec::new(),
            },
            agent: AgentServiceSummary {
                state: "stopped".into(),
                pid: None,
                bind: None,
                groups: Vec::new(),
            },
            keystore: KeystoreSummary {
                host_paired_islands: 0,
                worker_paired: false,
                worker_last_group: None,
            },
        };
        let stopped_ps = format_ps_human(&stopped_snap);
        assert!(stopped_ps.contains("no active `accord up` service"));
        assert!(!stopped_ps.contains("Standby agent:"));
    }

    #[test]
    fn collect_local_service_snapshot_counts_multigroup_keystore_and_live_stages_and_runs_ps() {
        use crate::keystore::PairedIslandEntry;
        use crate::run_state::{ControlHooks, LocalControlServer, UpControlMeta};
        use std::fs;
        use std::net::SocketAddr;
        use std::sync::Arc;

        struct IdleHooks(u64);
        impl ControlHooks for IdleHooks {
            fn idle_secs(&self) -> u64 {
                self.0
            }
        }

        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!(
            "accord_ps_multigroup_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let prev = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &dir) };

        let res = std::panic::catch_unwind(|| {
            // Pair islands across non-default groups ONLY first, plus default group.
            let mut ks = HostKeystore::new("host_main");
            let addr1: SocketAddr = "192.0.2.10:30550".parse().unwrap();
            let addr2: SocketAddr = "192.0.2.20:30550".parse().unwrap();
            let addr3: SocketAddr = "192.0.2.30:30550".parse().unwrap();
            ks.upsert_island(PairedIslandEntry {
                island_id: "worker_a".into(),
                address: addr1,
                secret_hex: "11".repeat(32),
                cache_dir: String::new(),
                slot_num: Some(1),
                hostname: Some("mini-a".into()),
            });
            ks.upsert_island(PairedIslandEntry {
                island_id: "worker_b".into(),
                address: addr2,
                secret_hex: "22".repeat(32),
                cache_dir: String::new(),
                slot_num: Some(2),
                hostname: Some("mini-b".into()),
            });
            ks.save().unwrap();

            // Even with zero islands in "default", count MUST be 2!
            let snap_non_default = collect_local_service_snapshot();
            assert_eq!(snap_non_default.keystore.host_paired_islands, 2);

            ks.upsert_island(PairedIslandEntry {
                island_id: "worker_c".into(),
                address: addr3,
                secret_hex: "33".repeat(32),
                cache_dir: String::new(),
                slot_num: Some(3),
                hostname: Some("mini-c".into()),
            });
            ks.save().unwrap();

            // Start live control server with stages & idle_unload_secs.
            let shutdown = Arc::new(AtomicBool::new(false));
            let srv = LocalControlServer::start_for_up(
                UpControlMeta {
                    group: "studio".into(),
                    gateway_bind: "127.0.0.1:8080".into(),
                    model: "qwen3.8".into(),
                    idle_unload_secs: Some(600),
                    stages: vec![StagePlacementView {
                        stage_id: 0,
                        island_id: "host_main".into(),
                        compute_id: "gpu1".into(),
                        first_layer: 0,
                        end_layer: 32,
                        vram_used_bytes: 12 * 1024 * 1024 * 1024,
                        ram_used_bytes: 0,
                    }],
                },
                shutdown,
                Some(Arc::new(IdleHooks(120))),
            )
            .unwrap();

            let snap = collect_local_service_snapshot_with_timeout(Duration::from_millis(1000));
            assert_eq!(snap.keystore.host_paired_islands, 3);
            assert_eq!(snap.up.state, "running");
            assert_eq!(snap.up.idle_secs, Some(120));
            assert_eq!(snap.up.remaining_idle_secs, Some(480));
            assert_eq!(snap.up.stages.len(), 1);
            assert_eq!(snap.up.stages[0].compute_id, "gpu1");

            // Verify zero secret leakage (control_token_hex & keystore secret_hex) in ps JSON/human.
            let mut ps_json_buf = Vec::new();
            write_ps_output(&mut ps_json_buf, &snap, true).unwrap();
            let ps_json_str = String::from_utf8(ps_json_buf).unwrap();
            let ps_human_str = format_ps_human(&snap);
            for secret_marker in ["11".repeat(16), "22".repeat(16), "33".repeat(16)] {
                assert!(!ps_json_str.contains(&secret_marker), "ps JSON leaked keystore secret");
                assert!(!ps_human_str.contains(&secret_marker), "ps human leaked keystore secret");
            }
            assert!(!ps_json_str.contains("control_token_hex"), "ps JSON must not contain control_token_hex");

            // Smoke-test run_ps in both human and JSON modes.
            run_ps(false).unwrap();
            run_ps(true).unwrap();

            drop(srv);
        });

        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe {
            match prev {
                Some(v) => std::env::set_var("ACCORD_HOME", v),
                None => std::env::remove_var("ACCORD_HOME"),
            }
        }
        let _ = fs::remove_dir_all(&dir);
        if let Err(e) = res {
            std::panic::resume_unwind(e);
        }
    }

    #[test]
    fn format_status_human_shows_active_up_groups_and_auth_failure_hints() {
        use crate::status_cmd::PeerVersionView;

        // 1. Auth error classification handles all expected keywords case-insensitively and
        //    avoids false positives on unrelated transport or OS errors.
        for auth_err in [
            "Auth handshake failed",
            "HMAC verification mismatch",
            "invalid MAC tag",
            "peer returned UNAUTHORIZED",
            "handshake Rejected by responder",
        ] {
            assert!(
                is_probe_auth_error(auth_err),
                "expected auth error match for {auth_err:?}"
            );
        }
        for non_auth_err in [
            "connection timed out",
            "connection refused on macOS peer",
            "remote machine closed socket",
        ] {
            assert!(
                !is_probe_auth_error(non_auth_err),
                "unexpected auth error match for {non_auth_err:?}"
            );
        }

        // 2. Active paused `up` summary + configured groups + auth-failed peer row.
        let report = StatusReport {
            accord_version: "0.6.0".into(),
            protocol_version: "0.6.0".into(),
            local_hostname: "main-pc".into(),
            local_ram_total: 64 * 1024 * 1024 * 1024,
            local_ram_free: 36 * 1024 * 1024 * 1024,
            local_gpus: vec![],
            local_engine: "auto".into(),
            local_backend: "auto".into(),
            active_group: Some("duo".into()),
            configured_groups: vec!["duo".into(), "solo".into()],
            active_up_summary: Some(UpServiceSummary {
                state: "paused".into(),
                pid: Some(7777),
                group: Some("duo".into()),
                model: Some("qwen38".into()),
                gateway_bind: Some("127.0.0.1:8080".into()),
                ..Default::default()
            }),
            plugins: vec![],
            peers: vec![PeerStatusRow {
                slot: 1,
                island_id: "mini_pc".into(),
                hostname: "mini-box".into(),
                address: "192.0.2.30:30550".into(),
                is_local: false,
                reachable: true,
                rtt_ms: Some(1.4),
                tier: 2,
                engine_override: None,
                units: vec![],
                live_memory: None,
                version: Some(PeerVersionView {
                    protocol_version: None,
                    accord_version: None,
                    plugins: vec![],
                    worker_busy: false,
                    active_group: None,
                    compat: VersionCompat::MinorWarning("HMAC check failed".into()),
                    probe_error: Some("HMAC check failed".into()),
                }),
                probe_error: Some("HMAC check failed".into()),
                telemetry: None,
                telemetry_error: None,
            }],
            service: None,
            local_telemetry: None,
        };

        let expected_hint =
            "auth failed (worker may have left — run 'accord link rm mini_pc' or re-link)";
        let concise = format_status_human(&report, false, false, false);
        assert!(
            concise.contains(
                "Active:   up paused (model=qwen38, group=duo, 127.0.0.1:8080) — run 'accord ps' for stage split"
            ),
            "concise:\n{concise}"
        );
        assert!(
            concise.contains("Groups:   duo, solo (Active group: duo)"),
            "concise:\n{concise}"
        );
        // Auth hint appears once in concise mode (never duplicated across lines).
        assert_eq!(concise.matches(expected_hint).count(), 1, "concise:\n{concise}");
        assert!(!concise.contains('\x1b'), "plain output must have zero ANSI escapes");

        // `-uv` reports auth failure cleanly without repeating the full hint across summary,
        // live-memory, and version lines.
        let expanded = format_status_human(&report, true, true, false);
        assert!(
            expanded.contains("live memory: unavailable (auth failed)"),
            "expanded:\n{expanded}"
        );
        assert!(
            expanded.contains(&format!("version: [WARN] {expected_hint}")),
            "expanded:\n{expanded}"
        );
        assert_eq!(
            expanded.matches(expected_hint).count(),
            1,
            "auth hint must not be duplicated:\n{expanded}"
        );

        // `-v` only also emits the auth hint exactly once (not duplicated on summary line).
        let versions_only = format_status_human(&report, false, true, false);
        assert_eq!(
            versions_only.matches(expected_hint).count(),
            1,
            "versions_only must not duplicate auth hint:\n{versions_only}"
        );

        // When `active_group` is None and groups exist, Active group displays `all`.
        let mut all_grp_report = report;
        all_grp_report.active_group = None;
        all_grp_report.active_up_summary = None;
        let all_out = format_status_human(&all_grp_report, false, false, false);
        assert!(!all_out.contains("Active:   up"), "all_out:\n{all_out}");
        assert!(
            all_out.contains("Groups:   duo, solo (Active group: all)"),
            "all_out:\n{all_out}"
        );
    }
}
