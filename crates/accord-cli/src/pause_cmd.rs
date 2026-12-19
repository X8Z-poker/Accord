//! `accord pause` / `accord resume` CLI commands and `--idle-unload` duration parser.
//!
//! Role: sends authenticated `PAUSE` / `RESUME` commands to a running local `accord up`
//! instance over its `127.0.0.1` control socket and parses user-supplied idle-unload durations.
//! Inputs: `json` output flag, `--idle-unload` string (`10m`, `300s`, `1h30m`, `0`, `off`).
//! Outputs: structured JSON or human-readable confirmation; `Option<Duration>` for idle unload.
//! Invariants: never touches remote machines directly (the running `accord up` process owns
//! worker teardown/reload); duration `"0"` / `"off"` explicitly disables idle unloading.

use crate::run_state::{load_live_up_state_in, run_state_dir, send_control_command};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::path::Path;
use std::time::Duration;

const PAUSE_CMD_TIMEOUT: Duration = Duration::from_secs(10);
const RESUME_CMD_TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PauseResumeReport {
    pub action: String,
    pub status: String,
    pub pid: u32,
    pub group: String,
    pub model: String,
    pub gateway_bind: String,
}

/// Parse an `--idle-unload` duration string such as `"10m"`, `"300s"`, `"1h30m"`, `"300"`, or
/// `"0"` / `"off"` (returns `Ok(None)` when disabled).
#[allow(dead_code)]
pub fn parse_idle_unload_duration(raw: &str) -> Result<Option<Duration>> {
    let trimmed = raw.trim();
    ensure!(
        !trimmed.is_empty(),
        "empty --idle-unload duration (examples: '10m', '300s', '1h', or '0' to disable)"
    );
    let lower = trimmed.to_ascii_lowercase();
    if matches!(lower.as_str(), "0" | "0s" | "0m" | "0h" | "off" | "none" | "disable" | "disabled") {
        return Ok(None);
    }
    if lower.bytes().all(|b| b.is_ascii_digit()) {
        let secs: u64 = lower
            .parse()
            .with_context(|| format!("invalid --idle-unload seconds {raw:?}"))?;
        return Ok((secs > 0).then(|| Duration::from_secs(secs)));
    }

    let bytes = lower.as_bytes();
    let mut idx = 0usize;
    let mut total_secs: u64 = 0;
    let mut saw_part = false;
    while idx < bytes.len() {
        let num_start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx == num_start {
            bail!(
                "invalid --idle-unload duration {raw:?} (expected e.g. '10m', '300s', '1h30m', or '0')"
            );
        }
        let value: u64 = lower[num_start..idx]
            .parse()
            .with_context(|| format!("numeric overflow in --idle-unload {raw:?}"))?;
        let unit_start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_alphabetic() {
            idx += 1;
        }
        let unit = &lower[unit_start..idx];
        let mult: u64 = match unit {
            "s" | "sec" | "secs" => 1,
            "m" | "min" | "mins" => 60,
            "h" | "hr" | "hrs" => 3600,
            "d" | "day" | "days" => 86_400,
            _ => bail!(
                "unsupported unit {unit:?} in --idle-unload {raw:?} (supported: s, m, h, d)"
            ),
        };
        let part_secs = value
            .checked_mul(mult)
            .with_context(|| format!("duration overflow in --idle-unload {raw:?}"))?;
        total_secs = total_secs
            .checked_add(part_secs)
            .with_context(|| format!("duration overflow in --idle-unload {raw:?}"))?;
        saw_part = true;
    }

    ensure!(
        saw_part,
        "invalid --idle-unload duration {raw:?} (examples: '10m', '300s', '0')"
    );
    Ok((total_secs > 0).then(|| Duration::from_secs(total_secs)))
}

/// Pause the currently running local `accord up` service (unloading workers to free VRAM/RAM).
#[allow(dead_code)]
pub fn run_pause(json: bool) -> Result<()> {
    let dir = run_state_dir()?;
    let report = execute_pause_in(&dir, PAUSE_CMD_TIMEOUT)?;
    print_report(&report, json)
}

/// Resume a paused local `accord up` service.
#[allow(dead_code)]
pub fn run_resume(json: bool) -> Result<()> {
    let dir = run_state_dir()?;
    let report = execute_resume_in(&dir, RESUME_CMD_TIMEOUT)?;
    print_report(&report, json)
}

pub(crate) fn execute_pause_in(run_dir: &Path, timeout: Duration) -> Result<PauseResumeReport> {
    let Some(state) = load_live_up_state_in(run_dir)? else {
        bail!(
            "no running `accord up` service found. \
             Hint: start one with `accord up <model>` first."
        );
    };
    send_control_command(&state.control_addr, &state.control_token_hex, "PAUSE", timeout)
        .with_context(|| format!("failed to pause `accord up` (pid={})", state.pid))?;
    Ok(PauseResumeReport {
        action: "pause".to_string(),
        status: "paused".to_string(),
        pid: state.pid,
        group: state.group.clone(),
        model: state.model.clone(),
        gateway_bind: state.gateway_bind.clone(),
    })
}

pub(crate) fn execute_resume_in(run_dir: &Path, timeout: Duration) -> Result<PauseResumeReport> {
    let Some(state) = load_live_up_state_in(run_dir)? else {
        bail!(
            "no running `accord up` service found. \
             Hint: start one with `accord up <model>` first."
        );
    };
    send_control_command(&state.control_addr, &state.control_token_hex, "RESUME", timeout)
        .with_context(|| format!("failed to resume `accord up` (pid={})", state.pid))?;
    Ok(PauseResumeReport {
        action: "resume".to_string(),
        status: "running".to_string(),
        pid: state.pid,
        group: state.group.clone(),
        model: state.model.clone(),
        gateway_bind: state.gateway_bind.clone(),
    })
}

fn print_report(report: &PauseResumeReport, json: bool) -> Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(report)?);
    } else if report.action == "pause" {
        println!(
            "Accord paused (pid={}, group={}, model={}, bind={}). Run `accord resume` to resume.",
            report.pid, report.group, report.model, report.gateway_bind
        );
    } else {
        println!(
            "Accord resumed (pid={}, group={}, model={}, bind={}).",
            report.pid, report.group, report.model, report.gateway_bind
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run_state::{ControlHooks, LocalControlServer, UpControlMeta, query_live_up_status_in};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    static PAUSE_TEST_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_run_dir(tag: &str) -> PathBuf {
        let seq = PAUSE_TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "accord_pause_cmd_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    struct ToggleHooks {
        paused: AtomicBool,
    }

    impl ControlHooks for ToggleHooks {
        fn on_pause(&self) -> Result<()> {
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
    }

    #[test]
    fn resume_timeout_matches_worker_reload_budget() {
        assert_eq!(PAUSE_CMD_TIMEOUT, Duration::from_secs(10));
        assert_eq!(RESUME_CMD_TIMEOUT, Duration::from_secs(600));
    }

    #[test]
    fn parse_idle_unload_duration_handles_valid_and_disabled_inputs() {
        assert_eq!(parse_idle_unload_duration("0").unwrap(), None);
        assert_eq!(parse_idle_unload_duration("0s").unwrap(), None);
        assert_eq!(parse_idle_unload_duration("0m").unwrap(), None);
        assert_eq!(parse_idle_unload_duration("off").unwrap(), None);
        assert_eq!(parse_idle_unload_duration("disabled").unwrap(), None);

        assert_eq!(
            parse_idle_unload_duration("300").unwrap(),
            Some(Duration::from_secs(300))
        );
        assert_eq!(
            parse_idle_unload_duration("300s").unwrap(),
            Some(Duration::from_secs(300))
        );
        assert_eq!(
            parse_idle_unload_duration("10m").unwrap(),
            Some(Duration::from_secs(600))
        );
        assert_eq!(
            parse_idle_unload_duration(" 2H ").unwrap(),
            Some(Duration::from_secs(7200))
        );
        assert_eq!(
            parse_idle_unload_duration("1h30m15s").unwrap(),
            Some(Duration::from_secs(5415))
        );
        assert_eq!(
            parse_idle_unload_duration("1d").unwrap(),
            Some(Duration::from_secs(86_400))
        );

        for bad in ["", "   ", "-5s", "10x", "m10", "abc", "10m-5s", "99999999999999999999h"] {
            assert!(
                parse_idle_unload_duration(bad).is_err(),
                "expected error for {bad:?}"
            );
        }
    }

    #[test]
    fn pause_and_resume_roundtrip_over_control_socket() {
        let dir = temp_run_dir("roundtrip");
        // Errors cleanly when no local `accord up` is running.
        assert!(execute_pause_in(&dir, Duration::from_secs(1)).is_err());
        assert!(execute_resume_in(&dir, Duration::from_secs(1)).is_err());

        let shutdown = Arc::new(AtomicBool::new(false));
        let hooks = Arc::new(ToggleHooks {
            paused: AtomicBool::new(false),
        });
        let srv = LocalControlServer::start_for_up_in(
            &dir,
            UpControlMeta {
                group: "default".into(),
                gateway_bind: "127.0.0.1:8080".into(),
                model: "demo-model".into(),
                idle_unload_secs: Some(600),
                stages: Vec::new(),
            },
            shutdown,
            Some(hooks.clone()),
        )
        .unwrap();

        let p = execute_pause_in(&dir, Duration::from_secs(2)).unwrap();
        assert_eq!(p.action, "pause");
        assert_eq!(p.status, "paused");
        assert!(hooks.is_paused());
        assert_eq!(
            query_live_up_status_in(&dir, Duration::from_secs(2))
                .unwrap()
                .unwrap()
                .state,
            "paused"
        );

        let r = execute_resume_in(&dir, Duration::from_secs(2)).unwrap();
        assert_eq!(r.action, "resume");
        assert_eq!(r.status, "running");
        assert!(!hooks.is_paused());
        assert_eq!(
            query_live_up_status_in(&dir, Duration::from_secs(2))
                .unwrap()
                .unwrap()
                .state,
            "running"
        );

        drop(srv);
        let _ = fs::remove_dir_all(&dir);
    }
}
