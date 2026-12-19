//! On-demand telemetry collection and 80–100 column human formatting for `accord status -t`.
//!
//! Role: fetches `AgentControlReq::GetTelemetry` from paired remote islands in parallel via
//! `std::thread::scope`, collects local Host telemetry via `agent_rpc::collect_local_telemetry`,
//! and renders concise per-peer telemetry lines honoring `term_style::Style`.
//! Inputs: `PeerStatusRow` slice, `HostKeystore`, timeout, and `AgentTelemetryRsp` values.
//! Outputs: populated `PeerStatusRow::{telemetry, telemetry_error}` fields and styled/plain lines.
//! Invariants: strictly on-demand (zero background timers); remote failures or legacy peers record
//! `telemetry_error` without failing `accord status`; `Style::plain()` emits zero ANSI escapes.

use super::PeerStatusRow;
use super::probe_peer::agent_rpc_call_addr;
use crate::keystore::HostKeystore;
use crate::term_style::Style;
use accord_wire::{
    AgentControlReq, AgentControlRsp, AgentTelemetryReq, AgentTelemetryRsp, zeroize_bytes,
};
use anyhow::{Result, bail};
use std::fmt::Write as FmtWrite;
use std::time::Duration;

const MAX_TELEMETRY_COLS: usize = 96;
const TELEMETRY_PREFIX: &str = "      telemetry: ";
const TELEMETRY_CONT: &str = "                 ";
const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB_F64: f64 = 1024.0 * 1024.0;
const ONE_GIB: u64 = 1024 * 1024 * 1024;

/// Fetch a single on-demand `AgentTelemetryRsp` from a remote Island Agent over `AuthenticatedChannel`.
pub fn fetch_remote_telemetry(
    addr: &str,
    host_id: &str,
    island_id: &str,
    secret: &[u8; 32],
    timeout: Duration,
) -> Result<AgentTelemetryRsp> {
    let req = AgentControlReq::GetTelemetry(AgentTelemetryReq::default());
    match agent_rpc_call_addr(addr, host_id, island_id, secret, &req, timeout)? {
        AgentControlRsp::Telemetry(rsp) => Ok(rsp),
        AgentControlRsp::Error { message } => bail!("remote agent error: {message}"),
        other => bail!("unexpected remote agent reply variant to GetTelemetry: {other:?}"),
    }
}

struct RemoteTelemetryJob {
    idx: usize,
    address: String,
    host_id: String,
    island_id: String,
    secret: [u8; 32],
}

impl Drop for RemoteTelemetryJob {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.secret);
    }
}

/// Collect local Host telemetry on demand and fetch all reachable paired remote islands in parallel.
///
/// Always returns the local `AgentTelemetryRsp` (for `StatusReport::local_telemetry`) and populates
/// `telemetry` / `telemetry_error` on every row in `peers` without ever failing `accord status`.
pub(super) fn populate_status_telemetry(
    peers: &mut [PeerStatusRow],
    ks: Option<&HostKeystore>,
    timeout: Duration,
) -> AgentTelemetryRsp {
    let local_tel =
        crate::agent_rpc::collect_local_telemetry(&AgentTelemetryReq::default(), &[], None);
    let group_islands = ks.map(|k| k.all_islands());
    let mut jobs: Vec<RemoteTelemetryJob> = Vec::new();

    for (idx, peer) in peers.iter_mut().enumerate() {
        if peer.is_local {
            peer.telemetry = Some(local_tel.clone());
            peer.telemetry_error = None;
            continue;
        }
        if !peer.reachable {
            peer.telemetry = None;
            peer.telemetry_error = Some("offline".to_string());
            continue;
        }
        let Some(ks_ref) = ks else {
            peer.telemetry = None;
            peer.telemetry_error = Some("host keystore unavailable".to_string());
            continue;
        };
        let Some(entry) = group_islands.as_ref().and_then(|m| m.get(&peer.island_id)) else {
            peer.telemetry = None;
            peer.telemetry_error = Some("unpaired".to_string());
            continue;
        };
        match entry.secret_bytes() {
            Ok(secret) => jobs.push(RemoteTelemetryJob {
                idx,
                address: peer.address.clone(),
                host_id: ks_ref.host_id.clone(),
                island_id: peer.island_id.clone(),
                secret,
            }),
            Err(e) => {
                peer.telemetry = None;
                peer.telemetry_error = Some(format!("invalid keystore secret: {e:#}"));
            }
        }
    }

    if !jobs.is_empty() {
        let results: Vec<(usize, Result<AgentTelemetryRsp>)> = std::thread::scope(|scope| {
            let handles: Vec<_> = jobs
                .iter()
                .map(|job| {
                    scope.spawn(move || {
                        let res = fetch_remote_telemetry(
                            &job.address,
                            &job.host_id,
                            &job.island_id,
                            &job.secret,
                            timeout,
                        );
                        (job.idx, res)
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| match h.join() {
                    Ok(pair) => pair,
                    Err(_) => (usize::MAX, Err(anyhow::anyhow!("telemetry thread panicked"))),
                })
                .collect()
        });

        for (idx, res) in results {
            let Some(peer) = peers.get_mut(idx) else {
                continue;
            };
            match res {
                Ok(rsp) => {
                    peer.telemetry = Some(rsp);
                    peer.telemetry_error = None;
                }
                Err(e) => {
                    peer.telemetry = None;
                    peer.telemetry_error = Some(format!("{e:#}"));
                }
            }
        }
    }

    local_tel
}

fn format_bytes_compact(bytes: u64) -> String {
    if bytes == 0 {
        return "0MiB".to_string();
    }
    if bytes >= ONE_GIB {
        format!("{:.1}GiB", bytes as f64 / GIB_F64)
    } else {
        format!("{:.0}MiB", bytes as f64 / MIB_F64)
    }
}

fn format_mem_pair(avail: Option<u64>, total: Option<u64>) -> Option<String> {
    match (avail, total) {
        (Some(a), Some(t)) if t >= ONE_GIB => {
            Some(format!("mem={:.1}/{:.1}GiB", a as f64 / GIB_F64, t as f64 / GIB_F64))
        }
        (Some(a), Some(t)) => {
            Some(format!("mem={:.0}/{:.0}MiB", a as f64 / MIB_F64, t as f64 / MIB_F64))
        }
        (Some(a), None) => Some(format!("mem_avail={}", format_bytes_compact(a))),
        (None, Some(t)) => Some(format!("mem_total={}", format_bytes_compact(t))),
        (None, None) => None,
    }
}

fn style_thermal_token(state: &str, style: Style) -> (String, String) {
    let plain = format!("thermal={state}");
    let styled_val = match state.trim().to_ascii_lowercase().as_str() {
        "nominal" => style.green(state),
        "fair" | "light" | "moderate" => style.yellow(state),
        "serious" | "critical" | "severe" | "emergency" | "shutdown" => style.red(state),
        _ => state.to_string(),
    };
    (plain, format!("thermal={styled_val}"))
}

/// Build `(plain, styled)` telemetry field tokens, omitting all `None` fields cleanly.
pub(crate) fn format_telemetry_tokens(
    tel: &AgentTelemetryRsp,
    style: Style,
) -> Vec<(String, String)> {
    let mut tokens: Vec<(String, String)> = Vec::new();
    let push_plain = |list: &mut Vec<(String, String)>, tok: String| {
        list.push((tok.clone(), tok));
    };

    let os = tel.os.trim();
    if !os.is_empty() {
        push_plain(&mut tokens, format!("os={os}"));
    }

    if let Some(ref clusters) = tel.cpu_freq_mhz
        && let Some(top) = clusters.first()
    {
        let tok = match top.max_mhz {
            Some(max) if max > 0 => format!("cpu={}/{}MHz", top.cur_mhz, max),
            _ => format!("cpu={}MHz", top.cur_mhz),
        };
        push_plain(&mut tokens, tok);
    }

    if let Some(ref state) = tel.thermal_state {
        let trimmed = state.trim();
        if !trimmed.is_empty() {
            tokens.push(style_thermal_token(trimmed, style));
        }
    }

    if let Some(pct) = tel.battery_pct {
        let suffix = match tel.charging {
            Some(true) => "(chg)",
            Some(false) => "(dis)",
            None => "",
        };
        push_plain(&mut tokens, format!("bat={pct}%{suffix}"));
    }

    if let Some(bt) = tel.battery_temp_c
        && bt.is_finite()
    {
        push_plain(&mut tokens, format!("btemp={bt:.1}C"));
    }

    match (tel.gpu_freq_mhz, tel.gpu_util_pct.filter(|u| u.is_finite())) {
        (Some(mhz), Some(util)) => push_plain(&mut tokens, format!("gpu={mhz}MHz({util:.0}%)")),
        (Some(mhz), None) => push_plain(&mut tokens, format!("gpu={mhz}MHz")),
        (None, Some(util)) => push_plain(&mut tokens, format!("gpu={util:.0}%")),
        (None, None) => {}
    }

    if let Some(w) = tel.gpu_power_w
        && w.is_finite()
    {
        push_plain(&mut tokens, format!("pwr={w:.0}W"));
    }

    if let Some(mem) = format_mem_pair(tel.mem_avail_bytes, tel.mem_total_bytes) {
        push_plain(&mut tokens, mem);
    }

    if let Some(swap) = tel.swap_used_bytes {
        push_plain(&mut tokens, format!("swap={}", format_bytes_compact(swap)));
    }

    if let Some(rss) = tel.worker_rss_bytes {
        push_plain(&mut tokens, format!("rss={}", format_bytes_compact(rss)));
    }

    if let Some(metal) = tel.metal_working_set_bytes {
        push_plain(&mut tokens, format!("metal={}", format_bytes_compact(metal)));
    }

    if let Some(t) = tel.gpu_temp_c
        && t.is_finite()
    {
        push_plain(&mut tokens, format!("temp={t:.1}C"));
    }

    if let Some(ref perf) = tel.last_perf_summary {
        if let Some(bw) = perf.eff_bw_gbs
            && bw.is_finite()
        {
            push_plain(&mut tokens, format!("perf={bw:.1}GB/s"));
        } else if let Some(us) = perf.median_us
            && us.is_finite()
        {
            push_plain(&mut tokens, format!("perf={us:.0}us"));
        }
    }

    tokens
}

/// Write a wrapped 80–100 column telemetry block under a peer row in `accord status -t`.
pub(crate) fn write_telemetry_line(
    out: &mut String,
    tel: Option<&AgentTelemetryRsp>,
    err: Option<&str>,
    style: Style,
) {
    let label = style.dim("telemetry:");
    if let Some(t) = tel {
        let tokens = format_telemetry_tokens(t, style);
        if tokens.is_empty() {
            let _ = writeln!(out, "      {label} {}", style.dim("(no fields reported)"));
            return;
        }
        let mut cur_vis = TELEMETRY_PREFIX.chars().count();
        let mut line = format!("      {label} ");
        let mut has_tok = false;
        for (plain, styled) in tokens {
            let tok_len = plain.chars().count();
            let sep_len = usize::from(has_tok);
            if has_tok && cur_vis + sep_len + tok_len > MAX_TELEMETRY_COLS {
                let _ = writeln!(out, "{line}");
                line = format!("{TELEMETRY_CONT}{styled}");
                cur_vis = TELEMETRY_CONT.chars().count() + tok_len;
                has_tok = true;
            } else {
                if has_tok {
                    line.push(' ');
                }
                line.push_str(&styled);
                cur_vis += sep_len + tok_len;
                has_tok = true;
            }
        }
        let _ = writeln!(out, "{line}");
    } else if let Some(reason) = err {
        let badge = style.yellow("[unavailable]");
        let one_line = reason.lines().next().unwrap_or(reason).trim();
        let max_reason = MAX_TELEMETRY_COLS
            .saturating_sub(TELEMETRY_PREFIX.len() + "[unavailable] ".len());
        let clipped = crate::term_style::truncate_ellipsis(one_line, max_reason);
        let _ = writeln!(out, "      {label} {badge} {clipped}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent_daemon::{ManagedAgentArgs, ManagedAgentServer};
    use crate::plugin_caps::DiscoveredPlugin;
    use crate::status_cmd::{PeerStatusRow, StatusReport};
    use crate::status_watch::{format_status_human, format_status_human_styled};
    use accord_wire::{CpuClusterFreq, PerfSummary};
    use std::fs;
    use std::path::PathBuf;
    use std::sync::Arc;

    #[test]
    fn telemetry_formatting_renders_linux_ios_and_unavailable_within_100_cols() {
        let linux_tel = AgentTelemetryRsp {
            os: "linux".into(),
            cpu_freq_mhz: Some(vec![CpuClusterFreq {
                label: "cluster0".into(),
                cur_mhz: 3600,
                max_mhz: Some(4500),
            }]),
            mem_avail_bytes: Some((23.4 * GIB_F64) as u64),
            mem_total_bytes: Some((30.9 * GIB_F64) as u64),
            swap_used_bytes: Some(0),
            worker_rss_bytes: Some((13.8 * GIB_F64) as u64),
            gpu_temp_c: Some(42.0),
            ..Default::default()
        };
        let mut linux_out = String::new();
        write_telemetry_line(&mut linux_out, Some(&linux_tel), None, Style::plain());
        assert!(!linux_out.contains('\x1b'));
        assert!(linux_out.contains("os=linux"), "{linux_out}");
        assert!(linux_out.contains("cpu=3600/4500MHz"), "{linux_out}");
        assert!(linux_out.contains("mem=23.4/30.9GiB"), "{linux_out}");
        assert!(linux_out.contains("swap=0MiB"), "{linux_out}");
        assert!(linux_out.contains("rss=13.8GiB"), "{linux_out}");
        assert!(linux_out.contains("temp=42.0C"), "{linux_out}");
        assert!(!linux_out.contains("bat="), "None fields must be omitted: {linux_out}");
        assert!(!linux_out.contains("metal="), "None fields must be omitted: {linux_out}");

        let ios_tel = AgentTelemetryRsp {
            os: "ios".into(),
            thermal_state: Some("nominal".into()),
            battery_pct: Some(85),
            charging: Some(true),
            mem_avail_bytes: Some((4.8 * GIB_F64) as u64),
            mem_total_bytes: Some((8.0 * GIB_F64) as u64),
            worker_rss_bytes: Some(142 * 1024 * 1024),
            metal_working_set_bytes: Some((5.3 * GIB_F64) as u64),
            last_perf_summary: Some(PerfSummary {
                label: "selftest".into(),
                eff_bw_gbs: Some(71.4),
                median_us: Some(420.0),
                ts_ms: Some(1000),
            }),
            ..Default::default()
        };
        let mut ios_out = String::new();
        write_telemetry_line(&mut ios_out, Some(&ios_tel), None, Style::plain());
        assert!(ios_out.contains("os=ios"), "{ios_out}");
        assert!(ios_out.contains("thermal=nominal"), "{ios_out}");
        assert!(ios_out.contains("bat=85%(chg)"), "{ios_out}");
        assert!(ios_out.contains("mem=4.8/8.0GiB"), "{ios_out}");
        assert!(ios_out.contains("rss=142MiB"), "{ios_out}");
        assert!(ios_out.contains("metal=5.3GiB"), "{ios_out}");
        assert!(ios_out.contains("perf=71.4GB/s"), "{ios_out}");
        for line in ios_out.lines() {
            assert!(
                line.chars().count() <= 100,
                "telemetry line exceeded 100 cols ({}): {line}",
                line.chars().count()
            );
        }

        let mut err_out = String::new();
        write_telemetry_line(
            &mut err_out,
            None,
            Some("remote agent error: unsupported op"),
            Style::plain(),
        );
        assert!(err_out.contains("telemetry: [unavailable] remote agent error: unsupported op"));
        assert!(!err_out.contains('\x1b'));

        let mut colored = String::new();
        write_telemetry_line(&mut colored, Some(&ios_tel), None, Style::colored());
        assert!(colored.contains("\x1b[32mnominal\x1b[0m"), "{colored}");
    }

    #[test]
    fn loopback_managed_agent_fetch_remote_telemetry_and_status_formatting() {
        let root = std::env::temp_dir().join(format!(
            "accord_status_tel_e2e_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let cache_dir = root.join("cache");
        fs::create_dir_all(&cache_dir).unwrap();
        let secret_path = root.join("agent.key");
        let secret = *b"status-telemetry-e2e-secret-32by";
        crate::secrets::write_test_secret_file(&secret_path, secret);

        let srv = Arc::new(
            ManagedAgentServer::bind(ManagedAgentArgs {
                island: Some("mini_pc".into()),
                bind: "127.0.0.1:0".parse().unwrap(),
                engine_bin: None,
                cache_dir: Some(cache_dir),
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
        let srv_bg = Arc::clone(&srv);
        let handle = std::thread::spawn(move || srv_bg.serve_until_shutdown());

        let remote_tel = fetch_remote_telemetry(
            &addr.to_string(),
            "host_main",
            "mini_pc",
            &secret,
            Duration::from_secs(3),
        )
        .expect("live GetTelemetry RPC must succeed");
        assert!(!remote_tel.os.is_empty());

        let local_tel =
            crate::agent_rpc::collect_local_telemetry(&AgentTelemetryReq::default(), &[], None);
        assert_eq!(local_tel.os, std::env::consts::OS);

        let report = StatusReport {
            accord_version: "0.6.0".into(),
            protocol_version: "0.6.0".into(),
            local_hostname: "workstation".into(),
            local_ram_total: 64 * ONE_GIB,
            local_ram_free: 40 * ONE_GIB,
            local_gpus: vec![],
            local_engine: "auto".into(),
            local_backend: "auto".into(),
            active_group: None,
            configured_groups: vec![],
            active_up_summary: None,
            plugins: vec![DiscoveredPlugin {
                name: "accord-engine-cpu".into(),
                path: PathBuf::from("accord-engine-cpu"),
                capabilities: None,
                note: None,
            }],
            peers: vec![
                PeerStatusRow {
                    slot: 0,
                    island_id: "host_main".into(),
                    hostname: "workstation".into(),
                    address: "127.0.0.1:30550".into(),
                    is_local: true,
                    reachable: true,
                    rtt_ms: Some(0.0),
                    tier: 1,
                    engine_override: None,
                    units: vec![],
                    live_memory: None,
                    version: None,
                    probe_error: None,
                    telemetry: Some(local_tel.clone()),
                    telemetry_error: None,
                },
                PeerStatusRow {
                    slot: 1,
                    island_id: "mini_pc".into(),
                    hostname: "mini-pc".into(),
                    address: addr.to_string(),
                    is_local: false,
                    reachable: true,
                    rtt_ms: Some(0.5),
                    tier: 2,
                    engine_override: None,
                    units: vec![],
                    live_memory: None,
                    version: None,
                    probe_error: None,
                    telemetry: Some(remote_tel),
                    telemetry_error: None,
                },
                PeerStatusRow {
                    slot: 2,
                    island_id: "offline_pad".into(),
                    hostname: "local".into(),
                    address: "192.0.2.40:30550".into(),
                    is_local: false,
                    reachable: false,
                    rtt_ms: None,
                    tier: 2,
                    engine_override: None,
                    units: vec![],
                    live_memory: None,
                    version: None,
                    probe_error: None,
                    telemetry: None,
                    telemetry_error: Some("offline".into()),
                },
            ],
            service: None,
            local_telemetry: Some(local_tel),
        };

        let plain = format_status_human(&report, false, false, false);
        assert!(!plain.contains('\x1b'), "plain output must have zero ANSI escapes");
        assert!(plain.contains("telemetry: os="), "human:\n{plain}");
        assert!(plain.contains("telemetry: [unavailable] offline"), "human:\n{plain}");
        for line in plain.lines() {
            assert!(
                line.chars().count() <= 100,
                "status -t line exceeded 100 cols ({}): {line}",
                line.chars().count()
            );
        }

        let json_str = serde_json::to_string_pretty(&report).unwrap();
        assert!(!json_str.contains('\x1b'), "--json must contain zero ANSI escapes");
        let val: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(val["local_telemetry"]["os"], std::env::consts::OS);
        assert_eq!(val["peers"][1]["telemetry"]["os"], std::env::consts::OS);
        assert_eq!(val["peers"][2]["telemetry_error"], "offline");

        let colored = format_status_human_styled(&report, false, false, false, Style::colored());
        assert!(colored.contains("\x1b["), "colored mode should style telemetry");

        srv.request_shutdown();
        let _ = handle.join();
        let _ = fs::remove_dir_all(&root);
    }
}
