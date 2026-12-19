//! Human-readable 80–100 column formatting blocks and probe auth-hint helpers for `accord status`.
//!
//! Input: `StatusReport`, `PeerStatusRow`, `LocalServiceSnapshot`, display flags
//! (`show_units`, `show_versions`, `show_service`), and `Style` (plain or restrained ANSI).
//! Output: aligned, deterministically sorted summary rows or per-node detail blocks.
//! Invariants: pure string formatting with zero side effects or I/O; `Style::plain()` emits zero
//! ANSI escapes; auth/probe error hints are never duplicated across summary and detail lines.

use super::{LocalServiceSnapshot, UpServiceSummary, format_stages_summary, format_up_until};
use crate::plugin_cmd::missing_plugin_hint;
use crate::status_cmd::{
    LiveGpuView, PeerStatusRow, StatusReport, VersionCompat, is_placeholder_hostname,
    write_telemetry_line,
};
use crate::term_style::{
    Style, pad_left_visible, pad_right_visible, truncate_ellipsis, wrap_csv_lines,
};
use accord_config::format_bytes_human;
use std::fmt::Write as FmtWrite;

const MAX_TERM_COLS: usize = 96;

/// Detect remote probe authentication/MAC rejection errors (case-insensitive).
pub fn is_probe_auth_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    if lower.contains("auth")
        || lower.contains("hmac")
        || lower.contains("unauthorized")
        || lower.contains("rejected")
    {
        return true;
    }
    lower.split(|c: char| !c.is_ascii_alphanumeric()).any(|tok| tok == "mac")
}

/// Format an actionable hint when remote probe authentication fails.
pub fn format_probe_auth_hint(island_id: &str) -> String {
    format!("auth failed (worker may have left — run 'accord link rm {island_id}' or re-link)")
}

fn peer_probe_error(peer: &PeerStatusRow) -> Option<&str> {
    peer.probe_error
        .as_deref()
        .or_else(|| peer.version.as_ref().and_then(|v| v.probe_error.as_deref()))
}

fn effective_active_up(report: &StatusReport) -> Option<&UpServiceSummary> {
    report
        .active_up_summary
        .as_ref()
        .or_else(|| report.service.as_ref().map(|s| &s.up))
        .filter(|u| u.pid.is_some() && (u.state == "running" || u.state == "paused"))
}

/// Resolve a readable host/island display label, replacing placeholder names (`local`, `unknown`)
/// with the peer's `island_id` so heterogeneous/mobile clusters stay clearly distinguishable.
pub(crate) fn peer_display_name(peer: &PeerStatusRow) -> String {
    let host = peer.hostname.trim();
    if peer.is_local {
        return if is_placeholder_hostname(host) {
            peer.island_id.clone()
        } else {
            host.to_string()
        };
    }
    if is_placeholder_hostname(host) || host.eq_ignore_ascii_case(&peer.island_id) {
        return peer.island_id.clone();
    }
    let combined = format!("{} ({host})", peer.island_id);
    if combined.chars().count() <= 24 { combined } else { peer.island_id.clone() }
}

fn format_rtt(rtt_ms: Option<f64>) -> String {
    rtt_ms.map(|ms| format!("{ms:.1}ms")).unwrap_or_else(|| "-".to_string())
}

struct PeerColumnWidths {
    slot: usize,
    name: usize,
    addr: usize,
    rtt: usize,
}

impl PeerColumnWidths {
    fn from_peers(peers: &[&PeerStatusRow]) -> Self {
        let slot = peers.iter().map(|p| format!("#{}", p.slot).len()).max().unwrap_or(2).max(2);
        let name = peers
            .iter()
            .map(|p| peer_display_name(p).chars().count())
            .max()
            .unwrap_or(8)
            .clamp(8, 24);
        let addr = peers
            .iter()
            .map(|p| p.address.chars().count())
            .max()
            .unwrap_or(15)
            .clamp(15, 22);
        let rtt = peers.iter().map(|p| format_rtt(p.rtt_ms).len()).max().unwrap_or(5).max(5);
        Self { slot, name, addr, rtt }
    }
}

/// Format a `StatusReport` into plain text (zero ANSI escapes) for tests and non-TTY output.
#[cfg(test)]
pub fn format_status_human(
    report: &StatusReport,
    show_units: bool,
    show_versions: bool,
    show_service: bool,
) -> String {
    format_status_human_styled(report, show_units, show_versions, show_service, Style::plain())
}

/// Format a `StatusReport` into concise default text or expanded `-u`/`-v`/`-s` sections,
/// applying restrained ANSI colors only when `style` is enabled.
pub fn format_status_human_styled(
    report: &StatusReport,
    show_units: bool,
    show_versions: bool,
    show_service: bool,
    style: Style,
) -> String {
    let mut out = String::new();
    let expanded = show_units || show_versions || show_service;
    let host_label = if is_placeholder_hostname(&report.local_hostname) {
        "host"
    } else {
        report.local_hostname.as_str()
    };
    let _ = writeln!(
        out,
        "{} — {} | RAM {} / {} free | engine={} backend={} plugins={}",
        style.bold("Accord Status"),
        style.cyan(host_label),
        format_bytes_human(report.local_ram_free),
        format_bytes_human(report.local_ram_total),
        report.local_engine,
        report.local_backend,
        report.plugins.len()
    );

    if let Some(up) = effective_active_up(report) {
        let model = up.model.as_deref().unwrap_or("-");
        let group = up.group.as_deref().unwrap_or("all");
        let bind = up.gateway_bind.as_deref().unwrap_or("-");
        let state_s = if up.state == "running" { style.green(&up.state) } else { style.yellow(&up.state) };
        let _ = writeln!(
            out,
            "  Active:   up {state_s} (model={model}, group={group}, {bind}) — run 'accord ps' for stage split"
        );
    }

    if !report.configured_groups.is_empty() {
        let active_label = report.active_group.as_deref().unwrap_or("all");
        let _ = writeln!(out, "  Groups:   {} (Active group: {active_label})", report.configured_groups.join(", "));
    } else if let Some(ref active_label) = report.active_group {
        let _ = writeln!(out, "  Active group: {active_label}");
    }

    if report.peers.is_empty() {
        if expanded {
            out.push('\n');
        }
        let online = style.green("[ONLINE ]");
        let _ = writeln!(out, "  #0  {host_label} (local)  {online}  single-PC mode");
        if let Some(ref tel) = report.local_telemetry {
            write_telemetry_line(&mut out, Some(tel), None, style);
        }
        if show_units {
            write_live_memory_lines(&mut out, report.local_ram_free, report.local_ram_total, &report.local_gpus);
        }
    } else {
        let mut ordered: Vec<&PeerStatusRow> = report.peers.iter().collect();
        ordered.sort_by(|a, b| {
            b.is_local
                .cmp(&a.is_local)
                .then_with(|| a.slot.cmp(&b.slot))
                .then_with(|| a.island_id.cmp(&b.island_id))
        });
        let widths = PeerColumnWidths::from_peers(&ordered);
        for peer in ordered {
            if expanded {
                out.push('\n');
            }
            write_peer_summary_line(&mut out, peer, &widths, style);
            if peer.telemetry.is_some() || peer.telemetry_error.is_some() {
                write_telemetry_line(
                    &mut out,
                    peer.telemetry.as_ref(),
                    peer.telemetry_error.as_deref(),
                    style,
                );
            }
            if !show_units
                && !show_versions
                && let Some(err) = peer_probe_error(peer)
            {
                let warn = style.yellow("[WARN]");
                if is_probe_auth_error(err) {
                    let _ = writeln!(out, "      {warn} {}", format_probe_auth_hint(&peer.island_id));
                } else {
                    let _ = writeln!(out, "      {warn} probe failed: {err}");
                }
            }
            if show_units {
                write_peer_units_block(&mut out, peer, show_versions);
            }
            if show_versions {
                write_peer_version_block(&mut out, peer, style);
            }
        }
    }

    if show_versions {
        out.push('\n');
        write_local_versions_block(&mut out, report, style);
    }
    if show_service && let Some(ref svc) = report.service {
        out.push('\n');
        write_service_block_styled(&mut out, svc, style);
    }
    if report.plugins.is_empty() {
        let _ = writeln!(out, "  {}", style.dim(&missing_plugin_hint()));
    }
    out
}

fn write_peer_summary_line(
    out: &mut String,
    peer: &PeerStatusRow,
    widths: &PeerColumnWidths,
    style: Style,
) {
    let slot_plain = format!("#{}", peer.slot);
    let slot_col = pad_right_visible(&slot_plain, widths.slot, &style.bold(&slot_plain));
    let name_plain = truncate_ellipsis(&peer_display_name(peer), widths.name);
    let name_col = pad_right_visible(&name_plain, widths.name, &name_plain);
    let addr_plain = truncate_ellipsis(&peer.address, widths.addr);
    let addr_col = pad_right_visible(&addr_plain, widths.addr, &style.dim(&addr_plain));
    let is_auth_err = peer_probe_error(peer).is_some_and(is_probe_auth_error);
    let state_col = if is_auth_err {
        style.red("[AUTH   ]")
    } else if peer.reachable {
        style.green("[ONLINE ]")
    } else {
        style.red("[OFFLINE]")
    };
    let rtt_plain = format_rtt(peer.rtt_ms);
    let rtt_col = pad_left_visible(&rtt_plain, widths.rtt, &style.dim(&rtt_plain));
    let eng = peer.engine_override.as_deref().unwrap_or("auto");
    let role_tag = if peer.is_local { format!(" {}", style.cyan("[local]")) } else { String::new() };
    let _ = writeln!(out, "  {slot_col}  {name_col}  {addr_col}  {state_col}  {rtt_col}  t{}  engine={eng}{role_tag}", peer.tier);
}

fn write_live_memory_lines(out: &mut String, ram_free: u64, ram_total: u64, gpus: &[LiveGpuView]) {
    let _ = writeln!(
        out,
        "      live RAM: {} free / {} total",
        format_bytes_human(ram_free),
        format_bytes_human(ram_total)
    );
    for gpu in gpus {
        let _ = writeln!(
            out,
            "      live GPU {}: {} ({}) VRAM {} free / {} total",
            gpu.id,
            gpu.name,
            gpu.backend,
            format_bytes_human(gpu.vram_free_bytes),
            format_bytes_human(gpu.vram_total_bytes)
        );
    }
}

fn write_peer_units_block(out: &mut String, peer: &PeerStatusRow, show_versions: bool) {
    if let Some(ref mem) = peer.live_memory {
        write_live_memory_lines(out, mem.ram_free_bytes, mem.ram_total_bytes, &mem.gpus);
    } else if !peer.is_local {
        if let Some(err) = peer_probe_error(peer) {
            if is_probe_auth_error(err) {
                if show_versions {
                    let _ = writeln!(out, "      live memory: unavailable (auth failed)");
                } else {
                    let _ = writeln!(out, "      live memory: unavailable ({})", format_probe_auth_hint(&peer.island_id));
                }
            } else if show_versions {
                let _ = writeln!(out, "      live memory: unavailable (probe failed)");
            } else {
                let _ = writeln!(out, "      live memory: unavailable (probe failed: {err})");
            }
        } else {
            let _ = writeln!(out, "      live memory: unavailable (offline or unpaired)");
        }
    }

    for u in &peer.units {
        let enabled = if u.use_unit { "on" } else { "off" };
        let budget = u.budget.as_deref().unwrap_or("auto");
        let max_s = u.max.as_deref().map(|m| format!(" max={m}")).unwrap_or_default();
        let layers_s = u.layers.as_deref().map(|l| format!(" layers={l}")).unwrap_or_default();
        let _ = writeln!(
            out,
            "      unit {:<12} kind={:<9} use={} budget={}{} spill={} by={}{}",
            u.unit_id, u.kind, enabled, budget, max_s, u.spill, u.by, layers_s
        );
    }
}

fn write_peer_version_block(out: &mut String, peer: &PeerStatusRow, style: Style) {
    let Some(ref v) = peer.version else {
        if !peer.is_local {
            let label = if peer.reachable { style.yellow("[SKIP] unpaired") } else { style.red("[OFFLINE] unreachable") };
            let _ = writeln!(out, "      version: {label}");
        }
        return;
    };
    if let Some(ref err) = v.probe_error {
        let warn = style.yellow("[WARN]");
        if is_probe_auth_error(err) {
            let _ = writeln!(out, "      version: {warn} {}", format_probe_auth_hint(&peer.island_id));
        } else {
            let _ = writeln!(out, "      version: {warn} probe failed: {err}");
        }
        return;
    }

    let (badge_plain, badge_styled, detail_opt) = match &v.compat {
        VersionCompat::Compatible => ("[OK]", style.green("[OK]"), None),
        VersionCompat::MinorWarning(msg) => ("[WARN]", style.yellow("[WARN]"), Some(msg.as_str())),
        VersionCompat::Incompatible(msg) => ("[INCOMPATIBLE]", style.red("[INCOMPATIBLE]"), Some(msg.as_str())),
    };
    let acrd = v.protocol_version.as_deref().unwrap_or("unknown");
    let cli = v.accord_version.as_deref().unwrap_or("unknown");
    let busy = if v.worker_busy {
        format!(" busy(group={})", v.active_group.as_deref().unwrap_or("default"))
    } else {
        String::new()
    };
    let eng_key = if v.plugins.len() <= 1 { "engine" } else { "engines" };
    let eng_val = if v.plugins.is_empty() { "none".to_string() } else { v.plugins.join(", ") };
    let single_plain = format!("      version: {badge_plain} acrd={acrd} cli={cli} {eng_key}={eng_val}{busy}");
    if single_plain.chars().count() <= MAX_TERM_COLS {
        let _ = writeln!(out, "      version: {badge_styled} acrd={acrd} cli={cli} {eng_key}={eng_val}{busy}");
    } else {
        let _ = writeln!(out, "      version: {badge_styled} acrd={acrd} cli={cli}{busy}");
        for line in wrap_csv_lines(&v.plugins, "               engines: ", "                        ", MAX_TERM_COLS) {
            let _ = writeln!(out, "{line}");
        }
    }
    if let Some(detail) = detail_opt {
        let _ = writeln!(out, "               {detail}");
    }
}

fn write_local_versions_block(out: &mut String, report: &StatusReport, style: Style) {
    let _ = writeln!(out, "  {} accord={} acrd={}", style.bold("Versions (local):"), report.accord_version, report.protocol_version);
    if report.plugins.is_empty() {
        let _ = writeln!(out, "  Plugins: (none detected in trusted plugin directories)");
        return;
    }
    for p in &report.plugins {
        if let Some(ref c) = p.capabilities {
            let head_plain = format!("    - {} [{}] backends={}", p.name, c.protocol, c.backends.join(","));
            let archs_joined = c.architectures.join(",");
            if head_plain.chars().count() + " archs=".len() + archs_joined.chars().count() <= MAX_TERM_COLS {
                let _ = writeln!(out, "    - {} [{}] backends={} archs={}", style.bold(&p.name), c.protocol, c.backends.join(","), archs_joined);
            } else {
                let _ = writeln!(out, "    - {} [{}] backends={}", style.bold(&p.name), c.protocol, c.backends.join(","));
                for line in wrap_csv_lines(&c.architectures, "        archs: ", "               ", MAX_TERM_COLS) {
                    let _ = writeln!(out, "{line}");
                }
            }
        } else {
            let _ = writeln!(out, "    - {} ({})", style.bold(&p.name), p.note.as_deref().unwrap_or("legacy"));
        }
    }
}

pub(super) fn write_service_block_styled(out: &mut String, svc: &LocalServiceSnapshot, style: Style) {
    let _ = writeln!(out, "  {}", style.bold("Services:"));
    match svc.up.pid {
        Some(pid) => {
            let until = format_up_until(&svc.up);
            let state_s = if svc.up.state == "running" { style.green(&svc.up.state) } else { style.yellow(&svc.up.state) };
            let _ = writeln!(
                out,
                "    up    : {state_s} (pid={pid} group={} bind={} model={} | {until})",
                svc.up.group.as_deref().unwrap_or("default"),
                svc.up.gateway_bind.as_deref().unwrap_or("-"),
                svc.up.model.as_deref().unwrap_or("-")
            );
            if !svc.up.stages.is_empty() {
                let _ = writeln!(out, "    stages: {}", format_stages_summary(&svc.up.stages));
            }
        }
        None => {
            let _ = writeln!(out, "    up    : {}", style.dim("stopped"));
        }
    }
    match svc.agent.pid {
        Some(pid) => {
            let groups = if svc.agent.groups.is_empty() { "default".to_string() } else { svc.agent.groups.join(",") };
            let _ = writeln!(
                out,
                "    agent : {} (pid={pid} bind={} groups=[{groups}])",
                style.green(&svc.agent.state),
                svc.agent.bind.as_deref().unwrap_or("-")
            );
        }
        None => {
            let _ = writeln!(out, "    agent : {}", style.dim("stopped"));
        }
    }
    let worker_desc = if svc.keystore.worker_paired {
        format!("paired (last_group={})", svc.keystore.worker_last_group.as_deref().unwrap_or("default"))
    } else {
        "unpaired".to_string()
    };
    let _ = writeln!(out, "    keys  : host_paired_islands={} worker={worker_desc}", svc.keystore.host_paired_islands);
}

#[cfg(test)]
pub(super) fn write_service_block(out: &mut String, svc: &LocalServiceSnapshot) {
    write_service_block_styled(out, svc, Style::plain());
}
