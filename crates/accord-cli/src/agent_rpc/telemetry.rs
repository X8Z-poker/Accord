//! Strictly on-demand local OS telemetry collector and cross-platform telemetry parsers.
//!
//! Role: exposes `collect_local_telemetry` for both Island Agent `GetTelemetry` RPCs and local
//! Host CLI telemetry views, plus pure parsing/aggregation helpers for `/proc/meminfo`,
//! `/proc/<pid>/status`, `cpufreq` clusters, `nvidia-smi` CSV, and thermal/battery sysfs values.
//! Inputs: `AgentTelemetryReq`, active worker PIDs, and optional cached `PerfSummary`.
//! Outputs: `AgentTelemetryRsp` with all unavailable OS-specific fields set cleanly to `None`.
//! Invariants: strictly on-demand with zero background polling timers; never errors or blocks
//! indefinitely on missing tools or permission-denied sysfs/procfs entries.

use super::telemetry_os;
use accord_wire::{AgentTelemetryReq, AgentTelemetryRsp, CpuClusterFreq, PerfSummary};
use std::collections::BTreeMap;

/// Collect an on-demand hardware and runtime telemetry snapshot for the current host/agent.
///
/// Never spawns background polling timers; every OS probe runs synchronously on demand and
/// returns `None` for any field that is unsupported or permission-gated on the current platform.
pub fn collect_local_telemetry(
    req: &AgentTelemetryReq,
    worker_pids: &[u32],
    last_perf: Option<PerfSummary>,
) -> AgentTelemetryRsp {
    let mut unique_pids: Vec<u32> = Vec::with_capacity(worker_pids.len());
    for &pid in worker_pids {
        if pid > 0 && !unique_pids.contains(&pid) {
            unique_pids.push(pid);
        }
    }

    let mut rsp = AgentTelemetryRsp {
        os: std::env::consts::OS.to_string(),
        last_perf_summary: last_perf,
        ring_samples: None,
        ..AgentTelemetryRsp::default()
    };
    telemetry_os::collect_os_telemetry(req, &unique_pids, &mut rsp);
    rsp
}

/// Parsed Linux/Android `/proc/meminfo` fields relevant to telemetry.
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LinuxMemTelemetry {
    pub mem_total_bytes: Option<u64>,
    pub mem_avail_bytes: Option<u64>,
    pub swap_used_bytes: Option<u64>,
}

/// Best-effort parser for Linux/Android `/proc/meminfo`.
///
/// Extracts `MemTotal`, `MemAvailable`, and `SwapTotal - SwapFree` (when both swap fields exist).
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
pub(crate) fn parse_linux_meminfo_telemetry(text: &str) -> LinuxMemTelemetry {
    let mut total_kib: Option<u64> = None;
    let mut avail_kib: Option<u64> = None;
    let mut swap_total_kib: Option<u64> = None;
    let mut swap_free_kib: Option<u64> = None;

    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = parse_kib_field(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = parse_kib_field(rest);
        } else if let Some(rest) = line.strip_prefix("SwapTotal:") {
            swap_total_kib = parse_kib_field(rest);
        } else if let Some(rest) = line.strip_prefix("SwapFree:") {
            swap_free_kib = parse_kib_field(rest);
        }
    }

    let mem_total_bytes = total_kib.and_then(|k| (k > 0).then(|| k.saturating_mul(1024)));
    let mem_avail_bytes = avail_kib.map(|k| k.saturating_mul(1024));
    let swap_used_bytes = match (swap_total_kib, swap_free_kib) {
        (Some(tot), Some(free)) => Some(tot.saturating_sub(free).saturating_mul(1024)),
        _ => None,
    };

    LinuxMemTelemetry {
        mem_total_bytes,
        mem_avail_bytes,
        swap_used_bytes,
    }
}

/// Parse `VmRSS:` in bytes from `/proc/<pid>/status`.
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
pub(crate) fn parse_proc_status_vm_rss_bytes(text: &str) -> Option<u64> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return parse_kib_field(rest).map(|kib| kib.saturating_mul(1024));
        }
    }
    None
}

#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
fn parse_kib_field(rest: &str) -> Option<u64> {
    let mut parts = rest.split_whitespace();
    let value = parts.next()?.parse::<u64>().ok()?;
    match parts.next() {
        None | Some("kB") | Some("KB") | Some("KiB") => Some(value),
        _ => None,
    }
}

/// Group per-CPU `(cur_mhz, max_mhz)` readings into clusters keyed by `max_mhz`.
///
/// Clusters are ordered descending by `max_mhz` (`cluster0` = fastest domain) and report the
/// rounded mean `cur_mhz` across cores in each domain.
pub(crate) fn group_cpu_cluster_freqs(samples: &[(u32, Option<u32>)]) -> Option<Vec<CpuClusterFreq>> {
    let mut grouped: BTreeMap<Option<u32>, (u64, u64)> = BTreeMap::new();
    for &(cur_mhz, max_mhz) in samples {
        let norm_max = max_mhz.filter(|&m| m > 0);
        if cur_mhz == 0 && norm_max.is_none() {
            continue;
        }
        let entry = grouped.entry(norm_max).or_insert((0, 0));
        entry.0 = entry.0.saturating_add(u64::from(cur_mhz));
        entry.1 = entry.1.saturating_add(1);
    }
    if grouped.is_empty() {
        return None;
    }

    let mut ordered: Vec<(Option<u32>, u32)> = grouped
        .into_iter()
        .map(|(max_mhz, (sum, cnt))| {
            let avg = ((sum.saturating_add(cnt / 2)) / cnt).min(u64::from(u32::MAX)) as u32;
            (max_mhz, avg)
        })
        .collect();
    ordered.sort_by(|a, b| {
        b.0.unwrap_or(0)
            .cmp(&a.0.unwrap_or(0))
            .then_with(|| b.1.cmp(&a.1))
    });

    let clusters = ordered
        .into_iter()
        .enumerate()
        .map(|(idx, (max_mhz, cur_mhz))| CpuClusterFreq {
            label: format!("cluster{idx}"),
            cur_mhz,
            max_mhz,
        })
        .collect();
    Some(clusters)
}

/// Best-effort parsed NVIDIA GPU telemetry snapshot from a single `nvidia-smi` CSV row.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct GpuSnapshot {
    pub freq_mhz: Option<u32>,
    pub temp_c: Option<f32>,
    pub power_w: Option<f32>,
    pub util_pct: Option<f32>,
}

/// Parse the first non-empty CSV line from
/// `nvidia-smi --query-gpu=clocks.gr,temperature.gpu,power.draw,utilization.gpu --format=csv,noheader,nounits`.
pub(crate) fn parse_nvidia_smi_telemetry_csv(text: &str) -> Option<GpuSnapshot> {
    let line = text.lines().map(str::trim).find(|l| !l.is_empty())?;
    let cols: Vec<&str> = line.split(',').map(str::trim).collect();
    if cols.len() < 4 {
        return None;
    }
    let snap = GpuSnapshot {
        freq_mhz: parse_opt_f32(cols[0]).map(|v| v.round() as u32),
        temp_c: parse_opt_f32(cols[1]),
        power_w: parse_opt_f32(cols[2]),
        util_pct: parse_opt_f32(cols[3]),
    };
    if snap.freq_mhz.is_none()
        && snap.temp_c.is_none()
        && snap.power_w.is_none()
        && snap.util_pct.is_none()
    {
        return None;
    }
    Some(snap)
}

fn parse_opt_f32(raw: &str) -> Option<f32> {
    let s = raw.trim();
    if s.is_empty() || s.starts_with('[') || s.eq_ignore_ascii_case("n/a") {
        return None;
    }
    let v = s.parse::<f32>().ok()?;
    (v.is_finite() && v >= 0.0).then_some(v)
}

/// Parse Linux/Android `/sys/class/power_supply/*/temp` into degrees Celsius.
///
/// Standard Linux/Android power-supply `temp` reports tenths of a degree Celsius (`312` -> `31.2`),
/// while some drivers report millidegrees (`31200` -> `31.2`).
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
pub(crate) fn parse_linux_battery_temp_c(raw: &str) -> Option<f32> {
    let val = raw.trim().parse::<f32>().ok()?;
    if !val.is_finite() {
        return None;
    }
    let deg = if val.abs() > 2_000.0 {
        val / 1_000.0
    } else if val.abs() > 150.0 {
        val / 10.0
    } else {
        val
    };
    ((-30.0..=120.0).contains(&deg)).then_some(deg)
}

/// Parse Linux/Android `/sys/class/power_supply/*/status` into a charging boolean.
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
pub(crate) fn parse_linux_battery_charging(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "charging" | "full" => Some(true),
        "discharging" | "not charging" => Some(false),
        _ => None,
    }
}

/// Map a peak Celsius reading from Linux/Android thermal zones or hwmon to a coarse thermal state.
#[cfg_attr(not(any(target_os = "linux", target_os = "android")), allow(dead_code))]
pub(crate) fn classify_thermal_state_c(max_temp_c: f32) -> &'static str {
    if max_temp_c >= 92.0 {
        "critical"
    } else if max_temp_c >= 80.0 {
        "serious"
    } else if max_temp_c >= 65.0 {
        "fair"
    } else {
        "nominal"
    }
}
