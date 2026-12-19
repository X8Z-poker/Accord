//! Bounded iOS log ring, event-cached device telemetry snapshot, and C-ABI FFI helpers.
//!
//! Role: maintains the process-wide `accord_wire::AgentLogRing`, bridges pushed logs into the
//! active `ManagedAgentServer`'s `AgentRpcState`, stores the event-driven iOS device telemetry
//! snapshot (`thermal_state`, `battery_pct`, `charging`, startup-cached `metal_working_set_bytes`),
//! parses `--selftest-perf` summaries, and builds on-demand `AgentTelemetryRsp` / `AgentLogsRsp`.
//! Inputs: C-ABI calls (`accord_ios_agent_push_log`, `accord_ios_agent_set_device_telemetry`),
//! internal Rust lifecycle logs, and `AgentLogsReq` / `AgentTelemetryReq` RPC payloads.
//! Outputs: `AgentLogsRsp` and `AgentTelemetryRsp` with zero background timers and zero private APIs.
//! Invariants: `extern "C"` helpers are null-safe, UTF-8 lossy-safe, and never unwind across FFI;
//! `cpu_freq_mhz` and `gpu_freq_mhz` are always `None` on iOS; Metal is never queried on telemetry.

use crate::memory_diag::{query_memory_diag, query_phys_footprint_bytes};
use accord_cli::agent_rpc::AgentRpcState;
use accord_wire::{
    AgentLogRing, AgentLogRole, AgentLogsReq, AgentLogsRsp, AgentTelemetryReq, AgentTelemetryRsp,
    MAX_AGENT_LOG_TAIL_LINES, PerfSummary,
};
use std::collections::VecDeque;
use std::ffi::{CStr, c_char};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// C-ABI log role tag matching `ACCORD_IOS_LOG_ROLE_ALL` in `include/accord_ios_agent.h`.
pub const ACCORD_IOS_LOG_ROLE_ALL: u8 = 0;
/// C-ABI log role tag matching `ACCORD_IOS_LOG_ROLE_AGENT` in `include/accord_ios_agent.h`.
pub const ACCORD_IOS_LOG_ROLE_AGENT: u8 = 1;
/// C-ABI log role tag matching `ACCORD_IOS_LOG_ROLE_STAGE` in `include/accord_ios_agent.h`.
pub const ACCORD_IOS_LOG_ROLE_STAGE: u8 = 2;
/// C-ABI log role tag matching `ACCORD_IOS_LOG_ROLE_EXPERT` in `include/accord_ios_agent.h`.
pub const ACCORD_IOS_LOG_ROLE_EXPERT: u8 = 3;

const MAX_PRE_START_BUFFERED_LOGS: usize = 512;

/// Event-driven snapshot updated from Swift via `accord_ios_agent_set_device_telemetry`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct IosDeviceTelemetry {
    pub(crate) thermal_state: Option<String>,
    pub(crate) battery_pct: Option<u8>,
    pub(crate) charging: Option<bool>,
    pub(crate) metal_working_set_bytes: Option<u64>,
}

struct LogHub {
    standalone_ring: AgentLogRing,
    active_rpc: Option<AgentRpcState>,
    pre_start_backlog: VecDeque<(AgentLogRole, String, String)>,
}

impl LogHub {
    fn new() -> Self {
        Self {
            standalone_ring: AgentLogRing::new(),
            active_rpc: None,
            pre_start_backlog: VecDeque::new(),
        }
    }
}

static LOG_HUB: OnceLock<Mutex<LogHub>> = OnceLock::new();
static DEVICE_TELEMETRY: OnceLock<Mutex<IosDeviceTelemetry>> = OnceLock::new();
static LAST_PERF_SUMMARY: OnceLock<Mutex<Option<PerfSummary>>> = OnceLock::new();

// Ensure staticlib archives always retain both telemetry/log C-ABI entrypoints.
#[used]
static _KEEP_ACCORD_IOS_AGENT_PUSH_LOG: unsafe extern "C" fn(
    u8,
    *const c_char,
    *const c_char,
) = accord_ios_agent_push_log;
#[used]
static _KEEP_ACCORD_IOS_AGENT_SET_DEVICE_TELEMETRY: unsafe extern "C" fn(
    *const c_char,
    i32,
    i32,
    u64,
) = accord_ios_agent_set_device_telemetry;

fn log_hub() -> &'static Mutex<LogHub> {
    LOG_HUB.get_or_init(|| Mutex::new(LogHub::new()))
}

/// Map C-ABI `role: u8` (`0=all/agent, 1=agent, 2=stage, 3=expert`) onto `AgentLogRole`.
pub(crate) fn map_log_role(role: u8) -> AgentLogRole {
    match role {
        ACCORD_IOS_LOG_ROLE_STAGE => AgentLogRole::Stage,
        ACCORD_IOS_LOG_ROLE_EXPERT => AgentLogRole::Expert,
        ACCORD_IOS_LOG_ROLE_ALL | ACCORD_IOS_LOG_ROLE_AGENT | _ => AgentLogRole::Agent,
    }
}

fn default_source_for_role(role: AgentLogRole) -> &'static str {
    match role {
        AgentLogRole::Stage => "stage",
        AgentLogRole::Expert => "expert",
        AgentLogRole::All | AgentLogRole::Agent => "agent",
    }
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Attach a running `ManagedAgentServer`'s `AgentRpcState` and replay buffered pre-start logs.
pub(crate) fn attach_active_rpc_state(state: AgentRpcState) {
    let mut hub = log_hub().lock().unwrap_or_else(|e| e.into_inner());
    while let Some((role, source, line)) = hub.pre_start_backlog.pop_front() {
        let _ = state.push_worker_line(role, &source, &line);
    }
    if let Some(perf) = cached_perf_summary() {
        state.set_perf_summary(perf);
    }
    hub.active_rpc = Some(state);
}

/// Detach the active `ManagedAgentServer`'s `AgentRpcState` on agent stop.
pub(crate) fn detach_active_rpc_state() {
    let mut hub = log_hub().lock().unwrap_or_else(|e| e.into_inner());
    hub.active_rpc = None;
}

/// Return a cheap `Arc`-backed clone of the active (or standalone) `AgentLogRing`.
pub(crate) fn shared_log_ring() -> AgentLogRing {
    let hub = log_hub().lock().unwrap_or_else(|e| e.into_inner());
    match &hub.active_rpc {
        Some(rpc) => rpc.log_ring().clone(),
        None => hub.standalone_ring.clone(),
    }
}

/// Read the latest event-driven Swift device telemetry snapshot.
pub(crate) fn snapshot_device_telemetry() -> IosDeviceTelemetry {
    let lock = DEVICE_TELEMETRY.get_or_init(|| Mutex::new(IosDeviceTelemetry::default()));
    lock.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

fn cached_perf_summary() -> Option<PerfSummary> {
    let lock = LAST_PERF_SUMMARY.get_or_init(|| Mutex::new(None));
    lock.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Push a log line into the bounded `AgentLogRing` (and active `ManagedAgentServer` if running)
/// and opportunistically update `last_perf_summary` from `--selftest-perf` lines.
pub(crate) fn push_internal_log(role: AgentLogRole, source: &str, text: &str) {
    let trimmed = text.trim_end_matches(['\r', '\n']);
    if trimmed.trim().is_empty() {
        return;
    }
    let eff_source = if source.trim().is_empty() {
        default_source_for_role(role)
    } else {
        source.trim()
    };
    let ts_ms = now_unix_ms();
    let perf = parse_perf_summary(trimmed, Some(ts_ms));
    if let Some(ref p) = perf {
        let lock = LAST_PERF_SUMMARY.get_or_init(|| Mutex::new(None));
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = Some(p.clone());
    }

    let mut hub = log_hub().lock().unwrap_or_else(|e| e.into_inner());
    let _ = hub.standalone_ring.push(role, eff_source, ts_ms, trimmed);
    if let Some(ref rpc) = hub.active_rpc {
        let _ = rpc.push_worker_line(role, eff_source, trimmed);
        if let Some(p) = perf {
            rpc.set_perf_summary(p);
        }
    } else {
        if hub.pre_start_backlog.len() >= MAX_PRE_START_BUFFERED_LOGS {
            hub.pre_start_backlog.pop_front();
        }
        hub.pre_start_backlog
            .push_back((role, eff_source.to_owned(), trimmed.to_owned()));
    }
}

/// Handle `AgentControlReq::GetLogs(req)` against `ring`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn handle_get_logs(ring: &AgentLogRing, req: &AgentLogsReq) -> AgentLogsRsp {
    ring.query(req)
}

/// Collect an on-demand iOS/iPadOS `AgentTelemetryRsp` with zero background timers and zero
/// private Apple API calls.
pub(crate) fn collect_ios_telemetry(_req: &AgentTelemetryReq) -> AgentTelemetryRsp {
    let ring = shared_log_ring();
    let mem_diag = query_memory_diag().ok();
    let mem_total_bytes = mem_diag.as_ref().map(|d| d.physical_bytes);
    let mem_avail_bytes = mem_diag.as_ref().map(|d| d.proc_available_bytes);
    let worker_rss_bytes = query_phys_footprint_bytes();
    let dev = snapshot_device_telemetry();
    let last_perf_summary = find_latest_perf_summary(&ring);

    AgentTelemetryRsp {
        os: "ios".to_owned(),
        cpu_freq_mhz: None,
        gpu_freq_mhz: None,
        gpu_temp_c: None,
        gpu_power_w: None,
        gpu_util_pct: None,
        thermal_state: dev.thermal_state,
        battery_pct: dev.battery_pct,
        battery_temp_c: None,
        charging: dev.charging,
        mem_avail_bytes,
        mem_total_bytes,
        swap_used_bytes: None,
        worker_rss_bytes,
        metal_working_set_bytes: dev.metal_working_set_bytes,
        last_perf_summary,
        ring_samples: None,
    }
}

fn find_latest_perf_summary(ring: &AgentLogRing) -> Option<PerfSummary> {
    let recent = ring.query(&AgentLogsReq {
        role: AgentLogRole::All,
        tail_lines: MAX_AGENT_LOG_TAIL_LINES,
        since_seq: None,
    });
    for line in recent.lines.iter().rev() {
        if let Some(perf) = parse_perf_summary(&line.text, Some(line.ts_ms)) {
            return Some(perf);
        }
    }
    cached_perf_summary()
}

/// Best-effort parser for `--selftest-perf` worker output lines such as:
/// `[SELFTEST-PERF] decode-1T-k4 T=1 P=4 uniqE=4 it=32 | total=412.5/450.0 us | ... | eff_bw=42.50 GB/s`
pub(crate) fn parse_perf_summary(line: &str, ts_ms: Option<u64>) -> Option<PerfSummary> {
    let lower = line.to_ascii_lowercase();
    let tag_pos = lower.find("[selftest-perf]").or_else(|| {
        if lower.contains("selftest-perf")
            && (lower.contains("eff_bw=") || lower.contains("total=") || lower.contains("median_us="))
        {
            lower.find("selftest-perf")
        } else {
            None
        }
    })?;

    let eff_bw_gbs = extract_f32_after(&lower, "eff_bw=");
    let median_us = extract_f32_after(&lower, "total=")
        .or_else(|| extract_f32_after(&lower, "median_us="))
        .or_else(|| extract_f32_after(&lower, "med="));
    if eff_bw_gbs.is_none() && median_us.is_none() {
        return None;
    }

    let label = extract_perf_label(line, tag_pos);
    Some(PerfSummary {
        label,
        eff_bw_gbs,
        median_us,
        ts_ms,
    })
}

fn extract_perf_label(line: &str, tag_pos: usize) -> String {
    let after = &line[tag_pos..];
    let rest = if let Some(close) = after.find(']') {
        after[close + 1..].trim_start()
    } else if after.len() > "selftest-perf".len() {
        after["selftest-perf".len()..].trim_start_matches([':', ' ', '\t'])
    } else {
        ""
    };
    if let Some(tok) = rest.split_whitespace().next() {
        let cleaned = tok.trim_matches(|c: char| c == ':' || c == ',' || c == '|');
        if !cleaned.is_empty() && !cleaned.contains('=') && cleaned != "|" {
            return cleaned.to_owned();
        }
    }
    "selftest-perf".to_owned()
}

fn extract_f32_after(haystack: &str, key: &str) -> Option<f32> {
    let idx = haystack.find(key)?;
    let tail = haystack[idx + key.len()..].trim_start();
    let end = tail
        .bytes()
        .take_while(|b| b.is_ascii_digit() || *b == b'.' || *b == b'+' || *b == b'-')
        .count();
    if end == 0 {
        return None;
    }
    let val: f32 = tail[..end].parse().ok()?;
    (val.is_finite() && val >= 0.0).then_some(val)
}

/// Push a captured worker/agent stderr or diagnostic line into the bounded `AgentLogRing`.
///
/// `role` mapping: `0 = all/agent`, `1 = agent`, `2 = stage`, `3 = expert`.
///
/// # Safety
/// `source_utf8` and `line_utf8` may be null. When non-null, each must point to a valid
/// NUL-terminated C string readable for the duration of this call.
// SAFETY: Exported C-ABI symbol matching `include/accord_ios_agent.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn accord_ios_agent_push_log(
    role: u8,
    source_utf8: *const c_char,
    line_utf8: *const c_char,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if line_utf8.is_null() {
            return;
        }
        // SAFETY: `line_utf8` was verified non-null and caller guarantees NUL-terminated C string.
        let line = unsafe { CStr::from_ptr(line_utf8) }.to_string_lossy();
        let mapped_role = map_log_role(role);
        let source = if source_utf8.is_null() {
            default_source_for_role(mapped_role).to_owned()
        } else {
            // SAFETY: `source_utf8` was verified non-null and caller guarantees NUL-terminated C string.
            unsafe { CStr::from_ptr(source_utf8) }
                .to_string_lossy()
                .into_owned()
        };
        push_internal_log(mapped_role, &source, &line);
    }));
}

/// Update the event-driven iOS device telemetry snapshot cached for on-demand `GetTelemetry` RPCs.
///
/// Pass `battery_pct < 0` or `charging < 0` when unavailable (`None`), and
/// `metal_working_set_bytes == 0` when unknown (`None`).
///
/// # Safety
/// `thermal_state_utf8` may be null. When non-null, it must point to a valid NUL-terminated
/// C string readable for the duration of this call.
// SAFETY: Exported C-ABI symbol matching `include/accord_ios_agent.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn accord_ios_agent_set_device_telemetry(
    thermal_state_utf8: *const c_char,
    battery_pct: i32,
    charging: i32,
    metal_working_set_bytes: u64,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let thermal_state = if thermal_state_utf8.is_null() {
            None
        } else {
            // SAFETY: `thermal_state_utf8` was verified non-null and caller guarantees NUL-terminated C string.
            let raw = unsafe { CStr::from_ptr(thermal_state_utf8) }.to_string_lossy();
            let trimmed = raw.trim().to_ascii_lowercase();
            (!trimmed.is_empty()).then_some(trimmed)
        };
        let battery_pct = if battery_pct < 0 {
            None
        } else {
            Some(battery_pct.min(100) as u8)
        };
        let charging = if charging < 0 {
            None
        } else {
            Some(charging != 0)
        };
        let metal_working_set_bytes = (metal_working_set_bytes > 0).then_some(metal_working_set_bytes);

        let lock = DEVICE_TELEMETRY.get_or_init(|| Mutex::new(IosDeviceTelemetry::default()));
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = IosDeviceTelemetry {
            thermal_state,
            battery_pct,
            charging,
            metal_working_set_bytes,
        };
    }));
}

#[cfg(test)]
pub(crate) fn reset_telemetry_and_logs_for_test() {
    let mut hub = log_hub().lock().unwrap_or_else(|e| e.into_inner());
    *hub = LogHub::new();
    drop(hub);
    let dev_lock = DEVICE_TELEMETRY.get_or_init(|| Mutex::new(IosDeviceTelemetry::default()));
    *dev_lock.lock().unwrap_or_else(|e| e.into_inner()) = IosDeviceTelemetry::default();
    let perf_lock = LAST_PERF_SUMMARY.get_or_init(|| Mutex::new(None));
    *perf_lock.lock().unwrap_or_else(|e| e.into_inner()) = None;
}
