//! Platform dispatch and optional short-timeout `nvidia-smi` probe for `collect_local_telemetry`.
//!
//! Role: routes on-demand OS telemetry collection to Windows (`telemetry_win`), Linux/Android
//! (`telemetry_unix`), macOS (public probes), or generic fallback, and provides the bounded
//! 1-second `nvidia-smi` GPU telemetry helper shared by Windows and Linux.
//! Inputs: `AgentTelemetryReq`, deduplicated positive `worker_pids`, and mutable `AgentTelemetryRsp`.
//! Outputs: populated optional fields on `AgentTelemetryRsp` without ever failing the caller.
//! Invariants: strictly on-demand with zero background timers; returns `None` immediately on
//! missing tools or timeouts.

use accord_wire::{AgentTelemetryReq, AgentTelemetryRsp};
#[cfg(any(target_os = "windows", target_os = "linux"))]
use super::telemetry::{GpuSnapshot, parse_nvidia_smi_telemetry_csv};
#[cfg(any(target_os = "windows", target_os = "linux"))]
use std::io::Read;
#[cfg(any(target_os = "windows", target_os = "linux"))]
use std::process::{Command, Stdio};
#[cfg(any(target_os = "windows", target_os = "linux"))]
use std::time::{Duration, Instant};

#[cfg(any(target_os = "windows", target_os = "linux"))]
pub(super) const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(1);

#[cfg(target_os = "windows")]
pub(super) fn collect_os_telemetry(
    req: &AgentTelemetryReq,
    worker_pids: &[u32],
    rsp: &mut AgentTelemetryRsp,
) {
    rsp.os = "windows".to_string();
    if let Some((total, avail, swap_used)) = super::telemetry_win::query_memory() {
        rsp.mem_total_bytes = Some(total);
        rsp.mem_avail_bytes = Some(avail);
        rsp.swap_used_bytes = swap_used;
    }
    rsp.worker_rss_bytes = super::telemetry_win::query_worker_rss_bytes(worker_pids);
    if req.include_clocks {
        rsp.cpu_freq_mhz = super::telemetry_win::query_cpu_cluster_freqs();
        if let Some(gpu) = query_nvidia_smi_telemetry(NVIDIA_SMI_TIMEOUT) {
            rsp.gpu_freq_mhz = gpu.freq_mhz;
            rsp.gpu_temp_c = gpu.temp_c;
            rsp.gpu_power_w = gpu.power_w;
            rsp.gpu_util_pct = gpu.util_pct;
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
pub(super) fn collect_os_telemetry(
    req: &AgentTelemetryReq,
    worker_pids: &[u32],
    rsp: &mut AgentTelemetryRsp,
) {
    rsp.os = if cfg!(target_os = "android") {
        "android".to_string()
    } else {
        "linux".to_string()
    };
    super::telemetry_unix::fill_telemetry(req, worker_pids, rsp);
}

#[cfg(target_os = "macos")]
pub(super) fn collect_os_telemetry(
    _req: &AgentTelemetryReq,
    worker_pids: &[u32],
    rsp: &mut AgentTelemetryRsp,
) {
    rsp.os = "macos".to_string();
    if let Ok((total, avail)) = accord_probe::probe_system_memory() {
        rsp.mem_total_bytes = Some(total);
        rsp.mem_avail_bytes = Some(avail);
    }
    rsp.worker_rss_bytes = query_macos_worker_rss_bytes(worker_pids);
}

#[cfg(not(any(
    target_os = "windows",
    target_os = "linux",
    target_os = "android",
    target_os = "macos"
)))]
pub(super) fn collect_os_telemetry(
    _req: &AgentTelemetryReq,
    _worker_pids: &[u32],
    rsp: &mut AgentTelemetryRsp,
) {
    rsp.os = std::env::consts::OS.to_string();
    if let Ok((total, avail)) = accord_probe::probe_system_memory() {
        rsp.mem_total_bytes = Some(total);
        rsp.mem_avail_bytes = Some(avail);
    }
}

/// Best-effort bounded-timeout `nvidia-smi` telemetry query returning `None` on absence or timeout.
#[cfg(any(target_os = "windows", target_os = "linux"))]
pub(super) fn query_nvidia_smi_telemetry(timeout: Duration) -> Option<GpuSnapshot> {
    let mut cmd = Command::new("nvidia-smi");
    cmd.args([
        "--query-gpu=clocks.gr,temperature.gpu,power.draw,utilization.gpu",
        "--format=csv,noheader,nounits",
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null());
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }

    let mut child = cmd.spawn().ok()?;
    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    };
    if !status.success() {
        return None;
    }
    let mut stdout = child.stdout.take()?;
    let mut buf = Vec::with_capacity(256);
    let _ = stdout.by_ref().take(4_096).read_to_end(&mut buf);
    let text = String::from_utf8_lossy(&buf);
    parse_nvidia_smi_telemetry_csv(&text)
}

#[cfg(target_os = "macos")]
fn query_macos_worker_rss_bytes(pids: &[u32]) -> Option<u64> {
    use std::process::{Command, Stdio};

    let mut total = 0u64;
    let mut saw_any = false;
    for &pid in pids {
        let out = Command::new("ps")
            .args(["-o", "rss=", "-p", &pid.to_string()])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !out.status.success() {
            continue;
        }
        if let Ok(kib) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
            total = total.saturating_add(kib.saturating_mul(1024));
            saw_any = true;
        }
    }
    saw_any.then_some(total)
}
