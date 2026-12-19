//! Linux and Android non-root `/proc` and `/sys` telemetry readers.
//!
//! Role: reads `/proc/meminfo`, `/proc/<pid>/status` (`VmRSS`), `cpufreq` sysfs clusters,
//! `/sys/class/power_supply/*`, and `/sys/class/thermal` / `hwmon` sensors on demand.
//! Inputs: `AgentTelemetryReq`, deduplicated positive `worker_pids`, and mutable `AgentTelemetryRsp`.
//! Outputs: populated optional telemetry fields, skipping missing or SELinux-denied paths cleanly.
//! Invariants: zero background timers, zero root requirements, and never errors on `EACCES`/`ENOENT`.

use super::telemetry::{
    classify_thermal_state_c, group_cpu_cluster_freqs, parse_linux_battery_charging,
    parse_linux_battery_temp_c, parse_linux_meminfo_telemetry, parse_proc_status_vm_rss_bytes,
};
use accord_wire::{AgentTelemetryReq, AgentTelemetryRsp, CpuClusterFreq};
use std::fs;
use std::path::Path;

pub(super) fn fill_telemetry(
    req: &AgentTelemetryReq,
    worker_pids: &[u32],
    rsp: &mut AgentTelemetryRsp,
) {
    if let Ok(raw) = fs::read_to_string("/proc/meminfo") {
        let mem = parse_linux_meminfo_telemetry(&raw);
        rsp.mem_total_bytes = mem.mem_total_bytes;
        rsp.mem_avail_bytes = mem.mem_avail_bytes;
        rsp.swap_used_bytes = mem.swap_used_bytes;
    }
    rsp.worker_rss_bytes = query_worker_rss_bytes(worker_pids);
    fill_battery(rsp);
    fill_thermal(rsp);

    if req.include_clocks {
        rsp.cpu_freq_mhz = query_cpu_cluster_freqs();
        #[cfg(target_os = "linux")]
        if let Some(gpu) =
            super::telemetry_os::query_nvidia_smi_telemetry(super::telemetry_os::NVIDIA_SMI_TIMEOUT)
        {
            rsp.gpu_freq_mhz = gpu.freq_mhz;
            if gpu.temp_c.is_some() {
                rsp.gpu_temp_c = gpu.temp_c;
            }
            rsp.gpu_power_w = gpu.power_w;
            rsp.gpu_util_pct = gpu.util_pct;
        }
    }
}

fn query_worker_rss_bytes(pids: &[u32]) -> Option<u64> {
    let mut total = 0u64;
    let mut saw_any = false;
    for &pid in pids {
        let path = format!("/proc/{pid}/status");
        if let Ok(raw) = fs::read_to_string(&path)
            && let Some(rss) = parse_proc_status_vm_rss_bytes(&raw)
        {
            total = total.saturating_add(rss);
            saw_any = true;
        }
    }
    saw_any.then_some(total)
}

fn query_cpu_cluster_freqs() -> Option<Vec<CpuClusterFreq>> {
    let entries = fs::read_dir("/sys/devices/system/cpu").ok()?;
    let mut samples = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        let Some(num) = name_str.strip_prefix("cpu") else {
            continue;
        };
        if num.is_empty() || !num.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let cpufreq = entry.path().join("cpufreq");
        let cur_khz = read_u64_file(&cpufreq.join("scaling_cur_freq"));
        let max_khz = read_u64_file(&cpufreq.join("cpuinfo_max_freq"))
            .or_else(|| read_u64_file(&cpufreq.join("scaling_max_freq")));
        let cur_mhz = cur_khz.map_or(0, |k| (k / 1_000).min(u64::from(u32::MAX)) as u32);
        let max_mhz = max_khz
            .map(|k| (k / 1_000).min(u64::from(u32::MAX)) as u32)
            .filter(|&m| m > 0);
        if cur_mhz > 0 || max_mhz.is_some() {
            samples.push((cur_mhz, max_mhz));
        }
    }
    group_cpu_cluster_freqs(&samples)
}

fn fill_battery(rsp: &mut AgentTelemetryRsp) {
    let root = Path::new("/sys/class/power_supply");
    for name in ["battery", "BAT0", "BAT1"] {
        if read_battery_dir(&root.join(name), rsp) {
            return;
        }
    }
    if let Ok(entries) = fs::read_dir(root) {
        for entry in entries.flatten() {
            let dir = entry.path();
            if let Ok(kind) = fs::read_to_string(dir.join("type"))
                && kind.trim().eq_ignore_ascii_case("battery")
                && read_battery_dir(&dir, rsp)
            {
                return;
            }
        }
    }
}

fn read_battery_dir(dir: &Path, rsp: &mut AgentTelemetryRsp) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let pct = read_u64_file(&dir.join("capacity")).map(|v| v.min(100) as u8);
    let temp_c = fs::read_to_string(dir.join("temp"))
        .ok()
        .and_then(|s| parse_linux_battery_temp_c(&s));
    let charging = fs::read_to_string(dir.join("status"))
        .ok()
        .and_then(|s| parse_linux_battery_charging(&s));
    if pct.is_none() && temp_c.is_none() && charging.is_none() {
        return false;
    }
    rsp.battery_pct = pct;
    rsp.battery_temp_c = temp_c;
    rsp.charging = charging;
    true
}

fn fill_thermal(rsp: &mut AgentTelemetryRsp) {
    let mut max_temp_c: Option<f32> = None;
    if let Ok(entries) = fs::read_dir("/sys/class/thermal") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("thermal_zone") {
                continue;
            }
            if let Some(t) = read_millideg_temp_c(&entry.path().join("temp")) {
                max_temp_c = Some(max_temp_c.map_or(t, |m| m.max(t)));
            }
        }
    }
    if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
        for entry in entries.flatten() {
            let dir = entry.path();
            let hwmon_name = fs::read_to_string(dir.join("name"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            let is_gpu = matches!(
                hwmon_name.as_str(),
                "amdgpu" | "nvidia" | "nouveau" | "i915" | "xe" | "panfrost" | "msm"
            );
            if let Ok(files) = fs::read_dir(&dir) {
                for f in files.flatten() {
                    let fname = f.file_name();
                    let fname = fname.to_string_lossy();
                    if fname.starts_with("temp")
                        && fname.ends_with("_input")
                        && let Some(t) = read_millideg_temp_c(&f.path())
                    {
                        max_temp_c = Some(max_temp_c.map_or(t, |m| m.max(t)));
                        if is_gpu && rsp.gpu_temp_c.is_none() {
                            rsp.gpu_temp_c = Some(t);
                        }
                    }
                }
            }
        }
    }
    if let Some(t) = max_temp_c {
        rsp.thermal_state = Some(classify_thermal_state_c(t).to_string());
    }
}

fn read_u64_file(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn read_millideg_temp_c(path: &Path) -> Option<f32> {
    let raw = fs::read_to_string(path).ok()?.trim().parse::<f32>().ok()?;
    if !raw.is_finite() || raw <= 0.0 {
        return None;
    }
    let c = if raw > 1_000.0 { raw / 1_000.0 } else { raw };
    ((1.0..=150.0).contains(&c)).then_some(c)
}
