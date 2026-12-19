//! Multi-vendor OS GPU discovery, canonical unit ID assignment, and platform probe adapters.
//!
//! - **Inputs**: Host RAM totals/free bytes, `nvidia-smi` CSV output, DXGI adapter observations,
//!   and OS-native discovery APIs (Windows DXGI, Linux DRM sysfs, macOS `sysctl`).
//! - **Outputs**: Normalized `Vec<GpuDeviceReport>` with canonical IDs (`gpu1`, `igpu`, `metal`),
//!   re-exporting vendor/gen/bandwidth classification from `classify` and DRM parsing from `linux_drm`.
//! - **Invariants**: Never fabricates fake GPUs when none exist; preserves discrete-before-UMA
//!   Vulkan index alignment and zero external crate dependencies.

mod classify;
mod linux_drm;

pub use classify::{classify_gpu_gen, classify_nvidia_compute_cap, estimate_gpu_bw_bps};
pub use linux_drm::parse_linux_drm_device_dir;

#[cfg(target_os = "linux")]
use linux_drm::merge_linux_drm;

#[cfg(windows)]
use crate::dxgi_win::enumerate_dxgi_adapters;
use crate::dxgi_win::{DxgiAdapterObservation, resolve_dxgi_memory};
use crate::types::{GpuDeviceReport, GpuGenId, GpuVendor};
#[cfg(not(target_os = "ios"))]
use std::process::Command;

pub(super) const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

/// Probe all real hardware GPUs/APUs visible to the OS (NEVER fabricates a fake iGPU when none exist).
pub fn probe_os_gpus(_host_ram_total: u64, host_ram_free: u64) -> Vec<GpuDeviceReport> {
    #[cfg(not(target_os = "ios"))]
    let mut gpus = probe_nvidia_smi();
    #[cfg(target_os = "ios")]
    let mut gpus = Vec::new();

    #[cfg(windows)]
    {
        merge_windows_dxgi(&mut gpus, host_ram_free);
    }

    #[cfg(target_os = "linux")]
    {
        merge_linux_drm(&mut gpus, host_ram_free);
    }

    #[cfg(target_os = "macos")]
    {
        if gpus.is_empty() {
            if let Some(apple_gpu) = probe_macos_metal_gpu(_host_ram_total, host_ram_free) {
                gpus.push(apple_gpu);
            }
        }
    }

    #[cfg(target_os = "ios")]
    {
        let brand = crate::cpu::probe_cpu_info().raw_brand;
        if let Some(apple_gpu) = build_ios_metal_gpu_report(_host_ram_total, host_ram_free, &brand)
        {
            gpus.push(apple_gpu);
        }
    }

    #[cfg(not(any(windows, target_os = "linux", target_os = "macos", target_os = "ios")))]
    let _ = host_ram_free;

    assign_canonical_unit_ids(&mut gpus);
    gpus
}

/// Assign canonical `id` (`gpu1`, `gpu2`, ... for discrete; `igpu`/`metal` for UMA when standalone).
pub fn assign_canonical_unit_ids(gpus: &mut [GpuDeviceReport]) {
    let any_discrete = gpus.iter().any(|g| !g.is_unified_memory);
    let mut discrete_idx = 0usize;
    let mut uma_idx = 0usize;
    for g in gpus.iter_mut() {
        if !g.is_unified_memory {
            discrete_idx += 1;
            g.id = format!("gpu{discrete_idx}");
        } else if !any_discrete && uma_idx == 0 {
            uma_idx += 1;
            g.id = if g.vendor == GpuVendor::Apple {
                "metal".to_string()
            } else {
                "igpu".to_string()
            };
        } else {
            uma_idx += 1;
            if uma_idx == 1 {
                g.id = if g.vendor == GpuVendor::Apple {
                    "metal".to_string()
                } else {
                    "igpu".to_string()
                };
            } else {
                g.id = format!("igpu{uma_idx}");
            }
        }
    }
}

/// Parse `nvidia-smi --query-gpu=uuid,pci.bus_id,name,memory.total,memory.free[,compute_cap]`.
pub fn parse_nvidia_smi_csv(text: &str) -> Vec<GpuDeviceReport> {
    let mut gpus = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() < 5 {
            continue;
        }
        let Ok(total_mib) = cols[3].parse::<u64>() else {
            continue;
        };
        let Ok(free_mib) = cols[4].parse::<u64>() else {
            continue;
        };
        let Some(vram_total_bytes) = total_mib.checked_mul(MIB) else {
            continue;
        };
        let Some(vram_free_bytes) = free_mib.checked_mul(MIB) else {
            continue;
        };
        let name = cols[2].to_string();
        let gen_id = cols
            .get(5)
            .filter(|s| !s.is_empty())
            .map(|cc| classify_nvidia_compute_cap(cc))
            .unwrap_or_else(|| classify_gpu_gen(GpuVendor::Nvidia, &name, None));
        let est_bw_bps = estimate_gpu_bw_bps(GpuVendor::Nvidia, &gen_id, &name, false);
        gpus.push(GpuDeviceReport {
            id: format!("gpu{}", idx + 1),
            uuid: cols[0].to_string(),
            pci_bus_id: cols[1].to_string(),
            name,
            vram_total_bytes,
            vram_free_bytes: vram_free_bytes.min(vram_total_bytes),
            adapter_id: format!("cuda:{idx}"),
            backend: "cuda".to_string(),
            device_index: idx,
            vendor: GpuVendor::Nvidia,
            gen_id,
            is_unified_memory: false,
            est_bw_bps,
            has_dp4: true,
            subgroup_size: 32,
        });
    }
    gpus
}

#[cfg(not(target_os = "ios"))]
fn probe_nvidia_smi() -> Vec<GpuDeviceReport> {
    let with_cc = Command::new("nvidia-smi")
        .args([
            "--query-gpu=uuid,pci.bus_id,name,memory.total,memory.free,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output();
    match with_cc {
        Ok(out) if out.status.success() => {
            let parsed = parse_nvidia_smi_csv(&String::from_utf8_lossy(&out.stdout));
            if !parsed.is_empty() {
                return parsed;
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        _ => {}
    }
    let fallback = Command::new("nvidia-smi")
        .args([
            "--query-gpu=uuid,pci.bus_id,name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output();
    match fallback {
        Ok(out) if out.status.success() => parse_nvidia_smi_csv(&String::from_utf8_lossy(&out.stdout)),
        _ => Vec::new(),
    }
}

/// Build fallback `GpuDeviceReport` entries from DXGI adapter observations, sorting discrete
/// GPUs before integrated GPUs to align `vulkan:{idx}` indices with Vulkan physical-device order.
pub fn build_windows_dxgi_gpu_reports(
    adapters: &[DxgiAdapterObservation],
    has_nvidia_smi: bool,
    host_ram_free: u64,
) -> Vec<GpuDeviceReport> {
    let mut resolved_list: Vec<(&DxgiAdapterObservation, crate::dxgi_win::DxgiResolvedMemory)> =
        adapters
            .iter()
            .filter_map(|obs| {
                let res = resolve_dxgi_memory(obs, host_ram_free);
                (res.total_bytes > 0).then_some((obs, res))
            })
            .collect();
    // Keep discrete GPUs ahead of integrated GPUs (matching `vulkan::Vk::new` ordering).
    resolved_list.sort_by_key(|(_, res)| u8::from(res.is_unified_memory));

    let mut out = Vec::new();
    for (vk_idx, (obs, resolved)) in resolved_list.into_iter().enumerate() {
        if resolved.vendor == GpuVendor::Nvidia && has_nvidia_smi {
            continue;
        }
        let gen_id = classify_gpu_gen(resolved.vendor, &obs.name, Some(obs.device_id));
        let est_bw_bps = estimate_gpu_bw_bps(
            resolved.vendor,
            &gen_id,
            &obs.name,
            resolved.is_unified_memory,
        );
        let luid_tag = format!("dxgi:{:08x}-{:08x}", obs.luid_high as u32, obs.luid_low);
        let has_dp4 = !matches!(gen_id, GpuGenId::AmdVegaGcn);
        let subgroup_size = if matches!(gen_id, GpuGenId::AmdVegaGcn) {
            64
        } else {
            32
        };
        out.push(GpuDeviceReport {
            id: String::new(),
            uuid: luid_tag,
            pci_bus_id: String::new(),
            name: obs.name.clone(),
            vram_total_bytes: resolved.total_bytes,
            vram_free_bytes: resolved.free_bytes,
            adapter_id: format!("vulkan:{vk_idx}"),
            backend: "vulkan".to_string(),
            device_index: vk_idx,
            vendor: resolved.vendor,
            gen_id,
            is_unified_memory: resolved.is_unified_memory,
            est_bw_bps,
            has_dp4,
            subgroup_size,
        });
    }
    out
}

#[cfg(windows)]
fn merge_windows_dxgi(gpus: &mut Vec<GpuDeviceReport>, host_ram_free: u64) {
    let has_nvidia_smi = gpus.iter().any(|g| g.vendor == GpuVendor::Nvidia);
    let adapters = enumerate_dxgi_adapters();
    gpus.extend(build_windows_dxgi_gpu_reports(
        &adapters,
        has_nvidia_smi,
        host_ram_free,
    ));
}

/// Build an Apple Metal UMA GPU report for iOS/iPadOS using Jetsam-clamped unified memory.
///
/// Returns `None` when `host_ram_total == 0`. Used by `probe_os_gpus` on `target_os = "ios"` so
/// pairing (`accord link open`) sees a real Metal compute unit before engine raw probes merge.
pub fn build_ios_metal_gpu_report(
    host_ram_total: u64,
    host_ram_free: u64,
    raw_brand: &str,
) -> Option<GpuDeviceReport> {
    if host_ram_total == 0 {
        return None;
    }
    let total_bytes =
        crate::os_mem_disk::clamp_ios_available_memory(host_ram_total, host_ram_total);
    let free_bytes = host_ram_free.min(total_bytes);
    let trimmed = raw_brand.trim();
    let name = if trimmed.is_empty() {
        "Apple Mobile Metal GPU".to_string()
    } else {
        trimmed.to_string()
    };
    let est_bw_bps = estimate_gpu_bw_bps(GpuVendor::Apple, &GpuGenId::AppleMetal, &name, true);
    Some(GpuDeviceReport {
        id: "metal".to_string(),
        uuid: "metal:0".to_string(),
        pci_bus_id: String::new(),
        name,
        vram_total_bytes: total_bytes,
        vram_free_bytes: free_bytes,
        adapter_id: "metal:0".to_string(),
        backend: "metal".to_string(),
        device_index: 0,
        vendor: GpuVendor::Apple,
        gen_id: GpuGenId::AppleMetal,
        is_unified_memory: true,
        est_bw_bps,
        has_dp4: true,
        subgroup_size: 32,
    })
}

/// Resolve macOS Apple Silicon unified GPU budget from `(hw_memsize, wired_limit_mb)`.
///
/// Per macOS IOGPU semantics: `wired_limit_mb == 0` means "OS default heuristic"
/// (`2/3` of `hw.memsize` when `<= 32 GiB`, `3/4` when `> 32 GiB`), NOT 0 bytes!
pub fn resolve_macos_wired_limit_bytes(hw_memsize: u64, wired_limit_mb: u64) -> u64 {
    if wired_limit_mb > 0 {
        wired_limit_mb.saturating_mul(MIB).min(hw_memsize)
    } else if hw_memsize <= 32 * GIB {
        (hw_memsize / 3).saturating_mul(2)
    } else {
        (hw_memsize / 4).saturating_mul(3)
    }
}

#[cfg(target_os = "macos")]
fn probe_macos_metal_gpu(host_ram_total: u64, host_ram_free: u64) -> Option<GpuDeviceReport> {
    if host_ram_total == 0 {
        return None;
    }
    let wired_mb = Command::new("sysctl")
        .args(["-n", "iogpu.wired_limit_mb"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse::<u64>().ok())
        .unwrap_or(0);
    let brand = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "Apple Silicon GPU".to_string());

    let total_bytes = resolve_macos_wired_limit_bytes(host_ram_total, wired_mb);
    let free_bytes = host_ram_free.min(total_bytes);
    let est_bw_bps = estimate_gpu_bw_bps(GpuVendor::Apple, &GpuGenId::AppleMetal, &brand, true);

    Some(GpuDeviceReport {
        id: "metal".to_string(),
        uuid: "metal:0".to_string(),
        pci_bus_id: String::new(),
        name: brand,
        vram_total_bytes: total_bytes,
        vram_free_bytes: free_bytes,
        adapter_id: "metal:0".to_string(),
        backend: "metal".to_string(),
        device_index: 0,
        vendor: GpuVendor::Apple,
        gen_id: GpuGenId::AppleMetal,
        is_unified_memory: true,
        est_bw_bps,
        has_dp4: true,
        subgroup_size: 32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_dxgi(
        adapter_index: usize,
        name: &str,
        vendor_id: u32,
        device_id: u32,
        ded_vram: u64,
        shared_ram: u64,
        is_uma: bool,
        luid_low: u32,
    ) -> DxgiAdapterObservation {
        DxgiAdapterObservation {
            adapter_index,
            name: name.to_string(),
            vendor_id,
            device_id,
            luid_low,
            luid_high: 0,
            flags: 0,
            dedicated_video_memory: ded_vram,
            shared_system_memory: shared_ram,
            local_budget: Some(if is_uma { shared_ram } else { ded_vram }),
            local_usage: Some(0),
            non_local_budget: Some(if is_uma { 0 } else { shared_ram }),
        }
    }

    #[test]
    fn dxgi_fallback_orders_discrete_gpus_before_integrated_vulkan_indices() {
        let gib = 1024_u64 * 1024 * 1024;
        // DXGI returns integrated GPU first, then two discrete GPUs (NVIDIA + AMD).
        let adapters = vec![
            mk_dxgi(0, "Intel(R) UHD Graphics 770", 0x8086, 0x4680, 128 * 1024 * 1024, 32 * gib, true, 1),
            mk_dxgi(1, "NVIDIA GeForce RTX 4070", 0x10DE, 0x2786, 12 * gib, 32 * gib, false, 2),
            mk_dxgi(2, "AMD Radeon RX 7800 XT", 0x1002, 0x747E, 16 * gib, 32 * gib, false, 3),
        ];

        // When nvidia-smi already reported NVIDIA (slot 0), AMD stays at vulkan:1 and Intel iGPU at vulkan:2.
        let with_nv = build_windows_dxgi_gpu_reports(&adapters, true, 48 * gib);
        assert_eq!(with_nv.len(), 2);
        assert_eq!(with_nv[0].vendor, GpuVendor::Amd);
        assert_eq!(with_nv[0].adapter_id, "vulkan:1");
        assert_eq!(with_nv[0].device_index, 1);
        assert!(!with_nv[0].is_unified_memory);
        assert_eq!(with_nv[1].vendor, GpuVendor::Intel);
        assert_eq!(with_nv[1].adapter_id, "vulkan:2");
        assert_eq!(with_nv[1].device_index, 2);
        assert!(with_nv[1].is_unified_memory);

        // Without nvidia-smi, all three appear in discrete-before-integrated order (0, 1, 2).
        let without_nv = build_windows_dxgi_gpu_reports(&adapters, false, 48 * gib);
        assert_eq!(without_nv.len(), 3);
        assert_eq!(without_nv[0].adapter_id, "vulkan:0");
        assert_eq!(without_nv[0].vendor, GpuVendor::Nvidia);
        assert_eq!(without_nv[1].adapter_id, "vulkan:1");
        assert_eq!(without_nv[1].vendor, GpuVendor::Amd);
        assert_eq!(without_nv[2].adapter_id, "vulkan:2");
        assert_eq!(without_nv[2].vendor, GpuVendor::Intel);
    }
}
