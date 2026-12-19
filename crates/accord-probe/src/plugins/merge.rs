//! Multi-API raw probe merging and backend preference priority for `accord-probe`.
//!
//! Role: reconciles engine and external plugin `RawEngineProbe` device lists into a host's
//! `LocalProbeReport` without clobbering higher-priority compute backends or richer OS CPU metadata.
//! Inputs/Outputs: mutable `LocalProbeReport` and slice of `RawEngineProbe` observations.
//! Invariants: CPU pseudo-devices never enter `report.gpus`; higher-priority API views
//! (`cuda > metal > rocm/hip > vulkan > opencl > cpu`) win when multiple APIs report one GPU.

use crate::gpu::{assign_canonical_unit_ids, estimate_gpu_bw_bps};
use crate::types::{
    CpuGenId, GpuDeviceReport, GpuVendor, LocalProbeReport, RAW_PROBE_SCHEMA_VERSION,
    RawEngineProbe, RawProbeDevice,
};

/// Canonical compute backend preference order when multiple API views describe the same
/// physical GPU: `cuda > metal > rocm/hip > vulkan > opencl/hexagon > cpu > unknown`.
pub fn backend_priority(backend: &str) -> u8 {
    match backend.trim().to_ascii_lowercase().as_str() {
        "cuda" => 50,
        "metal" => 40,
        "rocm" | "hip" => 30,
        "vulkan" => 20,
        "opencl" | "hexagon" | "htp" => 15,
        "cpu" => 10,
        _ => 0,
    }
}

fn normalize_pci_bus_id(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("0000")
        && rest.len() >= 11
        && rest.as_bytes().get(4) == Some(&b':')
    {
        return rest;
    }
    trimmed
}

fn is_real_hw_uuid(uuid: &str) -> bool {
    let u = uuid.trim();
    !u.is_empty()
        && !u.starts_with("dxgi:")
        && !u.starts_with("drm:")
        && !u.starts_with("metal:")
}

/// Merge engine / external plugin raw probe observations into `report`.
///
/// Engine/plugin entries carry authoritative `(adapter_id, backend, device_index, gen_id,
/// est_bw_bps, has_dp4, subgroup_size)` and upgrade matching OS-discovered GPUs or append new ones.
/// When multiple API backends expose the same physical GPU (e.g. `cuda:0` and `vulkan:0` on an
/// NVIDIA host), higher-priority backends (`cuda > metal > rocm/hip > vulkan > opencl > cpu`) win.
pub fn merge_raw_probes(report: &mut LocalProbeReport, probes: &[RawEngineProbe]) {
    for raw in probes {
        if raw.schema_version != RAW_PROBE_SCHEMA_VERSION {
            continue;
        }
        if raw.os_page_bytes > 0 {
            report.os_page_bytes = raw.os_page_bytes;
        }
        if !raw.cpu.raw_brand.is_empty() || raw.cpu.logical_cores > 0 {
            match report.cpu.as_mut() {
                Some(existing) if !existing.raw_brand.is_empty() && raw.cpu.raw_brand.is_empty() => {
                    if existing.logical_cores == 0 && raw.cpu.logical_cores > 0 {
                        existing.logical_cores = raw.cpu.logical_cores;
                    }
                    if matches!(existing.gen_id, CpuGenId::CpuGeneric | CpuGenId::Unknown(_))
                        && !matches!(raw.cpu.gen_id, CpuGenId::CpuGeneric | CpuGenId::Unknown(_))
                    {
                        existing.gen_id = raw.cpu.gen_id.clone();
                    }
                }
                _ => {
                    report.cpu = Some(raw.cpu.clone());
                }
            }
        }
        for dev in &raw.devices {
            merge_one_device(&mut report.gpus, dev);
        }
    }
    assign_canonical_unit_ids(&mut report.gpus);
}

fn find_matching_gpu_index(gpus: &[GpuDeviceReport], dev: &RawProbeDevice) -> Option<usize> {
    // Tier 1: normalized PCI bus ID (strongest physical hardware identity).
    let dev_pci = normalize_pci_bus_id(&dev.pci_bus_id);
    if !dev_pci.is_empty()
        && let Some(idx) = gpus.iter().position(|g| {
            !g.pci_bus_id.is_empty()
                && normalize_pci_bus_id(&g.pci_bus_id).eq_ignore_ascii_case(dev_pci)
        })
    {
        return Some(idx);
    }

    // Tier 2: real hardware UUID (non-synthetic).
    if is_real_hw_uuid(&dev.uuid)
        && let Some(idx) = gpus.iter().position(|g| {
            is_real_hw_uuid(&g.uuid) && g.uuid.trim().eq_ignore_ascii_case(dev.uuid.trim())
        })
    {
        return Some(idx);
    }

    // Tier 3: exact adapter_id ONLY when vendors are compatible (prevents cross-vendor
    // `vulkan:0` collision between e.g. DXGI Intel iGPU and Vulkan NVIDIA dGPU).
    if !dev.adapter_id.is_empty()
        && let Some(idx) = gpus.iter().position(|g| {
            g.adapter_id.eq_ignore_ascii_case(&dev.adapter_id)
                && (g.vendor == dev.vendor
                    || g.vendor == GpuVendor::Unknown
                    || dev.vendor == GpuVendor::Unknown)
        })
    {
        return Some(idx);
    }

    // Tier 4: exact `(vendor, name, device_index)`.
    if !dev.name.is_empty()
        && let Some(idx) = gpus.iter().position(|g| {
            g.vendor == dev.vendor
                && g.name.eq_ignore_ascii_case(&dev.name)
                && g.device_index == dev.device_index
        })
    {
        return Some(idx);
    }

    // Tier 5: Cross-API fallback (e.g. `cuda:0` vs `vulkan:1` when an iGPU shifts Vulkan indices):
    // match only if a different backend exposes a unique GPU with identical `(vendor, name)`.
    if !dev.name.is_empty() && !dev.backend.is_empty() {
        let mut unique_match = None;
        for (idx, g) in gpus.iter().enumerate() {
            if g.vendor == dev.vendor && g.name.eq_ignore_ascii_case(&dev.name) {
                if unique_match.is_some() {
                    return None;
                }
                unique_match = Some((idx, g));
            }
        }
        if let Some((idx, g)) = unique_match
            && !g.backend.is_empty()
            && !g.backend.eq_ignore_ascii_case(&dev.backend)
        {
            return Some(idx);
        }
    }
    None
}

fn merge_one_device(gpus: &mut Vec<GpuDeviceReport>, dev: &RawProbeDevice) {
    // CPU pseudo-devices reported by CPU-capable plugins must NEVER pollute `report.gpus`
    // (preserving fail-closed 0-GPU detection and discrete/iGPU indexing).
    if dev.backend.trim().eq_ignore_ascii_case("cpu") {
        return;
    }
    let matched_idx = find_matching_gpu_index(gpus, dev);

    let est_bw_bps = if dev.est_bw_bps > 0 {
        dev.est_bw_bps
    } else {
        estimate_gpu_bw_bps(dev.vendor, &dev.gen_id, &dev.name, dev.is_unified_memory)
    };

    if let Some(idx) = matched_idx {
        let existing = &mut gpus[idx];
        let existing_prio = backend_priority(&existing.backend);
        let incoming_prio = backend_priority(&dev.backend);
        if !dev.backend.is_empty() && incoming_prio < existing_prio {
            // Preserve higher-priority API view (e.g. keep `cuda:0` when `vulkan:0` also matches);
            // only backfill missing hardware metadata without downgrading backend/capabilities.
            if existing.name.is_empty() && !dev.name.is_empty() {
                existing.name = dev.name.clone();
            }
            if existing.vram_total_bytes == 0 && dev.total_bytes > 0 {
                existing.vram_total_bytes = dev.total_bytes;
            }
            if existing.vram_free_bytes == 0 && dev.free_bytes > 0 {
                existing.vram_free_bytes = dev.free_bytes.min(existing.vram_total_bytes);
            }
            if existing.est_bw_bps == 0 && est_bw_bps > 0 {
                existing.est_bw_bps = est_bw_bps;
            }
            if existing.subgroup_size == 0 && dev.subgroup_size > 0 {
                existing.subgroup_size = dev.subgroup_size;
            }
            if existing.uuid.is_empty() && !dev.uuid.is_empty() {
                existing.uuid = dev.uuid.clone();
            }
            if existing.pci_bus_id.is_empty() && !dev.pci_bus_id.is_empty() {
                existing.pci_bus_id = dev.pci_bus_id.clone();
            }
            return;
        }

        if !dev.adapter_id.is_empty() {
            existing.adapter_id = dev.adapter_id.clone();
        }
        if !dev.backend.is_empty() {
            existing.backend = dev.backend.clone();
        }
        existing.device_index = dev.device_index;
        existing.vendor = dev.vendor;
        existing.gen_id = dev.gen_id.clone();
        if !dev.name.is_empty() {
            existing.name = dev.name.clone();
        }
        existing.is_unified_memory = dev.is_unified_memory;
        if dev.total_bytes > 0 {
            existing.vram_total_bytes = dev.total_bytes;
            existing.vram_free_bytes = existing.vram_free_bytes.min(existing.vram_total_bytes);
        }
        if dev.free_bytes > 0 {
            existing.vram_free_bytes = dev.free_bytes.min(existing.vram_total_bytes);
        }
        if est_bw_bps > 0 {
            existing.est_bw_bps = est_bw_bps;
        }
        existing.has_dp4 = dev.has_dp4;
        if dev.subgroup_size > 0 {
            existing.subgroup_size = dev.subgroup_size;
        }
        if !dev.uuid.is_empty() {
            existing.uuid = dev.uuid.clone();
        }
        if !dev.pci_bus_id.is_empty() {
            existing.pci_bus_id = dev.pci_bus_id.clone();
        }
    } else {
        gpus.push(GpuDeviceReport {
            id: String::new(),
            uuid: dev.uuid.clone(),
            pci_bus_id: dev.pci_bus_id.clone(),
            name: dev.name.clone(),
            vram_total_bytes: dev.total_bytes,
            vram_free_bytes: dev.free_bytes.min(dev.total_bytes),
            adapter_id: dev.adapter_id.clone(),
            backend: dev.backend.clone(),
            device_index: dev.device_index,
            vendor: dev.vendor,
            gen_id: dev.gen_id.clone(),
            is_unified_memory: dev.is_unified_memory,
            est_bw_bps,
            has_dp4: dev.has_dp4,
            subgroup_size: dev.subgroup_size,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CpuInfo, CpuVendor, GpuGenId, OsKind};

    #[test]
    fn merge_raw_probes_clamps_vram_free_when_total_shrinks_and_raw_free_is_zero() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let mut report = LocalProbeReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_threads: 8,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 32 * GIB,
            ram_free_bytes: 24 * GIB,
            disks: vec![],
            gpus: vec![GpuDeviceReport {
                id: "gpu1".into(),
                uuid: String::new(),
                pci_bus_id: "0000:01:00.0".into(),
                name: "Test Discrete GPU".into(),
                vram_total_bytes: 16 * GIB,
                vram_free_bytes: 12 * GIB,
                adapter_id: "vulkan:0".into(),
                backend: "vulkan".into(),
                device_index: 0,
                vendor: GpuVendor::Amd,
                gen_id: GpuGenId::AmdRdna3,
                is_unified_memory: false,
                est_bw_bps: 300_000_000_000,
                has_dp4: true,
                subgroup_size: 32,
            }],
            peers: vec![],
        };
        let raw = RawEngineProbe {
            schema_version: RAW_PROBE_SCHEMA_VERSION,
            os: OsKind::Linux,
            os_page_bytes: 4096,
            cpu: CpuInfo::default(),
            devices: vec![RawProbeDevice {
                adapter_id: "vulkan:0".into(),
                backend: "vulkan".into(),
                device_index: 0,
                vendor: GpuVendor::Amd,
                gen_id: GpuGenId::AmdRdna3,
                name: "Test Discrete GPU".into(),
                uuid: String::new(),
                pci_bus_id: "0000:01:00.0".into(),
                is_unified_memory: false,
                total_bytes: 8 * GIB,
                free_bytes: 0,
                est_bw_bps: 300_000_000_000,
                has_dp4: true,
                subgroup_size: 32,
            }],
        };
        merge_raw_probes(&mut report, &[raw]);
        assert_eq!(report.gpus.len(), 1);
        assert_eq!(report.gpus[0].vram_total_bytes, 8 * GIB);
        assert!(
            report.gpus[0].vram_free_bytes <= report.gpus[0].vram_total_bytes,
            "vram_free_bytes ({}) must never exceed vram_total_bytes ({})",
            report.gpus[0].vram_free_bytes,
            report.gpus[0].vram_total_bytes
        );
        assert_eq!(report.gpus[0].vram_free_bytes, 8 * GIB);
    }

    #[test]
    fn merge_raw_probes_prefers_cuda_over_vulkan_regardless_of_enumeration_order() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert!(backend_priority("cuda") > backend_priority("metal"));
        assert!(backend_priority("metal") > backend_priority("rocm"));
        assert_eq!(backend_priority("rocm"), backend_priority("hip"));
        assert!(backend_priority("rocm") > backend_priority("vulkan"));
        assert!(backend_priority("vulkan") > backend_priority("opencl"));
        assert!(backend_priority("opencl") > backend_priority("cpu"));

        let cuda_dev = RawProbeDevice {
            adapter_id: "cuda:0".into(),
            backend: "cuda".into(),
            device_index: 0,
            vendor: GpuVendor::Nvidia,
            gen_id: GpuGenId::NvidiaAda,
            name: "Mock Ada Discrete GPU".into(),
            is_unified_memory: false,
            total_bytes: 16 * GIB,
            free_bytes: 15 * GIB,
            est_bw_bps: 500_000_000_000,
            has_dp4: true,
            subgroup_size: 32,
            uuid: String::new(),
            pci_bus_id: String::new(),
        };
        let vk_same_dev = RawProbeDevice {
            adapter_id: "vulkan:0".into(),
            backend: "vulkan".into(),
            device_index: 0,
            vendor: GpuVendor::Nvidia,
            gen_id: GpuGenId::NvidiaAda,
            name: "Mock Ada Discrete GPU".into(),
            is_unified_memory: false,
            total_bytes: 16 * GIB,
            free_bytes: 14 * GIB,
            est_bw_bps: 500_000_000_000,
            has_dp4: true,
            subgroup_size: 32,
            uuid: String::new(),
            pci_bus_id: "0000:01:00.0".into(),
        };
        let vk_igpu = RawProbeDevice {
            adapter_id: "vulkan:1".into(),
            backend: "vulkan".into(),
            device_index: 1,
            vendor: GpuVendor::Intel,
            gen_id: GpuGenId::IntelXe,
            name: "Mock Integrated GPU".into(),
            is_unified_memory: true,
            total_bytes: 8 * GIB,
            free_bytes: 6 * GIB,
            est_bw_bps: 50_000_000_000,
            has_dp4: true,
            subgroup_size: 32,
            uuid: String::new(),
            pci_bus_id: String::new(),
        };

        let mut rep_fwd = LocalProbeReport {
            os: "windows".into(),
            arch: "x86_64".into(),
            cpu_threads: 16,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 64 * GIB,
            ram_free_bytes: 48 * GIB,
            disks: vec![],
            gpus: vec![GpuDeviceReport {
                id: "gpu1".into(),
                uuid: "GPU-1111".into(),
                pci_bus_id: "00000000:01:00.0".into(),
                name: "Mock Ada Discrete GPU".into(),
                vram_total_bytes: 16 * GIB,
                vram_free_bytes: 15 * GIB,
                adapter_id: "cuda:0".into(),
                backend: "cuda".into(),
                device_index: 0,
                vendor: GpuVendor::Nvidia,
                gen_id: GpuGenId::NvidiaAda,
                is_unified_memory: false,
                est_bw_bps: 500_000_000_000,
                has_dp4: true,
                subgroup_size: 32,
            }],
            peers: vec![],
        };
        merge_raw_probes(
            &mut rep_fwd,
            &[RawEngineProbe {
                schema_version: RAW_PROBE_SCHEMA_VERSION,
                os: OsKind::Windows,
                os_page_bytes: 4096,
                cpu: CpuInfo::default(),
                devices: vec![cuda_dev.clone(), vk_same_dev.clone(), vk_igpu],
            }],
        );
        assert_eq!(rep_fwd.gpus.len(), 2);
        assert_eq!(rep_fwd.gpus[0].id, "gpu1");
        assert_eq!(rep_fwd.gpus[0].adapter_id, "cuda:0");
        assert_eq!(rep_fwd.gpus[0].backend, "cuda");
        assert_eq!(rep_fwd.gpus[0].device_index, 0);
        assert_eq!(rep_fwd.gpus[0].vram_free_bytes, 15 * GIB);
        assert_eq!(rep_fwd.gpus[1].id, "igpu");
        assert_eq!(rep_fwd.gpus[1].adapter_id, "vulkan:1");
        assert_eq!(rep_fwd.gpus[1].backend, "vulkan");

        let mut vk_shifted = vk_same_dev;
        vk_shifted.adapter_id = "vulkan:1".into();
        vk_shifted.device_index = 1;
        vk_shifted.pci_bus_id.clear();
        let mut rep_rev = LocalProbeReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_threads: 16,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 64 * GIB,
            ram_free_bytes: 48 * GIB,
            disks: vec![],
            gpus: vec![],
            peers: vec![],
        };
        merge_raw_probes(
            &mut rep_rev,
            &[RawEngineProbe {
                schema_version: RAW_PROBE_SCHEMA_VERSION,
                os: OsKind::Linux,
                os_page_bytes: 4096,
                cpu: CpuInfo::default(),
                devices: vec![vk_shifted, cuda_dev],
            }],
        );
        assert_eq!(rep_rev.gpus.len(), 1);
        assert_eq!(rep_rev.gpus[0].id, "gpu1");
        assert_eq!(rep_rev.gpus[0].adapter_id, "cuda:0");
        assert_eq!(rep_rev.gpus[0].backend, "cuda");
        assert_eq!(rep_rev.gpus[0].device_index, 0);

        let mut cuda_1 = RawProbeDevice {
            adapter_id: "cuda:1".into(),
            backend: "cuda".into(),
            device_index: 1,
            vendor: GpuVendor::Nvidia,
            gen_id: GpuGenId::NvidiaAda,
            name: "Mock Ada Discrete GPU".into(),
            is_unified_memory: false,
            total_bytes: 16 * GIB,
            free_bytes: 15 * GIB,
            est_bw_bps: 500_000_000_000,
            has_dp4: true,
            subgroup_size: 32,
            uuid: String::new(),
            pci_bus_id: String::new(),
        };
        let mut rep_dual = rep_rev;
        merge_raw_probes(
            &mut rep_dual,
            &[RawEngineProbe {
                schema_version: RAW_PROBE_SCHEMA_VERSION,
                os: OsKind::Linux,
                os_page_bytes: 4096,
                cpu: CpuInfo::default(),
                devices: vec![cuda_1.clone()],
            }],
        );
        assert_eq!(rep_dual.gpus.len(), 2);
        assert_eq!(rep_dual.gpus[0].adapter_id, "cuda:0");
        assert_eq!(rep_dual.gpus[1].adapter_id, "cuda:1");
        cuda_1.adapter_id = "vulkan:1".into();
        cuda_1.backend = "vulkan".into();
        merge_raw_probes(
            &mut rep_dual,
            &[RawEngineProbe {
                schema_version: RAW_PROBE_SCHEMA_VERSION,
                os: OsKind::Linux,
                os_page_bytes: 4096,
                cpu: CpuInfo::default(),
                devices: vec![cuda_1],
            }],
        );
        assert_eq!(rep_dual.gpus.len(), 2);
        assert_eq!(rep_dual.gpus[1].adapter_id, "cuda:1");
        assert_eq!(rep_dual.gpus[1].backend, "cuda");
    }

    #[test]
    fn merge_raw_probes_prevents_cross_vendor_adapter_overwrite_and_skips_cpu_devices() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let mut rep = LocalProbeReport {
            os: "windows".into(),
            arch: "x86_64".into(),
            cpu_threads: 16,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 64 * GIB,
            ram_free_bytes: 48 * GIB,
            disks: vec![],
            gpus: vec![
                GpuDeviceReport {
                    id: "igpu".into(),
                    uuid: "dxgi:00000000-00000001".into(),
                    pci_bus_id: String::new(),
                    name: "Mock Integrated GPU".into(),
                    vram_total_bytes: 8 * GIB,
                    vram_free_bytes: 6 * GIB,
                    adapter_id: "vulkan:0".into(),
                    backend: "vulkan".into(),
                    device_index: 0,
                    vendor: GpuVendor::Intel,
                    gen_id: GpuGenId::IntelXe,
                    is_unified_memory: true,
                    est_bw_bps: 50_000_000_000,
                    has_dp4: true,
                    subgroup_size: 32,
                },
                GpuDeviceReport {
                    id: "gpu1".into(),
                    uuid: "GPU-AAAA".into(),
                    pci_bus_id: "00000000:01:00.0".into(),
                    name: "Mock Discrete GPU".into(),
                    vram_total_bytes: 16 * GIB,
                    vram_free_bytes: 15 * GIB,
                    adapter_id: "cuda:0".into(),
                    backend: "cuda".into(),
                    device_index: 0,
                    vendor: GpuVendor::Nvidia,
                    gen_id: GpuGenId::NvidiaAda,
                    is_unified_memory: false,
                    est_bw_bps: 500_000_000_000,
                    has_dp4: true,
                    subgroup_size: 32,
                },
            ],
            peers: vec![],
        };

        merge_raw_probes(
            &mut rep,
            &[RawEngineProbe {
                schema_version: RAW_PROBE_SCHEMA_VERSION,
                os: OsKind::Windows,
                os_page_bytes: 4096,
                cpu: CpuInfo::default(),
                devices: vec![
                    RawProbeDevice {
                        adapter_id: "vulkan:0".into(),
                        backend: "vulkan".into(),
                        device_index: 0,
                        vendor: GpuVendor::Nvidia,
                        gen_id: GpuGenId::NvidiaAda,
                        name: "Mock Discrete GPU".into(),
                        is_unified_memory: false,
                        total_bytes: 16 * GIB,
                        free_bytes: 14 * GIB,
                        est_bw_bps: 500_000_000_000,
                        has_dp4: true,
                        subgroup_size: 32,
                        uuid: String::new(),
                        pci_bus_id: String::new(),
                    },
                    RawProbeDevice {
                        adapter_id: "cpu:0".into(),
                        backend: "cpu".into(),
                        device_index: 0,
                        vendor: GpuVendor::Unknown,
                        gen_id: GpuGenId::VulkanGeneric,
                        name: "Host CPU".into(),
                        is_unified_memory: true,
                        total_bytes: 64 * GIB,
                        free_bytes: 48 * GIB,
                        est_bw_bps: 45_000_000_000,
                        has_dp4: false,
                        subgroup_size: 1,
                        uuid: String::new(),
                        pci_bus_id: String::new(),
                    },
                ],
            }],
        );

        assert_eq!(rep.gpus.len(), 2, "CPU pseudo-device must not pollute report.gpus");
        let intel = rep.gpus.iter().find(|g| g.vendor == GpuVendor::Intel).expect("Intel iGPU preserved");
        assert_eq!(intel.name, "Mock Integrated GPU");
        assert_eq!(intel.adapter_id, "vulkan:0");
        let nv = rep.gpus.iter().find(|g| g.vendor == GpuVendor::Nvidia).expect("NVIDIA dGPU preserved");
        assert_eq!(nv.adapter_id, "cuda:0");
        assert_eq!(nv.backend, "cuda");
    }

    #[test]
    fn merge_raw_probes_maps_adreno_opencl_uma_to_igpu_and_preserves_os_soc_brand() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let mut rep = LocalProbeReport {
            os: "android".into(),
            arch: "aarch64".into(),
            cpu_threads: 8,
            os_page_bytes: 16384,
            cpu: Some(CpuInfo {
                vendor: CpuVendor::Arm,
                gen_id: CpuGenId::ArmMobile16k,
                raw_brand: "SM8735".into(),
                logical_cores: 8,
                has_avx2: false,
                has_avx512: false,
                has_sha_ni: false,
            }),
            ram_total_bytes: 12 * GIB,
            ram_free_bytes: 6 * GIB,
            disks: vec![],
            gpus: vec![],
            peers: vec![],
        };
        merge_raw_probes(
            &mut rep,
            &[RawEngineProbe {
                schema_version: RAW_PROBE_SCHEMA_VERSION,
                os: OsKind::Android,
                os_page_bytes: 16384,
                cpu: CpuInfo {
                    vendor: CpuVendor::Arm,
                    gen_id: CpuGenId::Unknown("arm_generic".into()),
                    raw_brand: String::new(),
                    logical_cores: 8,
                    has_avx2: false,
                    has_avx512: false,
                    has_sha_ni: false,
                },
                devices: vec![RawProbeDevice {
                    adapter_id: "opencl:0".into(),
                    backend: "opencl".into(),
                    device_index: 0,
                    vendor: GpuVendor::Qualcomm,
                    gen_id: GpuGenId::MobileAdreno,
                    name: "QUALCOMM Adreno(TM) 825".into(),
                    is_unified_memory: true,
                    total_bytes: 6 * GIB,
                    free_bytes: 5 * GIB,
                    est_bw_bps: 0,
                    has_dp4: false,
                    subgroup_size: 64,
                    uuid: String::new(),
                    pci_bus_id: String::new(),
                }],
            }],
        );
        assert_eq!(rep.cpu.as_ref().unwrap().raw_brand, "SM8735");
        assert_eq!(rep.cpu.as_ref().unwrap().gen_id, CpuGenId::ArmMobile16k);
        assert_eq!(rep.gpus.len(), 1);
        assert_eq!(rep.gpus[0].id, "igpu");
        assert_eq!(rep.gpus[0].adapter_id, "opencl:0");
        assert_eq!(rep.gpus[0].backend, "opencl");
        assert_eq!(rep.gpus[0].vendor, GpuVendor::Qualcomm);
        assert_eq!(rep.gpus[0].gen_id, GpuGenId::MobileAdreno);
        assert!(rep.gpus[0].is_unified_memory);
        assert!(rep.gpus[0].est_bw_bps > 0);
    }
}
