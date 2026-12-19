//! Linux DRM sysfs GPU discovery (`card*/device/*`) and cross-platform sysfs directory parser.
//!
//! - **Inputs**: A DRM card name, sysfs `device/` directory path, Vulkan device index, and
//!   available host RAM bytes.
//! - **Outputs**: Parsed [`GpuDeviceReport`] entries for AMD dGPU/APU UMA and Intel `xe`/`i915`
//!   adapters, plus Linux-only `/sys/class/drm` scanning merged into discovered GPUs.
//! - **Invariants**: Never sums overlapping `vram_total + gtt_total` on AMD APUs, bounds UMA
//!   free memory by `host_ram_free`, and deduplicates NVIDIA cards already found by `nvidia-smi`.

use super::GIB;
use super::classify::{classify_gpu_gen, estimate_gpu_bw_bps};
use crate::types::{GpuDeviceReport, GpuGenId, GpuVendor};
use std::path::Path;

/// Pure Linux DRM sysfs card parser (unit-testable on all OSes).
///
/// On AMD APUs, `mem_info_vram_total` and `mem_info_gtt_total` overlap on large carveouts:
/// NEVER sum them — use `max(vram_total, gtt_total)` with `is_unified_memory = true`, bounded by
/// `host_ram_free`. For Intel discrete cards, inspects `xe` (`tile*/physical_vram_size_bytes`)
/// and `i915` (`lmem_total_bytes`).
pub fn parse_linux_drm_device_dir(
    card_name: &str,
    device_dir: &Path,
    device_index: usize,
    host_ram_free: u64,
) -> Option<GpuDeviceReport> {
    let vendor_hex = read_trimmed(&device_dir.join("vendor"))?;
    let vendor_id = parse_hex_u32(&vendor_hex)?;
    let vendor = GpuVendor::from_pci_vendor_id(vendor_id);
    if vendor == GpuVendor::Unknown {
        return None;
    }
    let device_id = read_trimmed(&device_dir.join("device")).and_then(|s| parse_hex_u32(&s));
    let pci_bus_id = read_trimmed(&device_dir.join("uevent"))
        .and_then(|u| {
            u.lines()
                .find_map(|l| l.strip_prefix("PCI_SLOT_NAME=").map(|v| v.trim().to_string()))
        })
        .unwrap_or_default();

    let vram_total = read_u64_file(&device_dir.join("mem_info_vram_total"));
    let vram_used = read_u64_file(&device_dir.join("mem_info_vram_used"));
    let vis_vram_total = read_u64_file(&device_dir.join("mem_info_vis_vram_total"));
    let gtt_total = read_u64_file(&device_dir.join("mem_info_gtt_total"));
    let gtt_used = read_u64_file(&device_dir.join("mem_info_gtt_used"));
    let vram_vendor = read_trimmed(&device_dir.join("mem_info_vram_vendor"));
    let has_unique_id = read_trimmed(&device_dir.join("unique_id"))
        .and_then(|s| parse_hex_u64(&s))
        .is_some_and(|v| v != 0);

    // Intel discrete GPUs: `xe` tile*/physical_vram_size_bytes or `i915` lmem_total_bytes.
    let intel_lmem = if vendor == GpuVendor::Intel {
        probe_intel_drm_vram(device_dir)
    } else {
        None
    };

    let (is_unified_memory, total_bytes, free_bytes) = if let Some(lmem) = intel_lmem {
        (false, lmem, lmem)
    } else if let Some(vt) = vram_total {
        let gt = gtt_total.unwrap_or(0);
        let is_apu = vendor == GpuVendor::Amd
            && is_amd_drm_apu(
                device_id,
                vt,
                vis_vram_total,
                gt,
                vram_vendor.as_deref(),
                has_unique_id,
            );
        if is_apu {
            // NEVER sum vram_total + gtt_total on AMD APUs (overlapping carveout!).
            let tot = vt.max(gt);
            let used = vram_used.unwrap_or(0).max(gtt_used.unwrap_or(0));
            let raw_free = tot.saturating_sub(used);
            let free = if host_ram_free > 0 {
                raw_free.min(host_ram_free)
            } else {
                raw_free
            };
            (true, tot, free.min(tot))
        } else {
            let free = vt.saturating_sub(vram_used.unwrap_or(0));
            (false, vt, free)
        }
    } else if let Some(gt) = gtt_total.filter(|&g| g > 0) {
        let raw_free = gt.saturating_sub(gtt_used.unwrap_or(0));
        let free = if host_ram_free > 0 {
            raw_free.min(host_ram_free)
        } else {
            raw_free
        };
        (true, gt, free.min(gt))
    } else if vendor == GpuVendor::Intel && host_ram_free > 0 {
        // Intel integrated GPU sharing host RAM via GTT.
        (true, host_ram_free, host_ram_free)
    } else {
        return None;
    };

    if total_bytes == 0 {
        return None;
    }

    let name = format!(
        "{} GPU ({card_name}, dev=0x{:04x})",
        vendor.as_str().to_ascii_uppercase(),
        device_id.unwrap_or(0)
    );
    let gen_id = classify_gpu_gen(vendor, &name, device_id);
    let est_bw_bps = estimate_gpu_bw_bps(vendor, &gen_id, &name, is_unified_memory);
    let has_dp4 = !matches!(gen_id, GpuGenId::AmdVegaGcn);
    let subgroup_size = if matches!(gen_id, GpuGenId::AmdVegaGcn) {
        64
    } else {
        32
    };

    Some(GpuDeviceReport {
        id: String::new(),
        uuid: format!("drm:{card_name}"),
        pci_bus_id,
        name,
        vram_total_bytes: total_bytes,
        vram_free_bytes: free_bytes,
        adapter_id: format!("vulkan:{device_index}"),
        backend: "vulkan".to_string(),
        device_index,
        vendor,
        gen_id,
        is_unified_memory,
        est_bw_bps,
        has_dp4,
        subgroup_size,
    })
}

fn probe_intel_drm_vram(device_dir: &Path) -> Option<u64> {
    if let Some(lmem) = read_u64_file(&device_dir.join("lmem_total_bytes")).filter(|&v| v > 0) {
        return Some(lmem);
    }
    let rd = std::fs::read_dir(device_dir).ok()?;
    let mut sum = 0u64;
    for entry in rd.flatten() {
        let name = entry.file_name();
        let s = name.to_string_lossy();
        if s.starts_with("tile") {
            if let Some(v) = read_u64_file(&entry.path().join("physical_vram_size_bytes")) {
                sum = sum.saturating_add(v);
            }
        }
    }
    (sum > 0).then_some(sum)
}

#[cfg(target_os = "linux")]
pub(super) fn merge_linux_drm(gpus: &mut Vec<GpuDeviceReport>, host_ram_free: u64) {
    let drm_root = Path::new("/sys/class/drm");
    let Ok(rd) = std::fs::read_dir(drm_root) else {
        return;
    };
    let mut cards: Vec<(String, std::path::PathBuf)> = rd
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let rest = name.strip_prefix("card")?;
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                Some((name, e.path().join("device")))
            } else {
                None
            }
        })
        .collect();
    cards.sort_by(|a, b| a.0.cmp(&b.0));

    let mut vk_idx = 0usize;
    for (card_name, dev_dir) in cards {
        if let Some(rep) = parse_linux_drm_device_dir(&card_name, &dev_dir, vk_idx, host_ram_free) {
            let dup_nvidia = rep.vendor == GpuVendor::Nvidia
                && gpus.iter().any(|g| {
                    g.vendor == GpuVendor::Nvidia
                        && !rep.pci_bus_id.is_empty()
                        && g.pci_bus_id
                            .to_ascii_lowercase()
                            .ends_with(&rep.pci_bus_id.to_ascii_lowercase())
                });
            if !dup_nvidia {
                gpus.push(rep);
            }
            vk_idx += 1;
        }
    }
}

fn read_trimmed(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

fn read_u64_file(path: &Path) -> Option<u64> {
    read_trimmed(path)?.parse::<u64>().ok()
}

/// Pure classifier distinguishing AMD APUs (unified memory) from discrete AMD GPUs using
/// Linux DRM sysfs/PCI signals instead of `gtt_total > vram_total` (on Linux, `amdgpu`/`ttm`
/// exposes ~50% of host RAM as GTT even on discrete GPUs).
pub fn is_amd_drm_apu(
    device_id: Option<u32>,
    vram_total: u64,
    vis_vram_total: Option<u64>,
    gtt_total: u64,
    vram_vendor: Option<&str>,
    has_unique_id: bool,
) -> bool {
    // Partial CPU-visible VRAM aperture (non-ReBAR 256 MiB BAR) proves discrete VRAM;
    // APUs always expose their entire carveout as CPU-visible.
    if vis_vram_total.is_some_and(|vis| vis > 0 && vis < vram_total) {
        return false;
    }
    // A reported dedicated memory chip vendor (e.g. samsung/hynix/micron) proves discrete VRAM;
    // APUs omit the file or report "unknown".
    if vram_vendor.is_some_and(|v| {
        let t = v.trim();
        !t.is_empty() && !t.eq_ignore_ascii_case("unknown")
    }) {
        return false;
    }
    // Known AMD APU PCI device IDs (handles large-carveout APUs where vram_total >= gtt_total).
    if device_id.is_some_and(is_known_amd_apu_device_id) {
        return true;
    }
    // Discrete AMD GPUs expose a non-zero SMU `unique_id` in sysfs; consumer APUs do not.
    if has_unique_id {
        return false;
    }
    // Fallback for unrecognized PCI IDs without discrete sysfs signals: only treat small BIOS
    // carveouts (<= 2 GiB) paired with GTT as APUs.
    gtt_total > 0 && vram_total <= 2 * GIB
}

fn is_known_amd_apu_device_id(id: u32) -> bool {
    matches!(
        id,
        0x1114 // Krackan Point (RDNA 3.5)
        | 0x13C0 // Granite Ridge (RDNA 2)
        | 0x1506 // Mendocino (RDNA 2)
        | 0x150E // Strix Point (RDNA 3.5)
        | 0x1586 // Strix Halo (RDNA 3.5)
        | 0x15BF // Phoenix / Hawk Point (RDNA 3)
        | 0x15C8 // Phoenix 2 (RDNA 3)
        | 0x15D8 // Picasso / Raven 2 (Vega)
        | 0x15DD // Raven (Vega)
        | 0x15E7 // Barcelo (Vega)
        | 0x1636 // Renoir (Vega)
        | 0x1638 // Cezanne (Vega)
        | 0x163F // VanGogh (RDNA 2)
        | 0x164C // Lucienne (Vega)
        | 0x164E // Raphael (RDNA 2)
        | 0x1681 // Rembrandt (RDNA 2)
    )
}

fn parse_hex_u32(s: &str) -> Option<u32> {
    parse_hex_u64(s).and_then(|v| u32::try_from(v).ok())
}

fn parse_hex_u64(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u64::from_str_radix(hex, 16).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    #[test]
    fn amd_drm_apu_classifier_distinguishes_discrete_gpus_and_large_carveout_apus() {
        // 16 GiB discrete AMD GPU on 64 GiB host (GTT = 32 GiB > VRAM = 16 GiB): MUST stay discrete.
        assert!(!is_amd_drm_apu(
            Some(0x747E),
            16 * GIB,
            Some(16 * GIB),
            32 * GIB,
            None,
            false
        ));
        // Non-ReBAR 256 MiB visible aperture on 2 GiB card: MUST stay discrete.
        assert!(!is_amd_drm_apu(
            None,
            2 * GIB,
            Some(256 * MIB),
            16 * GIB,
            None,
            false
        ));
        // ReBAR-enabled 2 GiB discrete card with known GDDR vendor: MUST stay discrete.
        assert!(!is_amd_drm_apu(
            None,
            2 * GIB,
            Some(2 * GIB),
            16 * GIB,
            Some("samsung"),
            false
        ));
        // ReBAR-enabled discrete card with non-zero unique_id: MUST stay discrete.
        assert!(!is_amd_drm_apu(
            Some(0x744C),
            24 * GIB,
            Some(24 * GIB),
            32 * GIB,
            Some("unknown"),
            true
        ));
        // Large-carveout Strix Halo APU (64 GiB VRAM > 32 GiB GTT): MUST be classified as APU.
        assert!(is_amd_drm_apu(
            Some(0x1586),
            64 * GIB,
            Some(64 * GIB),
            32 * GIB,
            Some("unknown"),
            false
        ));
        // Medium-carveout Phoenix APU (8 GiB VRAM, 16 GiB GTT): MUST be classified as APU.
        assert!(is_amd_drm_apu(
            Some(0x15BF),
            8 * GIB,
            Some(8 * GIB),
            16 * GIB,
            None,
            false
        ));
        // Unrecognized small-carveout APU (512 MiB VRAM, 16 GiB GTT, no discrete signals): APU.
        assert!(is_amd_drm_apu(
            None,
            512 * MIB,
            Some(512 * MIB),
            16 * GIB,
            Some("unknown"),
            false
        ));
        // 4 GiB discrete card without extra sysfs files: NOT misclassified via gt > vt.
        assert!(!is_amd_drm_apu(
            Some(0x743F),
            4 * GIB,
            Some(4 * GIB),
            32 * GIB,
            None,
            false
        ));
    }

    #[test]
    fn parse_linux_drm_device_dir_keeps_16gib_discrete_amd_gpu_on_64gib_host_discrete() {
        let dir = std::env::temp_dir().join(format!(
            "accord_drm_dgpu_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("vendor"), "0x1002\n").unwrap();
        std::fs::write(dir.join("device"), "0x747e\n").unwrap();
        std::fs::write(dir.join("uevent"), "PCI_SLOT_NAME=0000:03:00.0\n").unwrap();
        std::fs::write(dir.join("mem_info_vram_total"), format!("{}\n", 16 * GIB)).unwrap();
        std::fs::write(dir.join("mem_info_vram_used"), format!("{}\n", 2 * GIB)).unwrap();
        std::fs::write(dir.join("mem_info_vis_vram_total"), format!("{}\n", 16 * GIB)).unwrap();
        std::fs::write(dir.join("mem_info_gtt_total"), format!("{}\n", 32 * GIB)).unwrap();
        std::fs::write(dir.join("mem_info_gtt_used"), "0\n").unwrap();
        // Zero unique_id must not crash or falsely act as non-zero.
        std::fs::write(dir.join("unique_id"), "0x0\n").unwrap();

        let rep = parse_linux_drm_device_dir("card0", &dir, 0, 48 * GIB).unwrap();
        assert!(!rep.is_unified_memory);
        assert_eq!(rep.vram_total_bytes, 16 * GIB);
        assert_eq!(rep.vram_free_bytes, 14 * GIB);

        // Large-carveout Strix Halo (64 GiB VRAM > 32 GiB GTT) reports unified 64 GiB.
        std::fs::write(dir.join("device"), "0x1586\n").unwrap();
        std::fs::write(dir.join("mem_info_vram_total"), format!("{}\n", 64 * GIB)).unwrap();
        std::fs::write(dir.join("mem_info_vis_vram_total"), format!("{}\n", 64 * GIB)).unwrap();
        std::fs::write(dir.join("mem_info_vram_vendor"), "unknown\n").unwrap();
        let apu = parse_linux_drm_device_dir("card0", &dir, 0, 96 * GIB).unwrap();
        assert!(apu.is_unified_memory);
        assert_eq!(apu.vram_total_bytes, 64 * GIB);
        assert_eq!(apu.vram_free_bytes, 62 * GIB);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
