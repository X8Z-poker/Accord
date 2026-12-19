//! OS page size and deterministic 3-tier CPU vendor/generation detection (zero external crates).

use crate::types::{CpuGenId, CpuInfo, CpuVendor, OsKind};

/// Query the host OS memory page size in bytes (`4096`, `16384`, or `65536`).
#[cfg(windows)]
pub fn probe_os_page_bytes() -> u64 {
    #[repr(C)]
    struct SystemInfo {
        oem_id_or_arch: u32,
        dw_page_size: u32,
        lp_min_app_addr: *mut core::ffi::c_void,
        lp_max_app_addr: *mut core::ffi::c_void,
        dw_active_processor_mask: usize,
        dw_number_of_processors: u32,
        dw_processor_type: u32,
        dw_allocation_granularity: u32,
        w_processor_level: u16,
        w_processor_revision: u16,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemInfo(lp_system_info: *mut SystemInfo);
    }

    let mut info: SystemInfo = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a stack-allocated `SYSTEM_INFO` matching Win32 ABI.
    unsafe { GetSystemInfo(&mut info) };
    if info.dw_page_size > 0 {
        u64::from(info.dw_page_size)
    } else {
        4096
    }
}

#[cfg(unix)]
pub fn probe_os_page_bytes() -> u64 {
    unsafe extern "C" {
        fn getpagesize() -> i32;
    }
    // SAFETY: `getpagesize` has no preconditions and returns the system page size.
    let sz = unsafe { getpagesize() };
    if sz > 0 { sz as u64 } else { 4096 }
}

#[cfg(not(any(windows, unix)))]
pub fn probe_os_page_bytes() -> u64 {
    4096
}

/// Estimate effective system-RAM bandwidth in bytes/sec for a probed CPU generation.
/// Used to give `ComputeBacking::CpuRam` and host-RAM spill stages realistic relative weights.
pub fn estimate_cpu_ram_bw_bps(cpu: &CpuInfo) -> u64 {
    match cpu.gen_id {
        CpuGenId::ArmGrace64k => 200_000_000_000,
        CpuGenId::ArmApple16k | CpuGenId::AppleDefault => 100_000_000_000,
        CpuGenId::AmdZen4_5 | CpuGenId::IntelCoreUltra => 64_000_000_000,
        CpuGenId::AmdZen2_3 | CpuGenId::IntelHybrid12_14 => 50_000_000_000,
        _ => 45_000_000_000,
    }
}

/// Probe local CPU vendor, generation ID (3-tier deterministic), brand string, and ISA flags.
pub fn probe_cpu_info() -> CpuInfo {
    let logical_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let page_bytes = probe_os_page_bytes();
    let os = OsKind::current();

    #[cfg(target_arch = "x86_64")]
    {
        let (vendor, raw_brand, family, model) = read_x86_cpuid();
        let gen_id = classify_cpu_gen(vendor, &raw_brand, Some((family, model)), os, page_bytes);
        CpuInfo {
            vendor,
            gen_id,
            raw_brand,
            logical_cores,
            has_avx2: std::arch::is_x86_feature_detected!("avx2"),
            has_avx512: std::arch::is_x86_feature_detected!("avx512f"),
            has_sha_ni: std::arch::is_x86_feature_detected!("sha"),
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        let raw_brand = read_arm_brand(os);
        let vendor = infer_arm_vendor(&raw_brand, os);
        let gen_id = classify_cpu_gen(vendor, &raw_brand, None, os, page_bytes);
        CpuInfo {
            vendor,
            gen_id,
            raw_brand,
            logical_cores,
            has_avx2: false,
            has_avx512: false,
            has_sha_ni: false,
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (page_bytes, os);
        CpuInfo {
            vendor: CpuVendor::Unknown,
            gen_id: CpuGenId::CpuGeneric,
            raw_brand: String::new(),
            logical_cores,
            has_avx2: false,
            has_avx512: false,
            has_sha_ni: false,
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn read_x86_cpuid() -> (CpuVendor, String, u32, u32) {
    use core::arch::x86_64::__cpuid;
    let leaf0 = __cpuid(0);
    let mut vendor_bytes = [0u8; 12];
    vendor_bytes[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    vendor_bytes[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    vendor_bytes[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    let vendor_str = String::from_utf8_lossy(&vendor_bytes);
    let vendor = CpuVendor::from_str_lossy(&vendor_str);

    let leaf1 = __cpuid(1);
    let eax = leaf1.eax;
    let base_family = (eax >> 8) & 0xF;
    let ext_family = (eax >> 20) & 0xFF;
    let base_model = (eax >> 4) & 0xF;
    let ext_model = (eax >> 16) & 0xF;
    let family = if base_family == 0xF {
        base_family + ext_family
    } else {
        base_family
    };
    let model = if base_family == 0x6 || base_family == 0xF {
        (ext_model << 4) | base_model
    } else {
        base_model
    };

    let ext0 = __cpuid(0x8000_0000);
    let raw_brand = if ext0.eax >= 0x8000_0004 {
        let mut buf = [0u8; 48];
        for (i, leaf) in [0x8000_0002u32, 0x8000_0003, 0x8000_0004]
            .into_iter()
            .enumerate()
        {
            let r = __cpuid(leaf);
            let off = i * 16;
            buf[off..off + 4].copy_from_slice(&r.eax.to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&r.ebx.to_le_bytes());
            buf[off + 8..off + 12].copy_from_slice(&r.ecx.to_le_bytes());
            buf[off + 12..off + 16].copy_from_slice(&r.edx.to_le_bytes());
        }
        let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..nul_pos]).trim().to_string()
    } else {
        String::new()
    };

    (vendor, raw_brand, family, model)
}

#[cfg(all(target_arch = "aarch64", target_os = "ios"))]
fn read_arm_brand(_os: OsKind) -> String {
    use std::ffi::{c_char, c_int, c_void};

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *mut c_void,
            newlen: usize,
        ) -> c_int;
    }

    let mut buf = [0u8; 128];
    let mut len = buf.len();
    // SAFETY: `c"hw.machine"` is NUL-terminated; `buf` is writable for `len` bytes and `newp` is null.
    let rc = unsafe {
        sysctlbyname(
            c"hw.machine".as_ptr(),
            buf.as_mut_ptr().cast::<c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || len == 0 {
        return String::new();
    }
    let slice = &buf[..len.min(buf.len())];
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).trim().to_string()
}

#[cfg(all(target_arch = "aarch64", not(target_os = "ios")))]
fn read_arm_brand(os: OsKind) -> String {
    if os == OsKind::Macos {
        if let Ok(out) = std::process::Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            && out.status.success()
        {
            return String::from_utf8_lossy(&out.stdout).trim().to_string();
        }
    }
    if os == OsKind::Android {
        for prop in ["ro.soc.model", "ro.board.platform"] {
            if let Ok(out) = std::process::Command::new("getprop").arg(prop).output()
                && out.status.success()
            {
                let t = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !t.is_empty() {
                    return t;
                }
            }
        }
    }
    if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in cpuinfo.lines() {
            if let Some(rest) = line
                .strip_prefix("Model")
                .or_else(|| line.strip_prefix("Hardware"))
                && let Some((_, val)) = rest.split_once(':')
            {
                let t = val.trim();
                if !t.is_empty() {
                    return t.to_string();
                }
            }
        }
    }
    String::new()
}

#[cfg(target_arch = "aarch64")]
fn infer_arm_vendor(brand: &str, os: OsKind) -> CpuVendor {
    let lower = brand.to_ascii_lowercase();
    if matches!(os, OsKind::Macos | OsKind::Ios) || lower.contains("apple") {
        CpuVendor::Apple
    } else {
        CpuVendor::Arm
    }
}

/// Deterministic 3-tier CPU generation classifier (Tier 1 exact -> Tier 2 `<vendor>_default`
/// -> Tier 3 `cpu_generic`; zero speculative guessing on unknown strings).
pub fn classify_cpu_gen(
    vendor: CpuVendor,
    raw_brand: &str,
    x86_family_model: Option<(u32, u32)>,
    os: OsKind,
    os_page_bytes: u64,
) -> CpuGenId {
    let lower = raw_brand.trim().to_ascii_lowercase();
    match vendor {
        CpuVendor::Intel => {
            if lower.contains("core(tm) ultra") || lower.contains("core ultra") {
                return CpuGenId::IntelCoreUltra;
            }
            if let Some((6, model)) = x86_family_model {
                match model {
                    // Meteor Lake / Arrow Lake / Lunar Lake
                    0xAA | 0xAC | 0xB5 | 0xBD | 0xC5 | 0xC6 => return CpuGenId::IntelCoreUltra,
                    // Alder Lake / Raptor Lake / Raptor Lake Refresh (12th-14th gen hybrid)
                    0x97 | 0x9A | 0xB7 | 0xBA | 0xBF => return CpuGenId::IntelHybrid12_14,
                    // Skylake through Rocket Lake / Sapphire Rapids monolithic server/desktop
                    0x4E | 0x55 | 0x5E | 0x6A | 0x6C | 0x7D | 0x7E | 0x8C | 0x8D | 0x8E
                    | 0x8F | 0x9E | 0xA5 | 0xA6 | 0xA7 => return CpuGenId::IntelMonolithic,
                    _ => {}
                }
            }
            if is_intel_hybrid_brand(&lower) {
                return CpuGenId::IntelHybrid12_14;
            }
            if lower.contains("xeon") || is_intel_monolithic_brand(&lower) {
                return CpuGenId::IntelMonolithic;
            }
            CpuGenId::IntelDefault
        }
        CpuVendor::Amd => {
            if let Some((family, model)) = x86_family_model {
                if family == 0x1A {
                    return CpuGenId::AmdZen4_5;
                }
                if family == 0x19 {
                    if model >= 0x60 {
                        return CpuGenId::AmdZen4_5;
                    }
                    return CpuGenId::AmdZen2_3;
                }
                if family == 0x17 && model >= 0x30 {
                    return CpuGenId::AmdZen2_3;
                }
            }
            if lower.contains("ryzen ai")
                || contains_amd_series(&lower, &["7", "8", "9"])
                || lower.contains("epyc 9")
            {
                return CpuGenId::AmdZen4_5;
            }
            if contains_amd_series(&lower, &["3", "4", "5", "6"])
                || lower.contains("epyc 7")
            {
                return CpuGenId::AmdZen2_3;
            }
            CpuGenId::AmdDefault
        }
        CpuVendor::Apple => {
            if matches!(os, OsKind::Macos | OsKind::Ios)
                || os_page_bytes == 16384
                || lower.contains("apple m")
            {
                CpuGenId::ArmApple16k
            } else {
                CpuGenId::AppleDefault
            }
        }
        CpuVendor::Arm => {
            if os_page_bytes == 65536
                || lower.contains("grace")
                || lower.contains("neoverse-v2")
            {
                CpuGenId::ArmGrace64k
            } else if os_page_bytes == 16384 {
                CpuGenId::ArmMobile16k
            } else {
                CpuGenId::ArmDefault
            }
        }
        CpuVendor::Unknown => CpuGenId::CpuGeneric,
    }
}

fn is_intel_hybrid_brand(lower: &str) -> bool {
    for prefix in ["i3-", "i5-", "i7-", "i9-"] {
        if let Some(pos) = lower.find(prefix) {
            let rest = &lower[pos + prefix.len()..];
            if rest.starts_with("12") || rest.starts_with("13") || rest.starts_with("14") {
                let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
                if digits >= 5 {
                    return true;
                }
            }
        }
    }
    false
}

fn is_intel_monolithic_brand(lower: &str) -> bool {
    for prefix in ["i3-", "i5-", "i7-", "i9-"] {
        if let Some(pos) = lower.find(prefix) {
            let rest = &lower[pos + prefix.len()..];
            let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
            if digits == 4
                || (digits >= 5 && (rest.starts_with("10") || rest.starts_with("11")))
            {
                return true;
            }
        }
    }
    false
}

fn contains_amd_series(lower: &str, lead_digits: &[&str]) -> bool {
    if !lower.contains("ryzen") {
        return false;
    }
    for tok in lower.split(|c: char| !c.is_ascii_alphanumeric()) {
        let digits: String = tok.chars().take_while(char::is_ascii_digit).collect();
        if digits.len() == 4 && lead_digits.iter().any(|d| digits.starts_with(d)) {
            return true;
        }
    }
    false
}
