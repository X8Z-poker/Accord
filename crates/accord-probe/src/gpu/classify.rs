//! Conservative fallback GPU generation classification and bandwidth estimation.
//!
//! - **Inputs**: NVIDIA compute capability strings, [`GpuVendor`], and unified-memory flags.
//! - **Outputs**: Normalized [`GpuGenId`] vendor-default values and conservative `est_bw_bps`
//!   fallbacks (`discrete` vs `unified`) in bytes/sec.
//! - **Invariants**: Engine plugin `--accord-probe` reports always take priority over these
//!   fallbacks. No hardcoded GPU product-name string tables or per-model bandwidth tables live
//!   in core `accord-probe`; logic is pure and side-effect-free.

use crate::types::{GpuGenId, GpuVendor};

/// Conservative fallback memory bandwidth for unified-memory (UMA / integrated) GPUs (64 GB/s)
/// used only when an engine plugin has not reported `est_bw_bps` via `--accord-probe`.
pub const DEFAULT_UNIFIED_GPU_BW_BPS: u64 = 64_000_000_000;

/// Conservative fallback memory bandwidth for discrete GPUs (256 GB/s)
/// used only when an engine plugin has not reported `est_bw_bps` via `--accord-probe`.
pub const DEFAULT_DISCRETE_GPU_BW_BPS: u64 = 256_000_000_000;

/// Deterministic NVIDIA Compute Capability -> `GpuGenId` mapping from numeric `(major, minor)`.
///
/// Falls back to `GpuGenId::NvidiaDefault` for unrecognized or malformed compute capabilities.
pub fn classify_nvidia_compute_cap(compute_cap: &str) -> GpuGenId {
    let mut parts = compute_cap.trim().split('.');
    let Ok(major) = parts.next().unwrap_or("").parse::<u32>() else {
        return GpuGenId::NvidiaDefault;
    };
    let Ok(minor) = parts.next().unwrap_or("").parse::<u32>() else {
        return GpuGenId::NvidiaDefault;
    };
    match (major, minor) {
        (6, _) => GpuGenId::NvidiaPascal,
        (7, 0 | 2) => GpuGenId::NvidiaVolta,
        (7, 5) => GpuGenId::NvidiaTuring,
        (8, 0 | 6 | 7) => GpuGenId::NvidiaAmpere,
        (8, 9) => GpuGenId::NvidiaAda,
        (9, 0) => GpuGenId::NvidiaHopper,
        (10 | 12, _) => GpuGenId::NvidiaBlackwell,
        _ => GpuGenId::NvidiaDefault,
    }
}

/// Fallback GPU generation classifier returning the vendor's default [`GpuGenId`].
///
/// Product-name strings and PCI device IDs are intentionally ignored; engine plugins should
/// supply exact generation identifiers through `--accord-probe`.
pub fn classify_gpu_gen(vendor: GpuVendor, _name: &str, _device_id: Option<u32>) -> GpuGenId {
    vendor.default_gen()
}

/// Conservative fallback bandwidth estimator in **bytes/sec** (`est_bw_bps`) used only when the
/// engine plugin has not reported a specific measurement via `--accord-probe`.
pub fn estimate_gpu_bw_bps(
    _vendor: GpuVendor,
    _gen_id: &GpuGenId,
    _name: &str,
    is_unified_memory: bool,
) -> u64 {
    if is_unified_memory {
        DEFAULT_UNIFIED_GPU_BW_BPS
    } else {
        DEFAULT_DISCRETE_GPU_BW_BPS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_gpu_gen_returns_vendor_default_without_name_matching() {
        assert_eq!(
            classify_gpu_gen(GpuVendor::Nvidia, "Example Discrete GPU 9090", Some(0x1234)),
            GpuGenId::NvidiaDefault
        );
        assert_eq!(
            classify_gpu_gen(GpuVendor::Amd, "Example Integrated APU", Some(0x1638)),
            GpuGenId::AmdDefault
        );
        assert_eq!(
            classify_gpu_gen(GpuVendor::Intel, "Example Graphics", None),
            GpuGenId::IntelDefault
        );
        assert_eq!(
            classify_gpu_gen(GpuVendor::Apple, "Example Silicon", None),
            GpuGenId::AppleDefault
        );
        assert_eq!(
            classify_gpu_gen(GpuVendor::Qualcomm, "Example Mobile GPU", None),
            GpuGenId::QualcommDefault
        );
        assert_eq!(
            classify_gpu_gen(GpuVendor::Unknown, "Unknown", None),
            GpuGenId::VulkanGeneric
        );
    }

    #[test]
    fn estimate_gpu_bw_bps_uses_discrete_or_unified_fallback_only() {
        for vendor in [
            GpuVendor::Nvidia,
            GpuVendor::Amd,
            GpuVendor::Intel,
            GpuVendor::Apple,
            GpuVendor::Qualcomm,
            GpuVendor::Unknown,
        ] {
            assert_eq!(
                estimate_gpu_bw_bps(vendor, &vendor.default_gen(), "Any GPU Name", false),
                DEFAULT_DISCRETE_GPU_BW_BPS
            );
            assert_eq!(
                estimate_gpu_bw_bps(vendor, &vendor.default_gen(), "Any GPU Name", true),
                DEFAULT_UNIFIED_GPU_BW_BPS
            );
        }
    }
}
