//! Cross-boundary hardware probe enums and forward-compatible generation IDs (`schema_version: 1`).
//!
//! Role: defines OS, CPU vendor/generation, and GPU vendor/generation identifiers shared across
//! `accord-probe`, engine `--accord-probe` JSON payloads, and external probe plugins.
//! Inputs/Outputs: canonical lowercase string representations and serde `Serialize`/`Deserialize`.
//! Invariants: unrecognized generation strings deserialize verbatim into `Unknown(String)` so
//! newer engine or plugin probes never break older hosts.

mod reports;

pub use reports::{
    CpuInfo, DiskSpaceReport, GpuDeviceReport, LocalProbeReport, PeerReachability, RawEngineProbe,
    RawProbeDevice,
};

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::fmt;

pub const RAW_PROBE_SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum OsKind {
    Windows,
    Linux,
    Macos,
    Android,
    Ios,
    #[default]
    Unknown,
}

impl OsKind {
    pub fn current() -> Self {
        match std::env::consts::OS {
            "windows" => Self::Windows,
            "linux" => Self::Linux,
            "macos" => Self::Macos,
            "android" => Self::Android,
            "ios" => Self::Ios,
            _ => Self::Unknown,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Windows => "windows",
            Self::Linux => "linux",
            Self::Macos => "macos",
            Self::Android => "android",
            Self::Ios => "ios",
            Self::Unknown => "unknown",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "windows" => Self::Windows,
            "linux" => Self::Linux,
            "macos" | "darwin" => Self::Macos,
            "android" => Self::Android,
            "ios" | "ipados" => Self::Ios,
            _ => Self::Unknown,
        }
    }
}

impl fmt::Display for OsKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for OsKind {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for OsKind {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(d)?;
        Ok(Self::from_str_lossy(&raw))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CpuVendor {
    Intel,
    Amd,
    Apple,
    Arm,
    #[default]
    Unknown,
}

impl CpuVendor {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Intel => "intel",
            Self::Amd => "amd",
            Self::Apple => "apple",
            Self::Arm => "arm",
            Self::Unknown => "unknown",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "intel" | "genuineintel" => Self::Intel,
            "amd" | "authenticamd" => Self::Amd,
            "apple" => Self::Apple,
            "arm" | "aarch64" => Self::Arm,
            _ => Self::Unknown,
        }
    }

    pub fn default_gen(self) -> CpuGenId {
        match self {
            Self::Intel => CpuGenId::IntelDefault,
            Self::Amd => CpuGenId::AmdDefault,
            Self::Apple => CpuGenId::AppleDefault,
            Self::Arm => CpuGenId::ArmDefault,
            Self::Unknown => CpuGenId::CpuGeneric,
        }
    }
}

impl fmt::Display for CpuVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for CpuVendor {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for CpuVendor {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(d)?;
        Ok(Self::from_str_lossy(&raw))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum CpuGenId {
    IntelMonolithic,
    IntelHybrid12_14,
    IntelCoreUltra,
    AmdZen2_3,
    AmdZen4_5,
    ArmApple16k,
    ArmGrace64k,
    ArmMobile16k,
    IntelDefault,
    AmdDefault,
    AppleDefault,
    ArmDefault,
    #[default]
    CpuGeneric,
    Unknown(String),
}

impl CpuGenId {
    pub fn as_str(&self) -> &str {
        match self {
            Self::IntelMonolithic => "intel_monolithic",
            Self::IntelHybrid12_14 => "intel_hybrid_12_14",
            Self::IntelCoreUltra => "intel_core_ultra",
            Self::AmdZen2_3 => "amd_zen2_3",
            Self::AmdZen4_5 => "amd_zen4_5",
            Self::ArmApple16k => "arm_apple_16k",
            Self::ArmGrace64k => "arm_grace_64k",
            Self::ArmMobile16k => "arm_mobile_16k",
            Self::IntelDefault => "intel_default",
            Self::AmdDefault => "amd_default",
            Self::AppleDefault => "apple_default",
            Self::ArmDefault => "arm_default",
            Self::CpuGeneric => "cpu_generic",
            Self::Unknown(s) => s.as_str(),
        }
    }

    pub fn from_canonical(raw: &str) -> Self {
        match raw.trim() {
            "intel_monolithic" => Self::IntelMonolithic,
            "intel_hybrid_12_14" => Self::IntelHybrid12_14,
            "intel_core_ultra" => Self::IntelCoreUltra,
            "amd_zen2_3" => Self::AmdZen2_3,
            "amd_zen4_5" => Self::AmdZen4_5,
            "arm_apple_16k" => Self::ArmApple16k,
            "arm_grace_64k" => Self::ArmGrace64k,
            "arm_mobile_16k" => Self::ArmMobile16k,
            "intel_default" => Self::IntelDefault,
            "amd_default" => Self::AmdDefault,
            "apple_default" => Self::AppleDefault,
            "arm_default" => Self::ArmDefault,
            "cpu_generic" => Self::CpuGeneric,
            other => Self::Unknown(other.to_string()),
        }
    }
}

impl fmt::Display for CpuGenId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for CpuGenId {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for CpuGenId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(d)?;
        Ok(Self::from_canonical(&raw))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Qualcomm,
    #[default]
    Unknown,
}

impl GpuVendor {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nvidia => "nvidia",
            Self::Amd => "amd",
            Self::Intel => "intel",
            Self::Apple => "apple",
            Self::Qualcomm => "qualcomm",
            Self::Unknown => "unknown",
        }
    }

    pub fn from_pci_vendor_id(vendor_id: u32) -> Self {
        match vendor_id {
            0x10DE => Self::Nvidia,
            0x1002 | 0x1022 => Self::Amd,
            0x8086 => Self::Intel,
            0x106B => Self::Apple,
            0x5143 | 0x17CB => Self::Qualcomm,
            _ => Self::Unknown,
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "nvidia" => Self::Nvidia,
            "amd" | "ati" => Self::Amd,
            "intel" => Self::Intel,
            "apple" => Self::Apple,
            "qualcomm" | "adreno" => Self::Qualcomm,
            _ => Self::Unknown,
        }
    }

    pub fn default_gen(self) -> GpuGenId {
        match self {
            Self::Nvidia => GpuGenId::NvidiaDefault,
            Self::Amd => GpuGenId::AmdDefault,
            Self::Intel => GpuGenId::IntelDefault,
            Self::Apple => GpuGenId::AppleDefault,
            Self::Qualcomm => GpuGenId::QualcommDefault,
            Self::Unknown => GpuGenId::VulkanGeneric,
        }
    }
}

impl fmt::Display for GpuVendor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for GpuVendor {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for GpuVendor {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(d)?;
        Ok(Self::from_str_lossy(&raw))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum GpuGenId {
    NvidiaPascal,
    NvidiaVolta,
    NvidiaTuring,
    NvidiaAmpere,
    NvidiaAda,
    NvidiaHopper,
    NvidiaBlackwell,
    AmdVegaGcn,
    AmdVega20,
    AmdRdna1,
    AmdRdna2,
    AmdRdna3,
    AmdRdna35Halo,
    AmdRdna4,
    IntelXe,
    AppleMetal,
    MobileAdreno,
    QualcommHexagon,
    NvidiaDefault,
    AmdDefault,
    IntelDefault,
    AppleDefault,
    QualcommDefault,
    #[default]
    VulkanGeneric,
    Unknown(String),
}

impl GpuGenId {
    pub fn as_str(&self) -> &str {
        match self {
            Self::NvidiaPascal => "nvidia_pascal",
            Self::NvidiaVolta => "nvidia_volta",
            Self::NvidiaTuring => "nvidia_turing",
            Self::NvidiaAmpere => "nvidia_ampere",
            Self::NvidiaAda => "nvidia_ada",
            Self::NvidiaHopper => "nvidia_hopper",
            Self::NvidiaBlackwell => "nvidia_blackwell",
            Self::AmdVegaGcn => "amd_vega_gcn",
            Self::AmdVega20 => "amd_vega20",
            Self::AmdRdna1 => "amd_rdna1",
            Self::AmdRdna2 => "amd_rdna2",
            Self::AmdRdna3 => "amd_rdna3",
            Self::AmdRdna35Halo => "amd_rdna35_halo",
            Self::AmdRdna4 => "amd_rdna4",
            Self::IntelXe => "intel_xe",
            Self::AppleMetal => "apple_metal",
            Self::MobileAdreno => "mobile_adreno",
            Self::QualcommHexagon => "qualcomm_hexagon",
            Self::NvidiaDefault => "nvidia_default",
            Self::AmdDefault => "amd_default",
            Self::IntelDefault => "intel_default",
            Self::AppleDefault => "apple_default",
            Self::QualcommDefault => "qualcomm_default",
            Self::VulkanGeneric => "vulkan_generic",
            Self::Unknown(s) => s.as_str(),
        }
    }

    pub fn from_canonical(raw: &str) -> Self {
        match raw.trim() {
            "nvidia_pascal" => Self::NvidiaPascal,
            "nvidia_volta" => Self::NvidiaVolta,
            "nvidia_turing" => Self::NvidiaTuring,
            "nvidia_ampere" => Self::NvidiaAmpere,
            "nvidia_ada" => Self::NvidiaAda,
            "nvidia_hopper" => Self::NvidiaHopper,
            "nvidia_blackwell" => Self::NvidiaBlackwell,
            "amd_vega_gcn" => Self::AmdVegaGcn,
            "amd_vega20" => Self::AmdVega20,
            "amd_rdna1" => Self::AmdRdna1,
            "amd_rdna2" => Self::AmdRdna2,
            "amd_rdna3" => Self::AmdRdna3,
            "amd_rdna35_halo" => Self::AmdRdna35Halo,
            "amd_rdna4" => Self::AmdRdna4,
            "intel_xe" => Self::IntelXe,
            "apple_metal" => Self::AppleMetal,
            "mobile_adreno" => Self::MobileAdreno,
            "qualcomm_hexagon" => Self::QualcommHexagon,
            "nvidia_default" => Self::NvidiaDefault,
            "amd_default" => Self::AmdDefault,
            "intel_default" => Self::IntelDefault,
            "apple_default" => Self::AppleDefault,
            "qualcomm_default" => Self::QualcommDefault,
            "vulkan_generic" => Self::VulkanGeneric,
            other => Self::Unknown(other.to_string()),
        }
    }
}

impl fmt::Display for GpuGenId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for GpuGenId {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for GpuGenId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = String::deserialize(d)?;
        Ok(Self::from_canonical(&raw))
    }
}
