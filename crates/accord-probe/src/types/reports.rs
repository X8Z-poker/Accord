//! Serializable hardware probe report payloads (`schema_version: 1`).
//!
//! Role: holds structured CPU, GPU, disk, peer reachability, raw engine probe, and merged local
//! probe report types returned by `accord-probe` and `--accord-probe` plugins.
//! Inputs/Outputs: JSON-serializable structs using `#[serde(default)]` for forward compatibility.
//! Invariants: field names and defaults preserve backward-compatible `schema_version: 1` wire JSON.

use super::{CpuGenId, CpuVendor, GpuGenId, GpuVendor, OsKind};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuInfo {
    #[serde(default)]
    pub vendor: CpuVendor,
    #[serde(default)]
    pub gen_id: CpuGenId,
    #[serde(default)]
    pub raw_brand: String,
    #[serde(default)]
    pub logical_cores: usize,
    #[serde(default)]
    pub has_avx2: bool,
    #[serde(default)]
    pub has_avx512: bool,
    #[serde(default)]
    pub has_sha_ni: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawProbeDevice {
    pub adapter_id: String,
    pub backend: String,
    #[serde(default)]
    pub device_index: usize,
    #[serde(default)]
    pub vendor: GpuVendor,
    #[serde(default)]
    pub gen_id: GpuGenId,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub is_unified_memory: bool,
    #[serde(default)]
    pub total_bytes: u64,
    #[serde(default)]
    pub free_bytes: u64,
    #[serde(default)]
    pub est_bw_bps: u64,
    #[serde(default)]
    pub has_dp4: bool,
    #[serde(default)]
    pub subgroup_size: u32,
    #[serde(default)]
    pub uuid: String,
    #[serde(default)]
    pub pci_bus_id: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RawEngineProbe {
    pub schema_version: u32,
    #[serde(default)]
    pub os: OsKind,
    #[serde(default)]
    pub os_page_bytes: u64,
    #[serde(default)]
    pub cpu: CpuInfo,
    #[serde(default)]
    pub devices: Vec<RawProbeDevice>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiskSpaceReport {
    pub path: String,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuDeviceReport {
    pub id: String,
    #[serde(default)]
    pub uuid: String,
    #[serde(default)]
    pub pci_bus_id: String,
    pub name: String,
    pub vram_total_bytes: u64,
    pub vram_free_bytes: u64,
    #[serde(default)]
    pub adapter_id: String,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub device_index: usize,
    #[serde(default)]
    pub vendor: GpuVendor,
    #[serde(default)]
    pub gen_id: GpuGenId,
    #[serde(default)]
    pub is_unified_memory: bool,
    #[serde(default)]
    pub est_bw_bps: u64,
    #[serde(default)]
    pub has_dp4: bool,
    #[serde(default)]
    pub subgroup_size: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeerReachability {
    pub address: String,
    pub reachable: bool,
    pub latency_ms: Option<u64>,
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalProbeReport {
    pub os: String,
    pub arch: String,
    pub cpu_threads: usize,
    #[serde(default)]
    pub os_page_bytes: u64,
    #[serde(default)]
    pub cpu: Option<CpuInfo>,
    pub ram_total_bytes: u64,
    pub ram_free_bytes: u64,
    pub disks: Vec<DiskSpaceReport>,
    pub gpus: Vec<GpuDeviceReport>,
    pub peers: Vec<PeerReachability>,
}
