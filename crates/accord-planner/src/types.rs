//! Public hardware report, planning option, and stage-plan data structures for `accord-planner`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Explicit hardware memory backing class of a compute stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeBacking {
    /// Dedicated GPU VRAM. Pool 1 mandatory device allocations MUST fit in `vram_cap_bytes`
    /// even when `vram_cap_bytes == 0` (never silently falls back to `sys_ram`).
    DiscreteVram,
    /// Unified Memory Architecture (iGPU / Apple Silicon / APU) sharing physical RAM.
    UmaUnified,
    /// Host CPU compute executing directly out of `sys_ram`.
    CpuRam,
}

/// Hardware capacity report for a single unit on an Island.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnitHardwareReport {
    /// Physical total capacity in bytes.
    pub total_bytes: u64,
    /// Live free capacity in bytes at probe time.
    pub free_bytes: u64,
    /// Stable device identifier (PCI bus ID, driver UUID, or DXGI LUID) for compute units.
    #[serde(default)]
    pub device_id: Option<String>,
    /// Approximate memory bandwidth in GB/s (legacy field; superseded by `est_bw_bps` when set).
    #[serde(default)]
    pub bw_gbps: Option<f64>,
    /// Probed or estimated memory bandwidth in **bytes/sec** (must be `> 0` when provided).
    #[serde(default)]
    pub est_bw_bps: Option<u64>,
    /// Explicit probed adapter ID (e.g. `"cuda:0"`, `"vulkan:0"`, `"metal:0"`).
    #[serde(default)]
    pub adapter_id: Option<String>,
    /// Explicit compute backend name (e.g. `"cuda"`, `"vulkan"`, `"metal"`).
    #[serde(default)]
    pub backend: Option<String>,
    /// Explicit backend-local device index (e.g. `0`, `1`).
    #[serde(default)]
    pub device_index: Option<usize>,
    /// Optional backing filesystem volume identifier for `cache_dir` free-space deduplication.
    #[serde(default)]
    pub volume_id: Option<String>,
    /// Optional explicit per-unit compute backing (takes precedence over legacy island `is_uma`).
    #[serde(default)]
    pub backing: Option<ComputeBacking>,
}

impl UnitHardwareReport {
    pub fn new(total_bytes: u64, free_bytes: u64) -> Self {
        Self {
            total_bytes,
            free_bytes,
            device_id: None,
            bw_gbps: None,
            est_bw_bps: None,
            adapter_id: None,
            backend: None,
            device_index: None,
            volume_id: None,
            backing: None,
        }
    }

    pub fn with_device(mut self, device_id: impl Into<String>, bw_gbps: f64) -> Self {
        self.device_id = Some(device_id.into());
        self.bw_gbps = Some(bw_gbps);
        self
    }

    pub fn with_bw_bps(mut self, est_bw_bps: u64) -> Self {
        self.est_bw_bps = Some(est_bw_bps);
        self
    }

    pub fn with_adapter(
        mut self,
        adapter_id: impl Into<String>,
        backend: impl Into<String>,
        device_index: usize,
    ) -> Self {
        self.adapter_id = Some(adapter_id.into());
        self.backend = Some(backend.into());
        self.device_index = Some(device_index);
        self
    }

    pub fn with_volume(mut self, volume_id: impl Into<String>) -> Self {
        self.volume_id = Some(volume_id.into());
        self
    }

    pub fn with_backing(mut self, backing: ComputeBacking) -> Self {
        self.backing = Some(backing);
        self
    }
}

/// Hardware report for one Island, including per-unit live total/free bytes,
/// stable device UUID/PCI ID mapping, UMA indicator, and active-stage slot limit.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct IslandHardwareReport {
    /// Per-unit hardware reports keyed by unit name in `[islands.<id>.units]`.
    #[serde(default)]
    pub units: BTreeMap<String, UnitHardwareReport>,
    /// Stable logical compute ID (`"gpu1"`, `"gpu2"`, `"igpu"`, etc.) -> PCI bus ID / UUID.
    #[serde(default)]
    pub compute_devices: BTreeMap<String, String>,
    /// True when GPU units on this island use Unified Memory Architecture (UMA) sharing
    /// the island's physical RAM pool.
    #[serde(default)]
    pub is_uma: bool,
    /// Optional probed operating system identifier (`"ios"`, `"android"`, `"macos"`, `"linux"`,
    /// `"windows"`), used to apply iOS Metal file-backed working-set headroom without altering
    /// Android or desktop UMA clamping.
    #[serde(default)]
    pub os: Option<String>,
    /// Optional explicit physical host RAM ceiling (total / live free).
    #[serde(default)]
    pub shared_ram_total_bytes: Option<u64>,
    #[serde(default)]
    pub shared_ram_free_bytes: Option<u64>,
    /// Optional maximum number of concurrently active stages this island's agent can host
    /// (e.g. `Some(1)` for single-slot remote Island Agents; `None` = unlimited).
    #[serde(default)]
    pub max_active_stages: Option<u32>,
    /// Optional per-stage file-backed `mmap` ceiling in bytes (defaults to `5 GiB` on iOS/iPadOS
    /// when unset; set explicitly when extended virtual addressing raises the ceiling).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_mmap_file_bytes: Option<u64>,
    /// Optional per-island host RAM cap populated by the Windows WDDM guard without mutating raw
    /// `shared_ram_free_bytes` or per-unit `free_bytes` (so `LeaveMargin` is never double-counted
    /// and repeated guard application stays idempotent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wddm_ram_cap_bytes: Option<u64>,
    /// Optional per-island WDDM base shared-segment reserve in bytes recorded by
    /// `apply_wddm_guard_to_island` (e.g. from host-local `ACCORD_WDDM_SHARED_RESERVE_MIB`)
    /// so subsequent `resolve_island_budget` calls preserve the configured reserve even when
    /// `--ram-budget` or `--ram-keep` overrides recompute the WDDM cap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wddm_shared_reserve_bytes: Option<u64>,
}

impl IslandHardwareReport {
    /// Attach a probed operating system name (e.g. `"ios"`, `"android"`, `"macos"`).
    pub fn with_os(mut self, os: impl Into<String>) -> Self {
        self.os = Some(os.into());
        self
    }

    /// Returns `true` when this island's probed OS is iOS / iPadOS.
    pub fn is_ios(&self) -> bool {
        self.os
            .as_deref()
            .is_some_and(|o| o.eq_ignore_ascii_case("ios") || o.eq_ignore_ascii_case("ipados"))
    }

    /// Effective per-stage file-backed `mmap` ceiling in bytes (`Some(5 GiB)` by default on
    /// iOS/iPadOS unless explicitly overridden; `None` on desktop/Android unless set).
    pub fn effective_max_mmap_file_bytes(&self) -> Option<u64> {
        self.max_mmap_file_bytes
            .or_else(|| self.is_ios().then_some(crate::hardware::IOS_DEFAULT_MAX_MMAP_FILE_BYTES))
    }

    /// Clamp a resolved island physical RAM ceiling against `wddm_ram_cap_bytes` when set.
    pub fn apply_wddm_ram_cap(&self, cap_bytes: u64) -> u64 {
        match self.wddm_ram_cap_bytes {
            Some(wddm_cap) => cap_bytes.min(wddm_cap),
            None => cap_bytes,
        }
    }
}

/// Public planning options locked by the Accord v0.1 cross-crate contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanOptions {
    /// Resident KV / SSM / QSA state bytes per layer **per visit**.
    pub per_visit_kv_bytes: u64,
    /// Mandatory per-stage device scratch & pre-window snapshot bytes.
    pub scratch_and_snapshot_bytes: u64,
    /// Allow missing hardware reports to use conservative offline defaults (explicitly supplied
    /// hardware reports are ALWAYS honored, including `free_bytes == 0`).
    pub offline_estimate: bool,
}

/// Extended planning options separating device vs host staging peaks and external drafter bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetailedPlanOptions {
    pub per_visit_kv_bytes: u64,
    /// Device-side mandatory scratch & pre-window snapshot bytes (charged to VRAM on discrete GPUs).
    pub device_scratch_and_snapshot_bytes: u64,
    /// Optional per-layer device snapshot/recurrent scratch bytes scaled by each stage's `(b - a)`
    /// layer count (instead of charging full `model.n_layers` snapshot scratch to every stage).
    #[serde(default)]
    pub per_layer_snapshot_bytes: u64,
    /// Host-side pinned wire staging & Save/Restore buffer peak bytes per active stage
    /// (charged to the island's physical RAM pool).
    pub host_staging_and_snapshot_bytes: u64,
    /// Additional output-owner stage reservation for an external speculative drafter artifact
    /// (embedded MTP tensors are already folded into `model.output_head_bytes`). Charged to
    /// Stage 0 when `output_at_head` is `true`, otherwise to the final stage.
    pub external_drafter_bytes: u64,
    /// When `true`, reject planning if `external_drafter_bytes == 0`.
    pub external_drafter_required: bool,
    /// When `true` (`HeadOutput` / U-turn topology), charge `output_head_bytes` (`output.weight`
    /// + `output_norm` + built-in MTP) and `external_drafter_bytes` to Stage 0 (`a == 0`) instead
    /// of Stage `N-1`, and evaluate Stage `N-1` (`a > 0`) as a pure `SliceRole::Stage`.
    #[serde(default)]
    pub output_at_head: bool,
    /// Allow missing hardware reports to synthesize offline defaults (supplied reports are honored).
    pub offline_estimate: bool,
}

impl From<PlanOptions> for DetailedPlanOptions {
    fn from(o: PlanOptions) -> Self {
        Self {
            per_visit_kv_bytes: o.per_visit_kv_bytes,
            device_scratch_and_snapshot_bytes: o.scratch_and_snapshot_bytes,
            per_layer_snapshot_bytes: 0,
            host_staging_and_snapshot_bytes: 0,
            external_drafter_bytes: 0,
            external_drafter_required: false,
            output_at_head: false,
            offline_estimate: o.offline_estimate,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum StageRole {
    Leader,
    Worker,
}

/// Exact 4-pool memory and storage usage breakdown for a single assigned stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FourPoolUsage {
    /// Pool 1: mandatory device/UMA resident (`embed_bytes` on Head, `output_head_bytes` +
    /// external drafter on the output-owning stage, dense layer weights, per-visit KV/SSM/QSA
    /// state, device scratch).
    pub resident_mandatory_bytes: u64,
    /// Output-owning stage external drafter footprint included in `resident_mandatory_bytes`.
    #[serde(default)]
    pub external_drafter_bytes: u64,
    /// Host-side pinned wire staging / Save-Restore peak charged to island physical RAM.
    #[serde(default)]
    pub host_staging_bytes: u64,
    /// Pool 2a: sparse MoE routed experts placed in VRAM.
    pub moe_experts_vram_bytes: u64,
    /// Pool 2b: sparse MoE routed experts placed in bound host `sys_ram`.
    pub moe_experts_ram_bytes: u64,
    /// Pool 3a: dictionary / PLE table bytes placed in VRAM.
    pub dictionary_vram_bytes: u64,
    /// Pool 3b: dictionary / PLE table bytes placed in bound host `sys_ram`.
    pub dictionary_ram_bytes: u64,
    /// Pool 4: persistent sliced GGUF artifact bytes written to bound `cache_dir`
    /// (including GGUF header, metadata, tensor descriptors, and alignment padding).
    pub persistent_cache_bytes: u64,
    /// Pool 4b: weights or dictionary tables spilled to disk/NVMe storage beyond RAM/VRAM caps.
    #[serde(default)]
    pub disk_spill_bytes: u64,
}

impl FourPoolUsage {
    pub fn total_memory_bytes(self) -> u64 {
        self.resident_mandatory_bytes
            .saturating_add(self.host_staging_bytes)
            .saturating_add(self.moe_experts_vram_bytes)
            .saturating_add(self.moe_experts_ram_bytes)
            .saturating_add(self.dictionary_vram_bytes)
            .saturating_add(self.dictionary_ram_bytes)
    }
}

/// Assigned contiguous layer slice and resource reservations for one compute stage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StageAssignment {
    pub stage_id: String,
    pub island_id: String,
    pub compute_id: String,
    pub address: String,
    pub role: StageRole,
    pub backing: ComputeBacking,
    pub tier: u32,
    pub is_uma: bool,
    pub device_id: Option<String>,
    #[serde(default)]
    pub adapter_id: Option<String>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub device_index: usize,
    #[serde(default)]
    pub est_bw_bps: u64,
    pub first_layer: usize,
    pub end_layer: usize,
    pub pools: FourPoolUsage,
    pub vram_used_bytes: u64,
    pub ram_used_bytes: u64,
    pub vram_cap_bytes: u64,
    pub ram_cap_bytes: u64,
    pub cache_cap_bytes: Option<u64>,
    pub compute_work: u64,
}

impl StageAssignment {
    pub fn layer_count(&self) -> usize {
        self.end_layer.saturating_sub(self.first_layer)
    }

    /// Estimated bytes spilled to disk/NVMe storage (planner-recorded cache spill or weight
    /// footprint exceeding configured VRAM + RAM caps, excluding wire host staging).
    pub fn disk_spill_bytes(&self) -> u64 {
        let weight_ram = self
            .ram_used_bytes
            .saturating_sub(self.pools.host_staging_bytes);
        let over_cap = self
            .vram_used_bytes
            .saturating_add(weight_ram)
            .saturating_sub(self.vram_cap_bytes.saturating_add(self.ram_cap_bytes));
        self.pools.disk_spill_bytes.max(over_cap)
    }
}

/// Aggregated physical RAM pool peak consumption for one Island.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IslandPoolSummary {
    pub island_id: String,
    pub is_uma: bool,
    pub physical_ram_peak_bytes: u64,
    pub physical_ram_cap_bytes: u64,
    pub session_cache_reserved_bytes: u64,
    /// Resolved per-unit `SysRam` caps keyed by unit ID (used by stage coalescing to deduplicate
    /// mixed `auto` and dedicated RAM units without double-counting or under-counting).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub ram_unit_caps_bytes: BTreeMap<String, u64>,
}

/// Complete contiguous multi-stage execution plan produced by `plan_cluster_stages`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StagePlan {
    pub arch: String,
    pub total_layers: usize,
    pub loop_range: Option<(usize, usize)>,
    pub loop_visits: u32,
    pub active_max_tier: u32,
    pub stages: Vec<StageAssignment>,
    pub island_pools: BTreeMap<String, IslandPoolSummary>,
    pub bypassed_stages: Vec<String>,
    pub bypassed_islands: Vec<String>,
    /// True when this multi-stage plan budgeted `output_head_bytes` and `external_drafter_bytes`
    /// on Stage 0 (`HeadOutput`) rather than Stage `N-1` (`TailOutput`).
    #[serde(default)]
    pub output_at_head: bool,
}
