//! Windows WDDM Shared Segment Guard & `<= 64 GiB` everyday-desktop RAM protection.
//!
//! On Windows WDDM hosts with one or more discrete GPUs:
//! 1. Pinned host memory (`cudaHostAlloc` / `VirtualLock`) shares the WDDM shared GPU memory
//!    segment (hard-capped by Windows at 50% of physical RAM). Exhausting that segment causes
//!    subsequent GPU allocations (`cudaMalloc` / Vulkan device-local fallback) to fail even when
//!    total system RAM looks free. Reserving `DEFAULT_WDDM_SHARED_RESERVE_BYTES` (`2048 MiB`, plus
//!    `EXTRA_GPU_WDDM_RESERVE_BYTES` per additional discrete GPU) keeps WDDM headroom intact.
//! 2. On everyday desktop PCs with `<= 64 GiB` physical RAM, pinning full model weights in host
//!    RAM starves desktop apps and triggers OS pagefile thrashing; capping default host RAM to
//!    the safe WDDM pinned ceiling steers the DP planner to offload overflow stages to peer
//!    workers while keeping explicit user budget overrides possible with clear advisories.

use crate::types::{
    ComputeBacking, DetailedPlanOptions, IslandHardwareReport, StagePlan, UnitHardwareReport,
};
use accord_config::NormalizedCluster;
use accord_gguf::{ModelSummary, ParsedShard};
use std::collections::BTreeMap;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

/// Default WDDM shared-segment safety reserve (`2048 MiB`) for a single discrete GPU on Windows.
pub const DEFAULT_WDDM_SHARED_RESERVE_BYTES: u64 = 2048 * MIB;

/// Additional WDDM shared-segment reserve (`1024 MiB`) per extra discrete GPU on multi-GPU Windows hosts.
pub const EXTRA_GPU_WDDM_RESERVE_BYTES: u64 = 1024 * MIB;

/// Physical RAM ceiling (`64 GiB`) at or below which everyday-desktop pinning protection activates.
pub const EVERYDAY_DESKTOP_RAM_THRESHOLD_BYTES: u64 = 64 * GIB;

/// Configuration for the Windows WDDM shared-segment guard and `<= 64 GiB` everyday-PC cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WddmGuardConfig {
    /// True when the target island runs Windows WDDM.
    pub is_windows: bool,
    /// Base shared-segment reserve for the first discrete GPU (default `2048 MiB`).
    pub shared_reserve_bytes: u64,
    /// Extra shared-segment reserve per additional discrete GPU (default `1024 MiB`).
    pub extra_gpu_reserve_bytes: u64,
    /// Physical RAM threshold (`<= 64 GiB`) activating everyday-desktop pin protection.
    pub everyday_ram_threshold_bytes: u64,
    /// When `true`, clamp default host RAM cap on `<= 64 GiB` Windows hosts to the safe WDDM
    /// 50%-minus-reserve pinned ceiling so the planner prioritizes peer-worker stage offloading.
    /// Set `false` when the user explicitly configured a custom host RAM budget override.
    pub enforce_everyday_pin_ceiling: bool,
}

impl Default for WddmGuardConfig {
    fn default() -> Self {
        Self::windows_default()
    }
}

impl WddmGuardConfig {
    pub const fn windows_default() -> Self {
        Self {
            is_windows: true,
            shared_reserve_bytes: DEFAULT_WDDM_SHARED_RESERVE_BYTES,
            extra_gpu_reserve_bytes: EXTRA_GPU_WDDM_RESERVE_BYTES,
            everyday_ram_threshold_bytes: EVERYDAY_DESKTOP_RAM_THRESHOLD_BYTES,
            enforce_everyday_pin_ceiling: true,
        }
    }

    pub const fn non_windows() -> Self {
        Self {
            is_windows: false,
            shared_reserve_bytes: DEFAULT_WDDM_SHARED_RESERVE_BYTES,
            extra_gpu_reserve_bytes: EXTRA_GPU_WDDM_RESERVE_BYTES,
            everyday_ram_threshold_bytes: EVERYDAY_DESKTOP_RAM_THRESHOLD_BYTES,
            enforce_everyday_pin_ceiling: false,
        }
    }

    /// Construct guard config from a probed OS name (`"windows"` vs `"linux"` / `"macos"`).
    ///
    /// Pure/side-effect-free: never reads the local host's `ACCORD_WDDM_SHARED_RESERVE_MIB`
    /// environment variable so remote Windows islands are never mutated by host-local settings.
    pub fn for_os(os: &str) -> Self {
        if os.eq_ignore_ascii_case("windows") {
            Self::windows_default()
        } else {
            Self::non_windows()
        }
    }

    /// Construct guard config for the **local** host island, honoring the optional
    /// `ACCORD_WDDM_SHARED_RESERVE_MIB` environment variable when `os` is Windows.
    pub fn for_local_os(os: &str) -> Self {
        let mut cfg = Self::for_os(os);
        if cfg.is_windows
            && let Ok(raw) = std::env::var("ACCORD_WDDM_SHARED_RESERVE_MIB")
            && let Ok(mib) = raw.trim().parse::<u64>()
        {
            cfg.shared_reserve_bytes = mib.saturating_mul(MIB);
        }
        cfg
    }
}

/// Result of applying Windows WDDM shared-segment and `<= 64 GiB` everyday-PC guards to one island.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WddmIslandAssessment {
    pub island_id: String,
    pub discrete_gpu_count: usize,
    pub wddm_reserve_bytes: u64,
    pub safe_pinned_ceiling_bytes: u64,
    pub original_free_ram_bytes: u64,
    pub guarded_free_ram_bytes: u64,
    pub everyday_64gib_guard_active: bool,
    pub prefer_remote_offload: bool,
    pub advisories: Vec<String>,
}

/// Compute the WDDM shared-segment reserve for `discrete_gpu_count` discrete GPUs on Windows.
pub const fn compute_wddm_reserve_bytes(discrete_gpu_count: usize, cfg: &WddmGuardConfig) -> u64 {
    if !cfg.is_windows || discrete_gpu_count == 0 {
        return 0;
    }
    let extra = (discrete_gpu_count.saturating_sub(1) as u64)
        .saturating_mul(cfg.extra_gpu_reserve_bytes);
    cfg.shared_reserve_bytes.saturating_add(extra)
}

/// Compute the safe Windows WDDM pinned host memory ceiling (`50% * physical_ram - wddm_reserve`).
pub const fn compute_wddm_safe_pinned_ceiling(
    ram_total_bytes: u64,
    wddm_reserve_bytes: u64,
) -> u64 {
    (ram_total_bytes / 2).saturating_sub(wddm_reserve_bytes)
}

fn island_is_windows(hw: &IslandHardwareReport, cfg: &WddmGuardConfig) -> bool {
    if !cfg.is_windows {
        return false;
    }
    match hw.os.as_deref() {
        Some(os) => os.eq_ignore_ascii_case("windows"),
        None => true,
    }
}

fn is_discrete_gpu_unit(unit_id: &str, u: &UnitHardwareReport, island_is_uma: bool) -> bool {
    match u.backing {
        Some(ComputeBacking::DiscreteVram) => true,
        Some(ComputeBacking::UmaUnified | ComputeBacking::CpuRam) => false,
        None => {
            let lower = unit_id.to_ascii_lowercase();
            let compute_id = lower.strip_suffix("_vram").unwrap_or(lower.as_str());
            !island_is_uma
                && compute_id != "igpu"
                && compute_id != "metal"
                && (lower.ends_with("_vram")
                    || lower.starts_with("gpu")
                    || u.backend
                        .as_deref()
                        .is_some_and(|b| b.eq_ignore_ascii_case("cuda")))
        }
    }
}

fn is_host_sys_ram_unit(unit_id: &str, u: &UnitHardwareReport) -> bool {
    if matches!(u.backing, Some(ComputeBacking::DiscreteVram)) {
        return false;
    }
    accord_config::is_sys_ram_unit_name(unit_id)
}

fn island_ram_total_bytes(hw: &IslandHardwareReport) -> u64 {
    hw.shared_ram_total_bytes.unwrap_or_else(|| {
        hw.units
            .iter()
            .filter(|(id, u)| is_host_sys_ram_unit(id, u))
            .map(|(_, u)| u.total_bytes)
            .max()
            .unwrap_or(0)
    })
}

/// Apply Windows WDDM shared-segment reservation (`2048 MiB` default, multi-GPU scaled) and
/// `<= 64 GiB` everyday-desktop pinning protection to a single island's hardware report.
///
/// Records the resulting cap in `hw.wddm_ram_cap_bytes` without mutating raw `shared_ram_free_bytes`
/// or unit `free_bytes`, keeping repeated calls idempotent and preventing double-counting when
/// `LeaveMargin` budgets are later resolved during hardware resolution.
pub fn apply_wddm_guard_to_island(
    island_id: &str,
    hw: &mut IslandHardwareReport,
    cfg: &WddmGuardConfig,
) -> WddmIslandAssessment {
    let discrete_gpu_count = hw
        .units
        .iter()
        .filter(|(id, u)| is_discrete_gpu_unit(id, u, hw.is_uma))
        .count();

    let ram_total = island_ram_total_bytes(hw);
    let orig_free = hw.shared_ram_free_bytes.unwrap_or_else(|| {
        hw.units
            .iter()
            .filter(|(id, u)| is_host_sys_ram_unit(id, u))
            .map(|(_, u)| u.free_bytes)
            .max()
            .unwrap_or(0)
    });

    let effective_cfg = if island_is_windows(hw, cfg) {
        *cfg
    } else {
        WddmGuardConfig::non_windows()
    };
    hw.wddm_shared_reserve_bytes = effective_cfg
        .is_windows
        .then_some(effective_cfg.shared_reserve_bytes);
    let reserve = compute_wddm_reserve_bytes(discrete_gpu_count, &effective_cfg);
    if reserve == 0 {
        hw.wddm_ram_cap_bytes = None;
        return WddmIslandAssessment {
            island_id: island_id.to_string(),
            discrete_gpu_count,
            wddm_reserve_bytes: 0,
            safe_pinned_ceiling_bytes: orig_free,
            original_free_ram_bytes: orig_free,
            guarded_free_ram_bytes: orig_free,
            everyday_64gib_guard_active: false,
            prefer_remote_offload: false,
            advisories: Vec::new(),
        };
    }

    let safe_pin_ceiling = compute_wddm_safe_pinned_ceiling(ram_total, reserve);
    let everyday_64gib = ram_total > 0 && ram_total <= effective_cfg.everyday_ram_threshold_bytes;
    let mut guarded_free = orig_free.saturating_sub(reserve);
    let mut advisories = Vec::new();

    if discrete_gpu_count > 1 {
        advisories.push(format!(
            "island '{island_id}': Windows WDDM multi-GPU ({discrete_gpu_count} discrete GPUs) \
             reserves {} MiB shared segment to protect secondary device allocations",
            reserve / MIB
        ));
    }

    if everyday_64gib {
        if effective_cfg.enforce_everyday_pin_ceiling && guarded_free > safe_pin_ceiling {
            guarded_free = safe_pin_ceiling;
        }
        advisories.push(format!(
            "island '{island_id}': Windows <= 64 GiB desktop host ({} GiB RAM) — WDDM shared-segment \
             pinned ceiling is {} MiB (reserve {} MiB); prefer offloading excess layers to peer \
             workers rather than pinning full weights in host RAM",
            ram_total / GIB,
            safe_pin_ceiling / MIB,
            reserve / MIB
        ));
    }

    hw.wddm_ram_cap_bytes = Some(guarded_free);

    WddmIslandAssessment {
        island_id: island_id.to_string(),
        discrete_gpu_count,
        wddm_reserve_bytes: reserve,
        safe_pinned_ceiling_bytes: safe_pin_ceiling,
        original_free_ram_bytes: orig_free,
        guarded_free_ram_bytes: guarded_free,
        everyday_64gib_guard_active: everyday_64gib,
        prefer_remote_offload: everyday_64gib,
        advisories,
    }
}

/// Apply Windows WDDM guard to Windows islands in `hw_map`, skipping non-Windows islands based
/// on each island's probed `hw.os`.
pub fn apply_wddm_guard_to_hardware(
    hw_map: &mut BTreeMap<String, IslandHardwareReport>,
    cfg: &WddmGuardConfig,
) -> Vec<WddmIslandAssessment> {
    hw_map
        .iter_mut()
        .map(|(id, hw)| apply_wddm_guard_to_island(id, hw, cfg))
        .collect()
}

/// Audit a planned [`StagePlan`] against Windows WDDM shared-segment and `<= 64 GiB` desktop limits.
pub fn audit_stage_plan_wddm(
    plan: &StagePlan,
    hw_map: &BTreeMap<String, IslandHardwareReport>,
    cfg: &WddmGuardConfig,
) -> Vec<String> {
    if !cfg.is_windows {
        return Vec::new();
    }
    let mut warnings = Vec::new();
    for (island_id, pool) in &plan.island_pools {
        let Some(hw) = hw_map.get(island_id) else {
            continue;
        };
        if !island_is_windows(hw, cfg) {
            continue;
        }
        let discrete_gpus = hw
            .units
            .iter()
            .filter(|(id, u)| is_discrete_gpu_unit(id, u, hw.is_uma))
            .count();
        let reserve = compute_wddm_reserve_bytes(discrete_gpus, cfg);
        if reserve == 0 {
            continue;
        }
        let ram_total = island_ram_total_bytes(hw);
        if ram_total == 0 {
            continue;
        }
        let safe_pin = compute_wddm_safe_pinned_ceiling(ram_total, reserve);
        if pool.physical_ram_peak_bytes > safe_pin {
            warnings.push(format!(
                "warning: island '{island_id}' planned host RAM peak ({} MiB) exceeds Windows WDDM \
                 50% safe pinned ceiling ({} MiB, reserve {} MiB); avoid full-weight pinning and \
                 prefer offloading layers to a peer worker",
                pool.physical_ram_peak_bytes / MIB,
                safe_pin / MIB,
                reserve / MIB
            ));
        }
    }
    warnings
}

/// Plan cluster stages with Windows WDDM shared-segment protection applied to a cloned hardware map.
pub fn plan_cluster_stages_with_wddm_guard(
    model: &ModelSummary,
    shards: Option<&[ParsedShard]>,
    cluster: &NormalizedCluster,
    hw: &BTreeMap<String, IslandHardwareReport>,
    opts: &DetailedPlanOptions,
    cfg: &WddmGuardConfig,
) -> anyhow::Result<(StagePlan, Vec<WddmIslandAssessment>, Vec<String>)> {
    let mut guarded_hw = hw.clone();
    let assessments = apply_wddm_guard_to_hardware(&mut guarded_hw, cfg);
    let plan = crate::plan_cluster_stages_detailed(model, shards, cluster, &guarded_hw, opts)?;
    let plan_warnings = audit_stage_plan_wddm(&plan, hw, cfg);
    Ok((plan, assessments, plan_warnings))
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_config::ClusterConfig;
    use accord_gguf::LayerFootprint;

    #[test]
    fn wddm_guard_reserves_shared_segment_for_single_and_multi_gpu_and_skips_non_windows() {
        let mut units = BTreeMap::new();
        units.insert(
            "gpu1_vram".into(),
            UnitHardwareReport::new(16 * GIB, 14 * GIB).with_backing(ComputeBacking::DiscreteVram),
        );
        units.insert("sys_ram".into(), UnitHardwareReport::new(128 * GIB, 80 * GIB));
        let mut hw = IslandHardwareReport {
            units,
            compute_devices: BTreeMap::new(),
            is_uma: false,
            os: None,
            shared_ram_total_bytes: Some(128 * GIB),
            shared_ram_free_bytes: Some(80 * GIB),
            max_active_stages: None,
            ..Default::default()
        };

        // Non-Windows: strict no-op (also when hw.os is explicitly linux/macos).
        let mut linux_hw = hw.clone();
        let linux_res =
            apply_wddm_guard_to_island("pc", &mut linux_hw, &WddmGuardConfig::non_windows());
        assert_eq!(linux_res.wddm_reserve_bytes, 0);
        assert_eq!(linux_hw.wddm_ram_cap_bytes, None);
        assert_eq!(linux_hw.shared_ram_free_bytes, Some(80 * GIB));

        // 128 GiB Windows single-GPU: sets 2048 MiB WDDM reserve cap without mutating raw free_bytes.
        let win_cfg = WddmGuardConfig::windows_default();
        let res1 = apply_wddm_guard_to_island("pc", &mut hw, &win_cfg);
        assert_eq!(res1.discrete_gpu_count, 1);
        assert_eq!(res1.wddm_reserve_bytes, 2048 * MIB);
        assert!(!res1.everyday_64gib_guard_active);
        assert_eq!(res1.guarded_free_ram_bytes, 80 * GIB - 2048 * MIB);
        assert_eq!(hw.wddm_ram_cap_bytes, Some(80 * GIB - 2048 * MIB));
        assert_eq!(hw.shared_ram_free_bytes, Some(80 * GIB));
        assert_eq!(hw.units["sys_ram"].free_bytes, 80 * GIB);
        assert_eq!(hw.units["gpu1_vram"].free_bytes, 14 * GIB);

        // Idempotent: applying a second time does not subtract the reserve twice.
        let res1_again = apply_wddm_guard_to_island("pc", &mut hw, &win_cfg);
        assert_eq!(res1_again, res1);
        assert_eq!(hw.wddm_ram_cap_bytes, Some(80 * GIB - 2048 * MIB));

        // Multi-GPU Windows (2 discrete GPUs): reserves 2048 + 1024 = 3072 MiB + advisory.
        // Adding `igpu_vram` (backing=None) must NOT be counted as a 3rd discrete GPU.
        hw.units.insert(
            "gpu2_vram".into(),
            UnitHardwareReport::new(16 * GIB, 14 * GIB).with_backing(ComputeBacking::DiscreteVram),
        );
        hw.units.insert("igpu_vram".into(), UnitHardwareReport::new(8 * GIB, 8 * GIB));
        let res2 = apply_wddm_guard_to_island("pc", &mut hw, &win_cfg);
        assert_eq!(res2.discrete_gpu_count, 2);
        assert_eq!(res2.wddm_reserve_bytes, 3072 * MIB);
        assert_eq!(hw.wddm_ram_cap_bytes, Some(80 * GIB - 3072 * MIB));
        assert!(res2.advisories.iter().any(|a| a.contains("multi-GPU")));
    }

    #[test]
    fn wddm_guard_skips_non_windows_islands_and_avoids_leave_margin_double_counting() {
        let toml = r#"
        [cluster]
        host = "win"
        leader = "win.gpu1"
        [islands.win]
        address = "192.0.2.10:30550"
        [islands.win.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        sys_ram = { use = true, by = "gpu1", budget = "-20GiB" }
        [islands.lin]
        address = "192.0.2.11:30550"
        [islands.lin.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        ram = { use = true, by = "gpu1", budget = "32GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let mut hw_map = BTreeMap::from([
            (
                "win".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([
                        (
                            "gpu1_vram".into(),
                            UnitHardwareReport::new(16 * GIB, 14 * GIB)
                                .with_device("0000:01:00.0", 500.0)
                                .with_backing(ComputeBacking::DiscreteVram),
                        ),
                        ("sys_ram".into(), UnitHardwareReport::new(128 * GIB, 44 * GIB)),
                    ]),
                    os: Some("windows".into()),
                    shared_ram_total_bytes: Some(128 * GIB),
                    shared_ram_free_bytes: Some(44 * GIB),
                    ..Default::default()
                },
            ),
            (
                "lin".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([
                        (
                            "gpu1_vram".into(),
                            UnitHardwareReport::new(16 * GIB, 14 * GIB)
                                .with_device("0000:02:00.0", 500.0)
                                .with_backing(ComputeBacking::DiscreteVram),
                        ),
                        ("ram".into(), UnitHardwareReport::new(64 * GIB, 40 * GIB)),
                    ]),
                    os: Some("linux".into()),
                    shared_ram_total_bytes: Some(64 * GIB),
                    shared_ram_free_bytes: Some(40 * GIB),
                    ..Default::default()
                },
            ),
        ]);

        let mut cfg = WddmGuardConfig::windows_default();
        cfg.enforce_everyday_pin_ceiling = false;
        let _ = apply_wddm_guard_to_hardware(&mut hw_map, &cfg);
        // Linux worker must remain completely untouched even when called with windows_default().
        assert_eq!(hw_map["lin"].wddm_ram_cap_bytes, None);
        assert_eq!(hw_map["win"].wddm_ram_cap_bytes, Some(42 * GIB));

        // 44 GiB free with LeaveMargin(-20GiB) must yield 24 GiB (NOT 22 GiB double-counted!).
        let model = ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 1,
            head_and_embed_bytes: GIB,
            layers: vec![LayerFootprint {
                layer: 0,
                dense_bytes: GIB,
                routed_expert_bytes: 0,
            }],
            hidden_dim: 4096,
            hc_n: 1,
            loop_visits: 1,
            ..Default::default()
        };
        let plan = crate::plan_cluster_stages_detailed(
            &model,
            None,
            &cluster,
            &hw_map,
            &DetailedPlanOptions::default(),
        )
        .unwrap();
        assert_eq!(plan.island_pools["win"].physical_ram_cap_bytes, 24 * GIB);

        // `for_os` must NOT read host env var (remote Windows island stays at default 2048 MiB).
        let remote_cfg = WddmGuardConfig::for_os("windows");
        assert_eq!(remote_cfg.shared_reserve_bytes, DEFAULT_WDDM_SHARED_RESERVE_BYTES);

        // Unit matching: `ram` matches, `my_sys_ram_cache` does NOT match.
        let dummy = UnitHardwareReport::new(16 * GIB, 16 * GIB);
        assert!(is_host_sys_ram_unit("ram", &dummy));
        assert!(is_host_sys_ram_unit("RAM", &dummy));
        assert!(!is_host_sys_ram_unit("my_sys_ram_cache", &dummy));
    }

    #[test]
    fn wddm_64gib_everyday_guard_caps_host_pinning_and_steers_offload_to_peer_worker() {
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        sys_ram = { use = true, by = "gpu1", budget = "42GiB" }
        [islands.peer]
        address = "192.0.2.20:30550"
        [islands.peer.units]
        gpu1_vram = { use = true, budget = "16GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();

        let mut pc_units = BTreeMap::new();
        pc_units.insert(
            "gpu1_vram".into(),
            UnitHardwareReport::new(16 * GIB, 14 * GIB)
                .with_device("0000:01:00.0", 500.0)
                .with_backing(ComputeBacking::DiscreteVram),
        );
        pc_units.insert("sys_ram".into(), UnitHardwareReport::new(64 * GIB, 48 * GIB));
        let mut peer_units = BTreeMap::new();
        peer_units.insert(
            "gpu1_vram".into(),
            UnitHardwareReport::new(16 * GIB, 16 * GIB)
                .with_device("0000:02:00.0", 350.0)
                .with_backing(ComputeBacking::DiscreteVram),
        );

        let hw_map = BTreeMap::from([
            (
                "pc".to_string(),
                IslandHardwareReport {
                    units: pc_units,
                    compute_devices: BTreeMap::new(),
                    is_uma: false,
                    os: None,
                    shared_ram_total_bytes: Some(64 * GIB),
                    shared_ram_free_bytes: Some(48 * GIB),
                    max_active_stages: None,
                    ..Default::default()
                },
            ),
            (
                "peer".to_string(),
                IslandHardwareReport {
                    units: peer_units,
                    compute_devices: BTreeMap::new(),
                    is_uma: false,
                    os: None,
                    shared_ram_total_bytes: Some(32 * GIB),
                    shared_ram_free_bytes: Some(28 * GIB),
                    max_active_stages: Some(1),
                    ..Default::default()
                },
            ),
        ]);

        // 8 layers * (1 GiB dense + 4 GiB MoE experts) = 40 GiB weights (> 30 GiB safe WDDM pin cap).
        let model = ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 8,
            head_and_embed_bytes: 1 * GIB,
            embed_bytes: 0,
            output_head_bytes: 0,
            tied_word_embeddings: false,
            dictionary_table_bytes: 0,
            layers: (0..8)
                .map(|i| LayerFootprint {
                    layer: i,
                    dense_bytes: 1 * GIB,
                    routed_expert_bytes: 4 * GIB,
                })
                .collect(),
            shard_paths: vec![],
            hidden_dim: 4096,
            hc_n: 1,
            loop_range: None,
            loop_visits: 1,
            has_qsa_indexer: false,
            has_mtp_nextn: false,
            max_ple_layer: None,
            shard_digests: vec![],
            ..Default::default()
        };

        let mut guarded_hw = hw_map.clone();
        let pc_assessment = apply_wddm_guard_to_island(
            "pc",
            guarded_hw.get_mut("pc").unwrap(),
            &WddmGuardConfig::windows_default(),
        );
        assert!(pc_assessment.everyday_64gib_guard_active);
        assert!(pc_assessment.prefer_remote_offload);
        assert_eq!(pc_assessment.safe_pinned_ceiling_bytes, 30 * GIB);
        assert_eq!(pc_assessment.guarded_free_ram_bytes, 30 * GIB);

        let plan = crate::plan_cluster_stages_detailed(
            &model,
            None,
            &cluster,
            &guarded_hw,
            &DetailedPlanOptions::default(),
        )
        .unwrap();
        assert_eq!(
            plan.stages.len(),
            2,
            "64 GiB WDDM guard must steer overflow layers onto peer worker instead of pinning 30+ GiB on Host"
        );
        assert!(plan.island_pools["pc"].physical_ram_peak_bytes <= 30 * GIB);

        // Auditing an unguarded single-host plan that exceeds 30 GiB RAM emits a clear WDDM advisory.
        let unguarded_plan = crate::plan_cluster_stages_detailed(
            &model,
            None,
            &cluster,
            &hw_map,
            &DetailedPlanOptions::default(),
        )
        .unwrap();
        if unguarded_plan.island_pools["pc"].physical_ram_peak_bytes > 30 * GIB {
            let warns =
                audit_stage_plan_wddm(&unguarded_plan, &hw_map, &WddmGuardConfig::windows_default());
            assert!(warns.iter().any(|w| w.contains("WDDM 50% safe pinned ceiling")));
        }
    }
}
