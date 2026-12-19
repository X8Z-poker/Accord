//! Feasibility-first Dynamic Programming (DP) contiguous stage planner for Accord v0.1.
//!
//! - **Inputs**: [`ModelSummary`] (plus optional `&[ParsedShard]` for byte-exact slice cache
//!   sizing), [`NormalizedCluster`], per-island [`IslandHardwareReport`], and [`PlanOptions`] /
//!   [`DetailedPlanOptions`].
//! - **Outputs**: [`StagePlan`] with exact 4-pool accounting, per-stage compute backing
//!   (`DiscreteVram` / `UmaUnified` / `CpuRam`), per-RAM-unit & deduplicated cache-volume
//!   enforcement, order-independent worker feasibility search, atomic `loop_range` preservation,
//!   and automatic `tier` escalation.

pub mod budget_resolve;
pub mod device_id;
pub mod dp;
pub mod dp_island;
pub mod gguf_size;
pub mod hardware;
pub mod pools;
pub mod types;
pub mod wddm_guard;

pub use budget_resolve::{
    MemoryBudgetOverrides, PoolResolveInput, ResolvedIslandBudget, ResolvedMemoryPool,
    has_explicit_ram_override, resolve_island_budget, resolve_memory_pool,
};
pub use gguf_size::{
    estimate_slice_bytes_from_summary, estimate_slice_gguf_bytes, validate_summary_matches_shards,
};
pub use hardware::{
    IOS_DEFAULT_MAX_MMAP_FILE_BYTES, IOS_METAL_VRAM_HEADROOM_BYTES,
    ios_metal_budget_uses_auto_headroom,
};
pub use pools::{
    estimate_device_base_scratch_bytes, estimate_device_scratch_and_snapshot_bytes,
    estimate_snapshot_bytes_per_layer,
};
pub use types::{
    ComputeBacking, DetailedPlanOptions, FourPoolUsage, IslandHardwareReport, IslandPoolSummary,
    PlanOptions, StageAssignment, StagePlan, StageRole, UnitHardwareReport,
};
pub use wddm_guard::{
    DEFAULT_WDDM_SHARED_RESERVE_BYTES, EVERYDAY_DESKTOP_RAM_THRESHOLD_BYTES,
    EXTRA_GPU_WDDM_RESERVE_BYTES, WddmGuardConfig, WddmIslandAssessment,
    apply_wddm_guard_to_hardware, apply_wddm_guard_to_island, audit_stage_plan_wddm,
    compute_wddm_reserve_bytes, compute_wddm_safe_pinned_ceiling,
    plan_cluster_stages_with_wddm_guard,
};

use accord_config::NormalizedCluster;
use accord_gguf::{ModelSummary, ParsedShard};
use anyhow::bail;
use std::collections::BTreeMap;

/// Compute the optimal feasible contiguous stage split across the cluster.
pub fn plan_cluster_stages(
    model: &ModelSummary,
    cluster: &NormalizedCluster,
    hw: &BTreeMap<String, IslandHardwareReport>,
    opts: &PlanOptions,
) -> anyhow::Result<StagePlan> {
    let detailed: DetailedPlanOptions = (*opts).into();
    plan_cluster_stages_detailed(model, None, cluster, hw, &detailed)
}

/// Full-featured planner entry point supporting optional `&[ParsedShard]` for byte-exact
/// `slicer.rs` cache sizing, separate device vs host staging/snapshot peaks, and Leader-only
/// external drafter reservations.
pub fn plan_cluster_stages_detailed(
    model: &ModelSummary,
    shards: Option<&[ParsedShard]>,
    cluster: &NormalizedCluster,
    hw: &BTreeMap<String, IslandHardwareReport>,
    opts: &DetailedPlanOptions,
) -> anyhow::Result<StagePlan> {
    plan_cluster_stages_with_loop(
        model,
        shards,
        model.loop_range,
        model.loop_visits,
        cluster,
        hw,
        opts,
    )
}

/// Same as [`plan_cluster_stages_detailed`] with explicit `(loop_range, loop_visits)`.
pub fn plan_cluster_stages_with_loop(
    model: &ModelSummary,
    shards: Option<&[ParsedShard]>,
    loop_range: Option<(usize, usize)>,
    loop_visits: u32,
    cluster: &NormalizedCluster,
    hw: &BTreeMap<String, IslandHardwareReport>,
    opts: &DetailedPlanOptions,
) -> anyhow::Result<StagePlan> {
    plan_cluster_stages_inner(
        model,
        shards,
        loop_range,
        loop_visits,
        cluster,
        hw,
        opts,
        &BTreeMap::new(),
    )
}

/// Same as [`plan_cluster_stages_detailed`] with per-island [`MemoryBudgetOverrides`] applied
/// before hardware capacity resolution (preserving [`DetailedPlanOptions`] as `Copy`).
pub fn plan_cluster_stages_with_budgets(
    model: &ModelSummary,
    shards: Option<&[ParsedShard]>,
    cluster: &NormalizedCluster,
    hw: &BTreeMap<String, IslandHardwareReport>,
    opts: &DetailedPlanOptions,
    budget_overrides: &BTreeMap<String, MemoryBudgetOverrides>,
) -> anyhow::Result<StagePlan> {
    plan_cluster_stages_inner(
        model,
        shards,
        model.loop_range,
        model.loop_visits,
        cluster,
        hw,
        opts,
        budget_overrides,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_cluster_stages_inner(
    model: &ModelSummary,
    shards: Option<&[ParsedShard]>,
    loop_range: Option<(usize, usize)>,
    loop_visits: u32,
    cluster: &NormalizedCluster,
    hw: &BTreeMap<String, IslandHardwareReport>,
    opts: &DetailedPlanOptions,
    budget_overrides: &BTreeMap<String, MemoryBudgetOverrides>,
) -> anyhow::Result<StagePlan> {
    if let Some(sh) = shards {
        gguf_size::validate_summary_matches_shards(model, sh)?;
    }
    let prefix = pools::build_prefix_sums(model, shards, loop_range, loop_visits, opts)?;
    let islands = hardware::resolve_cluster_hardware_with_overrides(
        cluster,
        hw,
        opts,
        budget_overrides,
    )?;

    let leader_tier = islands
        .iter()
        .find(|i| i.is_leader_island)
        .map(|i| i.tier)
        .unwrap_or(1);
    let mut tiers: Vec<u32> = islands.iter().map(|i| i.tier.max(leader_tier)).collect();
    tiers.sort_unstable();
    tiers.dedup();

    for &max_tier in &tiers {
        if let Some(plan) =
            dp::solve_tier_prefix(&islands, max_tier, model, shards, &prefix, opts)?
        {
            return Ok(plan);
        }
    }

    let total_model_mem: u128 = (model.head_and_embed_bytes as u128)
        .saturating_add(opts.external_drafter_bytes as u128)
        .saturating_add(model.dictionary_table_bytes as u128)
        .saturating_add(prefix.dense[model.n_layers])
        .saturating_add(prefix.experts[model.n_layers])
        .saturating_add(prefix.kv[model.n_layers]);
    bail!(
        "no feasible contiguous stage split found across {} island(s) (tiers {:?}) for model {:?} \
         ({} layers, {} B weights+KV, loop_range={:?}, loop_visits={})",
        islands.len(),
        tiers,
        model.arch,
        model.n_layers,
        total_model_mem,
        loop_range,
        prefix.loop_visits
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_config::ClusterConfig;
    use accord_gguf::{LayerFootprint, SliceRole, inspect_model, slice_stage_gguf};
    use std::io::Write;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    /// Build a complete synthetic `ModelSummary` (head > 0 and dense > 0 on every layer).
    fn make_model(
        layer_specs: &[(u64, u64)],
        head_bytes: u64,
        dict_bytes: u64,
        loop_range: Option<(usize, usize)>,
        loop_visits: u32,
    ) -> ModelSummary {
        ModelSummary {
            arch: "qwen3moe".to_string(),
            n_layers: layer_specs.len(),
            head_and_embed_bytes: head_bytes,
            embed_bytes: 0,
            output_head_bytes: 0,
            tied_word_embeddings: false,
            dictionary_table_bytes: dict_bytes,
            layers: layer_specs
                .iter()
                .enumerate()
                .map(|(i, &(dense, experts))| LayerFootprint {
                    layer: i,
                    dense_bytes: dense,
                    routed_expert_bytes: experts,
                })
                .collect(),
            shard_paths: vec![],
            hidden_dim: 4096,
            hc_n: 1,
            loop_range,
            loop_visits,
            has_qsa_indexer: false,
            has_mtp_nextn: false,
            max_ple_layer: None,
            shard_digests: vec![],
            ..Default::default()
        }
    }

    fn gpu_hw(total: u64, free: u64, pci: &str) -> UnitHardwareReport {
        UnitHardwareReport::new(total, free).with_device(pci, 400.0)
    }

    #[test]
    fn dp_succeeds_on_4_6_layer_costs_with_5_6_caps() {
        let toml = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.1:30550"
        weight = "50%"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "5GiB" }
        [islands.b]
        address = "192.0.2.2:30550"
        weight = "50%"
        [islands.b.units]
        gpu1_vram = { use = true, budget = "6GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = BTreeMap::from([
            ("a".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(5 * GIB, 5 * GIB, "PCI:0000:01:00.0"))]),
                ..Default::default()
            }),
            ("b".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(6 * GIB, 6 * GIB, "PCI:0000:01:00.0"))]),
                ..Default::default()
            }),
        ]);
        // Leader: 1 GiB head + 3 GiB L0 = 4 GiB <= 5 GiB; Worker: 6 GiB L1 <= 6 GiB!
        let model = make_model(&[(3 * GIB, 0), (6 * GIB, 0)], 1 * GIB, 0, None, 1);
        let plan = plan_cluster_stages(&model, &cluster, &hw, &PlanOptions::default()).unwrap();
        assert_eq!(plan.stages.len(), 2);
        assert_eq!((plan.stages[0].first_layer, plan.stages[0].end_layer), (0, 1));
        assert_eq!(plan.stages[0].vram_used_bytes, 4 * GIB);
        assert_eq!((plan.stages[1].first_layer, plan.stages[1].end_layer), (1, 2));
        assert_eq!(plan.stages[1].vram_used_bytes, 6 * GIB);
    }

    #[test]
    fn worker_ordering_and_13_worker_zero_cap_and_7_stage_middle_skip() {
        // 1) Layers [1, 6, 4] across Leader=1 + 13 workers (4, 6, and eleven 0s) MUST succeed!
        let mut toml = String::from(
            "[cluster]\nhost = \"lead\"\nleader = \"lead.gpu1\"\n\
             [islands.lead]\naddress = \"192.0.2.1:30550\"\n[islands.lead.units]\ngpu1_vram = { use = true, budget = \"1GiB\" }\n",
        );
        let mut hw = BTreeMap::new();
        hw.insert(
            "lead".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(2 * GIB, 2 * GIB, "0000:01:00.0"))]),
                ..Default::default()
            },
        );
        let worker_caps = [4u64, 6, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        for (i, &cap) in worker_caps.iter().enumerate() {
            let id = format!("w{i:02}");
            toml.push_str(&format!(
                "[islands.{id}]\naddress = \"192.0.2.{}:30550\"\n[islands.{id}.units]\ngpu1_vram = {{ use = true, budget = \"{cap}GiB\" }}\n",
                10 + i
            ));
            hw.insert(
                id,
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "gpu1_vram".to_string(),
                        gpu_hw(8 * GIB, cap * GIB, "0000:01:00.0"),
                    )]),
                    ..Default::default()
                },
            );
        }
        let cluster = ClusterConfig::parse_accord_toml(&toml).unwrap().validate().unwrap();
        let model = make_model(&[(512 * MIB, 0), (6 * GIB, 0), (4 * GIB, 0)], 512 * MIB, 0, None, 1);
        let plan = plan_cluster_stages(&model, &cluster, &hw, &PlanOptions::default()).unwrap();
        assert_eq!(plan.stages.len(), 3);
        assert_eq!(plan.stages[1].island_id, "w01"); // 6 GiB worker placed BEFORE 4 GiB worker!
        assert_eq!(plan.stages[2].island_id, "w00");

        // 2) Single island with 7 stages where middle stage `gpu4` has 0 free VRAM MUST skip `gpu4`!
        let mut t7 = String::from(
            "[cluster]\nhost = \"rig\"\nleader = \"rig.gpu1\"\n\
             [islands.rig]\naddress = \"192.0.2.5:30550\"\n[islands.rig.units]\n",
        );
        let mut u7 = BTreeMap::new();
        for i in 1..=7 {
            let cap = if i == 4 { 0 } else { 2 * GIB };
            t7.push_str(&format!("gpu{i}_vram = {{ use = true, budget = \"2GiB\" }}\n"));
            u7.insert(
                format!("gpu{i}_vram"),
                gpu_hw(2 * GIB, cap, &format!("0000:0{i}:00.0")),
            );
        }
        let c7 = ClusterConfig::parse_accord_toml(&t7).unwrap().validate().unwrap();
        let hw7 = BTreeMap::from([(
            "rig".to_string(),
            IslandHardwareReport {
                units: u7,
                ..Default::default()
            },
        )]);
        let m7 = make_model(
            &[(1 * GIB, 0), (2 * GIB, 0), (2 * GIB, 0), (2 * GIB, 0), (2 * GIB, 0), (2 * GIB, 0)],
            1 * GIB,
            0,
            None,
            1,
        );
        let p7 = plan_cluster_stages(&m7, &c7, &hw7, &PlanOptions::default()).unwrap();
        assert_eq!(p7.stages.len(), 6);
        assert!(p7.bypassed_stages.contains(&"rig.gpu4".to_string()));
    }

    #[test]
    fn zero_vram_discrete_and_mixed_uma_island_and_some_zero_phys_ram() {
        // 1) Discrete GPU with LeaveMargin->0 VRAM NEVER falls back to bound 32 GiB `sys_ram`.
        let toml = r#"
        [cluster]
        host = "box"
        leader = "box.gpu1"
        [islands.box]
        address = "192.0.2.20:30550"
        [islands.box.units]
        gpu1_vram = { use = true, budget = "-1536MiB" }
        sys_ram   = { use = true, budget = "32GiB", by = "gpu1" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = BTreeMap::from([(
            "box".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([
                    ("gpu1_vram".to_string(), gpu_hw(16 * GIB, 1 * GIB, "0000:01:00.0")),
                    ("sys_ram".to_string(), UnitHardwareReport::new(64 * GIB, 48 * GIB)),
                ]),
                ..Default::default()
            },
        )]);
        let m1 = make_model(&[(1 * GIB, 0)], 1 * MIB, 0, None, 1);
        assert!(plan_cluster_stages(&m1, &cluster, &hw, &PlanOptions::default()).is_err());

        // 2) Mixed island (`is_uma = true`) with dedicated discrete PCI GPU + iGPU keeps
        //    discrete GPU as `DiscreteVram` (requiring PCI ID!) and iGPU as `UmaUnified`!
        let mixed_toml = r#"
        [cluster]
        host = "mix"
        leader = "mix.gpu1"
        [islands.mix]
        address = "192.0.2.25:30550"
        [islands.mix.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        sys_ram   = { use = true, budget = "8GiB", by = "igpu" }
        "#;
        let mc = ClusterConfig::parse_accord_toml(mixed_toml).unwrap().validate().unwrap();
        let mhw = BTreeMap::from([(
            "mix".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([
                    (
                        "gpu1_vram".to_string(),
                        gpu_hw(8 * GIB, 8 * GIB, "0000:01:00.0")
                            .with_backing(ComputeBacking::DiscreteVram),
                    ),
                    ("sys_ram".to_string(), UnitHardwareReport::new(32 * GIB, 16 * GIB)),
                ]),
                is_uma: true,
                ..Default::default()
            },
        )]);
        let m2 = make_model(&[(6 * GIB, 0), (7 * GIB, 0)], 1 * GIB, 0, None, 1);
        let mp = plan_cluster_stages(&m2, &mc, &mhw, &PlanOptions::default()).unwrap();
        assert_eq!(mp.stages[0].backing, ComputeBacking::DiscreteVram);
        assert_eq!(mp.stages[1].backing, ComputeBacking::UmaUnified);

        // 3) Explicit `shared_ram_total_bytes = Some(0)` / `Some(0)` MUST clamp UMA to 0 (reject!).
        let uma_toml = r#"
        [cluster]
        host = "apu"
        leader = "apu.igpu"
        [islands.apu]
        address = "192.0.2.30:30550"
        [islands.apu.units]
        igpu_vram = { use = true, budget = "16GiB" }
        "#;
        let uc = ClusterConfig::parse_accord_toml(uma_toml).unwrap().validate().unwrap();
        let uhw_zero = BTreeMap::from([(
            "apu".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([("igpu_vram".to_string(), UnitHardwareReport::new(16 * GIB, 16 * GIB))]),
                is_uma: true,
                shared_ram_total_bytes: Some(0),
                shared_ram_free_bytes: Some(0),
                ..Default::default()
            },
        )]);
        assert!(plan_cluster_stages(&m1, &uc, &uhw_zero, &PlanOptions::default()).is_err());
    }

    #[test]
    fn enforces_per_ram_unit_auto_and_separated_session_ram_staging_peak() {
        // 1) Logical spill-RAM unit (1 GiB) MUST NOT break a 2 GiB `session_cache_ram`
        //    on an island with 8 GiB physically free; AND `staging + session` exact-fit vs +1 B fail!
        let toml = r#"
        [cluster]
        host = "box"
        leader = "box.gpu1"
        session_cache_ram = "2GiB"
        [islands.box]
        address = "192.0.2.26:30550"
        [islands.box.units]
        gpu1_vram = { use = true, budget = "4GiB" }
        spill_ram = { use = true, budget = "1GiB", by = "gpu1" }
        "#;
        let c = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = BTreeMap::from([(
            "box".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([
                    ("gpu1_vram".to_string(), gpu_hw(8 * GIB, 8 * GIB, "0000:01:00.0")),
                    ("spill_ram".to_string(), UnitHardwareReport::new(16 * GIB, 8 * GIB)),
                ]),
                shared_ram_total_bytes: Some(16 * GIB),
                shared_ram_free_bytes: Some(8 * GIB),
                ..Default::default()
            },
        )]);
        // 2 GiB VRAM + 1 GiB MoE spill + 2 GiB session + 5 GiB host_staging = 8 GiB EXACT!
        let model = make_model(&[(1 * GIB, 3 * GIB)], 1 * GIB, 0, None, 1);
        let exact_opts = DetailedPlanOptions {
            host_staging_and_snapshot_bytes: 5 * GIB,
            ..Default::default()
        };
        let p = plan_cluster_stages_detailed(&model, None, &c, &hw, &exact_opts).unwrap();
        assert_eq!(p.island_pools["box"].session_cache_reserved_bytes, 2 * GIB);
        assert_eq!(p.island_pools["box"].physical_ram_peak_bytes, 8 * GIB);

        // +1 byte of host staging exceeds combined 8 GiB physical RAM peak -> MUST fail!
        let over_opts = DetailedPlanOptions {
            host_staging_and_snapshot_bytes: 5 * GIB + 1,
            ..Default::default()
        };
        assert!(plan_cluster_stages_detailed(&model, None, &c, &hw, &over_opts).is_err());

        // `session_cache_ram = "total:50%"` on 100 GiB total / 10 GiB free requires 50 GiB -> MUST fail!
        let toml_tot = toml.replace("session_cache_ram = \"2GiB\"", "session_cache_ram = \"total:50%\"");
        let c_tot = ClusterConfig::parse_accord_toml(&toml_tot).unwrap().validate().unwrap();
        let hw_100 = BTreeMap::from([(
            "box".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([
                    ("gpu1_vram".to_string(), gpu_hw(8 * GIB, 8 * GIB, "0000:01:00.0")),
                    ("spill_ram".to_string(), UnitHardwareReport::new(100 * GIB, 10 * GIB)),
                ]),
                shared_ram_total_bytes: Some(100 * GIB),
                shared_ram_free_bytes: Some(10 * GIB),
                ..Default::default()
            },
        )]);
        assert!(plan_cluster_stages(&model, &c_tot, &hw_100, &PlanOptions::default()).is_err());
    }

    #[test]
    fn enforces_loop_atomicity_oracle_and_prefix_monotone_global_tie_break() {
        // 1) Loop atomicity oracle where interior cut fits Tier 1, atomic loop forces Tier 2!
        let toml = r#"
        [cluster]
        host = "fast_a"
        leader = "fast_a.gpu1"
        [islands.fast_a]
        address = "192.0.2.10:30550"
        tier = 1
        [islands.fast_a.units]
        gpu1_vram = { use = true, budget = "3584MiB" }
        [islands.fast_b]
        address = "192.0.2.11:30550"
        tier = 1
        [islands.fast_b.units]
        gpu1_vram = { use = true, budget = "3584MiB" }
        [islands.tank]
        address = "192.0.2.12:30550"
        tier = 2
        [islands.tank.units]
        sys_ram = { use = true, budget = "8GiB", by = "igpu" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = BTreeMap::from([
            ("fast_a".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(8 * GIB, 8 * GIB, "0000:01:00.0"))]),
                ..Default::default()
            }),
            ("fast_b".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(8 * GIB, 8 * GIB, "0000:01:00.0"))]),
                ..Default::default()
            }),
            ("tank".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("sys_ram".to_string(), UnitHardwareReport::new(32 * GIB, 24 * GIB))]),
                is_uma: true,
                ..Default::default()
            }),
        ]);
        let opts = PlanOptions {
            per_visit_kv_bytes: 512 * MIB,
            scratch_and_snapshot_bytes: 0,
            offline_estimate: false,
        };
        let non_loop = make_model(
            &[(512 * MIB, 0), (1536 * MIB, 0), (1536 * MIB, 0), (1024 * MIB, 0)],
            512 * MIB,
            0,
            None,
            1,
        );
        assert_eq!(plan_cluster_stages(&non_loop, &cluster, &hw, &opts).unwrap().active_max_tier, 1);

        let looped = make_model(
            &[(512 * MIB, 0), (1024 * MIB, 0), (1024 * MIB, 0), (1024 * MIB, 0)],
            512 * MIB,
            0,
            Some((1, 3)),
            2,
        );
        let p2 = plan_cluster_stages(&looped, &cluster, &hw, &opts).unwrap();
        assert_eq!(p2.active_max_tier, 2);
        let holder = p2.stages.iter().find(|s| s.first_layer <= 1 && s.end_layer >= 3).unwrap();
        assert_eq!(holder.island_id, "tank");
        // Invalid loop_visits == 2 when loop_range is None MUST fail!
        let bad_no_loop = make_model(&[(1 * GIB, 0); 2], 512 * MIB, 0, None, 2);
        assert!(plan_cluster_stages(&bad_no_loop, &cluster, &hw, &opts).is_err());

        // 2) Globally canonical prefix-monotone tie-break (`[2, 2, 4]` on `l.g1(4), l.g2(2), z.g1(4)`):
        //    `["l.g1", "l.g1", "z.g1"] < ["l.g1", "l.g2", "z.g1"]` both locally AND globally!
        let tie_toml = r#"
        [cluster]
        host = "l"
        leader = "l.g1"
        [islands.l]
        address = "192.0.2.50:30550"
        weight = "75%"
        [islands.l.units]
        g1_vram = { use = true, budget = "4GiB" }
        g2_vram = { use = true, budget = "2GiB" }
        [islands.z]
        address = "192.0.2.51:30550"
        weight = "25%"
        [islands.z.units]
        g1_vram = { use = true, budget = "4GiB" }
        "#;
        let tc = ClusterConfig::parse_accord_toml(tie_toml).unwrap().validate().unwrap();
        let thw = BTreeMap::from([
            ("l".to_string(), IslandHardwareReport {
                units: BTreeMap::from([
                    ("g1_vram".to_string(), UnitHardwareReport::new(4 * GIB, 4 * GIB).with_device("0000:01:00.0", 200.0)),
                    ("g2_vram".to_string(), UnitHardwareReport::new(2 * GIB, 2 * GIB).with_device("0000:02:00.0", 100.0)),
                ]),
                ..Default::default()
            }),
            ("z".to_string(), IslandHardwareReport {
                units: BTreeMap::from([
                    ("g1_vram".to_string(), UnitHardwareReport::new(4 * GIB, 4 * GIB).with_device("0000:01:00.0", 100.0)),
                ]),
                ..Default::default()
            }),
        ]);
        let tm = make_model(&[(1 * GIB, 0), (2 * GIB, 0), (4 * GIB, 0)], 1 * GIB, 0, None, 1);
        let tp = plan_cluster_stages(&tm, &tc, &thw, &PlanOptions::default()).unwrap();
        assert_eq!(tp.stages.len(), 2);
        assert_eq!(tp.stages[0].stage_id, "l.g1");
        assert_eq!((tp.stages[0].first_layer, tp.stages[0].end_layer), (0, 2));
        assert_eq!(tp.stages[1].stage_id, "z.g1");
    }

    #[test]
    fn exact_gguf_slice_cache_mtp_trunk_alignment_and_mixed_volume_dedup() {
        // Real GGUF with `blk.1.nextn.aux.weight` inside trunk block 1 + trailing MTP block 2:
        // verifies `estimate_slice_gguf_bytes` matches `slice_stage_gguf().total_bytes_written`
        // BYTE-FOR-BYTE for BOTH Head and Worker stages!
        let dir = std::env::temp_dir().join(format!("accord_planner_mtp_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("model.gguf");
        let head_out = dir.join("head.gguf");
        let stage_out = dir.join("stage.gguf");
        write_test_gguf_with_trunk_nextn(&src);

        let (summary, shards) = inspect_model(&src).unwrap();
        let head_stats = slice_stage_gguf(&shards, 0, 1, SliceRole::HeadEmbed, &head_out).unwrap();
        let stage_stats = slice_stage_gguf(&shards, 1, 2, SliceRole::Tail, &stage_out).unwrap();

        let toml = format!(
            "[cluster]\nhost = \"box\"\nleader = \"box.gpu1\"\n\
             [islands.box]\naddress = \"192.0.2.80:30550\"\n[islands.box.units]\n\
             gpu1_vram = {{ use = true, budget = \"1GiB\" }}\n\
             gpu2_vram = {{ use = true, budget = \"1GiB\" }}\n\
             c1 = {{ use = true, cache_dir = \"/var/cache/shared\", max = \"{}B\", by = \"gpu1\" }}\n\
             c2 = {{ use = true, cache_dir = \"/var/cache/shared/\", max = \"{}B\", by = \"gpu2\" }}\n",
            head_stats.total_bytes_written, stage_stats.total_bytes_written
        );
        let cluster = ClusterConfig::parse_accord_toml(&toml).unwrap().validate().unwrap();
        let combined_bytes = head_stats.total_bytes_written + stage_stats.total_bytes_written;

        // Mixed present/absent `volume_id` on the SAME directory MUST reconcile into ONE live-free pool!
        let hw_exact = BTreeMap::from([(
            "box".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([
                    ("gpu1_vram".to_string(), gpu_hw(2 * GIB, 2 * GIB, "0000:01:00.0")),
                    ("gpu2_vram".to_string(), gpu_hw(2 * GIB, 2 * GIB, "0000:02:00.0")),
                    ("c1".to_string(), UnitHardwareReport::new(100 * GIB, combined_bytes).with_volume("nvme0")),
                    ("c2".to_string(), UnitHardwareReport::new(100 * GIB, combined_bytes)),
                ]),
                ..Default::default()
            },
        )]);
        let plan = plan_cluster_stages_detailed(
            &summary,
            Some(&shards),
            &cluster,
            &hw_exact,
            &DetailedPlanOptions::default(),
        )
        .unwrap();
        assert_eq!(plan.stages[0].pools.persistent_cache_bytes, head_stats.total_bytes_written);
        assert_eq!(plan.stages[1].pools.persistent_cache_bytes, stage_stats.total_bytes_written);

        // One byte below combined shared-volume free space MUST fail!
        let mut hw_short = hw_exact.clone();
        hw_short.get_mut("box").unwrap().units.get_mut("c1").unwrap().free_bytes = combined_bytes - 1;
        hw_short.get_mut("box").unwrap().units.get_mut("c2").unwrap().free_bytes = combined_bytes - 1;
        assert!(plan_cluster_stages_detailed(
            &summary,
            Some(&shards),
            &cluster,
            &hw_short,
            &DetailedPlanOptions::default(),
        )
        .is_err());

        // Distinct directories (`dir_a` with `volume_id = Some("vol1")`, `dir_b` with `None`)
        // MUST collapse into ONE conservative shared pool (never double-counting `live_free`)!
        let toml_distinct = toml
            .replace("/var/cache/shared/", "/var/cache/dir_b")
            .replace("/var/cache/shared", "/var/cache/dir_a");
        let c_distinct = ClusterConfig::parse_accord_toml(&toml_distinct)
            .unwrap()
            .validate()
            .unwrap();
        assert!(plan_cluster_stages_detailed(
            &summary,
            Some(&shards),
            &c_distinct,
            &hw_exact,
            &DetailedPlanOptions::default(),
        )
        .is_ok());
        assert!(plan_cluster_stages_detailed(
            &summary,
            Some(&shards),
            &c_distinct,
            &hw_short,
            &DetailedPlanOptions::default(),
        )
        .is_err());

        // Mismatched ModelSummary arch vs ParsedShard MUST be rejected!
        let mut wrong_summary = summary.clone();
        wrong_summary.arch = "other_arch".to_string();
        assert!(plan_cluster_stages_detailed(
            &wrong_summary,
            Some(&shards),
            &cluster,
            &hw_exact,
            &DetailedPlanOptions::default(),
        )
        .is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pci_bounds_prefix_overflow_and_complete_model_checks() {
        let toml = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.70:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "16GiB" }
        [islands.b]
        address = "192.0.2.71:30550"
        [islands.b.units]
        gpu1_vram = { use = true, budget = "16GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();

        // Impossible PCI address `0000:01:ff.f` (dev=255>31, func=15>7) rejected!
        let hw_bad_pci = BTreeMap::from([
            ("a".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(16 * GIB, 16 * GIB, "0000:01:ff.f"))]),
                ..Default::default()
            }),
            ("b".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(16 * GIB, 16 * GIB, "0000:01:00.0"))]),
                ..Default::default()
            }),
        ]);
        let ok_model = make_model(&[(1 * GIB, 0), (1 * GIB, 0)], 1 * GIB, 0, None, 1);
        assert!(plan_cluster_stages(&ok_model, &cluster, &hw_bad_pci, &PlanOptions::default()).is_err());

        // Non-trivial prefix overflow oracle: L0 fits on `a` (1 GiB), L1 = u64::MAX, L2 = 20 GiB.
        // Checked `u128` prefix sums preserve L2's exact 20 GiB difference (never saturating to 0!).
        let m_ovf = make_model(&[(1 * GIB, 0), (u64::MAX, 0), (20 * GIB, 0)], 1 * GIB, 0, None, 1);
        let pref = pools::build_prefix_sums(&m_ovf, None, None, 1, &DetailedPlanOptions::default()).unwrap();
        assert_eq!(pref.dense[3] - pref.dense[2], (20 * GIB) as u128);

        // Missing Head weights (`head_and_embed_bytes == 0`) or expert-only layer (`dense == 0`)
        // rejected via shared `ModelSummary::is_complete_model()`!
        let hw_ok = BTreeMap::from([
            ("a".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(16 * GIB, 16 * GIB, "0000:01:00.0"))]),
                ..Default::default()
            }),
            ("b".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(16 * GIB, 16 * GIB, "0000:01:00.0"))]),
                ..Default::default()
            }),
        ]);
        let no_head = make_model(&[(1 * GIB, 0)], 0, 0, None, 1);
        assert!(plan_cluster_stages(&no_head, &cluster, &hw_ok, &PlanOptions::default()).is_err());
        let no_dense = make_model(&[(0, 1 * GIB)], 1 * GIB, 0, None, 1);
        assert!(plan_cluster_stages(&no_dense, &cluster, &hw_ok, &PlanOptions::default()).is_err());
    }

    #[test]
    fn head_covers_max_ple_layer_when_dictionary_lives_on_head() {
        // 4 layers (each 1 GiB dense) with `max_ple_layer = Some(1)` (like Qwen3.8-Flash-Next
        // where `blk.1.ple_key.weight` is highest) and `dictionary_table_bytes = 512 MiB` on Head.
        // Even though 25%/75% weights prefer `0..1 / 1..4`, Leader MUST cover `0..2` (`0..=1`)!
        let toml = r#"
        [cluster]
        host = "head"
        leader = "head.gpu1"
        [islands.head]
        address = "192.0.2.90:30550"
        weight = "25%"
        [islands.head.units]
        gpu1_vram = { use = true, budget = "4GiB" }
        [islands.worker]
        address = "192.0.2.91:30550"
        weight = "75%"
        [islands.worker.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = BTreeMap::from([
            ("head".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(8 * GIB, 8 * GIB, "0000:01:00.0"))]),
                ..Default::default()
            }),
            ("worker".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(8 * GIB, 8 * GIB, "0000:01:00.0"))]),
                ..Default::default()
            }),
        ]);

        let mut model_ple = make_model(&[(1 * GIB, 0); 4], 512 * MIB, 512 * MIB, None, 1);
        model_ple.max_ple_layer = Some(1);
        let plan = plan_cluster_stages(&model_ple, &cluster, &hw, &PlanOptions::default()).unwrap();
        assert_eq!((plan.stages[0].first_layer, plan.stages[0].end_layer), (0, 2));
        assert_eq!((plan.stages[1].first_layer, plan.stages[1].end_layer), (2, 4));

        // If Leader only fits `0..1` (2 GiB cap < 0.5 head + 0.5 dict + 2 layers = 3 GiB), reject!
        let toml_tight = toml.replace("budget = \"4GiB\"", "budget = \"2GiB\"");
        let c_tight = ClusterConfig::parse_accord_toml(&toml_tight).unwrap().validate().unwrap();
        assert!(plan_cluster_stages(&model_ple, &c_tight, &hw, &PlanOptions::default()).is_err());

        // Without Head dictionary (`dictionary_table_bytes == 0`), `0..1 / 1..4` is allowed.
        let mut model_no_dict = make_model(&[(1 * GIB, 0); 4], 512 * MIB, 0, None, 1);
        model_no_dict.max_ple_layer = Some(1);
        let plan_free = plan_cluster_stages(&model_no_dict, &c_tight, &hw, &PlanOptions::default()).unwrap();
        assert_eq!((plan_free.stages[0].first_layer, plan_free.stages[0].end_layer), (0, 1));
    }

    fn write_test_gguf_with_trunk_nextn(path: &std::path::Path) {
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(b"GGUF").unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        let names = vec![
            "token_embd.weight".to_string(),
            "output_norm.weight".to_string(),
            "blk.0.attn_q.weight".to_string(),
            "blk.0.ffn_gate.weight".to_string(),
            "blk.1.attn_q.weight".to_string(),
            "blk.1.ffn_gate.weight".to_string(),
            // Marker-named tensor inside trunk block 1: MUST stay with Stage owning block 1!
            "blk.1.nextn.aux.weight".to_string(),
        ];
        f.write_all(&(names.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&2u64.to_le_bytes()).unwrap();

        let write_str = |f: &mut std::fs::File, s: &str| {
            f.write_all(&(s.len() as u64).to_le_bytes()).unwrap();
            f.write_all(s.as_bytes()).unwrap();
        };
        write_str(&mut f, "general.architecture");
        f.write_all(&8u32.to_le_bytes()).unwrap();
        write_str(&mut f, "qwen3moe");

        write_str(&mut f, "qwen3moe.block_count");
        f.write_all(&4u32.to_le_bytes()).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();

        let mut off = 0u64;
        for name in &names {
            write_str(&mut f, name);
            f.write_all(&1u32.to_le_bytes()).unwrap();
            f.write_all(&32u64.to_le_bytes()).unwrap();
            f.write_all(&8u32.to_le_bytes()).unwrap(); // Q8_0 (34 B + 30 B alignment pad = 64 B)
            f.write_all(&off.to_le_bytes()).unwrap();
            off += 64;
        }
        let pos = f.metadata().unwrap().len();
        let pad = pos.next_multiple_of(32) - pos;
        f.write_all(&vec![0u8; pad as usize]).unwrap();
        for i in 0..names.len() {
            f.write_all(&vec![(i as u8) + 1; 34]).unwrap();
            f.write_all(&[0u8; 30]).unwrap();
        }
    }

    #[test]
    fn enforces_max_active_stages_one_on_multi_gpu_remote_island() {
        let toml = r#"
        [cluster]
        host = "lead"
        leader = "lead.gpu1"
        [islands.lead]
        address = "192.0.2.10:30550"
        [islands.lead.units]
        gpu1_vram = { use = true, budget = "4GiB" }
        [islands.rem]
        address = "192.0.2.11:30550"
        [islands.rem.units]
        gpu1_vram = { use = true, budget = "6GiB" }
        gpu2_vram = { use = true, budget = "6GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let mut hw = BTreeMap::from([
            ("lead".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(8 * GIB, 8 * GIB, "0000:01:00.0"))]),
                ..Default::default()
            }),
            ("rem".to_string(), IslandHardwareReport {
                units: BTreeMap::from([
                    ("gpu1_vram".to_string(), gpu_hw(8 * GIB, 8 * GIB, "0000:02:00.0")),
                    ("gpu2_vram".to_string(), gpu_hw(8 * GIB, 8 * GIB, "0000:03:00.0")),
                ]),
                max_active_stages: Some(1),
                ..Default::default()
            }),
        ]);
        // Model requires 4 GiB on lead + 10 GiB across rem -> impossible with max_active_stages=1!
        let m_need_two = make_model(&[(3 * GIB, 0), (5 * GIB, 0), (5 * GIB, 0)], 1 * GIB, 0, None, 1);
        assert!(plan_cluster_stages(&m_need_two, &cluster, &hw, &PlanOptions::default()).is_err());

        // With max_active_stages = Some(2), rem CAN host 2 stages and succeeds!
        hw.get_mut("rem").unwrap().max_active_stages = Some(2);
        let p_two = plan_cluster_stages(&m_need_two, &cluster, &hw, &PlanOptions::default()).unwrap();
        let rem_stages = p_two.stages.iter().filter(|s| s.island_id == "rem").count();
        assert_eq!(rem_stages, 2);

        // With max_active_stages = Some(1) and a 6 GiB tail, rem uses strictly <= 1 stage!
        hw.get_mut("rem").unwrap().max_active_stages = Some(1);
        let m_one = make_model(&[(3 * GIB, 0), (3 * GIB, 0), (3 * GIB, 0)], 1 * GIB, 0, None, 1);
        let p_one = plan_cluster_stages(&m_one, &cluster, &hw, &PlanOptions::default()).unwrap();
        let rem_stages_one = p_one.stages.iter().filter(|s| s.island_id == "rem").count();
        assert_eq!(rem_stages_one, 1);
    }

    #[test]
    fn fast_discrete_worker_beats_host_ddr4_spill_and_slower_unused_worker_is_not_forced_in() {
        // 1) Fast discrete GPU worker (360 GB/s) beats Host DDR4 spill (45 GB/s)!
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.20:30550"
        tier = 1
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "14GiB" }
        sys_ram   = { use = true, budget = "32GiB", by = "gpu1" }
        [islands.fast_worker]
        address = "192.0.2.21:30550"
        tier = 1
        [islands.fast_worker.units]
        gpu1_vram = { use = true, budget = "16GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = BTreeMap::from([
            ("pc".to_string(), IslandHardwareReport {
                units: BTreeMap::from([
                    ("gpu1_vram".to_string(), UnitHardwareReport::new(16 * GIB, 15 * GIB)
                        .with_device("0000:01:00.0", 672.0)
                        .with_bw_bps(672_000_000_000)
                        .with_adapter("cuda:0", "cuda", 0)),
                    ("sys_ram".to_string(), UnitHardwareReport::new(64 * GIB, 40 * GIB)
                        .with_bw_bps(45_000_000_000)),
                ]),
                shared_ram_total_bytes: Some(64 * GIB),
                shared_ram_free_bytes: Some(40 * GIB),
                ..Default::default()
            }),
            ("fast_worker".to_string(), IslandHardwareReport {
                units: BTreeMap::from([
                    ("gpu1_vram".to_string(), UnitHardwareReport::new(16 * GIB, 16 * GIB)
                        .with_device("0000:02:00.0", 360.0)
                        .with_bw_bps(360_000_000_000)
                        .with_adapter("vulkan:0", "vulkan", 0)),
                ]),
                max_active_stages: Some(1),
                ..Default::default()
            }),
        ]);
        // 4 layers x (2 GiB dense + 3.5 GiB MoE experts) + 1 GiB head = 23 GiB total.
        // Fits on PC alone ONLY by spilling 9 GiB to Host DDR4, OR 0 spill by using fast_worker!
        let m_big = make_model(&[(2 * GIB, 3584 * MIB); 4], 1 * GIB, 0, None, 1);
        let plan_big = plan_cluster_stages(&m_big, &cluster, &hw, &PlanOptions::default()).unwrap();
        assert_eq!(plan_big.stages.len(), 2, "must use fast discrete GPU worker instead of spilling to Host DDR4");
        assert_eq!(plan_big.stages[0].pools.moe_experts_ram_bytes, 0);
        assert_eq!(plan_big.stages[1].island_id, "fast_worker");
        assert_eq!(plan_big.stages[1].backend.as_deref(), Some("vulkan"));
        assert_eq!(plan_big.stages[1].adapter_id.as_deref(), Some("vulkan:0"));

        // 2) Small model (7 GiB) fits completely in fast PC VRAM (14 GiB):
        //    unnecessary slower tier=1 worker MUST NOT be forced in!
        let m_small = make_model(&[(1 * GIB, 512 * MIB); 4], 1 * GIB, 0, None, 1);
        let plan_small = plan_cluster_stages(&m_small, &cluster, &hw, &PlanOptions::default()).unwrap();
        assert_eq!(plan_small.stages.len(), 1, "unneeded slower tier=1 worker must remain bypassed");
        assert_eq!(plan_small.stages[0].island_id, "pc");
        assert!(plan_small.bypassed_islands.contains(&"fast_worker".to_string()));
    }

    #[test]
    fn mixed_auto_and_factor_weights_normalize_consistently_and_headroom_applies_once() {
        // 1) Mixed Auto + Factor ("30%") across equal-BW islands MUST give ~70% / 30% (NOT 99.8% / 0.2%!).
        let toml = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.30:30550"
        weight = "auto"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "9GiB" }
        [islands.b]
        address = "192.0.2.31:30550"
        weight = "30%"
        [islands.b.units]
        gpu1_vram = { use = true, budget = "9GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = BTreeMap::from([
            ("a".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(12 * GIB, 12 * GIB, "0000:01:00.0").with_bw_bps(400_000_000_000))]),
                ..Default::default()
            }),
            ("b".to_string(), IslandHardwareReport {
                units: BTreeMap::from([("gpu1_vram".to_string(), gpu_hw(12 * GIB, 12 * GIB, "0000:01:00.0").with_bw_bps(400_000_000_000))]),
                ..Default::default()
            }),
        ]);
        // 10 layers x 1 GiB + 0 GiB? Use 10 layers x 1 GiB + 1 GiB head = 11 GiB (> 9 GiB cap, forces 2 stages).
        // Optimal 70/30 split gives a ~7-8 GiB (0..7) and b ~3 GiB (7..10)!
        let m10 = make_model(&[(1 * GIB, 0); 10], 1 * GIB, 0, None, 1);
        let p = plan_cluster_stages(&m10, &cluster, &hw, &PlanOptions::default()).unwrap();
        assert_eq!(p.stages.len(), 2);
        assert_eq!((p.stages[0].first_layer, p.stages[0].end_layer), (0, 7));
        assert_eq!((p.stages[1].first_layer, p.stages[1].end_layer), (7, 10));

        // 2) Host headroom reserve (`-20GiB`) applied ONCE per physical island across 2 SysRam units:
        //    On 40 GiB free RAM, combined spill of gpu1 + gpu2 MUST stay <= 20 GiB (cannot spend 20+20=40 GiB!).
        let hr_toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.35:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "4GiB" }
        gpu2_vram = { use = true, budget = "4GiB" }
        ram_a = { use = true, budget = "-20GiB", by = "gpu1" }
        ram_b = { use = true, budget = "-20GiB", by = "gpu2" }
        "#;
        let hrc = ClusterConfig::parse_accord_toml(hr_toml).unwrap().validate().unwrap();
        let hrhw = BTreeMap::from([(
            "pc".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([
                    ("gpu1_vram".to_string(), gpu_hw(8 * GIB, 8 * GIB, "0000:01:00.0")),
                    ("gpu2_vram".to_string(), gpu_hw(8 * GIB, 8 * GIB, "0000:02:00.0")),
                    ("ram_a".to_string(), UnitHardwareReport::new(64 * GIB, 40 * GIB)),
                    ("ram_b".to_string(), UnitHardwareReport::new(64 * GIB, 40 * GIB)),
                ]),
                shared_ram_total_bytes: Some(64 * GIB),
                shared_ram_free_bytes: Some(40 * GIB),
                ..Default::default()
            },
        )]);
        // Needs 12 GiB spill on gpu1 + 12 GiB spill on gpu2 = 24 GiB > 20 GiB post-headroom ceiling -> MUST fail!
        let m_over = make_model(&[(2 * GIB, 14 * GIB), (2 * GIB, 14 * GIB)], 1 * GIB, 0, None, 1);
        assert!(plan_cluster_stages(&m_over, &hrc, &hrhw, &PlanOptions::default()).is_err());

        // Dynamic scratch estimation scales monotonically with hc_n, layers, ctx, max_chunk!
        let mut m_hc1 = make_model(&[(1 * GIB, 0); 24], 512 * MIB, 0, None, 1);
        m_hc1.hc_n = 1;
        let mut m_hc4 = make_model(&[(1 * GIB, 0); 48], 512 * MIB, 0, None, 1);
        m_hc4.hc_n = 4;
        let s_small = estimate_device_scratch_and_snapshot_bytes(&m_hc1, 4096, 512);
        let s_large = estimate_device_scratch_and_snapshot_bytes(&m_hc4, 131_072, 512);
        assert!(s_small >= 128 * MIB);
        assert!(s_large > s_small * 2);
    }

    #[test]
    fn expert_role_island_is_excluded_from_stage_planning() {
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"

        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.ep_worker]
        address = "192.0.2.20:30550"
        role = "expert"
        [islands.ep_worker.units]
        sys_ram = { use = true, by = "cpu", budget = "20GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        // Deliberately supply ONLY `pc` in hw_map (no hw_map entry required for expert island)
        // AND also test when hw_map includes `ep_worker` — neither may produce a pipeline stage!
        let hw_only_pc = BTreeMap::from([(
            "pc".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([(
                    "gpu1_vram".to_string(),
                    gpu_hw(16 * GIB, 14 * GIB, "0000:01:00.0"),
                )]),
                shared_ram_total_bytes: Some(32 * GIB),
                shared_ram_free_bytes: Some(24 * GIB),
                ..Default::default()
            },
        )]);
        let model = make_model(&[(1 * GIB, 0); 6], 1 * GIB, 0, None, 1);
        let plan1 = plan_cluster_stages(&model, &cluster, &hw_only_pc, &PlanOptions::default())
            .expect("expert island must be excluded from pipeline hardware resolution");
        assert_eq!(plan1.stages.len(), 1);
        assert_eq!(plan1.stages[0].island_id, "pc");
        assert_eq!((plan1.stages[0].first_layer, plan1.stages[0].end_layer), (0, 6));
        assert!(!plan1.island_pools.contains_key("ep_worker"));

        let mut hw_with_ep = hw_only_pc;
        hw_with_ep.insert(
            "ep_worker".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([(
                    "sys_ram".to_string(),
                    UnitHardwareReport::new(32 * GIB, 24 * GIB)
                        .with_adapter("cpu:0", "cpu", 0)
                        .with_backing(ComputeBacking::UmaUnified),
                )]),
                is_uma: true,
                shared_ram_total_bytes: Some(32 * GIB),
                shared_ram_free_bytes: Some(24 * GIB),
                ..Default::default()
            },
        );
        // Model needs 10 GiB (fits pc's 12 GiB) — verify ep_worker is never assigned stages.
        let plan2 = plan_cluster_stages(&model, &cluster, &hw_with_ep, &PlanOptions::default())
            .unwrap();
        assert_eq!(plan2.stages.len(), 1);
        assert_eq!(plan2.stages[0].island_id, "pc");
        assert!(!plan2.island_pools.contains_key("ep_worker"));
    }

    #[test]
    fn tail_output_placement_charges_embed_to_head_and_output_head_plus_drafter_to_tail() {
        let toml = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"

        [islands.a]
        address = "192.0.2.40:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "5GiB" }

        [islands.b]
        address = "192.0.2.41:30550"
        [islands.b.units]
        gpu1_vram = { use = true, budget = "7GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let hw = BTreeMap::from([
            (
                "a".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "gpu1_vram".to_string(),
                        gpu_hw(8 * GIB, 8 * GIB, "0000:01:00.0").with_bw_bps(400_000_000_000),
                    )]),
                    ..Default::default()
                },
            ),
            (
                "b".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "gpu1_vram".to_string(),
                        gpu_hw(8 * GIB, 8 * GIB, "0000:02:00.0").with_bw_bps(400_000_000_000),
                    )]),
                    ..Default::default()
                },
            ),
        ]);

        // 4 layers x 1 GiB + 512 MiB embed (Head) + 1 GiB output_head (Tail) + 1 GiB ext drafter (Tail).
        // Head cap = 5 GiB cannot fit all 4 layers + embed + output_head + drafter (6.5 GiB),
        // so it must split across Head (a) and Tail (b).
        let mut model = make_model(&[(1 * GIB, 0); 4], 1536 * MIB, 0, None, 1);
        model.embed_bytes = 512 * MIB;
        model.output_head_bytes = 1 * GIB;
        let opts = DetailedPlanOptions {
            external_drafter_bytes: 1 * GIB,
            ..Default::default()
        };

        let multi = plan_cluster_stages_detailed(&model, None, &cluster, &hw, &opts).unwrap();
        assert_eq!(multi.stages.len(), 2);
        let head = &multi.stages[0];
        let tail = &multi.stages[1];
        assert_eq!(head.first_layer, 0);
        assert_eq!(tail.end_layer, 4);
        // Head gets embed_bytes (512 MiB) and 0 external drafter.
        assert_eq!(head.pools.external_drafter_bytes, 0);
        assert_eq!(
            head.pools.resident_mandatory_bytes,
            model.embed_bytes + (head.layer_count() as u64) * GIB
        );
        // Tail gets output_head_bytes (1 GiB) + external_drafter_bytes (1 GiB).
        assert_eq!(tail.pools.external_drafter_bytes, 1 * GIB);
        assert_eq!(
            tail.pools.resident_mandatory_bytes,
            model.output_head_bytes
                + opts.external_drafter_bytes
                + (tail.layer_count() as u64) * GIB
        );
        // Disk cache estimate (shards == None) matches slicer.rs on-disk output:
        // HeadEmbed holds embed_bytes and Tail holds effective_tail_output_bytes(false).
        let head_disk_raw = model.effective_embed_bytes() + (head.layer_count() as u64) * GIB;
        let tail_disk_raw =
            model.effective_tail_output_bytes(false) + (tail.layer_count() as u64) * GIB;
        assert!(head.pools.persistent_cache_bytes > head_disk_raw);
        assert!(tail.pools.persistent_cache_bytes > tail_disk_raw);

        // Single-stage deployment (a gets 12 GiB): single stage gets BOTH embed_bytes and
        // output_head_bytes + external_drafter_bytes.
        let single_toml = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"

        [islands.a]
        address = "192.0.2.40:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        "#;
        let single_cluster = ClusterConfig::parse_accord_toml(single_toml)
            .unwrap()
            .validate()
            .unwrap();
        let single_hw = BTreeMap::from([(
            "a".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([(
                    "gpu1_vram".to_string(),
                    gpu_hw(16 * GIB, 16 * GIB, "0000:01:00.0"),
                )]),
                ..Default::default()
            },
        )]);
        let single =
            plan_cluster_stages_detailed(&model, None, &single_cluster, &single_hw, &opts).unwrap();
        assert_eq!(single.stages.len(), 1);
        assert_eq!(single.stages[0].pools.external_drafter_bytes, 1 * GIB);
        assert_eq!(
            single.stages[0].pools.resident_mandatory_bytes,
            model.embed_bytes + model.output_head_bytes + opts.external_drafter_bytes + 4 * GIB
        );

        // Tied-embedding model (output.weight absent): 2-stage charges embed_bytes to BOTH Head
        // and Tail, while single-stage charges embed_bytes only once (no double counting).
        let mut tied_model = make_model(&[(1 * GIB, 0); 4], 1536 * MIB, 0, None, 1);
        tied_model.embed_bytes = 1 * GIB;
        tied_model.output_head_bytes = 512 * MIB;
        tied_model.tied_word_embeddings = true;
        let tied_multi =
            plan_cluster_stages_detailed(&tied_model, None, &cluster, &hw, &opts).unwrap();
        assert_eq!(tied_multi.stages.len(), 2);
        assert_eq!(
            tied_multi.stages[0].pools.resident_mandatory_bytes,
            tied_model.embed_bytes + (tied_multi.stages[0].layer_count() as u64) * GIB
        );
        assert_eq!(
            tied_multi.stages[1].pools.resident_mandatory_bytes,
            tied_model.output_head_bytes
                + tied_model.embed_bytes
                + opts.external_drafter_bytes
                + (tied_multi.stages[1].layer_count() as u64) * GIB
        );
        let tied_single =
            plan_cluster_stages_detailed(&tied_model, None, &single_cluster, &single_hw, &opts)
                .unwrap();
        assert_eq!(tied_single.stages.len(), 1);
        assert_eq!(
            tied_single.stages[0].pools.resident_mandatory_bytes,
            tied_model.embed_bytes
                + tied_model.output_head_bytes
                + opts.external_drafter_bytes
                + 4 * GIB
        );
    }

    #[test]
    fn ios_metal_file_backed_vram_reaches_working_set_minus_640mib_while_android_and_desktop_stay_unchanged() {
        // Exact 8 GB iPad Air (M3) empirical geometry:
        // Metal recommendedMaxWorkingSetSize = 5,461 MiB, RAM total = 8,192 MiB, proc_avail = 4,980 MiB.
        // Usable Metal VRAM = 5,461 - 640 = 4,821 MiB (~4.71 GiB), fitting 10 layers * 480 MiB = 4,800 MiB
        // (or 9 layers + 256 MiB scratch/KV = 4,576 MiB) even when sys_ram reserve is 3,956 MiB!
        let ios_vram = 5461 * MIB;
        let ios_ram_total = 8192 * MIB;
        let ios_ram_free = 4980 * MIB;
        let expected_ios_usable = ios_vram - IOS_METAL_VRAM_HEADROOM_BYTES; // 4,821 MiB (~4.71 GiB)
        assert_eq!(expected_ios_usable, 4821 * MIB);

        // 1. iOS Metal worker with `-640MiB` budget (and a `-1GiB` sys_ram reserve = 3,956 MiB)
        //    must NOT double-subtract 640 MiB and must NOT clamp Metal VRAM down to 3,956 MiB.
        let ios_toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "14GiB" }
        [islands.ipad]
        address = "192.0.2.50:30550"
        [islands.ipad.units]
        metal_vram = { use = true, budget = "-640MiB" }
        sys_ram = { use = true, budget = "-1GiB", by = "cpu" }
        "#;
        let ios_cluster = ClusterConfig::parse_accord_toml(ios_toml).unwrap().validate().unwrap();
        let make_ios_hw = |os_name: &str| {
            BTreeMap::from([
                (
                    "pc".to_string(),
                    IslandHardwareReport {
                        units: BTreeMap::from([(
                            "gpu1_vram".to_string(),
                            gpu_hw(16 * GIB, 14 * GIB, "0000:01:00.0")
                                .with_backing(ComputeBacking::DiscreteVram),
                        )]),
                        os: Some("windows".into()),
                        shared_ram_total_bytes: Some(64 * GIB),
                        shared_ram_free_bytes: Some(40 * GIB),
                        ..Default::default()
                    },
                ),
                (
                    "ipad".to_string(),
                    IslandHardwareReport {
                        units: BTreeMap::from([
                            (
                                "metal_vram".to_string(),
                                UnitHardwareReport::new(ios_vram, ios_vram)
                                    .with_bw_bps(100_000_000_000)
                                    .with_adapter("metal:0", "metal", 0)
                                    .with_backing(ComputeBacking::UmaUnified),
                            ),
                            (
                                "sys_ram".to_string(),
                                UnitHardwareReport::new(ios_ram_total, ios_ram_free)
                                    .with_adapter("cpu:0", "cpu", 0)
                                    .with_backing(ComputeBacking::CpuRam),
                            ),
                        ]),
                        is_uma: true,
                        os: Some(os_name.into()),
                        shared_ram_total_bytes: Some(ios_ram_total),
                        shared_ram_free_bytes: Some(ios_ram_free),
                        max_active_stages: Some(1),
                        ..Default::default()
                    },
                ),
            ])
        };

        // 39 layers * 480 MiB = 18,720 MiB + 128 MiB head -> PC fits 29 layers (13,920 + 128 = 14,048 MiB <= 14 GiB = 14,336 MiB),
        // leaving 10 layers * 480 MiB = 4,800 MiB for iPad Air (M3)!
        let model_39l = make_model(&[(480 * MIB, 0); 39], 128 * MIB, 0, None, 1);
        let ios_hw = make_ios_hw("ios");
        let ios_plan =
            plan_cluster_stages_detailed(&model_39l, None, &ios_cluster, &ios_hw, &DetailedPlanOptions::default())
                .expect("iOS Metal must fit 10 layers (4,800 MiB <= 4,821 MiB) without clamping to sys_ram reserve (3,956 MiB)");
        assert_eq!(ios_plan.stages.len(), 2);
        let ipad_st = &ios_plan.stages[1];
        assert_eq!(ipad_st.island_id, "ipad");
        assert_eq!(ipad_st.compute_id, "metal");
        assert_eq!(ipad_st.vram_cap_bytes, expected_ios_usable);
        assert!(
            ipad_st.layer_count() >= 10,
            "expected >= 10 layers on iPad Air M3 Metal, got {}",
            ipad_st.layer_count()
        );
        assert_eq!(
            ios_plan.island_pools["ipad"].physical_ram_cap_bytes,
            ios_ram_free - GIB,
            "Jetsam ram_free - reserve must still govern physical_ram_cap_bytes for CPU/non-GPU pools"
        );
        assert_eq!(
            ios_plan.island_pools["ipad"].physical_ram_peak_bytes, 0,
            "file-backed iOS Metal weights must not charge Jetsam physical_ram_peak_bytes"
        );

        // 2. With `budget = "free:100%"`, iOS Metal enforces the automatic 640 MiB headroom (4,821 MiB):
        //    10 layers (4,800 MiB) fit, while 11 layers (5,280 MiB > 4,821 MiB) do NOT fit.
        //    An explicit user override like `budget = "-256MiB"` is honored verbatim (5,205 MiB).
        let ios_100_toml = ios_toml.replace("budget = \"-640MiB\"", "budget = \"free:100%\"");
        let ios_100_cluster = ClusterConfig::parse_accord_toml(&ios_100_toml)
            .unwrap()
            .validate()
            .unwrap();
        let ios_100_plan = plan_cluster_stages_detailed(
            &model_39l,
            None,
            &ios_100_cluster,
            &ios_hw,
            &DetailedPlanOptions::default(),
        )
        .unwrap();
        assert_eq!(ios_100_plan.stages[1].vram_cap_bytes, expected_ios_usable);

        // 40 layers -> PC takes at most 29 layers, leaving 11 layers (5,280 MiB > 4,821 MiB) -> must fail!
        let model_40l = make_model(&[(480 * MIB, 0); 40], 128 * MIB, 0, None, 1);
        assert!(
            plan_cluster_stages_detailed(
                &model_40l,
                None,
                &ios_100_cluster,
                &ios_hw,
                &DetailedPlanOptions::default()
            )
            .is_err(),
            "iOS Metal must enforce 640 MiB working-set headroom even under budget = free:100%"
        );

        let ios_override_toml = ios_toml.replace("budget = \"-640MiB\"", "budget = \"-256MiB\"");
        let ios_override_cluster = ClusterConfig::parse_accord_toml(&ios_override_toml)
            .unwrap()
            .validate()
            .unwrap();
        let ios_override_plan = plan_cluster_stages_detailed(
            &model_39l,
            None,
            &ios_override_cluster,
            &ios_hw,
            &DetailedPlanOptions::default(),
        )
        .unwrap();
        assert_eq!(
            ios_override_plan.stages[1].vram_cap_bytes,
            ios_vram - 256 * MIB,
            "explicit LeaveMargin(-256MiB) override must be honored verbatim"
        );

        // 2b. Anonymous KV cache + Metal compute scratch ARE charged to Jetsam `physical_ram_peak_bytes`:
        //     - Normal 8 GB iPad Air (M3) 35B stage with realistic KV (24 MiB/L) + scratch (256 MiB)
        //       fits 9 layers (4,320 + 216 + 256 = 4,792 MiB <= 4,821 MiB; Jetsam charge = 472 MiB).
        //     - Excessive anonymous KV + scratch exceeding SideStore's 3 GiB `proc_avail` MUST fail
        //       even when Metal working set (10.67 GiB on 16 GB iPad Pro) has plenty of room!
        let realistic_opts = DetailedPlanOptions {
            per_visit_kv_bytes: 24 * MIB,
            device_scratch_and_snapshot_bytes: 256 * MIB,
            ..Default::default()
        };
        // 37 layers -> PC (14 GiB = 14,336 MiB) fits 28 layers (128 + 28*504 + 256 = 14,496 > 14,336 -> 27L? Wait: 28*480=13440; 28*24=672; +128+256=14496; 27L=13992 <= 14336; wait 36L -> 27L PC + 9L iPad!)
        let model_36l = make_model(&[(480 * MIB, 0); 36], 128 * MIB, 0, None, 1);
        let realistic_plan = plan_cluster_stages_detailed(
            &model_36l,
            None,
            &ios_cluster,
            &ios_hw,
            &realistic_opts,
        )
        .expect("8 GB iPad Air M3 must fit 9L with realistic KV (216 MiB) + scratch (256 MiB)");
        assert_eq!(realistic_plan.stages.len(), 2);
        assert_eq!(realistic_plan.stages[1].island_id, "ipad");
        assert_eq!(realistic_plan.stages[1].layer_count(), 9);
        assert_eq!(
            realistic_plan.island_pools["ipad"].physical_ram_peak_bytes,
            9 * 24 * MIB + 256 * MIB,
            "file-backed iOS Metal stage must charge anonymous KV + compute scratch to Jetsam physical RAM peak"
        );

        // SideStore-style missing entitlement: 16 GB iPad Pro with 10,922 MiB Metal working set,
        // but Jetsam `proc_avail` capped at 3 GiB (3,072 MiB). 9L with 256 MiB/L KV + 1,024 MiB
        // scratch needs 3,328 MiB anonymous Jetsam RAM > 3,072 MiB -> MUST be rejected!
        let sidestore_toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "14GiB" }
        [islands.ipad]
        address = "192.0.2.50:30550"
        [islands.ipad.units]
        metal_vram = { use = true, budget = "-640MiB" }
        "#;
        let sidestore_cluster = ClusterConfig::parse_accord_toml(sidestore_toml)
            .unwrap()
            .validate()
            .unwrap();
        let sidestore_hw = BTreeMap::from([
            ("pc".to_string(), ios_hw["pc"].clone()),
            (
                "ipad".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "metal_vram".to_string(),
                        UnitHardwareReport::new(10_922 * MIB, 10_922 * MIB)
                            .with_bw_bps(100_000_000_000)
                            .with_adapter("metal:0", "metal", 0)
                            .with_backing(ComputeBacking::UmaUnified),
                    )]),
                    is_uma: true,
                    os: Some("ios".into()),
                    shared_ram_total_bytes: Some(16 * GIB),
                    shared_ram_free_bytes: Some(3 * GIB),
                    max_active_stages: Some(1),
                    ..Default::default()
                },
            ),
        ]);
        let heavy_anon_opts = DetailedPlanOptions {
            per_visit_kv_bytes: 256 * MIB,
            device_scratch_and_snapshot_bytes: 1024 * MIB,
            ..Default::default()
        };
        // 27 layers -> PC fits at most 18 layers (128 + 18*(480+256) + 1024 = 14,400 > 14,336 -> 17L),
        // leaving >= 10L for iPad -> anonymous KV + scratch = 10*256 + 1024 = 3,584 MiB > 3,072 MiB -> rejected!
        let model_27l = make_model(&[(480 * MIB, 0); 27], 128 * MIB, 0, None, 1);
        assert!(
            plan_cluster_stages_detailed(
                &model_27l,
                None,
                &sidestore_cluster,
                &sidestore_hw,
                &heavy_anon_opts
            )
            .is_err(),
            "anonymous KV + scratch exceeding SideStore 3 GiB Jetsam proc_avail must be rejected even with large Metal working set"
        );

        // 3. CPU-only stage on the same iOS island remains strictly capped by `ram_free` (3,956 MiB):
        //    9 layers * 480 MiB = 4,320 MiB > 3,956 MiB must fail on CPU-only iOS island.
        let ios_cpu_only_toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "14GiB" }
        [islands.ipad]
        address = "192.0.2.50:30550"
        [islands.ipad.units]
        sys_ram = { use = true, budget = "-1GiB", by = "cpu" }
        "#;
        let ios_cpu_cluster = ClusterConfig::parse_accord_toml(ios_cpu_only_toml)
            .unwrap()
            .validate()
            .unwrap();
        let model_38l = make_model(&[(480 * MIB, 0); 38], 128 * MIB, 0, None, 1);
        assert!(
            plan_cluster_stages_detailed(
                &model_38l,
                None,
                &ios_cpu_cluster,
                &ios_hw,
                &DetailedPlanOptions::default()
            )
            .is_err(),
            "CPU-only iOS stage must remain capped by Jetsam ram_free - reserve (3,956 MiB < 4,320 MiB)"
        );

        // 4. Desktop macOS Metal (`os = "macos"`) with identical numbers MUST remain shared-pool UMA
        //    (clamped to `physical_ram_cap_bytes = 3,956 MiB`, so 10 layers = 4,800 MiB is rejected).
        let macos_hw = make_ios_hw("macos");
        assert!(
            plan_cluster_stages_detailed(
                &model_39l,
                None,
                &ios_cluster,
                &macos_hw,
                &DetailedPlanOptions::default()
            )
            .is_err(),
            "desktop macOS UMA planning must stay clamped by shared_ram_free_bytes / sys_ram headroom"
        );

        // 5. Android UMA (`os = "android"`, `igpu_vram` = 5,461 MiB, `MemAvailable` = 4,096 MiB)
        //    MUST remain strictly clamped to `shared_ram_free_bytes` (`lmkd` / `MemAvailable`).
        let android_toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "14GiB" }
        [islands.phone]
        address = "192.0.2.60:30550"
        [islands.phone.units]
        igpu_vram = { use = true, budget = "free:100%" }
        "#;
        let android_cluster = ClusterConfig::parse_accord_toml(android_toml)
            .unwrap()
            .validate()
            .unwrap();
        let android_hw = BTreeMap::from([
            ("pc".to_string(), ios_hw["pc"].clone()),
            (
                "phone".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "igpu_vram".to_string(),
                        UnitHardwareReport::new(ios_vram, ios_vram)
                            .with_bw_bps(60_000_000_000)
                            .with_adapter("opencl:0", "opencl", 0)
                            .with_backing(ComputeBacking::UmaUnified),
                    )]),
                    is_uma: true,
                    os: Some("android".into()),
                    shared_ram_total_bytes: Some(12 * GIB),
                    shared_ram_free_bytes: Some(4 * GIB),
                    max_active_stages: Some(1),
                    ..Default::default()
                },
            ),
        ]);
        // 9 layers * 480 MiB = 4,320 MiB > 4,096 MiB MemAvailable -> Android MUST reject!
        assert!(
            plan_cluster_stages_detailed(
                &model_38l,
                None,
                &android_cluster,
                &android_hw,
                &DetailedPlanOptions::default()
            )
            .is_err(),
            "Android UMA must stay clamped to MemAvailable (4 GiB < 4,320 MiB)"
        );
        // 8 layers * 480 MiB = 3,840 MiB <= 4,096 MiB MemAvailable -> Android fits 8 layers!
        let model_37l = make_model(&[(480 * MIB, 0); 37], 128 * MIB, 0, None, 1);
        let android_plan = plan_cluster_stages_detailed(
            &model_37l,
            None,
            &android_cluster,
            &android_hw,
            &DetailedPlanOptions::default(),
        )
        .unwrap();
        assert_eq!(android_plan.stages[1].layer_count(), 8);
        assert_eq!(android_plan.island_pools["phone"].physical_ram_peak_bytes, 8 * 480 * MIB);
    }

    #[test]
    fn microbench_64l_multi_island_dp_with_shards() {
        use accord_gguf::{MetadataValue, ParsedShard, TensorEntry};
        use std::path::PathBuf;

        let n_layers = 64usize;
        let mut kv = BTreeMap::new();
        kv.insert(
            "general.architecture".to_string(),
            MetadataValue::Str("qwen3moe".to_string()),
        );
        kv.insert(
            "qwen3moe.block_count".to_string(),
            MetadataValue::U32(n_layers as u32),
        );
        kv.insert(
            "tokenizer.ggml.model".to_string(),
            MetadataValue::Str("gpt2".to_string()),
        );
        for k in 0..32 {
            kv.insert(
                format!("qwen3moe.meta_{k:02}"),
                MetadataValue::U32(k as u32),
            );
        }

        let mut tensors = Vec::new();
        let mut off = 0u64;
        let mut push_t = |name: String, byte_len: u64| {
            tensors.push(TensorEntry {
                name,
                dims: vec![4096, 1024],
                ggml_type: 12,
                offset_in_data: off,
                byte_len,
                shard_path: PathBuf::from("bench_64l.gguf"),
                file_data_base: 4096,
            });
            off += byte_len;
        };
        push_t("token_embd.weight".into(), 256 * MIB);
        push_t("output_norm.weight".into(), 64 * 1024);
        push_t("output.weight".into(), 256 * MIB);
        let suffixes = [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "post_attention_norm.weight",
        ];
        for il in 0..n_layers {
            for suf in suffixes {
                let sz = if suf.contains("_exps.") {
                    128 * MIB
                } else {
                    16 * MIB
                };
                push_t(format!("blk.{il}.{suf}"), sz);
            }
        }
        let shard = ParsedShard {
            path: PathBuf::from("bench_64l.gguf"),
            version: 3,
            alignment: 32,
            data_base: 4096,
            file_len: 4096 + off,
            kv,
            tensors,
        };
        let shards = [shard];

        let layer_specs: Vec<(u64, u64)> = (0..n_layers)
            .map(|_| (208 * MIB, 384 * MIB))
            .collect();
        let model = make_model(&layer_specs, 512 * MIB, 0, None, 1);

        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "14GiB" }
        gpu2_vram = { use = true, budget = "10GiB" }
        sys_ram   = { use = true, budget = "24GiB", by = "gpu1" }
        [islands.w1]
        address = "192.0.2.11:30550"
        [islands.w1.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        sys_ram   = { use = true, budget = "16GiB", by = "gpu1" }
        [islands.w2]
        address = "192.0.2.12:30550"
        [islands.w2.units]
        sys_ram   = { use = true, budget = "24GiB", by = "cpu" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = BTreeMap::from([
            (
                "pc".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([
                        ("gpu1_vram".into(), gpu_hw(16 * GIB, 14 * GIB, "0000:01:00.0")),
                        ("gpu2_vram".into(), gpu_hw(12 * GIB, 10 * GIB, "0000:02:00.0")),
                        ("sys_ram".into(), UnitHardwareReport::new(64 * GIB, 48 * GIB)),
                    ]),
                    shared_ram_total_bytes: Some(64 * GIB),
                    shared_ram_free_bytes: Some(48 * GIB),
                    ..Default::default()
                },
            ),
            (
                "w1".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([
                        ("gpu1_vram".into(), gpu_hw(16 * GIB, 12 * GIB, "0000:01:00.0")),
                        ("sys_ram".into(), UnitHardwareReport::new(32 * GIB, 24 * GIB)),
                    ]),
                    shared_ram_total_bytes: Some(32 * GIB),
                    shared_ram_free_bytes: Some(24 * GIB),
                    ..Default::default()
                },
            ),
            (
                "w2".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "sys_ram".into(),
                        UnitHardwareReport::new(32 * GIB, 24 * GIB)
                            .with_bw_bps(40_000_000_000)
                            .with_adapter("cpu:0", "cpu", 0)
                            .with_backing(ComputeBacking::CpuRam),
                    )]),
                    shared_ram_total_bytes: Some(32 * GIB),
                    shared_ram_free_bytes: Some(24 * GIB),
                    ..Default::default()
                },
            ),
        ]);

        let t0 = std::time::Instant::now();
        let plan = plan_cluster_stages_detailed(
            &model,
            Some(&shards),
            &cluster,
            &hw,
            &DetailedPlanOptions::default(),
        )
        .unwrap();
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(!plan.stages.is_empty());
        assert_eq!(plan.stages.first().unwrap().first_layer, 0);
        assert_eq!(plan.stages.last().unwrap().end_layer, n_layers);
        eprintln!(
            "[BENCH HOST-10] 64L multi-island DP (1027 tensors, 3 islands, 4 stages): {dt_ms:.2} ms (planned {} stages)",
            plan.stages.len()
        );
    }

    #[test]
    fn dict_ram_honors_zero_spill_ios_mmap_ceiling_and_per_layer_snapshot_scaling() {
        // 1. P1: With `spill = "0"` on nvme_cache (100 GiB max), 12 GiB Head PLE dictionary MUST
        //    still be charged to `dict_ram` (never zeroed by `cache_cap_bytes`)!
        let toml_ple = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "4GiB" }
        sys_ram   = { use = true, budget = "8GiB", by = "gpu1" }
        nvme_cache = { use = true, cache_dir = "/tmp/cache", max = "100GiB", spill = "0", by = "gpu1" }
        "#;
        let c_ple = ClusterConfig::parse_accord_toml(toml_ple).unwrap().validate().unwrap();
        let hw_ple = BTreeMap::from([(
            "pc".to_string(),
            IslandHardwareReport {
                units: BTreeMap::from([
                    ("gpu1_vram".into(), gpu_hw(4 * GIB, 4 * GIB, "0000:01:00.0")),
                    ("sys_ram".into(), UnitHardwareReport::new(32 * GIB, 16 * GIB)),
                    ("nvme_cache".into(), UnitHardwareReport::new(200 * GIB, 150 * GIB)),
                ]),
                shared_ram_total_bytes: Some(32 * GIB),
                shared_ram_free_bytes: Some(16 * GIB),
                ..Default::default()
            },
        )]);
        // 12 GiB PLE dictionary + 2 GiB layers + 1 GiB head: 1 GiB dict fits in VRAM, 11 GiB
        // overflows to RAM (> 8 GiB sys_ram cap) -> MUST fail because spill = "0"!
        let m_ple = make_model(&[(1 * GIB, 0), (1 * GIB, 0)], 1 * GIB, 12 * GIB, None, 1);
        assert!(
            plan_cluster_stages_detailed(&m_ple, None, &c_ple, &hw_ple, &DetailedPlanOptions::default())
                .is_err(),
            "spill=0 cache_dir must NOT zero out 11 GiB Head PLE dictionary RAM accounting"
        );
        // Raising `sys_ram` to `16GiB` (still `spill = "0"`) succeeds and accounts for the exact
        // 11 GiB Head PLE dictionary overflow in `dictionary_ram_bytes`!
        let c_ple_ram = ClusterConfig::parse_accord_toml(
            &toml_ple.replace(r#"budget = "8GiB""#, r#"budget = "16GiB""#),
        )
        .unwrap()
        .validate()
        .unwrap();
        let ok_ram = plan_cluster_stages_detailed(
            &m_ple,
            None,
            &c_ple_ram,
            &hw_ple,
            &DetailedPlanOptions::default(),
        )
        .unwrap();
        assert_eq!(ok_ram.stages[0].pools.dictionary_vram_bytes, 1 * GIB);
        assert_eq!(ok_ram.stages[0].pools.dictionary_ram_bytes, 11 * GIB);

        // 2. P2: iOS stage slice exceeding default 5.0 GiB `max_mmap_file_bytes` is rejected even
        //    when Metal working set is 10 GiB, and accepted when `max_mmap_file_bytes` is raised.
        let toml_ios = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "4GiB" }
        [islands.ipad]
        address = "192.0.2.50:30550"
        [islands.ipad.units]
        metal_vram = { use = true, budget = "10GiB" }
        "#;
        let c_ios = ClusterConfig::parse_accord_toml(toml_ios).unwrap().validate().unwrap();
        let make_ios = |override_mmap: Option<u64>| {
            BTreeMap::from([
                (
                    "pc".to_string(),
                    IslandHardwareReport {
                        units: BTreeMap::from([(
                            "gpu1_vram".into(),
                            gpu_hw(8 * GIB, 8 * GIB, "0000:01:00.0")
                                .with_backing(ComputeBacking::DiscreteVram),
                        )]),
                        os: Some("windows".into()),
                        ..Default::default()
                    },
                ),
                (
                    "ipad".to_string(),
                    IslandHardwareReport {
                        units: BTreeMap::from([(
                            "metal_vram".into(),
                            UnitHardwareReport::new(10 * GIB, 10 * GIB)
                                .with_adapter("metal:0", "metal", 0)
                                .with_backing(ComputeBacking::UmaUnified),
                        )]),
                        is_uma: true,
                        os: Some("ios".into()),
                        shared_ram_total_bytes: Some(16 * GIB),
                        shared_ram_free_bytes: Some(8 * GIB),
                        max_active_stages: Some(1),
                        max_mmap_file_bytes: override_mmap,
                        ..Default::default()
                    },
                ),
            ])
        };
        // PC fits 3 GiB (1 GiB head + 1 layer of 2 GiB), leaving 3 layers * 2 GiB = 6 GiB (> 5 GiB) for iPad!
        let m_big_ios = make_model(&[(2 * GIB, 0); 4], 1 * GIB, 0, None, 1);
        assert!(
            plan_cluster_stages_detailed(
                &m_big_ios,
                None,
                &c_ios,
                &make_ios(None),
                &DetailedPlanOptions::default()
            )
            .is_err(),
            "iOS stage exceeding default 5.0 GiB max_mmap_file_bytes must be rejected"
        );
        let entitled_plan = plan_cluster_stages_detailed(
            &m_big_ios,
            None,
            &c_ios,
            &make_ios(Some(8 * GIB)),
            &DetailedPlanOptions::default(),
        )
        .expect("explicit 8 GiB max_mmap_file_bytes entitlement must allow 6 GiB iOS slice");
        assert_eq!(entitled_plan.stages[1].island_id, "ipad");

        // 3. HOST-03: `per_layer_snapshot_bytes` scales by each stage's `(b - a)` count!
        let snap_opts = DetailedPlanOptions {
            device_scratch_and_snapshot_bytes: 128 * MIB,
            per_layer_snapshot_bytes: 100 * MIB,
            ..Default::default()
        };
        let snap_plan = plan_cluster_stages_detailed(
            &m_big_ios,
            None,
            &c_ios,
            &make_ios(Some(8 * GIB)),
            &snap_opts,
        )
        .unwrap();
        let s0 = &snap_plan.stages[0];
        let s1 = &snap_plan.stages[1];
        assert_eq!(
            s0.pools.resident_mandatory_bytes,
            1 * GIB + (s0.layer_count() as u64) * (2 * GIB + 100 * MIB) + 128 * MIB
        );
        assert_eq!(
            s1.pools.resident_mandatory_bytes,
            (s1.layer_count() as u64) * (2 * GIB + 100 * MIB) + 128 * MIB
        );
    }

    #[test]
    fn output_at_head_charges_output_head_and_draft_to_stage0_and_frees_remote_tail() {
        // 4 layers (each 2 GiB dense), 1 GiB token_embd, 1.5 GiB output_head, 512 MiB external draft.
        // Host GPU has 8 GiB VRAM; constrained remote edge GPU has 4.25 GiB VRAM.
        // Under TailOutput (output_at_head = false):
        //   Stage 0 (Host): 1 GiB embed + 2 layers (4 GiB) = 5 GiB <= 8 GiB,
        //   Stage 1 (Remote): 2 layers (4 GiB) + 1.5 GiB output_head + 0.5 GiB draft = 6 GiB > 4.25 GiB!
        //   Even 3 layers on Host (1 + 6 = 7 GiB) leaves 1 layer (2 GiB) + 1.5 + 0.5 = 4 GiB,
        //   so tighten Remote to 3.5 GiB: TailOutput fails (even 1 layer = 2 + 1.5 + 0.5 = 4 GiB > 3.5 GiB),
        //   while HeadOutput succeeds cleanly:
        //   Stage 0 (Host): 1 GiB embed + 1.5 GiB output_head + 0.5 GiB draft + 2 layers (4 GiB) = 7 GiB <= 8 GiB,
        //   Stage 1 (Remote): 1 layer (2 GiB) <= 3.5 GiB (or Host takes 3? 1+1.5+0.5+6=9>8, so 2+2=4>3.5 ->
        //   give Remote 4.5 GiB & 1.5 GiB layers so 2 layers = 3 GiB fits under HeadOutput but
        //   even 1 layer + 2 GiB output + 1 GiB draft = 4.5 GiB > 4 GiB fails under TailOutput!).
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "10GiB" }
        [islands.edge]
        address = "192.0.2.11:30550"
        [islands.edge.units]
        gpu1_vram = { use = true, budget = "4GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let hw = BTreeMap::from([
            (
                "pc".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "gpu1_vram".to_string(),
                        gpu_hw(12 * GIB, 12 * GIB, "0000:01:00.0"),
                    )]),
                    ..Default::default()
                },
            ),
            (
                "edge".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "gpu1_vram".to_string(),
                        gpu_hw(4 * GIB, 4 * GIB, "0000:01:00.0"),
                    )]),
                    ..Default::default()
                },
            ),
        ]);

        // 4 layers x 2 GiB dense = 8 GiB. embed = 1 GiB, output_head = 1536 MiB, ext_draft = 512 MiB.
        // Total = 11 GiB (cannot fit on 10 GiB pc alone).
        // TailOutput: edge needs >= 1 layer (2 GiB) + output_head (1.5 GiB) + draft (0.5 GiB) = 4 GiB,
        //   Wait: pc (10 GiB) can hold 1 embed + 3 layers = 7 GiB -> leaves 1 layer for edge.
        //   Make output_head = 2 GiB + draft = 512 MiB -> edge needs >= 2 + 2 + 0.5 = 4.5 GiB > 4 GiB -> FAIL!
        // HeadOutput: pc holds 1 embed + 2 output_head + 0.5 draft + 3 layers (6 GiB) = 9.5 GiB <= 10 GiB;
        //   edge holds 1 layer (2 GiB) + 0 output + 0 draft = 2 GiB <= 4 GiB -> PASS!
        let mut model = make_model(&[(2 * GIB, 0); 4], 3 * GIB, 0, None, 1);
        model.embed_bytes = 1 * GIB;
        model.output_head_bytes = 2 * GIB;

        let tail_opts = DetailedPlanOptions {
            external_drafter_bytes: 512 * MIB,
            output_at_head: false,
            ..Default::default()
        };
        assert!(
            plan_cluster_stages_detailed(&model, None, &cluster, &hw, &tail_opts).is_err(),
            "TailOutput must fail when remote edge cannot fit last layer + output_head + draft"
        );

        let head_opts = DetailedPlanOptions {
            external_drafter_bytes: 512 * MIB,
            output_at_head: true,
            ..Default::default()
        };
        let plan = plan_cluster_stages_detailed(&model, None, &cluster, &hw, &head_opts).unwrap();
        assert!(plan.output_at_head);
        assert_eq!(plan.stages.len(), 2);
        let s0 = &plan.stages[0];
        let s1 = &plan.stages[1];
        assert_eq!(s0.island_id, "pc");
        assert_eq!(s1.island_id, "edge");
        assert_eq!(s0.pools.external_drafter_bytes, 512 * MIB);
        assert_eq!(s1.pools.external_drafter_bytes, 0);
        assert_eq!(
            s0.pools.resident_mandatory_bytes,
            1 * GIB + 2 * GIB + 512 * MIB + (s0.layer_count() as u64) * 2 * GIB
        );
        assert_eq!(
            s1.pools.resident_mandatory_bytes,
            (s1.layer_count() as u64) * 2 * GIB
        );
        // Stage 1 persistent cache excludes head/output globals (SliceRole::Stage).
        let s1_expected_cache = estimate_slice_bytes_from_summary(
            &model,
            s1.first_layer,
            s1.end_layer,
            SliceRole::Stage,
            (s1.layer_count() as u64) * 2 * GIB,
        )
        .unwrap();
        assert_eq!(s1.pools.persistent_cache_bytes, s1_expected_cache);

        // Tied embeddings under HeadOutput MUST NOT double-charge token_embd on Stage 0 or Stage 1.
        // 5 layers x 2 GiB (10 GiB) + 1 GiB embed + 64 MiB norm + 512 MiB draft > 10 GiB pc -> 2 stages.
        let mut tied_model = make_model(&[(2 * GIB, 0); 5], 1 * GIB + 64 * MIB, 0, None, 1);
        tied_model.embed_bytes = 1 * GIB;
        tied_model.output_head_bytes = 64 * MIB;
        tied_model.tied_word_embeddings = true;
        let tied_plan =
            plan_cluster_stages_detailed(&tied_model, None, &cluster, &hw, &head_opts).unwrap();
        assert_eq!(tied_plan.stages.len(), 2);
        assert!(tied_plan.output_at_head);
        assert_eq!(
            tied_plan.stages[0].pools.resident_mandatory_bytes,
            1 * GIB + 64 * MIB + 512 * MIB + (tied_plan.stages[0].layer_count() as u64) * 2 * GIB
        );
        assert_eq!(
            tied_plan.stages[1].pools.resident_mandatory_bytes,
            (tied_plan.stages[1].layer_count() as u64) * 2 * GIB
        );
    }

    #[test]
    fn latency_first_plan_cost_avoids_slow_igpu_dump_and_prefers_faster_remote_cpu() {
        // 1. A 1-layer (1 GiB) overflow from fast dGPU (672 GB/s) to host DDR4 (45 GB/s) MUST NOT
        //    dump a full 5 GiB layer onto a slower remote iGPU (30 GB/s) just because iGPU has 0 spill.
        let toml_slow = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "14GiB" }
        sys_ram = { use = true, budget = "16GiB", by = "gpu1" }
        [islands.slow_apu]
        address = "192.0.2.11:30550"
        [islands.slow_apu.units]
        sys_ram = { use = true, budget = "16GiB", by = "igpu" }
        "#;
        let c_slow = ClusterConfig::parse_accord_toml(toml_slow).unwrap().validate().unwrap();
        let hw_slow = BTreeMap::from([
            (
                "pc".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([
                        ("gpu1_vram".into(), gpu_hw(16 * GIB, 14 * GIB, "0000:01:00.0").with_bw_bps(672_000_000_000)),
                        ("sys_ram".into(), UnitHardwareReport::new(64 * GIB, 40 * GIB).with_bw_bps(45_000_000_000)),
                    ]),
                    shared_ram_total_bytes: Some(64 * GIB),
                    shared_ram_free_bytes: Some(40 * GIB),
                    ..Default::default()
                },
            ),
            (
                "slow_apu".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "sys_ram".into(),
                        UnitHardwareReport::new(32 * GIB, 24 * GIB)
                            .with_bw_bps(30_000_000_000)
                            .with_backing(ComputeBacking::UmaUnified),
                    )]),
                    is_uma: true,
                    shared_ram_total_bytes: Some(32 * GIB),
                    shared_ram_free_bytes: Some(24 * GIB),
                    ..Default::default()
                },
            ),
        ]);
        // 3 layers x (2 GiB dense + 3 GiB MoE) = 15 GiB + 0? Use 1 GiB head + (1,4), (1,4), (1,4) = 16 GiB (spills 2 GiB).
        // On pc alone: 14/672 + 2/45 = 0.065s. Offloading L2 (5 GiB) to 30 GB/s APU: 11/672 + 5/30 = 0.183s!
        let m_ovf = make_model(&[(GIB, 4 * GIB); 3], GIB, 0, None, 1);
        let p_slow = plan_cluster_stages(&m_ovf, &c_slow, &hw_slow, &PlanOptions::default()).unwrap();
        assert_eq!(p_slow.stages.len(), 1, "must keep 2 GiB spill on 45 GB/s host RAM instead of dumping 5 GiB to 30 GB/s iGPU");

        // 2. A faster remote CpuRam worker (200 GB/s) MUST be chosen over spilling 10 GiB to 45 GB/s host RAM.
        let toml_cpu = toml_slow
            .replace("slow_apu", "fast_cpu")
            .replace(r#"by = "igpu""#, r#"by = "cpu""#);
        let c_cpu = ClusterConfig::parse_accord_toml(&toml_cpu).unwrap().validate().unwrap();
        let hw_cpu = BTreeMap::from([
            ("pc".to_string(), hw_slow["pc"].clone()),
            (
                "fast_cpu".to_string(),
                IslandHardwareReport {
                    units: BTreeMap::from([(
                        "sys_ram".into(),
                        UnitHardwareReport::new(64 * GIB, 48 * GIB)
                            .with_bw_bps(200_000_000_000)
                            .with_adapter("cpu:0", "cpu", 0)
                            .with_backing(ComputeBacking::CpuRam),
                    )]),
                    shared_ram_total_bytes: Some(64 * GIB),
                    shared_ram_free_bytes: Some(48 * GIB),
                    ..Default::default()
                },
            ),
        ]);
        // 5 layers x (1 GiB dense + 4 GiB MoE) + 1 GiB head = 26 GiB (12 GiB spill on pc alone).
        let m_big = make_model(&[(GIB, 4 * GIB); 5], GIB, 0, None, 1);
        let p_cpu = plan_cluster_stages(&m_big, &c_cpu, &hw_cpu, &PlanOptions::default()).unwrap();
        assert_eq!(p_cpu.stages.len(), 2, "must offload to 200 GB/s remote CPU worker instead of 45 GB/s host RAM spill");
        assert_eq!(p_cpu.stages[1].island_id, "fast_cpu");

        // 3. Linear scratch & smaller CpuRam base scratch (1/4 of GPU base scratch).
        let base_64k = estimate_device_base_scratch_bytes(&m_big, 65_536, 8192);
        let base_128k = estimate_device_base_scratch_bytes(&m_big, 131_072, 8192);
        assert!(base_64k < 1536 * MIB);
        assert!(base_128k - base_64k <= 256 * MIB, "scratch must scale linearly with ctx, not quadratically");
        let opts = DetailedPlanOptions {
            device_scratch_and_snapshot_bytes: 1024 * MIB,
            ..Default::default()
        };
        let p_scratch = plan_cluster_stages_detailed(&m_big, None, &c_cpu, &hw_cpu, &opts).unwrap();
        let cpu_st = p_scratch.stages.iter().find(|s| s.island_id == "fast_cpu").unwrap();
        assert_eq!(
            cpu_st.pools.resident_mandatory_bytes,
            (cpu_st.layer_count() as u64) * GIB + 256 * MIB
        );
    }
}
