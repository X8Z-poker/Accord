//! Hardware report conversion, config auto-resolution, and stage launch binding helpers
//! for zero-hassle `accord up`.
//!
//! - **Inputs**: explicit or discovered cluster config, local/remote [`LocalProbeReport`], and
//!   planned [`StageAssignment`] specs.
//! - **Outputs**: validated [`NormalizedCluster`], planner [`IslandHardwareReport`], per-stage
//!   [`StageLaunchBinding`], and local `virtual_slice` capability maps.
//! - **Submodules**: [`slice_cache`] owns disk slice reclaim, shard digest caching, local GGUF
//!   slicing, and 4 MiB streaming slice transfers (re-exported here).

mod slice_cache;
mod slice_upload;
mod upload_pacing;

pub(crate) use crate::draft_plan::resolve_draft_owner_stage_idx;
#[cfg(test)]
pub(crate) use crate::draft_plan::{
    resolve_companion_draft_model, stage_owned_tap_layers_for_owner,
};
#[cfg(test)]
pub(crate) use slice_cache::compute_slice_cache_key;
#[allow(unused_imports)]
pub(crate) use slice_cache::{
    SLICE_CACHE_FORMAT_VERSION, dir_existing_gguf_bytes, dir_existing_host_slice_bytes,
    host_slice_stem, prepare_local_stage_slice_with_keep,
    reclaim_stale_host_slices_until_fit, reclaim_stale_slices_until_fit,
    resolve_shard_digests_cached,
};
#[allow(unused_imports)]
pub(crate) use slice_upload::{
    agent_rpc_call, ensure_remote_slice_cached, ensure_remote_slice_cached_with_pacing,
};
#[allow(unused_imports)]
pub(crate) use upload_pacing::{
    SliceUploadPacing, describe_upload_pacing_policy, select_slice_upload_pacing,
};
use crate::keystore::accord_default_cache_dir;
use crate::pair_cmd::{DEFAULT_AGENT_PORT, synthesize_host_config_toml};
use crate::probe::{GpuDeviceReport, GpuVendor, LocalProbeReport, probe_disk_space, run_local_probe};
use accord_config::{ByBinding, ClusterConfig, NormalizedCluster, NormalizedIsland, UnitKind};
use accord_planner::{ComputeBacking, IslandHardwareReport, StageAssignment, UnitHardwareReport};
use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::fs;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Resolve `--config`, `<accord_home>/cluster.toml`, legacy `<accord_home>/groups/default.toml`,
/// `./cluster.toml`, or synthesize a single-island local configuration so `accord up --model <GGUF>`
/// works with zero setup files.
pub(crate) fn resolve_or_synthesize_cluster(
    explicit_config: Option<&Path>,
) -> Result<(NormalizedCluster, Option<PathBuf>)> {
    if let Some(found) = crate::local_cfg::resolve_cluster_config_path(explicit_config, None)? {
        let norm = ClusterConfig::load_path(&found)?.validate()?;
        return Ok((norm, Some(found)));
    }

    let cache_dir = accord_default_cache_dir()?;
    let hw = run_local_probe(std::slice::from_ref(&cache_dir), &[], Duration::from_secs(1))?;
    let addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), DEFAULT_AGENT_PORT);
    let doc = synthesize_host_config_toml("host_main", addr, &hw, &cache_dir)?;
    let norm = ClusterConfig::parse_accord_toml(&doc)?.validate()?;
    Ok((norm, None))
}

/// Normalize Windows WDDM 8-digit PCI domains (`00000000:01:00.0` -> `0000:01:00.0`), standard
/// PCI bus IDs, driver UUIDs, DXGI LUIDs (`dxgi:...`), or UMA IDs.
fn normalize_gpu_device_id(gpu: &GpuDeviceReport) -> String {
    let trimmed = gpu.pci_bus_id.trim();
    if let Some(rest) = trimmed.strip_prefix("0000")
        && rest.len() >= 11
        && rest.as_bytes().get(4) == Some(&b':')
    {
        return rest.to_string();
    }
    let cols: Vec<&str> = trimmed.split(':').collect();
    if cols.len() == 3 && cols[0].len() == 4 {
        return trimmed.to_string();
    }
    let uuid = gpu.uuid.trim();
    if !uuid.is_empty() && !uuid.starts_with("drm:") && !uuid.starts_with("metal:") {
        return uuid.to_string();
    }
    if gpu.is_unified_memory {
        let tag = if gpu.id.is_empty() { "igpu" } else { gpu.id.as_str() };
        return format!("uma:{tag}");
    }
    uuid.to_string()
}

fn find_probed_gpu_for_compute_id<'a>(
    probe: &'a LocalProbeReport,
    compute_id: &str,
) -> Option<&'a GpuDeviceReport> {
    if let Some(exact) = probe.gpus.iter().find(|g| g.id == compute_id) {
        return Some(exact);
    }
    if compute_id == "metal" {
        return probe
            .gpus
            .iter()
            .find(|g| g.is_unified_memory && g.vendor == GpuVendor::Apple)
            .or_else(|| probe.gpus.iter().find(|g| g.is_unified_memory));
    }
    if compute_id == "igpu" {
        return probe.gpus.iter().find(|g| g.is_unified_memory);
    }
    if let Some(idx) = compute_id
        .strip_prefix("gpu")
        .and_then(|s| s.parse::<usize>().ok())
        .and_then(|idx_1| idx_1.checked_sub(1))
    {
        let discrete: Vec<&GpuDeviceReport> =
            probe.gpus.iter().filter(|g| !g.is_unified_memory).collect();
        if let Some(&g) = discrete.get(idx) {
            return Some(g);
        }
        return probe.gpus.get(idx);
    }
    None
}

fn resolved_gpu_adapter_fields(g: &GpuDeviceReport) -> (String, String, usize, u64) {
    let backend = if !g.backend.trim().is_empty() {
        g.backend.trim().to_string()
    } else if g.vendor == GpuVendor::Nvidia {
        "cuda".to_string()
    } else if g.vendor == GpuVendor::Apple {
        "metal".to_string()
    } else if g.vendor == GpuVendor::Qualcomm {
        "opencl".to_string()
    } else {
        "vulkan".to_string()
    };
    let adapter_id = if !g.adapter_id.trim().is_empty() {
        g.adapter_id.trim().to_string()
    } else {
        format!("{backend}:{}", g.device_index)
    };
    let bw_bps = if g.est_bw_bps > 0 {
        g.est_bw_bps
    } else {
        accord_probe::estimate_gpu_bw_bps(g.vendor, &g.gen_id, &g.name, g.is_unified_memory)
    };
    (adapter_id, backend, g.device_index, bw_bps)
}

/// Convert a `LocalProbeReport` into an `accord_planner::IslandHardwareReport` matching all
/// enabled units in `isl`, preserving real `(adapter_id, backend, device_index, est_bw_bps)`
/// and NEVER fabricating a fake `igpu` UMA when no usable GPU exists.
pub(crate) fn probe_to_island_hw(
    isl: &NormalizedIsland,
    probe: &LocalProbeReport,
    is_local_host: bool,
    max_active_stages: Option<u32>,
) -> Result<IslandHardwareReport> {
    probe_to_island_hw_with_overrides(
        isl,
        probe,
        is_local_host,
        max_active_stages,
        &accord_planner::MemoryBudgetOverrides::default(),
    )
}

/// Like [`probe_to_island_hw`], applying explicit per-island [`accord_planner::MemoryBudgetOverrides`]
/// so Windows WDDM everyday ceiling checks agree with the unified budget resolver.
pub(crate) fn probe_to_island_hw_with_overrides(
    isl: &NormalizedIsland,
    probe: &LocalProbeReport,
    is_local_host: bool,
    max_active_stages: Option<u32>,
    overrides: &accord_planner::MemoryBudgetOverrides,
) -> Result<IslandHardwareReport> {
    let mut units = BTreeMap::new();

    let remote_disk = probe
        .disks
        .first()
        .map(|d| (d.total_bytes, d.free_bytes))
        .unwrap_or((256 * 1024 * 1024 * 1024, 64 * 1024 * 1024 * 1024));

    for unit in isl.units.values() {
        if !unit.use_unit {
            continue;
        }
        match &unit.kind {
            UnitKind::SysRam => {
                let cpu_bw_bps = probe
                    .cpu
                    .as_ref()
                    .map(accord_probe::estimate_cpu_ram_bw_bps)
                    .unwrap_or(45_000_000_000);
                let rep = if unit.by == ByBinding::Cpu {
                    UnitHardwareReport::new(probe.ram_total_bytes, probe.ram_free_bytes)
                        .with_bw_bps(cpu_bw_bps)
                        .with_adapter("cpu:0", "cpu", 0)
                        .with_backing(ComputeBacking::CpuRam)
                } else if unit.by.is_uma_compute() {
                    let cid = unit.by.target_compute_id().unwrap_or("igpu");
                    if let Some(g) = find_probed_gpu_for_compute_id(probe, cid) {
                        let (adapter_id, backend, device_index, bw_bps) =
                            resolved_gpu_adapter_fields(g);
                        let dev_id = normalize_gpu_device_id(g);
                        let mut r =
                            UnitHardwareReport::new(probe.ram_total_bytes, probe.ram_free_bytes)
                                .with_bw_bps(bw_bps)
                                .with_adapter(adapter_id, backend, device_index)
                                .with_backing(ComputeBacking::UmaUnified);
                        if !dev_id.is_empty() {
                            r.device_id = Some(dev_id);
                        }
                        r
                    } else {
                        // 0 matching real UMA GPUs detected: compute unavailable (never fabricate).
                        UnitHardwareReport::new(0, 0).with_backing(ComputeBacking::UmaUnified)
                    }
                } else {
                    UnitHardwareReport::new(probe.ram_total_bytes, probe.ram_free_bytes)
                        .with_bw_bps(cpu_bw_bps)
                };
                units.insert(unit.unit_id.clone(), rep);
            }
            UnitKind::CacheStorage => {
                let (tot, free) = if is_local_host {
                    if let Some(ref cdir) = unit.cache_dir {
                        let _ = fs::create_dir_all(cdir);
                        let (dtot, dfree) = probe_disk_space(cdir).unwrap_or(remote_disk);
                        let cached = dir_existing_host_slice_bytes(Path::new(cdir));
                        (dtot, dfree.saturating_add(cached).min(dtot))
                    } else {
                        remote_disk
                    }
                } else {
                    remote_disk
                };
                units.insert(unit.unit_id.clone(), UnitHardwareReport::new(tot, free));
            }
            UnitKind::Vram { compute_id } => {
                if let Some(g) = find_probed_gpu_for_compute_id(probe, compute_id) {
                    let dev_id = normalize_gpu_device_id(g);
                    let (adapter_id, backend, device_index, bw_bps) =
                        resolved_gpu_adapter_fields(g);
                    let backing = if g.is_unified_memory {
                        ComputeBacking::UmaUnified
                    } else {
                        ComputeBacking::DiscreteVram
                    };
                    let mut rep = UnitHardwareReport::new(g.vram_total_bytes, g.vram_free_bytes)
                        .with_bw_bps(bw_bps)
                        .with_adapter(adapter_id, backend, device_index)
                        .with_backing(backing);
                    if !dev_id.is_empty() {
                        rep.device_id = Some(dev_id);
                    }
                    units.insert(unit.unit_id.clone(), rep);
                } else {
                    // Missing/absent GPU: mark 0 usable VRAM instead of inventing a fake UMA pool.
                    units.insert(
                        unit.unit_id.clone(),
                        UnitHardwareReport::new(0, 0).with_backing(ComputeBacking::DiscreteVram),
                    );
                }
            }
            UnitKind::Disabled => {}
        }
    }

    let is_uma = !probe.gpus.is_empty() && probe.gpus.iter().all(|g| g.is_unified_memory);
    let mut report = IslandHardwareReport {
        units,
        compute_devices: BTreeMap::new(),
        is_uma,
        os: Some(probe.os.clone()),
        shared_ram_total_bytes: Some(probe.ram_total_bytes),
        shared_ram_free_bytes: Some(probe.ram_free_bytes),
        max_active_stages,
        max_mmap_file_bytes: None,
        wddm_ram_cap_bytes: None,
        wddm_shared_reserve_bytes: None,
    };

    if probe.os.eq_ignore_ascii_case("windows") {
        let mut wddm_cfg = if is_local_host {
            accord_planner::WddmGuardConfig::for_local_os(&probe.os)
        } else {
            accord_planner::WddmGuardConfig::for_os(&probe.os)
        };
        if accord_planner::has_explicit_ram_override(isl, overrides) {
            // Honor explicit absolute/margin RAM overrides while preserving the WDDM reserve floor.
            wddm_cfg.enforce_everyday_pin_ceiling = false;
        }
        let assessment =
            accord_planner::apply_wddm_guard_to_island(&isl.island_id, &mut report, &wddm_cfg);
        for advisory in &assessment.advisories {
            eprintln!("accord: {advisory}");
        }
    }

    Ok(report)
}

/// Explicit per-stage launch binding resolved from `probe -> planner (StageAssignment)`.
/// Preserves mixed-vendor `(adapter_id, backend, device_index)` without forcing one global
/// backend across heterogeneous stages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StageLaunchBinding {
    pub adapter_id: Option<String>,
    pub backend: String,
    pub device_index: usize,
}

#[cfg(test)]
pub(crate) fn resolve_stage_launch_binding(
    st: &StageAssignment,
    host_island: &str,
    explicit_backend_override: Option<&str>,
) -> StageLaunchBinding {
    resolve_stage_launch_binding_with_island(st, None, host_island, explicit_backend_override)
}

pub(crate) fn resolve_stage_launch_binding_with_island(
    st: &StageAssignment,
    island: Option<&NormalizedIsland>,
    host_island: &str,
    explicit_backend_override: Option<&str>,
) -> StageLaunchBinding {
    let backend = crate::stage_coalesce::resolve_stage_effective_backend(
        st,
        island,
        host_island,
        explicit_backend_override,
    );
    StageLaunchBinding {
        adapter_id: st.adapter_id.clone(),
        backend,
        device_index: st.device_index,
    }
}

/// Pick the preferred engine selector for `host_island` during initial capability/hardware
/// probing: when the Leader compute unit resides on `host_island` and declares a unit-level
/// `engine`, prefer that over `[islands.<host>].engine`.
pub(crate) fn resolve_host_preferred_engine<'a>(
    norm: &'a NormalizedCluster,
    island_engines: &'a BTreeMap<String, String>,
) -> Option<&'a str> {
    let leader_unit_engine = if norm.leader_island == norm.host_island {
        norm.islands
            .get(&norm.host_island)
            .and_then(|isl| isl.unit_engine_for_compute(&norm.leader_compute_id))
    } else {
        None
    };
    leader_unit_engine.or_else(|| island_engines.get(&norm.host_island).map(String::as_str))
}

/// Resolve per-stage `virtual_slice` capability for every local stage on `host_island` (and
/// validate model architecture compatibility when local stages use distinct unit engines).
/// Also returns any arch-matched `auto` engine binary used by stages without explicit config.
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_local_stage_virtual_slice_map(
    norm: &NormalizedCluster,
    island_engines: &BTreeMap<String, String>,
    stages: &[StageAssignment],
    cli_engine: Option<&Path>,
    host_preferred_engine: Option<&str>,
    host_engine_bin: Option<&Path>,
    host_engine_virtual_slice: bool,
    local_engine_default: Option<&str>,
    arch: &str,
    backend: Option<&str>,
) -> Result<(BTreeMap<u16, bool>, Option<PathBuf>)> {
    let mut stage_vs = BTreeMap::new();
    let mut probed_cache: BTreeMap<(Option<String>, String), (PathBuf, bool)> = BTreeMap::new();
    let mut auto_fallback_bin = if cli_engine.is_none() && host_preferred_engine.is_none() {
        host_engine_bin.map(Path::to_path_buf)
    } else {
        None
    };

    for (idx, st) in stages.iter().enumerate() {
        if st.island_id != norm.host_island {
            continue;
        }
        let stage_id = u16::try_from(idx).context("stage index overflow")?;
        if cli_engine.is_some() {
            stage_vs.insert(stage_id, host_engine_virtual_slice);
            continue;
        }
        let stage_cfg_engine = crate::auto_up_spawn::resolve_stage_config_engine(
            &norm.islands,
            island_engines,
            &st.island_id,
            &st.compute_id,
        );
        if stage_cfg_engine == host_preferred_engine && host_engine_bin.is_some() {
            stage_vs.insert(stage_id, host_engine_virtual_slice);
            continue;
        }
        let stage_backend = crate::stage_coalesce::resolve_stage_effective_backend(
            st,
            norm.islands.get(&st.island_id),
            &norm.host_island,
            backend,
        );
        let cache_key = (
            stage_cfg_engine.map(str::to_string),
            stage_backend.to_ascii_lowercase(),
        );
        let (bin, vs) = if let Some(cached) = probed_cache.get(&cache_key) {
            cached.clone()
        } else {
            let (bin, caps) = crate::keystore::resolve_engine_for_model(
                None,
                stage_cfg_engine,
                local_engine_default,
                arch,
                Some(stage_backend.as_str()),
            )?;
            let vs = caps.as_ref().is_some_and(|c| c.virtual_slice);
            probed_cache.insert(cache_key, (bin.clone(), vs));
            (bin, vs)
        };
        if stage_cfg_engine.is_none() && auto_fallback_bin.is_none() {
            auto_fallback_bin = Some(bin);
        }
        stage_vs.insert(stage_id, vs);
    }
    Ok((stage_vs, auto_fallback_bin))
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_gguf::{DraftModelSummary, align_up};

    fn write_tiny_draft_gguf(path: &Path, target_layers: &[u32]) {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        let k1 = b"dflash.selector_rank";
        out.extend_from_slice(&(k1.len() as u64).to_le_bytes());
        out.extend_from_slice(k1);
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&32u32.to_le_bytes());
        let k2 = b"dflash.target_layers";
        out.extend_from_slice(&(k2.len() as u64).to_le_bytes());
        out.extend_from_slice(k2);
        out.extend_from_slice(&9u32.to_le_bytes());
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&(target_layers.len() as u64).to_le_bytes());
        for &l in target_layers {
            out.extend_from_slice(&l.to_le_bytes());
        }
        let tname = b"dflash.fc.weight";
        out.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        out.extend_from_slice(tname);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&32u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        let data_base = align_up(out.len() as u64, 32).unwrap() as usize;
        out.resize(data_base + 128, 0x55);
        fs::write(path, out).unwrap();
    }

    #[test]
    fn companion_draft_auto_discovery_no_draft_and_layer_bounds() {
        let dir = std::env::temp_dir().join(format!("accord_draft_disc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let trunk = dir.join("model.gguf");
        fs::write(&trunk, b"placeholder").unwrap();

        assert!(resolve_companion_draft_model(&trunk, None, false, 48).unwrap().is_none());

        let draft = dir.join("Model-DFlash2-Q8_0.gguf");
        write_tiny_draft_gguf(&draft, &[5, 15, 35, 45]);
        let found = resolve_companion_draft_model(&trunk, None, false, 48)
            .unwrap()
            .expect("must auto-discover single *dflash*.gguf");
        assert_eq!(found.1.drafter_kind, "dflash2");
        assert_eq!(found.1.target_layers, vec![5, 15, 35, 45]);

        assert!(resolve_companion_draft_model(&trunk, None, true, 48).unwrap().is_none());
        assert!(resolve_companion_draft_model(&trunk, Some(&draft), true, 48).is_err());
        assert!(resolve_companion_draft_model(&trunk, None, false, 45).is_err());

        let draft2 = dir.join("second-dflash.gguf");
        write_tiny_draft_gguf(&draft2, &[5]);
        assert!(resolve_companion_draft_model(&trunk, None, false, 48).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn slice_cache_key_invalidates_on_shard_2_change_and_role_or_range_change() {
        let d0 = "a0".repeat(32);
        let d1 = "b1".repeat(32);
        let d2_a = "c2".repeat(32);
        let d2_b = "d3".repeat(32);

        let k_a = compute_slice_cache_key(&[d0.clone(), d1.clone(), d2_a.clone()], "head", 0, 16);
        let k_b = compute_slice_cache_key(&[d0.clone(), d1.clone(), d2_b], "head", 0, 16);
        let k_role = compute_slice_cache_key(&[d0.clone(), d1.clone(), d2_a.clone()], "stage", 0, 16);
        let k_range = compute_slice_cache_key(&[d0, d1, d2_a], "head", 0, 17);

        assert_eq!(k_a.len(), 32);
        assert_ne!(k_a, k_b, "changing shard 2 MUST invalidate slice cache key");
        assert_ne!(k_a, k_role, "changing role MUST invalidate slice cache key");
        assert_ne!(k_a, k_range, "changing layer range MUST invalidate slice cache key");
    }

    #[test]
    fn planned_mixed_vendor_adapter_binding_and_memory_cap_reach_worker_launch_unchanged() {
        use crate::probe::GpuGenId;
        use accord_gguf::{LayerFootprint, ModelSummary};
        use accord_planner::{PlanOptions, plan_cluster_stages};
        use accord_wire::StageRole;

        const GIB: u64 = 1024 * 1024 * 1024;
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "10GiB" }
        [islands.amd_box]
        address = "192.0.2.11:30550"
        [islands.amd_box.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();

        let pc_probe = LocalProbeReport {
            os: "windows".into(),
            arch: "x86_64".into(),
            cpu_threads: 20,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 64 * GIB,
            ram_free_bytes: 40 * GIB,
            disks: vec![],
            gpus: vec![GpuDeviceReport {
                id: "gpu1".into(),
                uuid: "GPU-11111111-2222-3333-4444-555555555555".into(),
                pci_bus_id: "00000000:01:00.0".into(),
                name: "Mock Discrete GPU A".into(),
                vram_total_bytes: 16 * GIB,
                vram_free_bytes: 14 * GIB,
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
        let amd_probe = LocalProbeReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_threads: 16,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 32 * GIB,
            ram_free_bytes: 24 * GIB,
            disks: vec![],
            gpus: vec![GpuDeviceReport {
                id: "gpu1".into(),
                uuid: "drm:card1".into(),
                pci_bus_id: "0000:06:00.0".into(),
                name: "Mock Discrete GPU B".into(),
                vram_total_bytes: 16 * GIB,
                vram_free_bytes: 14 * GIB,
                adapter_id: "vulkan:2".into(),
                backend: "vulkan".into(),
                device_index: 2,
                vendor: GpuVendor::Amd,
                gen_id: GpuGenId::AmdRdna3,
                is_unified_memory: false,
                est_bw_bps: 450_000_000_000,
                has_dp4: true,
                subgroup_size: 32,
            }],
            peers: vec![],
        };

        let hw_map = BTreeMap::from([
            (
                "pc".to_string(),
                probe_to_island_hw(&cluster.islands["pc"], &pc_probe, true, None).unwrap(),
            ),
            (
                "amd_box".to_string(),
                probe_to_island_hw(&cluster.islands["amd_box"], &amd_probe, false, Some(1)).unwrap(),
            ),
        ]);

        let model = ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 4,
            head_and_embed_bytes: 1 * GIB,
            embed_bytes: 0,
            output_head_bytes: 0,
            tied_word_embeddings: false,
            dictionary_table_bytes: 0,
            layers: (0..4)
                .map(|i| LayerFootprint {
                    layer: i,
                    dense_bytes: 4 * GIB,
                    routed_expert_bytes: 0,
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

        let plan = plan_cluster_stages(&model, &cluster, &hw_map, &PlanOptions::default()).unwrap();
        assert_eq!(plan.stages.len(), 2);

        let b0 = resolve_stage_launch_binding(&plan.stages[0], "pc", None);
        assert_eq!(b0.adapter_id.as_deref(), Some("cuda:0"));
        assert_eq!(b0.backend, "cuda");
        assert_eq!(b0.device_index, 0);

        let b1 = resolve_stage_launch_binding(&plan.stages[1], "pc", None);
        assert_eq!(b1.adapter_id.as_deref(), Some("vulkan:2"));
        assert_eq!(b1.backend, "vulkan");
        assert_eq!(b1.device_index, 2);

        // Host-local `--backend` MUST NOT leak to remote island (`amd_box`).
        let b0_ov = resolve_stage_launch_binding(&plan.stages[0], "pc", Some("vulkan"));
        assert_eq!(b0_ov.backend, "vulkan", "Host island applies explicit --backend override");
        let b1_ov = resolve_stage_launch_binding(&plan.stages[1], "pc", Some("cuda"));
        assert_eq!(
            b1_ov.backend, "vulkan",
            "Remote island MUST keep its probed backend even when Host passes --backend cuda"
        );

        let rb1 = crate::worker_launch::derive_stage_resource_box(
            cluster.islands.get("amd_box"),
            &plan.stages[1],
            &accord_wire::ResourceBox::default(),
        );
        assert_eq!(rb1.vram_budget_bytes, Some(12 * GIB));
        assert_eq!(rb1.vram_reserve_mib, None);

        let addr: SocketAddr = "127.0.0.1:30552".parse().unwrap();
        let argv1 = crate::worker_launch::build_worker_argv(
            &crate::worker_launch::WorkerLaunchSpec {
                stage_addr: addr,
                responder_id: "amd_box.stage_1",
                model_path: Path::new("s1.gguf"),
                stage_id: 1,
                role: StageRole::Tail,
                head_output: false,
                first_layer: 2,
                end_layer: 4,
                manifest_id_hex: &"11".repeat(32),
                slice_sha256_hex: &"22".repeat(32),
                plan_epoch: 1,
                backend: &b1.backend,
                device: b1.device_index,
                devices: &[],
                device_vram_budgets: &[],
                device_splits: &[],
                wire_quant: "q8_0",
                ctx_len: 8192,
                kv_cache: None,
                tap_layers: &[],
                drafter: None,
                draft_model: None,
                resource_box: &rb1,
                engine_args: &[],
                trace_stage: false,
                trace_stage_log: None,
                io_timeout_secs: None,
            },
        )
        .unwrap();
        assert!(argv1.windows(2).any(|w| w == ["--backend", "vulkan"]));
        assert!(argv1.windows(2).any(|w| w == ["--device", "2"]));
        assert!(argv1.windows(2).any(|w| w == ["--vram-budget-bytes", &(12 * GIB).to_string()]));
        assert!(!argv1.contains(&"--vram-reserve-mib".to_string()));
        assert!(!argv1.contains(&"--tuning-profile".to_string()));
    }

    #[test]
    fn cpu_ram_stage_resolves_explicit_cpu_adapter_backend_and_bw() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let toml = r#"
[cluster]
host = "pc"
leader = "pc.gpu1"

[islands.pc]
address = "192.0.2.20:30550"
[islands.pc.units]
gpu1_vram = { use = true, budget = "10GiB" }

[islands.cpu_box]
address = "192.0.2.30:30550"
[islands.cpu_box.units]
sys_ram = { use = true, budget = "24GiB", by = "cpu" }
"#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let cpu_probe = LocalProbeReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_threads: 16,
            os_page_bytes: 4096,
            cpu: Some(accord_probe::CpuInfo {
                vendor: accord_probe::CpuVendor::Amd,
                gen_id: accord_probe::CpuGenId::AmdZen4_5,
                raw_brand: "Mock Zen4 CPU".into(),
                logical_cores: 16,
                has_avx2: true,
                has_avx512: true,
                has_sha_ni: true,
            }),
            ram_total_bytes: 64 * GIB,
            ram_free_bytes: 48 * GIB,
            disks: vec![],
            gpus: vec![],
            peers: vec![],
        };
        let hw = probe_to_island_hw(
            norm.islands.get("cpu_box").unwrap(),
            &cpu_probe,
            false,
            Some(1),
        )
        .unwrap();
        let u = hw.units.get("sys_ram").expect("sys_ram unit");
        assert_eq!(u.backing, Some(ComputeBacking::CpuRam));
        assert_eq!(u.adapter_id.as_deref(), Some("cpu:0"));
        assert_eq!(u.backend.as_deref(), Some("cpu"));
        assert_eq!(u.device_index, Some(0));
        assert_eq!(u.est_bw_bps, Some(64_000_000_000));

        // Even when StageAssignment.backend is None, ComputeBacking::CpuRam defaults to "cpu".
        let stub = StageAssignment {
            stage_id: "cpu_box.cpu".into(),
            island_id: "cpu_box".into(),
            compute_id: "cpu".into(),
            address: "192.0.2.30:30550".into(),
            role: accord_planner::StageRole::Worker,
            backing: ComputeBacking::CpuRam,
            tier: 1,
            is_uma: true,
            device_id: None,
            adapter_id: None,
            backend: None,
            device_index: 0,
            est_bw_bps: 64_000_000_000,
            first_layer: 2,
            end_layer: 4,
            vram_cap_bytes: 0,
            vram_used_bytes: 0,
            ram_cap_bytes: 24 * GIB,
            ram_used_bytes: 8 * GIB,
            cache_cap_bytes: None,
            pools: Default::default(),
            compute_work: 0,
        };
        let binding = resolve_stage_launch_binding(&stub, "pc", None);
        assert_eq!(binding.backend, "cpu");
    }

    #[test]
    fn probe_to_island_hw_applies_windows_wddm_guard_and_respects_explicit_ram_budget() {
        use crate::probe::GpuGenId;
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        let make_probe = |os: &str| LocalProbeReport {
            os: os.into(),
            arch: "x86_64".into(),
            cpu_threads: 16,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 64 * GIB,
            ram_free_bytes: 44 * GIB,
            disks: vec![],
            gpus: vec![GpuDeviceReport {
                id: "gpu1".into(),
                uuid: "GPU-11111111-2222-3333-4444-555555555555".into(),
                pci_bus_id: "0000:01:00.0".into(),
                name: "Mock Discrete GPU".into(),
                vram_total_bytes: 16 * GIB,
                vram_free_bytes: 14 * GIB,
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

        // 1. Default Windows island without explicit sys_ram budget: clamped to 30 GiB safe WDDM pin cap.
        let toml_default = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        "#;
        let norm_def = ClusterConfig::parse_accord_toml(toml_default)
            .unwrap()
            .validate()
            .unwrap();
        let hw_win_def =
            probe_to_island_hw(&norm_def.islands["pc"], &make_probe("windows"), true, None)
                .unwrap();
        assert_eq!(hw_win_def.wddm_ram_cap_bytes, Some(30 * GIB));
        assert_eq!(hw_win_def.shared_ram_free_bytes, Some(44 * GIB));

        // 2. Percentage sys_ram budget (`free:80%`) on <= 64 GiB Windows keeps everyday ceiling active.
        let toml_pct = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        sys_ram = { use = true, by = "gpu1", budget = "free:80%" }
        "#;
        let norm_pct = ClusterConfig::parse_accord_toml(toml_pct)
            .unwrap()
            .validate()
            .unwrap();
        let hw_win_pct =
            probe_to_island_hw(&norm_pct.islands["pc"], &make_probe("windows"), true, None)
                .unwrap();
        assert_eq!(hw_win_pct.wddm_ram_cap_bytes, Some(30 * GIB));
        assert_eq!(hw_win_pct.units["sys_ram"].free_bytes, 44 * GIB);

        // 3. Explicit absolute/margin sys_ram override lifts everyday ceiling while preserving
        //    the 2048 MiB WDDM reserve floor without mutating raw free_bytes.
        let toml_explicit = toml_pct.replace("free:80%", "-8GiB");
        let norm_exp = ClusterConfig::parse_accord_toml(&toml_explicit)
            .unwrap()
            .validate()
            .unwrap();
        let hw_win_exp =
            probe_to_island_hw(&norm_exp.islands["pc"], &make_probe("windows"), true, None)
                .unwrap();
        assert_eq!(hw_win_exp.wddm_ram_cap_bytes, Some(44 * GIB - 2048 * MIB));
        assert_eq!(hw_win_exp.shared_ram_free_bytes, Some(44 * GIB));
        assert_eq!(hw_win_exp.units["sys_ram"].free_bytes, 44 * GIB);

        // 4. Linux probe: no WDDM deduction.
        let hw_lin =
            probe_to_island_hw(&norm_exp.islands["pc"], &make_probe("linux"), true, None).unwrap();
        assert_eq!(hw_lin.wddm_ram_cap_bytes, None);
        assert_eq!(hw_lin.shared_ram_free_bytes, Some(44 * GIB));
    }

    #[test]
    fn resolve_draft_owner_and_tap_layers_for_head_output_and_tail_output() {
        let make_stage = |island: &str, backing: ComputeBacking, first: usize, end: usize| StageAssignment {
            stage_id: format!("{island}.u0"),
            island_id: island.into(),
            compute_id: "u0".into(),
            address: "192.0.2.10:30550".into(),
            role: accord_planner::StageRole::Worker,
            backing,
            tier: 0,
            is_uma: false,
            device_id: None,
            adapter_id: None,
            backend: None,
            device_index: 0,
            est_bw_bps: 1,
            first_layer: first,
            end_layer: end,
            vram_cap_bytes: 0,
            vram_used_bytes: 0,
            ram_cap_bytes: 0,
            ram_used_bytes: 0,
            cache_cap_bytes: None,
            pools: Default::default(),
            compute_work: 0,
        };
        let draft = DraftModelSummary {
            drafter_kind: "dflash2".into(),
            block_size: 8,
            target_layers: vec![5, 15, 25, 35, 45],
            mtp_trunk_layers: None,
            byte_size: 1024,
            sha256: [0x22; 32],
        };

        // 1. Remote CPU Head [0..8) + Local GPU Tail [8..48) -> Tail owns draft, Head owns tap [5].
        let hetero_tail = vec![
            make_stage("worker_mini", ComputeBacking::CpuRam, 0, 8),
            make_stage("host_main", ComputeBacking::DiscreteVram, 8, 48),
        ];
        let owner_tail = resolve_draft_owner_stage_idx(&hetero_tail, "host_main", false);
        assert_eq!(owner_tail, 1);
        assert_eq!(
            stage_owned_tap_layers_for_owner(0, owner_tail, 0, 8, Some(&draft)),
            vec![5]
        );
        assert_eq!(
            stage_owned_tap_layers_for_owner(1, owner_tail, 8, 48, Some(&draft)),
            Vec::<u32>::new()
        );

        // 2. Local CPU Head [0..8) + Local GPU Tail [8..48) -> Tail owns draft, Head owns tap [5].
        let local_cpu_gpu = vec![
            make_stage("host_main", ComputeBacking::CpuRam, 0, 8),
            make_stage("host_main", ComputeBacking::DiscreteVram, 8, 48),
        ];
        assert_eq!(
            resolve_draft_owner_stage_idx(&local_cpu_gpu, "host_main", false),
            1
        );

        // 3. Local GPU Head [0..36) + Remote CPU Tail [36..48) -> Tail owns draft under TailOutput;
        //    under HeadOutput, Stage 0 owns draft and remote Stage 1 owns tap [45].
        let tail_remote = vec![
            make_stage("host_main", ComputeBacking::DiscreteVram, 0, 36),
            make_stage("worker_mini", ComputeBacking::CpuRam, 36, 48),
        ];
        let owner_remote_tail = resolve_draft_owner_stage_idx(&tail_remote, "host_main", false);
        assert_eq!(owner_remote_tail, 1);
        assert_eq!(
            stage_owned_tap_layers_for_owner(0, owner_remote_tail, 0, 36, Some(&draft)),
            vec![5, 15, 25, 35]
        );
        assert_eq!(
            stage_owned_tap_layers_for_owner(1, owner_remote_tail, 36, 48, Some(&draft)),
            Vec::<u32>::new()
        );

        let owner_head = resolve_draft_owner_stage_idx(&tail_remote, "host_main", true);
        assert_eq!(owner_head, 0);
        assert_eq!(
            stage_owned_tap_layers_for_owner(0, owner_head, 0, 36, Some(&draft)),
            Vec::<u32>::new()
        );
        assert_eq!(
            stage_owned_tap_layers_for_owner(1, owner_head, 36, 48, Some(&draft)),
            vec![45]
        );
    }

    #[test]
    fn probe_to_island_hw_preserves_ios_metal_working_set_end_to_end() {
        use crate::probe::GpuGenId;
        use accord_gguf::{LayerFootprint, ModelSummary};
        use accord_planner::{DetailedPlanOptions, plan_cluster_stages_detailed};

        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        let pc_probe = LocalProbeReport {
            os: "windows".into(),
            arch: "x86_64".into(),
            cpu_threads: 20,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 64 * GIB,
            ram_free_bytes: 40 * GIB,
            disks: vec![],
            gpus: vec![GpuDeviceReport {
                id: "gpu1".into(),
                uuid: "GPU-11111111-2222-3333-4444-555555555555".into(),
                pci_bus_id: "00000000:01:00.0".into(),
                name: "Mock Discrete GPU".into(),
                vram_total_bytes: 16 * GIB,
                vram_free_bytes: 14 * GIB,
                adapter_id: "cuda:0".into(),
                backend: "cuda".into(),
                device_index: 0,
                vendor: GpuVendor::Nvidia,
                gen_id: GpuGenId::NvidiaAda,
                is_unified_memory: false,
                est_bw_bps: 672_000_000_000,
                has_dp4: true,
                subgroup_size: 32,
            }],
            peers: vec![],
        };
        let ipad_probe = LocalProbeReport {
            os: "ios".into(),
            arch: "aarch64".into(),
            cpu_threads: 8,
            os_page_bytes: 16384,
            cpu: None,
            ram_total_bytes: 8192 * MIB,
            ram_free_bytes: 4980 * MIB,
            disks: vec![],
            gpus: vec![GpuDeviceReport {
                id: "metal".into(),
                uuid: "metal:0".into(),
                pci_bus_id: String::new(),
                name: "Apple M3 GPU".into(),
                vram_total_bytes: 5461 * MIB,
                vram_free_bytes: 5461 * MIB,
                adapter_id: "metal:0".into(),
                backend: "metal".into(),
                device_index: 0,
                vendor: GpuVendor::Apple,
                gen_id: GpuGenId::AppleMetal,
                is_unified_memory: true,
                est_bw_bps: 100_000_000_000,
                has_dp4: true,
                subgroup_size: 32,
            }],
            peers: vec![],
        };

        let ipad_addr: SocketAddr = "192.0.2.55:30550".parse().unwrap();
        let ipad_block = crate::pair_cmd::render_island_toml_block("ipad_m3", ipad_addr, Some(&ipad_probe), None);
        let cluster_toml = format!(
            "[cluster]\nhost = \"pc\"\nleader = \"pc.gpu1\"\n\
             [islands.pc]\naddress = \"192.0.2.10:30550\"\n[islands.pc.units]\n\
             gpu1_vram = {{ use = true, budget = \"14GiB\" }}\n\n{ipad_block}"
        );
        let norm = ClusterConfig::parse_accord_toml(&cluster_toml)
            .unwrap()
            .validate()
            .unwrap();

        let hw_map = BTreeMap::from([
            (
                "pc".to_string(),
                probe_to_island_hw(&norm.islands["pc"], &pc_probe, true, None).unwrap(),
            ),
            (
                "ipad_m3".to_string(),
                probe_to_island_hw(&norm.islands["ipad_m3"], &ipad_probe, false, Some(1)).unwrap(),
            ),
        ]);
        assert_eq!(hw_map["ipad_m3"].os.as_deref(), Some("ios"));

        // 39 layers * 480 MiB + 128 MiB head -> PC fits 29 layers, iPad Air M3 takes 10 layers (4,800 MiB <= 4,821 MiB).
        let model = ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 39,
            head_and_embed_bytes: 128 * MIB,
            embed_bytes: 0,
            output_head_bytes: 0,
            tied_word_embeddings: false,
            dictionary_table_bytes: 0,
            layers: (0..39)
                .map(|i| LayerFootprint {
                    layer: i,
                    dense_bytes: 480 * MIB,
                    routed_expert_bytes: 0,
                })
                .collect(),
            ..Default::default()
        };
        let plan = plan_cluster_stages_detailed(
            &model,
            None,
            &norm,
            &hw_map,
            &DetailedPlanOptions::default(),
        )
        .unwrap();
        assert_eq!(plan.stages.len(), 2);
        assert_eq!(plan.stages[1].island_id, "ipad_m3");
        assert_eq!(plan.stages[1].vram_cap_bytes, 4821 * MIB);
        assert_eq!(plan.stages[1].layer_count(), 10);

        let rb = crate::worker_launch::derive_stage_resource_box(
            norm.islands.get("ipad_m3"),
            &plan.stages[1],
            &accord_wire::ResourceBox::default(),
        );
        assert_eq!(rb.vram_budget_bytes, None);
        assert_eq!(rb.vram_reserve_mib, Some(640));
    }

    #[test]
    fn host_slice_reclaim_and_parallel_shard_digest_cache_work_cleanly() {
        use std::collections::BTreeSet;

        let dir = std::env::temp_dir().join(format!("accord_host_reclaim_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // 1. Parallel uncached multi-shard hashing + warm cache hit.
        let mut shards = Vec::new();
        for i in 0..4usize {
            let p = dir.join(format!("model-0000{}-of-00004.gguf", i + 1));
            fs::write(&p, vec![(i as u8 + 1) * 17; 4096 + i * 113]).unwrap();
            shards.push(p);
        }
        let cache_dir = dir.join("cache");
        let d1 = resolve_shard_digests_cached(&shards, &cache_dir).unwrap();
        assert_eq!(d1.len(), 4);
        for (i, hex) in d1.iter().enumerate() {
            assert_eq!(hex.len(), 64);
            assert_ne!(hex, &d1[(i + 1) % 4]);
        }
        let d2 = resolve_shard_digests_cached(&shards, &cache_dir).unwrap();
        assert_eq!(d1, d2);

        // 2. Host slice reclamation deletes oldest `slice_*.gguf` + `.sha256` while preserving
        //    kept stems and user source models.
        let old_slice = cache_dir.join("slice_old_head_L0_8.gguf");
        let old_sidecar = cache_dir.join("slice_old_head_L0_8.sha256");
        let keep_slice = cache_dir.join("slice_keep_tail_L8_16.gguf");
        let user_model = cache_dir.join("user_source_model.gguf");
        fs::write(&old_slice, vec![0xAA; 2048]).unwrap();
        fs::write(&old_sidecar, "deadbeef\n").unwrap();
        std::thread::sleep(Duration::from_millis(25));
        fs::write(&keep_slice, vec![0xBB; 2048]).unwrap();
        fs::write(&user_model, vec![0xCC; 4096]).unwrap();

        assert_eq!(dir_existing_host_slice_bytes(&cache_dir), 4096);
        let keep = BTreeSet::from(["slice_keep_tail_l8_16".to_string()]);
        let after_free = reclaim_stale_host_slices_until_fit(&cache_dir, 2000, 100, &keep);
        assert!(after_free >= 2000);
        assert!(!old_slice.exists(), "oldest stale slice must be reclaimed");
        assert!(!old_sidecar.exists(), "stale sidecar must be removed with slice");
        assert!(keep_slice.exists(), "kept slice must never be deleted");
        assert!(user_model.exists(), "arbitrary user GGUF must never be deleted");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_or_synthesize_cluster_finds_cluster_toml_and_default_group() {
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("accord_cfg_disc_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &dir) };

        let minimal_toml = |host: &str| {
            format!(
                "[cluster]\nhost = \"{host}\"\nleader = \"{host}.cpu\"\n\n\
                 [islands.{host}]\naddress = \"127.0.0.1:30550\"\n\
                 [islands.{host}.units]\nsys_ram = {{ use = true, budget = \"8GiB\", by = \"cpu\" }}\n"
            )
        };

        // 1. Discovers `<ACCORD_HOME>/cluster.toml` when no `cluster.accord` exists.
        let primary = dir.join("cluster.toml");
        fs::write(&primary, minimal_toml("home_primary")).unwrap();
        let (norm1, path1) = resolve_or_synthesize_cluster(None).unwrap();
        assert_eq!(norm1.host_island, "home_primary");
        assert_eq!(path1.as_deref(), Some(primary.as_path()));

        // 2. Falls back to `<ACCORD_HOME>/groups/default.toml` when `cluster.toml` is absent.
        fs::remove_file(&primary).unwrap();
        let groups_dir = dir.join("groups");
        fs::create_dir_all(&groups_dir).unwrap();
        let legacy_def = groups_dir.join("default.toml");
        fs::write(&legacy_def, minimal_toml("legacy_default")).unwrap();
        let (norm2, path2) = resolve_or_synthesize_cluster(None).unwrap();
        assert_eq!(norm2.host_island, "legacy_default");
        assert_eq!(path2.as_deref(), Some(legacy_def.as_path()));

        match prev_home {
            Some(v) => unsafe { std::env::set_var("ACCORD_HOME", v) },
            None => unsafe { std::env::remove_var("ACCORD_HOME") },
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
