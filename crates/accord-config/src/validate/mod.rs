//! Unified semantic validator for Accord cluster, local, gateway, and model configurations.
//!
//! Inputs: raw [`ClusterConfig`], `LocalSection`, `GatewaySection`, and model maps loaded
//! from TOML or JSON, plus runtime island reachability and protected model directory lists.
//! Outputs: canonical [`NormalizedCluster`] values and pre-launch readiness verification results.
//! Invariants: preserves every validation rule across groups, islands, units, leader resolution,
//! and cache-directory vs model-source overlap protection without altering raw input semantics.

mod paths;
mod units;

pub use paths::{check_cache_dir_against_protected, effective_parent_dir, normalize_path_key};
pub use units::is_sys_ram_unit_name;

use crate::schema::{
    ClusterConfig, IslandRole, NormalizedCluster, NormalizedIsland, is_valid_backend_name,
    is_valid_engine_name, is_valid_ident,
};
use anyhow::ensure;
use paths::check_dir_overlaps;
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use units::{
    IslandComputeIndex, build_compute_index_from_normalized, validate_island_units,
    validate_leader_from_index,
};

impl ClusterConfig {
    /// Validate this raw configuration (whether loaded from `.accord`/TOML or JSON)
    /// into a canonical [`NormalizedCluster`].
    pub fn validate(&self) -> anyhow::Result<NormalizedCluster> {
        ensure!(
            !self.islands.is_empty(),
            "cluster configuration must define at least one [islands.<id>]"
        );
        self.cluster.session_cache_ram.validate()?;

        // 1. Validate groups & compute per-island enablement and tier overrides.
        let mut disabled_by_group: BTreeSet<String> = BTreeSet::new();
        let mut group_tier_override: BTreeMap<String, (u32, String)> = BTreeMap::new();

        for (gid, group) in &self.groups {
            ensure!(is_valid_ident(gid), "invalid group id {gid:?}");
            if let Some(t) = group.tier {
                ensure!(t >= 1, "group {gid:?} tier must be >= 1, got {t}");
            }
            let mut seen_in_group = BTreeSet::new();
            for island_id in &group.islands {
                ensure!(
                    self.islands.contains_key(island_id),
                    "group {gid:?} references undefined island {island_id:?}"
                );
                ensure!(
                    seen_in_group.insert(island_id.as_str()),
                    "group {gid:?} lists island {island_id:?} more than once"
                );
                if !group.use_group {
                    disabled_by_group.insert(island_id.clone());
                } else if let Some(gt) = group.tier {
                    if let Some((prev_t, prev_gid)) = group_tier_override.get(island_id) {
                        ensure!(
                            *prev_t == gt,
                            "conflicting group tiers for island {island_id:?}: \
                             group {prev_gid:?} sets tier {prev_t}, group {gid:?} sets tier {gt}"
                        );
                    } else {
                        group_tier_override.insert(island_id.clone(), (gt, gid.clone()));
                    }
                }
            }
        }

        // 2. Validate each island and its units.
        let mut norm_islands = BTreeMap::new();
        let mut island_compute_maps: BTreeMap<String, IslandComputeIndex> = BTreeMap::new();

        for (island_id, icfg) in &self.islands {
            ensure!(is_valid_ident(island_id), "invalid island id {island_id:?}");
            let addr = icfg.address.trim();
            ensure!(
                !addr.is_empty() && !addr.chars().any(char::is_whitespace),
                "island {island_id:?} must specify a valid non-empty address"
            );
            ensure!(
                icfg.tier >= 1,
                "island {island_id:?} tier must be >= 1, got {}",
                icfg.tier
            );
            icfg.weight
                .validate()
                .map_err(|e| anyhow::anyhow!("island {island_id:?}: {e}"))?;
            let engine = match icfg.engine.as_deref() {
                Some(raw) => {
                    let trimmed = raw.trim();
                    ensure!(
                        is_valid_engine_name(trimmed),
                        "island {island_id:?}: invalid engine plugin name {raw:?} \
                         (use a single ASCII binary name such as \"accord-engine-example\" without path separators)"
                    );
                    Some(trimmed.to_string())
                }
                None => None,
            };
            let backend =
                crate::schema::validate_island_backend(island_id, icfg.backend.as_deref())?;

            let enabled = !disabled_by_group.contains(island_id);
            let effective_tier = match group_tier_override.get(island_id) {
                Some((gt, _)) => icfg.tier.max(*gt),
                None => icfg.tier,
            };

            for (k, v) in &icfg.tune {
                ensure!(
                    is_valid_ident(k),
                    "invalid [islands.{island_id}.tune] key {k:?}"
                );
                ensure!(
                    !v.trim().is_empty(),
                    "[islands.{island_id}.tune].{k} must not be empty"
                );
            }
            crate::schema::validate_engine_args(
                &format!("[islands.{island_id}].engine_args"),
                &icfg.engine_args,
            )?;

            let (norm_units, comp_idx) = validate_island_units(island_id, &icfg.units)?;
            island_compute_maps.insert(island_id.clone(), comp_idx);
            norm_islands.insert(
                island_id.clone(),
                NormalizedIsland {
                    island_id: island_id.clone(),
                    address: addr.to_string(),
                    role: icfg.role,
                    enabled,
                    tier: effective_tier,
                    weight: icfg.weight,
                    engine,
                    backend,
                    units: norm_units,
                    tune: icfg.tune.clone(),
                    engine_args: icfg.engine_args.clone(),
                },
            );
        }

        // 3. Validate [cluster].host.
        let host_island = self.cluster.host.trim();
        ensure!(!host_island.is_empty(), "[cluster].host must be specified");
        let host_entry = norm_islands.get(host_island).ok_or_else(|| {
            anyhow::anyhow!("[cluster].host references undefined island {host_island:?}")
        })?;
        ensure!(
            host_entry.enabled,
            "[cluster].host island {host_island:?} is disabled by a group with `use = false`"
        );
        ensure!(
            host_entry.role != IslandRole::Expert,
            "[cluster].host island {host_island:?} cannot have role = \"expert\""
        );

        // 4. Validate [cluster].leader (`<island>.<compute_id>`).
        let leader_raw = self.cluster.leader.trim();
        ensure!(
            !leader_raw.is_empty(),
            "[cluster].leader must be specified as \"<island>.<compute_id>\""
        );
        let (leader_island, leader_compute) = leader_raw.split_once('.').ok_or_else(|| {
            anyhow::anyhow!(
                "[cluster].leader {leader_raw:?} must have format \"<island>.<compute_id>\""
            )
        })?;
        ensure!(
            !leader_compute.contains('.')
                && is_valid_ident(leader_island)
                && is_valid_ident(leader_compute),
            "[cluster].leader {leader_raw:?} has invalid island or compute identifier"
        );
        let leader_isl = norm_islands.get(leader_island).ok_or_else(|| {
            anyhow::anyhow!("[cluster].leader references undefined island {leader_island:?}")
        })?;
        ensure!(
            leader_isl.enabled,
            "[cluster].leader island {leader_island:?} is disabled by a group with `use = false`"
        );
        ensure!(
            leader_isl.role != IslandRole::Expert,
            "[cluster].leader island {leader_island:?} cannot have role = \"expert\""
        );
        let leader_comp_idx = &island_compute_maps[leader_island];
        validate_leader_from_index(leader_island, leader_compute, leader_comp_idx)?;

        // 5. Validate [local], [gateway], [models.<name>], [cluster].default_model, and active_group.
        validate_local_section(&self.local)?;
        validate_gateway_section(&self.gateway)?;
        validate_models_map(&self.models)?;
        if let Some(ref dm) = self.cluster.default_model {
            let trimmed = dm.trim();
            ensure!(
                is_valid_ident(trimmed),
                "[cluster].default_model {dm:?} must be a valid model alias identifier"
            );
        }
        let active_group = match self.cluster.active_group.as_deref().map(str::trim) {
            None | Some("") => None,
            Some(g) if g.eq_ignore_ascii_case("all") => None,
            Some(g) => {
                ensure!(
                    is_valid_ident(g),
                    "[cluster].active_group {g:?} must be a valid group identifier"
                );
                ensure!(
                    self.groups.contains_key(g),
                    "[cluster].active_group {g:?} references undefined group (defined: {:?})",
                    self.groups.keys().collect::<Vec<_>>()
                );
                Some(g.to_string())
            }
        };

        // 6. Reject any overlap between host cache_dir and registered [models.*] parent directories.
        let mut protected_dirs: Vec<(&str, PathBuf, String)> = Vec::new();
        for (alias, m) in &self.models {
            for p in [Some(&m.path), m.draft.as_ref(), m.mmproj.as_ref()]
                .into_iter()
                .flatten()
            {
                let parent = effective_parent_dir(p);
                let norm = normalize_path_key(&parent)?;
                protected_dirs.push((alias.as_str(), parent, norm));
            }
        }
        if !protected_dirs.is_empty()
            && let Some(host_isl) = norm_islands.get(host_island)
        {
            let mut host_caches = Vec::new();
            for unit in host_isl.units.values() {
                if unit.use_unit
                    && let Some(ref cdir) = unit.cache_dir
                {
                    let norm = normalize_path_key(cdir)?;
                    host_caches.push((unit.unit_id.as_str(), cdir.clone(), norm));
                }
            }
            check_dir_overlaps(host_island, &protected_dirs, &host_caches)?;
        }

        Ok(NormalizedCluster {
            host_island: host_island.to_string(),
            leader_island: leader_island.to_string(),
            leader_compute_id: leader_compute.to_string(),
            wire_quant: self.cluster.wire_quant,
            session_cache_ram: self.cluster.session_cache_ram,
            default_model: self.cluster.default_model.clone(),
            active_group,
            local: self.local.clone(),
            gateway: self.gateway.clone(),
            models: self.models.clone(),
            islands: norm_islands,
            groups: self.groups.clone(),
        })
    }
}

pub fn validate_local_section(local: &crate::schema::LocalSection) -> anyhow::Result<()> {
    let eng = local.engine.trim();
    ensure!(
        eng.eq_ignore_ascii_case("auto") || is_valid_engine_name(eng),
        "[local].engine {eng:?} must be \"auto\" or a valid single ASCII binary name"
    );
    let backend = local.backend.trim();
    ensure!(
        is_valid_backend_name(backend),
        "[local].backend {backend:?} must be \"auto\" or a valid ASCII backend name (e.g. \"cuda\", \"metal\", \"vulkan\", \"hip\", \"opencl\", \"hexagon\", or \"cpu\")"
    );
    for (k, v) in &local.tune {
        ensure!(is_valid_ident(k), "invalid [local.tune] key {k:?}");
        ensure!(!v.trim().is_empty(), "[local.tune].{k} must not be empty");
    }
    crate::schema::validate_engine_args("[local].engine_args", &local.engine_args)?;
    for (idx, dir) in local.allowed_model_dirs.iter().enumerate() {
        ensure!(
            !dir.trim().is_empty(),
            "[local].allowed_model_dirs[{idx}] must not be empty"
        );
        ensure!(
            !dir.chars().any(char::is_control),
            "[local].allowed_model_dirs[{idx}] must not contain control characters"
        );
    }
    if let Some(p) = local.stage_port {
        ensure!(p > 0, "[local].stage_port must be in 1..=65535, got 0");
    }
    if let Some(p) = local.expert_port {
        ensure!(p > 0, "[local].expert_port must be in 1..=65535, got 0");
    }
    if let Some(t) = local.expert_threads {
        ensure!(t > 0, "[local].expert_threads must be > 0, got 0");
    }
    if let Some(ref dir) = local.expert_cache_dir {
        ensure!(
            !dir.trim().is_empty(),
            "[local].expert_cache_dir must not be empty"
        );
        ensure!(
            !dir.chars().any(char::is_control),
            "[local].expert_cache_dir must not contain control characters or NUL"
        );
    }
    if let Some(max_gib) = local.expert_cache_max_gib {
        ensure!(
            max_gib.is_finite() && max_gib > 0.0,
            "[local].expert_cache_max_gib must be finite and > 0.0, got {max_gib}"
        );
    }
    Ok(())
}

pub fn validate_gateway_section(gw: &crate::schema::GatewaySection) -> anyhow::Result<()> {
    for (name, val) in [
        ("max_body_bytes", gw.max_body_bytes.map(|v| v as u64)),
        ("max_queue", gw.max_queue.map(|v| v as u64)),
        ("max_queue_bytes", gw.max_queue_bytes.map(|v| v as u64)),
        ("max_prompt_tokens", gw.max_prompt_tokens.map(|v| v as u64)),
        ("max_output_tokens", gw.max_output_tokens.map(|v| v as u64)),
        ("max_context_tokens", gw.max_context_tokens.map(|v| v as u64)),
        ("sse_write_timeout_ms", gw.sse_write_timeout_ms),
    ] {
        if let Some(v) = val {
            ensure!(v > 0, "[gateway].{name} must be > 0");
        }
    }
    Ok(())
}

pub fn validate_models_map(
    models: &BTreeMap<String, crate::schema::ModelEntry>,
) -> anyhow::Result<()> {
    for (alias, entry) in models {
        ensure!(is_valid_ident(alias), "invalid model alias {alias:?}");
        ensure!(
            !entry.path.as_os_str().is_empty(),
            "[models.{alias}].path must be specified and non-empty"
        );
        if let Some(ref d) = entry.draft {
            ensure!(
                !d.as_os_str().is_empty(),
                "[models.{alias}].draft must not be empty when set"
            );
        }
        if let Some(ref m) = entry.mmproj {
            ensure!(
                !m.as_os_str().is_empty(),
                "[models.{alias}].mmproj must not be empty when set"
            );
        }
    }
    Ok(())
}

/// Verify Leader enablement, island reachability, and non-overlapping `cache_dir` vs
/// protected original model directories (`protected_model_dirs`) before launch.
pub fn validate_cluster_readiness(
    cluster: &NormalizedCluster,
    reachable_islands: &BTreeSet<String>,
    protected_model_dirs: &[PathBuf],
) -> anyhow::Result<()> {
    // 1. Re-verify leader island & leader compute unit are enabled.
    let leader_isl = cluster.islands.get(&cluster.leader_island).ok_or_else(|| {
        anyhow::anyhow!("leader island {:?} missing from cluster", cluster.leader_island)
    })?;
    ensure!(
        leader_isl.enabled,
        "leader island {:?} is disabled",
        cluster.leader_island
    );
    ensure!(
        leader_isl.role != IslandRole::Expert,
        "leader island {:?} cannot have role = \"expert\"",
        cluster.leader_island
    );
    let leader_idx = build_compute_index_from_normalized(leader_isl);
    validate_leader_from_index(&cluster.leader_island, &cluster.leader_compute_id, &leader_idx)?;

    // 2. Verify all enabled islands are reachable.
    let mut unreachable = Vec::new();
    for (id, isl) in &cluster.islands {
        if isl.enabled && !reachable_islands.contains(id) {
            unreachable.push(id.as_str());
        }
    }
    ensure!(
        unreachable.is_empty(),
        "cannot start cluster with unreachable enabled island(s): {}",
        unreachable.join(", ")
    );

    // 3. Enforce source-file protection: no enabled host cache_dir may overlap
    //    any protected original model directory (parents of `[models.*]` or CLI model paths).
    let mut protected_norm: Vec<(&str, PathBuf, String)> = Vec::new();
    for dir in protected_model_dirs {
        let norm = normalize_path_key(dir)?;
        protected_norm.push(("model_source", dir.clone(), norm));
    }
    if !protected_norm.is_empty()
        && let Some(host_isl) = cluster.islands.get(&cluster.host_island)
        && host_isl.enabled
    {
        let mut host_caches = Vec::new();
        for unit in host_isl.units.values() {
            if unit.use_unit
                && let Some(ref cdir) = unit.cache_dir
            {
                let norm = normalize_path_key(cdir)?;
                host_caches.push((unit.unit_id.as_str(), cdir.clone(), norm));
            }
        }
        check_dir_overlaps(&cluster.host_island, &protected_norm, &host_caches)?;
    }

    Ok(())
}
