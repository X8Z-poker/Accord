//! Per-stage backend resolution, engine identity/label helpers, and plugin capability checks
//! used by [`super::coalesce_planned_stages`].
//!
//! - **Inputs**: planned [`StageAssignment`], island config, CLI overrides, and discovered
//!   local/remote plugin manifests.
//! - **Outputs**: resolved backend string, [`ResolvedStageEngine`], and capability validation.
//! - **Invariants**: CLI `--backend` overrides apply only to `host_island`; `unit.backend = "auto"`
//!   skips `island.backend` and falls back to the probe default.

use super::CoalesceStagesContext;
use crate::auto_up_spawn::resolve_stage_config_engine;
use crate::keystore::resolve_engine_for_model;
use crate::plugin_caps::{
    AutoPluginSelection, DiscoveredPlugin, PluginCapabilities, plugin_supports_backend,
    select_compatible_plugin,
};
use accord_config::NormalizedIsland;
use accord_planner::{ComputeBacking, StageAssignment};
use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Resolved engine identity and optional capability manifest for one planned stage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedStageEngine {
    /// Canonical engine identity used to decide whether adjacent stages share one engine.
    pub engine_identity: String,
    /// Human-readable engine name for diagnostics and error messages.
    pub engine_label: String,
    /// Resolved local executable path (set for host stages, `None` for remote stages).
    pub local_bin: Option<PathBuf>,
    /// Probed plugin capabilities, when available.
    pub capabilities: Option<PluginCapabilities>,
}

/// Resolve the effective backend for a single planned stage using strict precedence:
/// `(is_host && cli_backend_override != "auto")` > `unit.backend` (with explicit `"auto"`
/// skipping `island.backend` and `local_backend_default`, falling back to probe default) >
/// `island.backend` (ignoring `"auto"`) > `(is_host && non-CPU && local_backend_default != "auto")`
/// > `st.backend` > (`CpuRam => "cpu"`, else `"auto"`).
pub(crate) fn resolve_stage_effective_backend(
    st: &StageAssignment,
    island: Option<&NormalizedIsland>,
    host_island: &str,
    cli_backend_override: Option<&str>,
) -> String {
    resolve_stage_effective_backend_with_local_default(
        st,
        island,
        host_island,
        cli_backend_override,
        None,
    )
}

/// Same as [`resolve_stage_effective_backend`], also applying an optional Host `[local].backend`
/// fallback below `unit.backend` and `island.backend` (and never overriding a `CpuRam` stage).
pub(crate) fn resolve_stage_effective_backend_with_local_default(
    st: &StageAssignment,
    island: Option<&NormalizedIsland>,
    host_island: &str,
    cli_backend_override: Option<&str>,
    local_backend_default: Option<&str>,
) -> String {
    let is_host = st.island_id == host_island;
    if is_host
        && let Some(cli) = cli_backend_override
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    {
        return cli.to_string();
    }

    let mut skip_lower_defaults = false;
    if let Some(unit_backend) = island
        .and_then(|isl| isl.unit_backend_for_compute(&st.compute_id))
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if unit_backend.eq_ignore_ascii_case("auto") {
            skip_lower_defaults = true;
        } else {
            return unit_backend.to_string();
        }
    }

    if !skip_lower_defaults
        && let Some(isl_backend) = island
            .and_then(|isl| isl.backend.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    {
        return isl_backend.to_string();
    }

    if !skip_lower_defaults
        && is_host
        && st.backing != ComputeBacking::CpuRam
        && let Some(local_def) = local_backend_default
            .map(str::trim)
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto"))
    {
        return local_def.to_string();
    }

    st.backend
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if st.backing == ComputeBacking::CpuRam {
                "cpu".to_string()
            } else {
                "auto".to_string()
            }
        })
}

/// Validate `backend` against the stage engine's `PluginCapabilities.backends`.
pub(crate) fn validate_stage_backend_against_caps(
    stage_label: &str,
    engine_label: &str,
    backend: &str,
    caps: Option<&PluginCapabilities>,
) -> Result<()> {
    if let Some(c) = caps
        && !plugin_supports_backend(c, Some(backend))
    {
        bail!(
            "stage {stage_label}: engine `{engine_label}` does not support backend {backend:?} \
             (supported backends: {:?})",
            c.backends
        );
    }
    Ok(())
}

fn normalize_plugin_name(name: &str) -> String {
    let trimmed = name.trim().to_ascii_lowercase();
    trimmed
        .strip_suffix(".exe")
        .unwrap_or(&trimmed)
        .to_string()
}

fn host_engine_identity(bin: &Path) -> String {
    let raw = bin.to_string_lossy();
    #[cfg(windows)]
    {
        format!("host:{}", raw.to_ascii_lowercase())
    }
    #[cfg(not(windows))]
    {
        format!("host:{raw}")
    }
}

fn host_engine_label(bin: &Path, caps: Option<&PluginCapabilities>) -> String {
    caps.map(|c| c.plugin.trim())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            bin.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("accord-engine")
                .to_string()
        })
}

/// Resolve a remote stage's engine identity and capabilities from the remote agent's
/// advertised `plugins` list and declarative `unit.engine` / `island.engine`.
/// When no explicit engine is configured, reuses `plugin_caps::select_compatible_plugin`
/// to filter by `(arch, backend)` and fail closed on ambiguity.
pub(crate) fn resolve_remote_stage_engine(
    island_id: &str,
    stage_cfg_engine: Option<&str>,
    remote_plugins: &[DiscoveredPlugin],
    arch: &str,
    backend: &str,
) -> Result<ResolvedStageEngine> {
    if let Some(name) = stage_cfg_engine.map(str::trim).filter(|s| !s.is_empty()) {
        let norm_req = normalize_plugin_name(name);
        let matched = remote_plugins.iter().find(|p| {
            normalize_plugin_name(&p.name) == norm_req
                || p.capabilities
                    .as_ref()
                    .is_some_and(|c| normalize_plugin_name(&c.plugin) == norm_req)
        });
        return Ok(ResolvedStageEngine {
            engine_identity: format!("remote:{island_id}:named:{norm_req}"),
            engine_label: name.to_string(),
            local_bin: None,
            capabilities: matched.and_then(|p| p.capabilities.clone()),
        });
    }

    let backend_opt = (!backend.trim().is_empty() && !backend.eq_ignore_ascii_case("auto"))
        .then_some(backend);
    match select_compatible_plugin(remote_plugins, arch, backend_opt) {
        AutoPluginSelection::Single(p) => {
            let norm_name = normalize_plugin_name(&p.name);
            Ok(ResolvedStageEngine {
                engine_identity: format!("remote:{island_id}:auto:{norm_name}"),
                engine_label: p.name.clone(),
                local_bin: None,
                capabilities: p.capabilities.clone(),
            })
        }
        AutoPluginSelection::Ambiguous(cands) => {
            let names: Vec<&str> = cands.iter().map(|p| p.name.as_str()).collect();
            bail!(
                "remote island '{island_id}' has multiple compatible Accord engine plugins for \
                 arch {arch:?} (backend {backend:?}; `engine = \"auto\"` is fail-closed when multiple \
                 plugins match): {}; set `engine = \"{}\"` in `cluster.toml` under \
                 `[islands.{island_id}]` (run `accord status -v` to inspect installed MIT-licensed \
                 `accord-engine-*` plugins)",
                names.join(", "),
                names[0]
            );
        }
        AutoPluginSelection::None => {
            let has_modern_arch_plugins = remote_plugins.iter().any(|p| {
                p.capabilities
                    .as_ref()
                    .is_some_and(|c| !c.architectures.is_empty())
            });
            if has_modern_arch_plugins {
                let installed: Vec<&str> = remote_plugins.iter().map(|p| p.name.as_str()).collect();
                bail!(
                    "remote island '{island_id}' has no installed engine plugin supporting arch \
                     {arch:?} and backend {backend:?} (installed: {})",
                    installed.join(", ")
                );
            }
            let default_plugin = remote_plugins.first();
            let label = default_plugin
                .map(|p| p.name.clone())
                .unwrap_or_else(|| "default".to_string());
            Ok(ResolvedStageEngine {
                engine_identity: format!("remote:{island_id}:default"),
                engine_label: label,
                local_bin: None,
                capabilities: default_plugin.and_then(|p| p.capabilities.clone()),
            })
        }
    }
}

pub(super) fn resolve_stage_engine_for_context(
    ctx: &CoalesceStagesContext<'_>,
    st: &StageAssignment,
    backend: &str,
    local_cache: &mut BTreeMap<(Option<String>, String), (PathBuf, Option<PluginCapabilities>)>,
    auto_fallback_bin: &mut Option<PathBuf>,
) -> Result<ResolvedStageEngine> {
    let stage_cfg_engine = resolve_stage_config_engine(
        &ctx.norm.islands,
        ctx.island_engines,
        &st.island_id,
        &st.compute_id,
    );
    if st.island_id != ctx.norm.host_island {
        let rplugins = ctx
            .remote_plugins
            .get(&st.island_id)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        return resolve_remote_stage_engine(
            &st.island_id,
            stage_cfg_engine,
            rplugins,
            ctx.arch,
            backend,
        );
    }

    if ctx.cli_engine.is_some()
        && let Some(hbin) = ctx.host_engine_bin
    {
        let caps = ctx.host_engine_caps.cloned();
        return Ok(ResolvedStageEngine {
            engine_identity: host_engine_identity(hbin),
            engine_label: host_engine_label(hbin, caps.as_ref()),
            local_bin: Some(hbin.to_path_buf()),
            capabilities: caps,
        });
    }

    let can_reuse_host_probe = stage_cfg_engine == ctx.host_preferred_engine
        && ctx.host_engine_bin.is_some()
        && (stage_cfg_engine.is_some()
            || ctx.local_engine_default.is_some()
            || ctx
                .host_engine_caps
                .is_none_or(|c| plugin_supports_backend(c, Some(backend))));
    if can_reuse_host_probe {
        let hbin = ctx.host_engine_bin.unwrap();
        let caps = ctx.host_engine_caps.cloned();
        return Ok(ResolvedStageEngine {
            engine_identity: host_engine_identity(hbin),
            engine_label: host_engine_label(hbin, caps.as_ref()),
            local_bin: Some(hbin.to_path_buf()),
            capabilities: caps,
        });
    }

    let cache_key = (
        stage_cfg_engine.map(str::to_string),
        backend.to_ascii_lowercase(),
    );
    let (bin, caps) = if let Some(cached) = local_cache.get(&cache_key) {
        cached.clone()
    } else {
        let (bin, caps) = resolve_engine_for_model(
            ctx.cli_engine,
            stage_cfg_engine,
            ctx.local_engine_default,
            ctx.arch,
            Some(backend),
        )?;
        local_cache.insert(cache_key, (bin.clone(), caps.clone()));
        (bin, caps)
    };
    if stage_cfg_engine.is_none() && auto_fallback_bin.is_none() {
        *auto_fallback_bin = Some(bin.clone());
    }
    Ok(ResolvedStageEngine {
        engine_identity: host_engine_identity(&bin),
        engine_label: host_engine_label(&bin, caps.as_ref()),
        local_bin: Some(bin),
        capabilities: caps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_config::ClusterConfig;
    use accord_planner::{FourPoolUsage, StageRole as PlannerStageRole};

    fn sample_stage(
        island_id: &str,
        compute_id: &str,
        backing: ComputeBacking,
        probe_backend: Option<&str>,
    ) -> StageAssignment {
        StageAssignment {
            stage_id: format!("{island_id}.{compute_id}"),
            island_id: island_id.into(),
            compute_id: compute_id.into(),
            address: "192.0.2.10:30550".into(),
            role: PlannerStageRole::Leader,
            backing,
            tier: 1,
            is_uma: backing != ComputeBacking::DiscreteVram,
            device_id: None,
            adapter_id: probe_backend.map(|b| format!("{b}:0")),
            backend: probe_backend.map(str::to_string),
            device_index: 0,
            est_bw_bps: 500_000_000_000,
            first_layer: 0,
            end_layer: 16,
            pools: FourPoolUsage::default(),
            vram_used_bytes: 0,
            ram_used_bytes: 0,
            vram_cap_bytes: 0,
            ram_cap_bytes: 0,
            cache_cap_bytes: None,
            compute_work: 1,
        }
    }

    #[test]
    fn local_backend_default_sits_below_unit_and_island_and_never_overrides_cpu_stage() {
        let doc = r#"
            [cluster]
            host = "host_pc"
            leader = "host_pc.gpu1"

            [islands.host_pc]
            address = "192.0.2.10:30550"
            [islands.host_pc.units]
            gpu1_vram = { use = true, budget = "14GiB" }
            gpu2_vram = { use = true, budget = "10GiB", backend = "vulkan" }
            gpu3_vram = { use = true, budget = "10GiB", backend = "auto" }
            sys_ram   = { use = true, budget = "24GiB", by = "cpu" }

            [islands.host_with_isl_backend]
            address = "192.0.2.11:30550"
            backend = "vulkan"
            [islands.host_with_isl_backend.units]
            gpu1_vram = { use = true, budget = "12GiB" }

            [islands.remote_box]
            address = "192.0.2.12:30550"
            [islands.remote_box.units]
            gpu1_vram = { use = true, budget = "12GiB" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(doc)
            .unwrap()
            .validate()
            .unwrap();
        let host_isl = norm.islands.get("host_pc");
        let isl_with_bk = norm.islands.get("host_with_isl_backend");
        let remote_isl = norm.islands.get("remote_box");

        let st_gpu1 = sample_stage("host_pc", "gpu1", ComputeBacking::DiscreteVram, Some("vulkan"));
        let st_gpu2 = sample_stage("host_pc", "gpu2", ComputeBacking::DiscreteVram, Some("cuda"));
        let st_gpu3 = sample_stage("host_pc", "gpu3", ComputeBacking::DiscreteVram, Some("hip"));
        let st_cpu = sample_stage("host_pc", "cpu", ComputeBacking::CpuRam, None);
        let st_isl_bk = sample_stage(
            "host_with_isl_backend",
            "gpu1",
            ComputeBacking::DiscreteVram,
            Some("hip"),
        );
        let st_remote = sample_stage("remote_box", "gpu1", ComputeBacking::DiscreteVram, Some("vulkan"));

        // [local].backend = "cuda" beats probe default ("vulkan") when unit & island backend unset.
        assert_eq!(
            resolve_stage_effective_backend_with_local_default(
                &st_gpu1,
                host_isl,
                "host_pc",
                None,
                Some("cuda"),
            ),
            "cuda"
        );
        // unit.backend = "vulkan" beats [local].backend = "cuda".
        assert_eq!(
            resolve_stage_effective_backend_with_local_default(
                &st_gpu2,
                host_isl,
                "host_pc",
                None,
                Some("cuda"),
            ),
            "vulkan"
        );
        // CLI --backend beats unit.backend = "vulkan" and [local].backend = "cuda".
        assert_eq!(
            resolve_stage_effective_backend_with_local_default(
                &st_gpu2,
                host_isl,
                "host_pc",
                Some("hip"),
                Some("cuda"),
            ),
            "hip"
        );
        // Explicit unit.backend = "auto" skips [local].backend and falls back to probe default ("hip").
        assert_eq!(
            resolve_stage_effective_backend_with_local_default(
                &st_gpu3,
                host_isl,
                "host_pc",
                None,
                Some("cuda"),
            ),
            "hip"
        );
        // island.backend = "vulkan" beats [local].backend = "cuda".
        assert_eq!(
            resolve_stage_effective_backend_with_local_default(
                &st_isl_bk,
                isl_with_bk,
                "host_with_isl_backend",
                None,
                Some("cuda"),
            ),
            "vulkan"
        );
        // [local].backend = "cuda" NEVER overrides a Host `by = "cpu"` stage.
        assert_eq!(
            resolve_stage_effective_backend_with_local_default(
                &st_cpu,
                host_isl,
                "host_pc",
                None,
                Some("cuda"),
            ),
            "cpu"
        );
        // [local].backend = "cuda" NEVER leaks onto remote islands.
        assert_eq!(
            resolve_stage_effective_backend_with_local_default(
                &st_remote,
                remote_isl,
                "host_pc",
                None,
                Some("cuda"),
            ),
            "vulkan"
        );
    }

    #[test]
    fn resolve_remote_stage_engine_reuses_select_compatible_plugin_and_rejects_ambiguity() {
        let mk = |name: &str, archs: &[&str], backends: &[&str]| DiscoveredPlugin {
            name: name.into(),
            path: PathBuf::from(name),
            capabilities: Some(PluginCapabilities {
                plugin: name.into(),
                protocol: "acrd-0.6".into(),
                backends: backends.iter().map(|s| (*s).into()).collect(),
                roles: vec!["head".into(), "stage".into(), "tail".into()],
                architectures: archs.iter().map(|s| (*s).into()).collect(),
                virtual_slice: true,
                ..Default::default()
            }),
            note: None,
        };
        let plugins = vec![
            mk("accord-engine-a", &["qwen35moe"], &["cpu", "vulkan"]),
            mk("accord-engine-b", &["qwen4exp", "qwen35moe"], &["cuda"]),
        ];
        // Narrowing by arch+backend picks the unique compatible plugin instead of plugins[0].
        let picked = resolve_remote_stage_engine("rem", None, &plugins, "qwen35moe", "cuda").unwrap();
        assert_eq!(picked.engine_label, "accord-engine-b");
        assert!(picked.engine_identity.contains(":auto:accord-engine-b"));

        // Unsupported arch+backend fails cleanly instead of blindly choosing plugins[0].
        assert!(resolve_remote_stage_engine("rem", None, &plugins, "gemma4", "cuda").is_err());

        // Ambiguous match fails closed with operator hint.
        let ambig = vec![
            mk("accord-engine-a", &["qwen35moe"], &["cpu"]),
            mk("accord-engine-b", &["qwen35moe"], &["cpu"]),
        ];
        assert!(resolve_remote_stage_engine("rem", None, &ambig, "qwen35moe", "cpu").is_err());
    }
}
