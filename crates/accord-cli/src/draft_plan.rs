//! Speculative drafter selection, companion draft GGUF resolution, and per-stage
//! tap / `--drafter` propagation rules for `accord up`.
//!
//! Inputs: CLI `--drafter` / `--no-draft` / `--draft-model`, `[models.<alias>].draft`,
//! target GGUF summary (`n_layers`, `has_mtp_nextn`), local plugin capabilities, and raw `engine_args`.
//! Outputs: [`ResolvedDraftPlan`] containing verified companion draft artifact (if any),
//! explicit per-stage `--drafter` strings, clamped `max_window`, and stage tap ownership.

mod args;
mod companion;
use args::discover_single_companion_by_keyword;
pub(crate) use args::{
    RequestedDrafterMode, engine_args_drafter_override, engine_args_has_external_mtp,
};
#[cfg(test)]
pub(crate) use companion::resolve_companion_draft_model;
use companion::{
    clamp_verify_window_for_caps, inspect_draft_gguf_cached, resolve_companion_draft_model_cached,
    validate_companion_against_trunk,
};

use crate::auto_up::DEFAULT_DRAFT_MAX_WINDOW;
use crate::plugin_caps::{PluginCapabilities, plugin_supports_drafter};
use crate::stage_coalesce::CoalescedStageLaunch;
use accord_gguf::{DEFAULT_MTP_VERIFY_WINDOW, DraftModelSummary};
use accord_planner::StageAssignment;
use anyhow::{Result, bail, ensure};
use std::path::{Path, PathBuf};

/// Complete resolved speculative drafting plan for an `accord up` launch.
#[derive(Clone, Debug)]
pub(crate) struct ResolvedDraftPlan {
    pub(crate) requested_mode: RequestedDrafterMode,
    pub(crate) explicit_cli_draft: bool,
    pub(crate) used_external_mtp_arg: bool,
    pub(crate) companion_draft: Option<(PathBuf, DraftModelSummary)>,
    /// True only when `companion_draft` was auto-discovered under `RequestedDrafterMode::Auto`
    /// (never set for explicit `--draft-model`, `[models.<alias>].draft`, or `--drafter dflash2`).
    #[allow(dead_code)]
    pub(crate) auto_discovered_companion: bool,
    /// `--drafter` passed to `draft_owner_idx` (`None` = omit flag so engine keeps `auto`).
    pub(crate) owner_drafter_arg: Option<String>,
    /// `--drafter` passed to non-owning stages (`Some("auto")` when speculative drafting is
    /// active so recurrent stages allocate rollback slots without loading a drafter;
    /// `Some("none")` when drafting is disabled cluster-wide).
    pub(crate) other_stage_drafter_arg: Option<String>,
    pub(crate) max_window: u32,
    pub(crate) require_stage_max_window: bool,
    pub(crate) auto_embedded_mtp: bool,
}

fn sync_other_stage_drafter_arg(plan: &mut ResolvedDraftPlan) {
    let active = plan.requested_mode != RequestedDrafterMode::None
        && plan.require_stage_max_window
        && plan.max_window > 1;
    plan.other_stage_drafter_arg = Some(if active { "auto" } else { "none" }.to_string());
}

fn mtp_inline_plan(used_external_mtp_arg: bool) -> ResolvedDraftPlan {
    ResolvedDraftPlan {
        requested_mode: RequestedDrafterMode::Mtp,
        explicit_cli_draft: false,
        used_external_mtp_arg,
        companion_draft: None,
        auto_discovered_companion: false,
        owner_drafter_arg: Some("mtp".to_string()),
        other_stage_drafter_arg: Some("auto".to_string()),
        max_window: DEFAULT_MTP_VERIFY_WINDOW.clamp(2, DEFAULT_DRAFT_MAX_WINDOW),
        require_stage_max_window: true,
        auto_embedded_mtp: false,
    }
}

fn mtp_companion_plan(
    path: PathBuf,
    summary: DraftModelSummary,
    explicit_cli_draft: bool,
) -> ResolvedDraftPlan {
    let raw_win = summary.block_size.clamp(2, DEFAULT_DRAFT_MAX_WINDOW);
    ResolvedDraftPlan {
        requested_mode: RequestedDrafterMode::Mtp,
        explicit_cli_draft,
        used_external_mtp_arg: false,
        companion_draft: Some((path, summary)),
        auto_discovered_companion: false,
        owner_drafter_arg: Some("mtp".to_string()),
        other_stage_drafter_arg: Some("auto".to_string()),
        max_window: raw_win,
        require_stage_max_window: true,
        auto_embedded_mtp: false,
    }
}

/// Phase 1 (pre-plan): discover & inspect companion draft artifacts and resolve initial drafter
/// intent without validating against a single host plugin or clamping `max_window` prematurely.
/// Call [`finalize_draft_plan_for_stages`] after stage planning & coalescing to validate against
/// the actual draft-owning Tail stage engine and clamp `max_window` across all active stages.
#[allow(clippy::too_many_arguments)]
pub(crate) fn discover_initial_draft_plan(
    mode: RequestedDrafterMode,
    model_path: &Path,
    explicit_cli_draft: Option<&Path>,
    resolved_draft: Option<&Path>,
    model_n_layers: usize,
    model_has_mtp_nextn: bool,
    engine_args: &[String],
    host_cache_dir: Option<&Path>,
) -> Result<ResolvedDraftPlan> {
    match mode {
        RequestedDrafterMode::None => {
            ensure!(
                explicit_cli_draft.is_none(),
                "cannot specify both --draft-model and --no-draft / --drafter none"
            );
            Ok(ResolvedDraftPlan {
                requested_mode: mode,
                explicit_cli_draft: false,
                used_external_mtp_arg: false,
                companion_draft: None,
                auto_discovered_companion: false,
                owner_drafter_arg: Some("none".to_string()),
                other_stage_drafter_arg: Some("none".to_string()),
                max_window: 1,
                require_stage_max_window: true,
                auto_embedded_mtp: false,
            })
        }
        RequestedDrafterMode::Auto => {
            let ea_drafter = engine_args_drafter_override(engine_args);
            let skip_dflash_auto = explicit_cli_draft.is_none()
                && matches!(
                    ea_drafter,
                    Some(RequestedDrafterMode::Mtp | RequestedDrafterMode::None)
                );
            let draft_info = if skip_dflash_auto {
                None
            } else {
                resolve_companion_draft_model_cached(
                    model_path,
                    resolved_draft,
                    false,
                    model_n_layers,
                    host_cache_dir,
                )?
            };
            let auto_discovered_companion =
                draft_info.is_some() && explicit_cli_draft.is_none() && resolved_draft.is_none();
            let owner_drafter_arg = draft_info.as_ref().map(|(_, d)| d.drafter_kind.clone());
            let ea_mtp = ea_drafter == Some(RequestedDrafterMode::Mtp)
                || (ea_drafter != Some(RequestedDrafterMode::None)
                    && engine_args_has_external_mtp(engine_args));
            let ea_dflash = ea_drafter == Some(RequestedDrafterMode::DFlash2);
            let auto_embedded_mtp = draft_info.is_none()
                && model_has_mtp_nextn
                && ea_drafter != Some(RequestedDrafterMode::None);
            let default_win = if ea_mtp || auto_embedded_mtp {
                DEFAULT_MTP_VERIFY_WINDOW.clamp(2, DEFAULT_DRAFT_MAX_WINDOW)
            } else if ea_dflash {
                DEFAULT_DRAFT_MAX_WINDOW
            } else {
                1
            };
            let raw_win = draft_info.as_ref().map_or(default_win, |(_, d)| {
                d.block_size.clamp(2, DEFAULT_DRAFT_MAX_WINDOW)
            });
            let mut plan = ResolvedDraftPlan {
                requested_mode: mode,
                explicit_cli_draft: explicit_cli_draft.is_some(),
                used_external_mtp_arg: false,
                companion_draft: draft_info,
                auto_discovered_companion,
                owner_drafter_arg,
                other_stage_drafter_arg: None,
                max_window: raw_win,
                require_stage_max_window: true,
                auto_embedded_mtp,
            };
            sync_other_stage_drafter_arg(&mut plan);
            Ok(plan)
        }
        RequestedDrafterMode::DFlash2 => {
            let cand = match explicit_cli_draft {
                Some(p) => Some(p.to_path_buf()),
                None => match resolved_draft {
                    Some(p) => Some(p.to_path_buf()),
                    None => discover_single_companion_by_keyword(
                        model_path,
                        "dflash",
                        "--drafter none",
                    )?,
                },
            };
            let Some(draft_path) = cand else {
                bail!(
                    "--drafter dflash2 requested, but no companion *dflash*.gguf was found next to {}; pass --draft-model <DFLASH2.gguf>",
                    model_path.display()
                );
            };
            let summary = inspect_draft_gguf_cached(&draft_path, host_cache_dir)?;
            ensure!(
                summary.drafter_kind == "dflash2" || summary.drafter_kind == "dflash",
                "--drafter dflash2 requires a DFlash/DFlash2 artifact, but {} is {:?}",
                draft_path.display(),
                summary.drafter_kind
            );
            validate_companion_against_trunk(&draft_path, &summary, model_n_layers)?;
            let raw_win = summary.block_size.clamp(2, DEFAULT_DRAFT_MAX_WINDOW);
            let owner_kind = summary.drafter_kind.clone();
            Ok(ResolvedDraftPlan {
                requested_mode: mode,
                explicit_cli_draft: explicit_cli_draft.is_some(),
                used_external_mtp_arg: false,
                companion_draft: Some((draft_path, summary)),
                auto_discovered_companion: false,
                owner_drafter_arg: Some(owner_kind),
                other_stage_drafter_arg: Some("auto".to_string()),
                max_window: raw_win,
                require_stage_max_window: true,
                auto_embedded_mtp: false,
            })
        }
        RequestedDrafterMode::Mtp => {
            if let Some(exp_path) = explicit_cli_draft {
                let summary = inspect_draft_gguf_cached(exp_path, host_cache_dir)?;
                ensure!(
                    summary.drafter_kind == "mtp",
                    "--drafter mtp requires an MTP draft GGUF, but --draft-model {} is {:?}",
                    exp_path.display(),
                    summary.drafter_kind
                );
                validate_companion_against_trunk(exp_path, &summary, model_n_layers)?;
                return Ok(mtp_companion_plan(exp_path.to_path_buf(), summary, true));
            }
            if engine_args_has_external_mtp(engine_args) {
                return Ok(mtp_inline_plan(true));
            }
            if let Some(cfg_path) = resolved_draft
                && let Ok(summary) = inspect_draft_gguf_cached(cfg_path, host_cache_dir)
                && summary.drafter_kind == "mtp"
            {
                validate_companion_against_trunk(cfg_path, &summary, model_n_layers)?;
                return Ok(mtp_companion_plan(cfg_path.to_path_buf(), summary, false));
            }
            if model_has_mtp_nextn {
                return Ok(mtp_inline_plan(false));
            }
            if let Some(disc_path) =
                discover_single_companion_by_keyword(model_path, "mtp", "--drafter none")?
            {
                let summary = inspect_draft_gguf_cached(&disc_path, host_cache_dir)?;
                ensure!(
                    summary.drafter_kind == "mtp",
                    "auto-discovered file {} is {:?}, not an MTP draft GGUF",
                    disc_path.display(),
                    summary.drafter_kind
                );
                validate_companion_against_trunk(&disc_path, &summary, model_n_layers)?;
                return Ok(mtp_companion_plan(disc_path, summary, false));
            }
            bail!(
                "--drafter mtp requested, but model {} has no embedded MTP (`nextn`) blocks, no companion *mtp*.gguf in its directory, and no external `--mtp <DIR>` engine arg; pass --draft-model <MTP.gguf> or `-- --mtp <DIR>`",
                model_path.display()
            )
        }
    }
}

fn validate_plan_for_owner_caps(
    plan: &mut ResolvedDraftPlan,
    owner_caps: Option<&PluginCapabilities>,
) -> Result<()> {
    match plan.requested_mode {
        RequestedDrafterMode::None => {}
        RequestedDrafterMode::Auto => {
            if let Some(caps) = owner_caps {
                if let Some((ref dpath, ref dinfo)) = plan.companion_draft
                    && !plugin_supports_drafter(caps, &dinfo.drafter_kind)
                {
                    if plan.explicit_cli_draft {
                        bail!(
                            "engine `{}` does not support drafter {:?} for explicit --draft-model {} (supported: {:?})",
                            caps.plugin,
                            dinfo.drafter_kind,
                            dpath.display(),
                            caps.drafters
                        );
                    }
                    eprintln!(
                        "accord: skipping {} draft model {} ({} does not advertise {:?} support)",
                        dinfo.drafter_kind,
                        dpath.display(),
                        caps.plugin,
                        dinfo.drafter_kind
                    );
                    plan.companion_draft = None;
                    plan.auto_discovered_companion = false;
                    plan.owner_drafter_arg = None;
                    plan.require_stage_max_window = true;
                    if plan.auto_embedded_mtp && plugin_supports_drafter(caps, "mtp") {
                        plan.max_window =
                            DEFAULT_MTP_VERIFY_WINDOW.clamp(2, DEFAULT_DRAFT_MAX_WINDOW);
                    } else {
                        plan.auto_embedded_mtp = false;
                        plan.max_window = 1;
                    }
                } else if plan.companion_draft.is_none()
                    && plan.auto_embedded_mtp
                    && !plugin_supports_drafter(caps, "mtp")
                {
                    plan.auto_embedded_mtp = false;
                    plan.max_window = 1;
                    plan.require_stage_max_window = true;
                }
            }
        }
        RequestedDrafterMode::DFlash2 => {
            if let Some(caps) = owner_caps
                && !plugin_supports_drafter(caps, "dflash2")
                && !plugin_supports_drafter(caps, "dflash")
            {
                bail!(
                    "engine `{}` does not advertise `dflash2` support (supported drafters: {:?})",
                    caps.plugin,
                    caps.drafters
                );
            }
        }
        RequestedDrafterMode::Mtp => {
            if let Some(caps) = owner_caps
                && !plugin_supports_drafter(caps, "mtp")
            {
                bail!(
                    "engine `{}` does not advertise `mtp` support (supported drafters: {:?})",
                    caps.plugin,
                    caps.drafters
                );
            }
            if plan.used_external_mtp_arg {
                ensure!(
                    owner_caps.is_some_and(|c| plugin_supports_drafter(c, "mtp")),
                    "--drafter mtp with external --mtp engine arg requires an engine plugin that advertises `mtp` support"
                );
            }
        }
    }
    sync_other_stage_drafter_arg(plan);
    Ok(())
}

/// Phase 2 (post-plan): validate drafter capabilities against the resolved output-owning stage's
/// engine (`Stage 0` for `HeadOutput`, final stage for `TailOutput`) and clamp `max_window` to
/// the minimum `max_verify_rows` across ALL active stages.
pub(crate) fn finalize_draft_plan_for_stages(
    plan: &mut ResolvedDraftPlan,
    coalesced_stages: &[CoalescedStageLaunch],
    head_output: bool,
) -> Result<()> {
    let owner_idx =
        resolve_draft_owner_stage_idx_for_topology(coalesced_stages.len(), head_output);
    let owner_caps = coalesced_stages
        .get(owner_idx)
        .and_then(|cs| cs.engine.capabilities.as_ref());
    validate_plan_for_owner_caps(plan, owner_caps)?;
    for cs in coalesced_stages {
        plan.max_window = clamp_verify_window_for_caps(
            plan.max_window,
            cs.engine.capabilities.as_ref(),
            Some(&cs.stage.stage_id),
        );
    }
    sync_other_stage_drafter_arg(plan);
    Ok(())
}

/// Single-stage convenience entry point combining discovery, validation, and clamping (for unit tests).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_effective_draft_plan(
    mode: RequestedDrafterMode,
    model_path: &Path,
    explicit_cli_draft: Option<&Path>,
    resolved_draft: Option<&Path>,
    model_n_layers: usize,
    model_has_mtp_nextn: bool,
    local_engine_caps: Option<&PluginCapabilities>,
    engine_args: &[String],
) -> Result<ResolvedDraftPlan> {
    let mut plan = discover_initial_draft_plan(
        mode,
        model_path,
        explicit_cli_draft,
        resolved_draft,
        model_n_layers,
        model_has_mtp_nextn,
        engine_args,
        None,
    )?;
    validate_plan_for_owner_caps(&mut plan, local_engine_caps)?;
    plan.max_window = clamp_verify_window_for_caps(plan.max_window, local_engine_caps, None);
    sync_other_stage_drafter_arg(&mut plan);
    Ok(plan)
}

/// Determine which stage hosts the active drafter for `stage_count` stages under `head_output`:
/// `Stage 0` when `head_output` is `true`, otherwise the final stage (`stage_count - 1`).
pub(crate) fn resolve_draft_owner_stage_idx_for_topology(
    stage_count: usize,
    head_output: bool,
) -> usize {
    if head_output {
        0
    } else {
        stage_count.saturating_sub(1)
    }
}

/// Determine which stage hosts the active drafter: `Stage 0` when `head_output` is `true`,
/// otherwise the final stage (`stages.len().saturating_sub(1)`).
pub(crate) fn resolve_draft_owner_stage_idx(
    stages: &[StageAssignment],
    _host_island: &str,
    head_output: bool,
) -> usize {
    resolve_draft_owner_stage_idx_for_topology(stages.len(), head_output)
}

/// Assign per-stage `owned_tap_layers` from `draft`: `draft_owner_idx` keeps `[]` (captures its
/// own target layers locally with zero wire overhead), while all other stages own all `l` in
/// `draft.target_layers` within `[first_layer..end_layer)`.
pub(crate) fn stage_owned_tap_layers_for_owner(
    stage_idx: usize,
    draft_owner_idx: usize,
    first_layer: usize,
    end_layer: usize,
    draft: Option<&DraftModelSummary>,
) -> Vec<u32> {
    if stage_idx == draft_owner_idx {
        return Vec::new();
    }
    let Some(d) = draft else {
        return Vec::new();
    };
    let mut out: Vec<u32> = d
        .target_layers
        .iter()
        .copied()
        .filter(|&l| (l as usize) >= first_layer && (l as usize) < end_layer)
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_gguf::align_up;
    use std::fs;

    fn write_tiny_mtp_gguf(path: &Path, trunk_layers: u32) {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        let k = b"general.architecture";
        out.extend_from_slice(&(k.len() as u64).to_le_bytes());
        out.extend_from_slice(k);
        out.extend_from_slice(&8u32.to_le_bytes());
        let arch = b"qwen4exp";
        out.extend_from_slice(&(arch.len() as u64).to_le_bytes());
        out.extend_from_slice(arch);
        let tname = format!("blk.{trunk_layers}.nextn.eh_proj.weight");
        out.extend_from_slice(&(tname.len() as u64).to_le_bytes());
        out.extend_from_slice(tname.as_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&32u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        let data_base = align_up(out.len() as u64, 32).unwrap() as usize;
        out.resize(data_base + 128, 0x44);
        fs::write(path, out).unwrap();
    }

    fn sample_caps(plugin: &str, drafters: &[&str], max_verify_rows: Option<u32>) -> PluginCapabilities {
        PluginCapabilities {
            plugin: plugin.to_string(),
            protocol: "acrd-0.6".to_string(),
            backends: vec!["cuda".to_string()],
            roles: vec!["head".to_string(), "tail".to_string()],
            architectures: vec!["qwen4exp".to_string()],
            drafters: drafters.iter().map(|s| (*s).to_string()).collect(),
            modalities: vec!["text".to_string()],
            virtual_slice: true,
            head_output: false,
            max_verify_rows,
            multi_device_backends: vec![],
            max_remote_experts: None,
        }
    }

    #[test]
    fn requested_drafter_mode_parses_and_rejects_conflicts() {
        assert_eq!(RequestedDrafterMode::parse(None, false).unwrap(), RequestedDrafterMode::Auto);
        assert_eq!(
            RequestedDrafterMode::parse(Some("auto"), false).unwrap(),
            RequestedDrafterMode::Auto
        );
        assert_eq!(
            RequestedDrafterMode::parse(Some("dflash2"), false).unwrap(),
            RequestedDrafterMode::DFlash2
        );
        assert_eq!(
            RequestedDrafterMode::parse(Some("MTP"), false).unwrap(),
            RequestedDrafterMode::Mtp
        );
        assert_eq!(
            RequestedDrafterMode::parse(Some("none"), false).unwrap(),
            RequestedDrafterMode::None
        );
        assert_eq!(RequestedDrafterMode::parse(None, true).unwrap(), RequestedDrafterMode::None);
        assert_eq!(
            RequestedDrafterMode::parse(Some("none"), true).unwrap(),
            RequestedDrafterMode::None
        );
        assert!(RequestedDrafterMode::parse(Some("mtp"), true).is_err());
        assert!(RequestedDrafterMode::parse(Some("dflash2"), true).is_err());
        assert!(RequestedDrafterMode::parse(Some("bogus"), false).is_err());
    }

    #[test]
    fn effective_draft_plan_handles_none_embedded_mtp_and_companion_mtp() {
        let dir = std::env::temp_dir().join(format!("accord_draft_plan_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let trunk = dir.join("model.gguf");
        fs::write(&trunk, b"stub").unwrap();
        let mtp_48 = dir.join("Qwen3.8-MTP-Q4_0.gguf");
        write_tiny_mtp_gguf(&mtp_48, 48);

        let caps_alpha = sample_caps("accord-engine-alpha", &["none", "dflash2", "mtp"], Some(16));
        let caps_beta = sample_caps("accord-engine-beta", &["none", "dflash2", "mtp"], Some(4));
        let caps_no_mtp = sample_caps("accord-engine-strata-dflash-only", &["none", "dflash2"], Some(8));

        // 1. `--no-draft` / `--drafter none` propagates explicit `"none"` and `--max-window 1`
        //    to BOTH owner and non-owner stages so zero rollback slots are wasted.
        let p_none = resolve_effective_draft_plan(
            RequestedDrafterMode::None,
            &trunk,
            None,
            None,
            48,
            true,
            Some(&caps_alpha),
            &[],
        )
        .unwrap();
        assert!(p_none.companion_draft.is_none());
        assert_eq!(p_none.owner_drafter_arg.as_deref(), Some("none"));
        assert_eq!(p_none.other_stage_drafter_arg.as_deref(), Some("none"));
        assert_eq!(p_none.max_window, 1);
        assert!(p_none.require_stage_max_window);

        // 2. Embedded `has_mtp_nextn = true` with `--drafter mtp` needs no external file,
        //    clamps window, and keeps non-owning stages on `"auto"` for recurrent rollback.
        let p_emb = resolve_effective_draft_plan(
            RequestedDrafterMode::Mtp,
            &trunk,
            None,
            None,
            40,
            true,
            Some(&caps_beta),
            &[],
        )
        .unwrap();
        assert!(p_emb.companion_draft.is_none());
        assert_eq!(p_emb.owner_drafter_arg.as_deref(), Some("mtp"));
        assert_eq!(p_emb.other_stage_drafter_arg.as_deref(), Some("auto"));
        assert_eq!(p_emb.max_window, 4);
        assert!(p_emb.require_stage_max_window);

        // 3. `has_mtp_nextn = false` auto-discovers single `*mtp*.gguf` and enforces layer match (48 == 48).
        let p_comp = resolve_effective_draft_plan(
            RequestedDrafterMode::Mtp,
            &trunk,
            None,
            None,
            48,
            false,
            Some(&caps_alpha),
            &[],
        )
        .unwrap();
        assert!(p_comp.companion_draft.is_some());
        assert_eq!(p_comp.owner_drafter_arg.as_deref(), Some("mtp"));
        assert_eq!(p_comp.other_stage_drafter_arg.as_deref(), Some("auto"));
        assert_eq!(p_comp.max_window, 5);
        assert!(p_comp.require_stage_max_window);

        // Layer mismatch (40 != 48) fails fast!
        assert!(
            resolve_effective_draft_plan(
                RequestedDrafterMode::Mtp,
                &trunk,
                Some(&mtp_48),
                Some(&mtp_48),
                40,
                false,
                Some(&caps_alpha),
                &[],
            )
            .is_err()
        );

        // Engine without `"mtp"` capability fails fast!
        assert!(
            resolve_effective_draft_plan(
                RequestedDrafterMode::Mtp,
                &trunk,
                Some(&mtp_48),
                Some(&mtp_48),
                48,
                false,
                Some(&caps_no_mtp),
                &[],
            )
            .is_err()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn write_tiny_dflash2_gguf(path: &Path, target_layers: &[u32]) {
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
    fn external_mtp_pack_and_dflash2_discovery_gating() {
        let dir = std::env::temp_dir().join(format!(
            "accord_draft_plan_mtp_gate_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let trunk = dir.join("model.gguf");
        fs::write(&trunk, b"stub").unwrap();
        let dflash = dir.join("Model-DFlash2-q4_0.gguf");
        write_tiny_dflash2_gguf(&dflash, &[5, 15, 35, 45]);

        let caps_mtp = sample_caps("accord-engine-mtp", &["none", "dflash2", "mtp"], Some(8));
        let caps_no_mtp = sample_caps("accord-engine-no-mtp", &["none", "dflash2"], Some(8));
        let mtp_args = vec!["--mtp".to_string(), "/opt/mtp_pack".to_string()];
        let mtp_eq_args = vec!["--mtp=/opt/mtp_pack".to_string()];

        // 1. `--drafter mtp` + external `--mtp <dir>` with n_mtp_layers == 0 and mtp-capable engine:
        //    allowed, and companion DFlash2 is NOT auto-discovered!
        for ea in [&mtp_args, &mtp_eq_args] {
            let plan = resolve_effective_draft_plan(
                RequestedDrafterMode::Mtp,
                &trunk,
                None,
                None,
                48,
                false,
                Some(&caps_mtp),
                ea,
            )
            .unwrap();
            assert!(plan.companion_draft.is_none());
            assert!(!plan.auto_discovered_companion);
            assert_eq!(plan.owner_drafter_arg.as_deref(), Some("mtp"));
            assert_eq!(plan.other_stage_drafter_arg.as_deref(), Some("auto"));
            assert_eq!(plan.max_window, 5);
            assert!(plan.require_stage_max_window);
        }

        // 2. `--drafter mtp` + external `--mtp <dir>` fails closed when engine lacks `"mtp"` cap
        //    or has no capability manifest (`None`).
        assert!(
            resolve_effective_draft_plan(
                RequestedDrafterMode::Mtp,
                &trunk,
                None,
                None,
                48,
                false,
                Some(&caps_no_mtp),
                &mtp_args,
            )
            .is_err()
        );
        assert!(
            resolve_effective_draft_plan(
                RequestedDrafterMode::Mtp,
                &trunk,
                None,
                None,
                48,
                false,
                None,
                &mtp_args,
            )
            .is_err()
        );

        // 3. `--drafter mtp` without embedded `nextn` AND without `--mtp` (and no `*mtp*.gguf`)
        //    is still rejected with a clear error even when a companion `*dflash*.gguf` exists.
        let err = resolve_effective_draft_plan(
            RequestedDrafterMode::Mtp,
            &trunk,
            None,
            None,
            48,
            false,
            Some(&caps_mtp),
            &[],
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("nextn"), "unexpected error: {err}");
        assert!(err.contains("--mtp"), "unexpected error: {err}");

        // 4. `--drafter none` NEVER auto-discovers companion DFlash2.
        let plan_none = resolve_effective_draft_plan(
            RequestedDrafterMode::None,
            &trunk,
            None,
            None,
            48,
            false,
            Some(&caps_mtp),
            &[],
        )
        .unwrap();
        assert!(plan_none.companion_draft.is_none());
        assert!(!plan_none.auto_discovered_companion);
        assert_eq!(plan_none.owner_drafter_arg.as_deref(), Some("none"));
        assert_eq!(plan_none.other_stage_drafter_arg.as_deref(), Some("none"));
        assert_eq!(plan_none.max_window, 1);
        assert!(plan_none.require_stage_max_window);

        // 5. `--drafter auto` with `--drafter mtp` or `--drafter none` passed via `engine_args`
        //    skips companion DFlash2 auto-discovery.
        let ea_mtp = vec![
            "--drafter".to_string(),
            "mtp".to_string(),
            "--mtp".to_string(),
            "/opt/mtp_pack".to_string(),
        ];
        let plan_auto_ea_mtp = resolve_effective_draft_plan(
            RequestedDrafterMode::Auto,
            &trunk,
            None,
            None,
            48,
            false,
            Some(&caps_mtp),
            &ea_mtp,
        )
        .unwrap();
        assert!(plan_auto_ea_mtp.companion_draft.is_none());
        assert!(!plan_auto_ea_mtp.auto_discovered_companion);
        assert_eq!(plan_auto_ea_mtp.owner_drafter_arg, None);
        assert_eq!(plan_auto_ea_mtp.other_stage_drafter_arg.as_deref(), Some("auto"));
        assert_eq!(plan_auto_ea_mtp.max_window, 5);
        assert!(plan_auto_ea_mtp.require_stage_max_window);

        let ea_none = vec!["--drafter=none".to_string()];
        let plan_auto_ea_none = resolve_effective_draft_plan(
            RequestedDrafterMode::Auto,
            &trunk,
            None,
            None,
            48,
            false,
            Some(&caps_mtp),
            &ea_none,
        )
        .unwrap();
        assert!(plan_auto_ea_none.companion_draft.is_none());
        assert!(!plan_auto_ea_none.auto_discovered_companion);
        assert_eq!(plan_auto_ea_none.other_stage_drafter_arg.as_deref(), Some("none"));
        assert_eq!(plan_auto_ea_none.max_window, 1);
        assert!(plan_auto_ea_none.require_stage_max_window);

        // 6. `--drafter auto` and `--drafter dflash2` preserve existing DFlash2 auto-discovery.
        let plan_auto = resolve_effective_draft_plan(
            RequestedDrafterMode::Auto,
            &trunk,
            None,
            None,
            48,
            false,
            Some(&caps_mtp),
            &[],
        )
        .unwrap();
        assert!(plan_auto.auto_discovered_companion);
        assert_eq!(
            plan_auto.companion_draft.as_ref().map(|(p, _)| p.as_path()),
            Some(dflash.as_path())
        );
        assert_eq!(plan_auto.owner_drafter_arg.as_deref(), Some("dflash2"));
        assert_eq!(plan_auto.other_stage_drafter_arg.as_deref(), Some("auto"));
        assert_eq!(plan_auto.max_window, 8);
        assert!(plan_auto.require_stage_max_window);

        let plan_df2 = resolve_effective_draft_plan(
            RequestedDrafterMode::DFlash2,
            &trunk,
            None,
            None,
            48,
            false,
            Some(&caps_mtp),
            &[],
        )
        .unwrap();
        assert!(!plan_df2.auto_discovered_companion);
        assert_eq!(
            plan_df2.companion_draft.as_ref().map(|(p, _)| p.as_path()),
            Some(dflash.as_path())
        );
        assert_eq!(plan_df2.owner_drafter_arg.as_deref(), Some("dflash2"));
        assert_eq!(plan_df2.other_stage_drafter_arg.as_deref(), Some("auto"));
        assert_eq!(plan_df2.max_window, 8);
        assert!(plan_df2.require_stage_max_window);

        // 7. `--drafter auto` with NO companion draft and NO embedded MTP disables non-owner rollback.
        let _ = fs::remove_file(&dflash);
        let plan_auto_empty = resolve_effective_draft_plan(
            RequestedDrafterMode::Auto,
            &trunk,
            None,
            None,
            48,
            false,
            Some(&caps_mtp),
            &[],
        )
        .unwrap();
        assert!(plan_auto_empty.companion_draft.is_none());
        assert_eq!(plan_auto_empty.owner_drafter_arg, None);
        assert_eq!(plan_auto_empty.other_stage_drafter_arg.as_deref(), Some("none"));
        assert_eq!(plan_auto_empty.max_window, 1);
        assert!(plan_auto_empty.require_stage_max_window);

        // 8. `--drafter auto` with embedded MTP (`has_mtp_nextn = true`) activates non-owner rollback
        //    on MTP-capable engines and disables it when owner lacks MTP capability.
        let plan_auto_emb_mtp = resolve_effective_draft_plan(
            RequestedDrafterMode::Auto,
            &trunk,
            None,
            None,
            48,
            true,
            Some(&caps_mtp),
            &[],
        )
        .unwrap();
        assert_eq!(plan_auto_emb_mtp.other_stage_drafter_arg.as_deref(), Some("auto"));
        assert!(plan_auto_emb_mtp.max_window > 1);
        assert!(plan_auto_emb_mtp.require_stage_max_window);

        let plan_auto_emb_no_mtp = resolve_effective_draft_plan(
            RequestedDrafterMode::Auto,
            &trunk,
            None,
            None,
            48,
            true,
            Some(&caps_no_mtp),
            &[],
        )
        .unwrap();
        assert_eq!(plan_auto_emb_no_mtp.other_stage_drafter_arg.as_deref(), Some("none"));
        assert_eq!(plan_auto_emb_no_mtp.max_window, 1);
        assert!(plan_auto_emb_no_mtp.require_stage_max_window);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn post_plan_finalization_validates_remote_tail_caps_and_clamps_window_across_all_stages() {
        use crate::stage_coalesce::{CoalescedStageLaunch, ResolvedStageEngine};
        use accord_planner::{ComputeBacking, FourPoolUsage, StageRole};

        let make_launch = |island: &str,
                           role: StageRole,
                           first: usize,
                           end: usize,
                           caps: PluginCapabilities| CoalescedStageLaunch {
            stage: StageAssignment {
                stage_id: format!("{island}.gpu0"),
                island_id: island.to_string(),
                compute_id: "gpu0".to_string(),
                address: "192.0.2.10:30550".to_string(),
                role,
                backing: ComputeBacking::DiscreteVram,
                tier: 1,
                is_uma: false,
                device_id: Some("gpu0".to_string()),
                adapter_id: Some("cuda:0".to_string()),
                backend: Some("cuda".to_string()),
                device_index: 0,
                est_bw_bps: 0,
                first_layer: first,
                end_layer: end,
                pools: FourPoolUsage::default(),
                vram_used_bytes: 0,
                ram_used_bytes: 0,
                vram_cap_bytes: 0,
                ram_cap_bytes: 0,
                cache_cap_bytes: None,
                compute_work: 0,
            },
            constituent_stages: vec![],
            resolved_backend: "cuda".into(),
            devices: vec![],
            device_vram_budgets: vec![],
            device_splits: vec![],
            manual_device_ranges: vec![],
            engine: ResolvedStageEngine {
                engine_identity: format!("remote:{island}"),
                engine_label: caps.plugin.clone(),
                local_bin: None,
                capabilities: Some(caps),
            },
        };
        let dummy_summary = DraftModelSummary {
            drafter_kind: "dflash2".to_string(),
            target_layers: vec![4, 12],
            mtp_trunk_layers: None,
            block_size: 8,
            byte_size: 128,
            sha256: [0x11; 32],
        };

        // 1. Remote Tail supports dflash2 (max_verify_rows=8) while Head has max_verify_rows=4:
        //    companion draft is preserved for remote transfer, max_window clamps to min(8,4)=4,
        //    and non-owning stages receive `Some("auto")` for recurrent rollback.
        let stages_supported = vec![
            make_launch(
                "host_main",
                StageRole::Leader,
                0,
                24,
                sample_caps("head-engine", &["none"], Some(4)),
            ),
            make_launch(
                "remote_tail",
                StageRole::Worker,
                24,
                48,
                sample_caps("tail-engine", &["none", "dflash2"], Some(8)),
            ),
        ];
        let mut auto_plan = ResolvedDraftPlan {
            requested_mode: RequestedDrafterMode::Auto,
            explicit_cli_draft: false,
            used_external_mtp_arg: false,
            companion_draft: Some((PathBuf::from("model-dflash.gguf"), dummy_summary.clone())),
            auto_discovered_companion: true,
            owner_drafter_arg: Some("dflash2".to_string()),
            other_stage_drafter_arg: Some("auto".to_string()),
            max_window: 8,
            require_stage_max_window: true,
            auto_embedded_mtp: false,
        };
        finalize_draft_plan_for_stages(&mut auto_plan, &stages_supported, false).unwrap();
        assert!(auto_plan.companion_draft.is_some());
        assert_eq!(auto_plan.owner_drafter_arg.as_deref(), Some("dflash2"));
        assert_eq!(auto_plan.other_stage_drafter_arg.as_deref(), Some("auto"));
        assert_eq!(auto_plan.max_window, 4);

        // TailOutput with max_verify_rows >= 8 on all stages preserves max_window=8 and `"auto"`.
        let stages_tail_8 = vec![
            make_launch(
                "host_main",
                StageRole::Leader,
                0,
                24,
                sample_caps("head-engine", &["none"], Some(8)),
            ),
            make_launch(
                "remote_tail",
                StageRole::Worker,
                24,
                48,
                sample_caps("tail-engine", &["none", "dflash2"], Some(8)),
            ),
        ];
        let mut tail_plan_8 = ResolvedDraftPlan {
            requested_mode: RequestedDrafterMode::DFlash2,
            explicit_cli_draft: false,
            used_external_mtp_arg: false,
            companion_draft: Some((PathBuf::from("model-dflash.gguf"), dummy_summary.clone())),
            auto_discovered_companion: false,
            owner_drafter_arg: Some("dflash2".to_string()),
            other_stage_drafter_arg: Some("auto".to_string()),
            max_window: 8,
            require_stage_max_window: true,
            auto_embedded_mtp: false,
        };
        finalize_draft_plan_for_stages(&mut tail_plan_8, &stages_tail_8, false).unwrap();
        assert_eq!(tail_plan_8.owner_drafter_arg.as_deref(), Some("dflash2"));
        assert_eq!(tail_plan_8.other_stage_drafter_arg.as_deref(), Some("auto"));
        assert_eq!(tail_plan_8.max_window, 8);

        // 2. Remote Tail lacks dflash2: auto-discovered skips cleanly; explicit --draft-model errors.
        let stages_no_dflash = vec![
            make_launch(
                "host_main",
                StageRole::Leader,
                0,
                24,
                sample_caps("head-engine", &["none", "dflash2"], Some(16)),
            ),
            make_launch(
                "remote_tail",
                StageRole::Worker,
                24,
                48,
                sample_caps("tail-engine-no-df", &["none"], Some(8)),
            ),
        ];
        let mut auto_skip = ResolvedDraftPlan {
            requested_mode: RequestedDrafterMode::Auto,
            explicit_cli_draft: false,
            used_external_mtp_arg: false,
            companion_draft: Some((PathBuf::from("model-dflash.gguf"), dummy_summary.clone())),
            auto_discovered_companion: true,
            owner_drafter_arg: Some("dflash2".to_string()),
            other_stage_drafter_arg: Some("auto".to_string()),
            max_window: 8,
            require_stage_max_window: true,
            auto_embedded_mtp: false,
        };
        finalize_draft_plan_for_stages(&mut auto_skip, &stages_no_dflash, false).unwrap();
        assert!(auto_skip.companion_draft.is_none());
        assert_eq!(auto_skip.owner_drafter_arg, None);
        assert_eq!(auto_skip.other_stage_drafter_arg.as_deref(), Some("none"));
        assert_eq!(auto_skip.max_window, 1);
        assert!(auto_skip.require_stage_max_window);

        let mut explicit_fail = ResolvedDraftPlan {
            requested_mode: RequestedDrafterMode::Auto,
            explicit_cli_draft: true,
            used_external_mtp_arg: false,
            companion_draft: Some((PathBuf::from("model-dflash.gguf"), dummy_summary.clone())),
            auto_discovered_companion: false,
            owner_drafter_arg: Some("dflash2".to_string()),
            other_stage_drafter_arg: Some("auto".to_string()),
            max_window: 8,
            require_stage_max_window: true,
            auto_embedded_mtp: false,
        };
        assert!(finalize_draft_plan_for_stages(&mut explicit_fail, &stages_no_dflash, false).is_err());

        // 3. Under HeadOutput (`head_output = true`), Stage 0 owns drafting even when remote
        //    Stage 1 lacks dflash2, and taps are assigned to Stage 1 (never Stage 0) with `"auto"`.
        let head_summary = DraftModelSummary {
            target_layers: vec![4, 12, 35],
            ..dummy_summary
        };
        let mut head_plan = ResolvedDraftPlan {
            requested_mode: RequestedDrafterMode::Auto,
            explicit_cli_draft: false,
            used_external_mtp_arg: false,
            companion_draft: Some((PathBuf::from("model-dflash.gguf"), head_summary.clone())),
            auto_discovered_companion: true,
            owner_drafter_arg: Some("dflash2".to_string()),
            other_stage_drafter_arg: Some("auto".to_string()),
            max_window: 12,
            require_stage_max_window: true,
            auto_embedded_mtp: false,
        };
        finalize_draft_plan_for_stages(&mut head_plan, &stages_no_dflash, true).unwrap();
        assert!(head_plan.companion_draft.is_some());
        assert_eq!(head_plan.owner_drafter_arg.as_deref(), Some("dflash2"));
        assert_eq!(head_plan.other_stage_drafter_arg.as_deref(), Some("auto"));
        assert_eq!(head_plan.max_window, 8, "must still clamp to remote stage max_verify_rows");
        let owner_idx = resolve_draft_owner_stage_idx_for_topology(2, true);
        assert_eq!(owner_idx, 0);
        assert!(
            stage_owned_tap_layers_for_owner(0, owner_idx, 0, 24, Some(&head_summary)).is_empty()
        );
        assert_eq!(
            stage_owned_tap_layers_for_owner(1, owner_idx, 24, 48, Some(&head_summary)),
            vec![35]
        );
    }
}
