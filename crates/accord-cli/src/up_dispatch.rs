//! Command dispatch for `accord up` and `accord dev up` plus group-selection and gateway
//! token-limit normalization helpers.
//!
//! Input: parsed `Command::Up` and `DevAction::Up` variants from `crate::cli_args`,
//! `<ACCORD_HOME>/local.toml`, and optional cluster configuration files.
//! Output: invokes `auto_up::run_auto_up[_with_selection]` with validated resource-box,
//! drafter, API key source, idle-unload, and island-selection arguments.
//! Invariants: preserves exact CLI arg precedence, eager `--tune`/`engine_args` validation,
//! and `--ctx`-tracking gateway token limits without mutating legacy `DevAction::Up` defaults.

use crate::cli_args::{DevAction, UpCliArgs};
use crate::{auto_up, draft_plan, local_cfg, model_resolve, pause_cmd, secrets, up_cluster_filter};
use accord_config::ClusterConfig;
use anyhow::Result;
use std::path::{Path, PathBuf};

fn parse_api_key_source_flags(
    api_key_from: Option<&str>,
) -> Result<(Option<PathBuf>, Option<String>, bool)> {
    match api_key_from {
        Some(raw) => match secrets::parse_api_key_source(raw)? {
            secrets::ApiKeySource::File(p) => Ok((Some(p), None, false)),
            secrets::ApiKeySource::Env(v) => Ok((None, Some(v), false)),
            secrets::ApiKeySource::Stdin => Ok((None, None, true)),
        },
        None => Ok((None, None, false)),
    }
}

pub(crate) fn dispatch_up_command(up: UpCliArgs) -> Result<()> {
    let UpCliArgs {
    model_pos,
    model_flag,
    draft_model,
    drafter,
    no_draft,
    config,
    local,
    only,
    exclude,
    group,
    stage_layers,
    auto_plan,
    no_coalesce_devices,
    output_owner,
    strict,
    ctx,
    kv,
    vram_reserve_mib,
    ram_keep_mib,
    ram_budget,
    cpu_cores,
    max_chunk,
    tune,
    engine,
    backend,
    engine_arg,
    trace,
    trace_stage_log,
    bind,
    api_key_from,
    idle_unload,
    dry_run,
    raw_engine_args,
    } = up;
    let local_cfg = local_cfg::load_local_config()?;
    let cfg_group_hint = group
        .as_deref()
        .filter(|g| !g.trim().eq_ignore_ascii_case("all"));
    let resolved_cfg_path =
        local_cfg::resolve_cluster_config_path(config.as_deref(), cfg_group_hint)?;
    let loaded_cluster = resolved_cfg_path
        .as_deref()
        .filter(|p| p.is_file())
        .map(|p| ClusterConfig::load_path(p).and_then(|c| c.validate()))
        .transpose()?;

    let req_drafter_mode =
        draft_plan::RequestedDrafterMode::parse(drafter.as_deref(), no_draft)?;
    let eff_no_draft = req_drafter_mode == draft_plan::RequestedDrafterMode::None;
    let model_arg = model_flag.or(model_pos);
    let explicit_model = model_arg.is_some();
    let sel = if dry_run
        && !explicit_model
        && local_cfg.default_model.is_none()
        && loaded_cluster
            .as_ref()
            .and_then(|c| c.default_model.as_ref())
            .is_none()
    {
        None
    } else {
        let s = model_resolve::resolve_model_selection(
            model_arg.as_deref(),
            draft_model.as_deref(),
            eff_no_draft,
            &local_cfg,
            loaded_cluster.as_ref(),
        )?;
        if dry_run && !explicit_model && !s.path.is_file() {
            None
        } else {
            Some(s)
        }
    };

    let eff_local = local_cfg::merge_local_sections(
        &local_cfg.local,
        loaded_cluster.as_ref().map(|c| &c.local),
    );
    let eff_output_owner = resolve_host_output_owner(
        loaded_cluster.as_ref(),
        &local_cfg.local.tune,
        &tune,
        output_owner,
    )?;
    let parsed_ram_budget = ram_budget
        .as_deref()
        .map(|raw| {
            raw.trim()
                .parse::<u64>()
                .or_else(|_| accord_config::parse_byte_quantity(raw.trim()))
        })
        .transpose()?;
    let cli_resource_box = accord_wire::ResourceBox {
        vram_reserve_mib,
        ram_budget_bytes: parsed_ram_budget,
        ram_keep_mib,
        cpu_cores,
        max_chunk,
        ..Default::default()
    };
    let mut cli_engine_args = engine_arg;
    cli_engine_args.extend(raw_engine_args);
    accord_config::validate_engine_args("CLI engine_args", &cli_engine_args)?;

    let eff_local_engine = {
        let e = eff_local.engine.trim();
        (!e.is_empty() && !e.eq_ignore_ascii_case("auto")).then(|| e.to_string())
    };
    let eff_local_backend = {
        let b = eff_local.backend.trim();
        (!b.is_empty() && !b.eq_ignore_ascii_case("auto")).then(|| b.to_string())
    };
    let (api_key_file, api_key_env, api_key_stdin) =
        parse_api_key_source_flags(api_key_from.as_deref())?;
    let gw = loaded_cluster
        .as_ref()
        .map(|c| c.gateway.clone())
        .unwrap_or_default();
    let (max_prompt_tokens, max_output_tokens, max_context_tokens) =
        resolve_up_gateway_limits(ctx, &gw);

    let parsed_idle_unload = idle_unload
        .as_deref()
        .map(pause_cmd::parse_idle_unload_duration)
        .transpose()?
        .flatten();

    let selection_group = resolve_up_selection_group(
        config.as_deref(),
        group.as_deref(),
        resolved_cfg_path.as_deref(),
        loaded_cluster.as_ref(),
    );
    let selection = up_cluster_filter::IslandSelectionFilter {
        local_only: local,
        group: selection_group,
        only,
        exclude,
    };
    auto_up::run_auto_up_with_selection(
        auto_up::AutoUpArgs {
            config: resolved_cfg_path,
            group,
            model: sel.as_ref().map(|s| s.path.clone()),
            explicit_draft_model: draft_model,
            draft_model: sel.as_ref().and_then(|s| s.draft.clone()),
            drafter,
            no_draft: eff_no_draft,
            manifest: None,
            stages: Vec::new(),
            stage_secret_files: Vec::new(),
            bind,
            ctx,
            engine_bin: engine,
            local_engine: eff_local_engine,
            backend,
            local_backend: eff_local_backend,
            stage_layers,
            auto_plan,
            no_coalesce_devices,
            output_owner: eff_output_owner,
            strict,
            trace,
            trace_stage_log,
            kv,
            resource_box: cli_resource_box,
            cli_tune_pairs: tune,
            engine_args: cli_engine_args,
            api_key_file,
            api_key_env,
            api_key_stdin,
            secret_file: None,
            secret_env: None,
            secret_stdin: false,
            max_body_bytes: gw.max_body_bytes.unwrap_or(64 * 1024 * 1024),
            max_queue: gw.max_queue.unwrap_or(8),
            max_queue_bytes: gw.max_queue_bytes.unwrap_or(4_194_304),
            max_prompt_tokens,
            max_output_tokens,
            max_context_tokens,
            sse_write_timeout_ms: gw.sse_write_timeout_ms.unwrap_or(10_000),
            idle_unload: parsed_idle_unload,
            dry_run,
        },
        selection,
    )?;
    Ok(())
}

pub(crate) fn dispatch_dev_up_command(action: DevAction) -> Result<()> {
    let DevAction::Up {
    config,
    model,
    manifest,
    stages,
    stage_secret_files,
    bind,
    api_key_from,
    secret_file,
    secret_env,
    secret_stdin,
    trace,
    dry_run,
    } = action else {
        unreachable!("dispatch_dev_up_command called with non-Up dev action");
    };
    let (api_key_file, api_key_env, api_key_stdin) =
        parse_api_key_source_flags(api_key_from.as_deref())?;
    let dev_ctx = 4096;
    let gw = config
        .is_file()
        .then(|| ClusterConfig::load_path(&config).ok().map(|c| c.gateway))
        .flatten()
        .unwrap_or_default();
    let (max_prompt_tokens, max_output_tokens, max_context_tokens) =
        auto_up::resolve_gateway_section_limits(dev_ctx, &gw, manifest.is_none());
    auto_up::run_auto_up(auto_up::AutoUpArgs {
        config: Some(config),
        group: None,
        model,
        explicit_draft_model: None,
        draft_model: None,
        drafter: Some("none".to_string()),
        no_draft: true,
        manifest,
        stages,
        stage_secret_files,
        bind,
        ctx: dev_ctx,
        engine_bin: None,
        local_engine: None,
        backend: None,
        local_backend: None,
        stage_layers: Vec::new(),
        auto_plan: false,
        no_coalesce_devices: false,
        output_owner: crate::cli_args::OutputOwnerMode::Auto,
        strict: false,
        trace,
        trace_stage_log: None,
        kv: None,
        resource_box: accord_wire::ResourceBox::default(),
        cli_tune_pairs: Vec::new(),
        engine_args: Vec::new(),
        api_key_file,
        api_key_env,
        api_key_stdin,
        secret_file,
        secret_env,
        secret_stdin,
        max_body_bytes: gw.max_body_bytes.unwrap_or(64 * 1024 * 1024),
        max_queue: gw.max_queue.unwrap_or(8),
        max_queue_bytes: gw.max_queue_bytes.unwrap_or(4_194_304),
        max_prompt_tokens,
        max_output_tokens,
        max_context_tokens,
        sse_write_timeout_ms: gw.sse_write_timeout_ms.unwrap_or(10_000),
        idle_unload: None,
        dry_run,
    })?;
    Ok(())
}

/// Normalize CLI `-g/--group` for `IslandSelectionFilter`: when no explicit `-c` was passed and
/// `resolve_cluster_config_path` fell back to a legacy `<ACCORD_HOME>/groups/<g>.toml` file that
/// defines no `[groups.<g>]` table, clear `selection.group` to `None` so all islands in that
/// legacy group file remain eligible. Otherwise preserve `group` so unknown `-g` fails closed.
pub(crate) fn resolve_up_selection_group(
    explicit_config: Option<&Path>,
    cli_group: Option<&str>,
    resolved_cfg_path: Option<&Path>,
    loaded_cluster: Option<&accord_config::NormalizedCluster>,
) -> Option<String> {
    let raw_g = cli_group?;
    let trimmed = raw_g.trim();
    if explicit_config.is_none()
        && !trimmed.is_empty()
        && !trimmed.eq_ignore_ascii_case("all")
        && let Some(path) = resolved_cfg_path
        && let Some(norm) = loaded_cluster
        && !norm.groups.contains_key(trimmed)
    {
        let parent_is_groups = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("groups"));
        let stem_matches = path
            .file_stem()
            .and_then(|s| s.to_str())
            .is_some_and(|s| s == trimmed);
        if parent_is_groups && stem_matches {
            return None;
        }
    }
    Some(raw_g.to_string())
}

/// Auto-track `--ctx` for Gateway token limits via `auto_up::resolve_gateway_section_limits`.
pub(crate) fn resolve_up_gateway_limits(
    ctx: usize,
    gw: &accord_config::GatewaySection,
) -> (Option<usize>, Option<usize>, Option<usize>) {
    auto_up::resolve_gateway_section_limits(ctx, gw, true)
}

/// Resolve the host island's effective `output_owner` (and eagerly validate `--tune` pairs) with
/// precedence `cluster [local.tune] < local.toml [local.tune] < [islands.<host>.tune] < --tune < --output-owner`.
fn resolve_host_output_owner(
    loaded_cluster: Option<&accord_config::NormalizedCluster>,
    machine_local_tune: &std::collections::BTreeMap<String, String>,
    cli_tune_pairs: &[String],
    cli_output_owner: Option<crate::cli_args::OutputOwnerMode>,
) -> Result<crate::cli_args::OutputOwnerMode> {
    let empty_tune = std::collections::BTreeMap::new();
    let cluster_local_tune = loaded_cluster.map_or(&empty_tune, |c| &c.local.tune);
    let host_island_tune = loaded_cluster
        .and_then(|c| c.islands.get(&c.host_island))
        .map_or(&empty_tune, |isl| &isl.tune);
    let tune_overrides = local_cfg::merge_island_tune_overrides(
        cluster_local_tune,
        machine_local_tune,
        host_island_tune,
        cli_tune_pairs,
    )?;
    Ok(cli_output_owner
        .or(tune_overrides.output_owner)
        .unwrap_or(crate::cli_args::OutputOwnerMode::Auto))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli_args::OutputOwnerMode;
    use std::collections::BTreeMap;

    #[test]
    fn resolve_host_output_owner_honors_island_tune_and_cli_precedence() {
        let toml_base = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [local.tune]
        output_owner = "tail"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        [islands.pc.tune]
        output_owner = "head"
        "#;
        let cluster = ClusterConfig::parse_accord_toml(toml_base).unwrap().validate().unwrap();
        let no_local = BTreeMap::new();
        let local_auto = BTreeMap::from([("output_owner".to_string(), "auto".to_string())]);

        assert_eq!(
            resolve_host_output_owner(None, &local_auto, &[], None).unwrap(),
            OutputOwnerMode::Auto
        );
        assert_eq!(
            resolve_host_output_owner(Some(&cluster), &local_auto, &[], None).unwrap(),
            OutputOwnerMode::Head
        );
        assert_eq!(
            resolve_host_output_owner(Some(&cluster), &no_local, &["output_owner=tail".into()], None)
                .unwrap(),
            OutputOwnerMode::Tail
        );
        assert_eq!(
            resolve_host_output_owner(
                Some(&cluster),
                &no_local,
                &["output_owner=tail".into()],
                Some(OutputOwnerMode::Head),
            )
            .unwrap(),
            OutputOwnerMode::Head
        );
    }

    #[test]
    fn resolve_up_gateway_limits_tracks_ctx_unless_max_output_tokens_is_explicit() {
        let omitted = accord_config::GatewaySection::default();
        assert_eq!(
            resolve_up_gateway_limits(65_536, &omitted),
            (Some(65_280), Some(65_536), Some(65_536))
        );
        let explicit = accord_config::GatewaySection {
            max_output_tokens: Some(4_096),
            ..Default::default()
        };
        assert_eq!(
            resolve_up_gateway_limits(65_536, &explicit),
            (Some(65_280), Some(4_096), Some(65_536))
        );
    }
}
