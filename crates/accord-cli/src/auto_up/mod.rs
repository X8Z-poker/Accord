//! Effortless end-to-end `accord up` orchestrator:
//! - `--dry-run`: offline config/auth/hardware check
//! - `--manifest <PATH>`: explicit manual worker connection + live Gateway & Web UI
//! - Default (`--model <GGUF>`): live cluster probe, DP stage planning, automatic GGUF slicing &
//!   remote 4 MiB streaming, local + remote worker spawning, `ClusterCoordinator` attach, and
//!   live `/v1/chat/completions` + browser Chat UI!
//!
//! Pipeline stage helpers live in [`plan_probe`] and [`launch`] while this root owns CLI
//! arguments, gateway token limit estimators, and top-level orchestration.

mod dry_run_budget;
mod launch;
mod output_owner;
mod plan_probe;
mod summary;

pub(crate) use dry_run_budget::resolve_dry_run_budget_overrides;
pub(crate) use summary::insert_dry_run_auto_fields;

use crate::agent_cmd::map_wire_quant;
use crate::auto_up_manual::run_manual_manifest_up;
use crate::auto_up_prep::{
    probe_to_island_hw_with_overrides, resolve_host_preferred_engine, resolve_or_synthesize_cluster,
};
#[cfg(test)]
use crate::auto_up_prep::resolve_local_stage_virtual_slice_map;
use crate::draft_plan::{
    RequestedDrafterMode, discover_initial_draft_plan, finalize_draft_plan_for_stages,
};
use crate::gateway::GatewayConfig;
use crate::keystore::{HostKeystore, resolve_engine_for_model};
use crate::probe::{ProbeOptions, run_local_probe_with_options};
use crate::secrets::{load_optional_api_keys, load_optional_secret};
use crate::up_cluster_filter::{IslandSelectionFilter, apply_island_selection_filter};
use accord_gguf::inspect_model;
#[cfg(test)]
use accord_planner::estimate_device_scratch_and_snapshot_bytes;
use accord_wire::hex_encode_32;
use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

pub(crate) const DEFAULT_MAX_CHUNK: u32 = 8192;
pub(crate) fn resolve_effective_max_chunk(arg: Option<u32>) -> u32 {
    arg.unwrap_or(DEFAULT_MAX_CHUNK).max(16)
}
pub(crate) const DEFAULT_MAX_WINDOW: u32 = 4;
pub(crate) const DEFAULT_DRAFT_MAX_WINDOW: u32 = 8;
pub(super) const DEFAULT_MAX_PROMPT_TOKENS: usize = 32_768;
pub(super) const DEFAULT_MAX_OUTPUT_TOKENS: usize = 4_096;
pub(super) const DEFAULT_MAX_CONTEXT_TOKENS: usize = 36_864;

/// Normalize optional `[gateway]` token limits against `--ctx` for both `accord up` and
/// `accord dev up`.
///
/// When `enforce_ctx_bound` is `true`, omitted `max_context_tokens` / `max_prompt_tokens`
/// auto-track `ctx` (preventing default 32k/36k DoS caps from rejecting 48k/64k/128k requests),
/// and explicit `[gateway]` overrides are clamped safely to `ctx`. When `enforce_ctx_bound` is
/// `false` (manual `--manifest` mode with externally managed worker `--ctx`), configured overrides
/// pass through unchanged and omitted fields retain `None` for default fallback.
pub(crate) fn resolve_gateway_section_limits(
    ctx: usize,
    gw: &accord_config::GatewaySection,
    enforce_ctx_bound: bool,
) -> (Option<usize>, Option<usize>, Option<usize>) {
    if !enforce_ctx_bound {
        return (
            gw.max_prompt_tokens,
            gw.max_output_tokens,
            gw.max_context_tokens,
        );
    }
    let eff_ctx = ctx.max(1);
    let max_context = gw
        .max_context_tokens
        .map(|v| v.clamp(1, eff_ctx))
        .unwrap_or(eff_ctx);
    let default_prompt = eff_ctx
        .saturating_sub(256)
        .max(eff_ctx / 2)
        .max(1)
        .min(max_context);
    let max_prompt = gw
        .max_prompt_tokens
        .map(|v| v.clamp(1, max_context))
        .unwrap_or(default_prompt);
    let max_output = gw.max_output_tokens.map(|v| v.clamp(1, max_context)).unwrap_or(max_context);
    (Some(max_prompt), Some(max_output), Some(max_context))
}

pub(crate) fn resolve_gateway_token_limits(
    ctx: usize,
    explicit_max_prompt: Option<usize>,
    explicit_max_output: Option<usize>,
    explicit_max_context: Option<usize>,
    enforce_ctx_bound: bool,
) -> Result<(usize, usize, usize)> {
    if enforce_ctx_bound {
        if let Some(mc) = explicit_max_context {
            ensure!(
                mc <= ctx,
                "--max-context-tokens ({mc}) exceeds worker --ctx ({ctx}); raise --ctx or lower --max-context-tokens"
            );
        }
        if let Some(mp) = explicit_max_prompt {
            ensure!(
                mp <= ctx,
                "--max-prompt-tokens ({mp}) exceeds worker --ctx ({ctx}); raise --ctx or lower --max-prompt-tokens"
            );
        }
        if let Some(mo) = explicit_max_output {
            ensure!(
                mo <= ctx,
                "--max-output-tokens ({mo}) exceeds worker --ctx ({ctx}); raise --ctx or lower --max-output-tokens"
            );
        }
    }
    let max_context = match explicit_max_context {
        Some(v) => v,
        None if enforce_ctx_bound => DEFAULT_MAX_CONTEXT_TOKENS.min(ctx),
        None => DEFAULT_MAX_CONTEXT_TOKENS,
    };
    let max_prompt = match explicit_max_prompt {
        Some(v) => v,
        None if enforce_ctx_bound => DEFAULT_MAX_PROMPT_TOKENS.min(ctx),
        None => DEFAULT_MAX_PROMPT_TOKENS,
    };
    let max_output = match explicit_max_output {
        Some(v) => v,
        None if enforce_ctx_bound => DEFAULT_MAX_OUTPUT_TOKENS.min(max_context),
        None => DEFAULT_MAX_OUTPUT_TOKENS,
    };
    Ok((max_prompt, max_output, max_context))
}

#[cfg(test)]
pub(crate) use plan_probe::{estimate_kv_per_visit_bytes, estimate_model_kv_per_visit_bytes};

pub struct AutoUpArgs {
    pub config: Option<PathBuf>,
    pub group: Option<String>,
    pub model: Option<PathBuf>,
    pub explicit_draft_model: Option<PathBuf>,
    pub draft_model: Option<PathBuf>,
    pub drafter: Option<String>,
    pub no_draft: bool,
    pub manifest: Option<PathBuf>,
    pub stages: Vec<String>,
    pub stage_secret_files: Vec<String>,
    pub bind: SocketAddr,
    pub ctx: usize,
    pub engine_bin: Option<PathBuf>,
    pub local_engine: Option<String>,
    pub backend: Option<String>,
    pub local_backend: Option<String>,
    pub stage_layers: Vec<String>,
    pub auto_plan: bool,
    pub no_coalesce_devices: bool,
    pub output_owner: crate::cli_args::OutputOwnerMode,
    pub strict: bool,
    pub trace: bool,
    pub trace_stage_log: Option<PathBuf>,
    pub kv: Option<String>,
    pub resource_box: accord_wire::ResourceBox,
    pub cli_tune_pairs: Vec<String>,
    pub engine_args: Vec<String>,
    pub api_key_file: Option<PathBuf>,
    pub api_key_env: Option<String>,
    pub api_key_stdin: bool,
    pub secret_file: Option<PathBuf>,
    pub secret_env: Option<String>,
    pub secret_stdin: bool,
    pub max_body_bytes: usize,
    pub max_queue: usize,
    pub max_queue_bytes: usize,
    pub max_prompt_tokens: Option<usize>,
    pub max_output_tokens: Option<usize>,
    pub max_context_tokens: Option<usize>,
    pub sse_write_timeout_ms: u64,
    pub idle_unload: Option<Duration>,
    pub dry_run: bool,
}

/// Collect Host-scoped effective raw `engine_args` in exact `overrides.rs` precedence order
/// (`cluster [local]` -> `local.toml [local]` -> `[islands.<host>]` -> CLI `--`), excluding
/// remote islands so remote flags never bleed into Host draft planning.
pub(crate) fn collect_effective_draft_engine_args(
    norm: &accord_config::NormalizedCluster,
    local_cfg: &accord_config::LocalConfig,
    cli_engine_args: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    out.extend(norm.local.engine_args.iter().cloned());
    out.extend(local_cfg.local.engine_args.iter().cloned());
    if let Some(host) = norm.islands.get(&norm.host_island) {
        out.extend(host.engine_args.iter().cloned());
    }
    out.extend(cli_engine_args.iter().cloned());
    out
}

pub fn run_auto_up(args: AutoUpArgs) -> Result<()> {
    let selection = IslandSelectionFilter {
        group: args.group.clone(),
        ..Default::default()
    };
    run_auto_up_with_selection(args, selection)
}

pub fn run_auto_up_with_selection(
    args: AutoUpArgs,
    selection: IslandSelectionFilter,
) -> Result<()> {
    if args.dry_run {
        return plan_probe::run_auto_up_dry_run(args, selection);
    }

    let api_keys = load_optional_api_keys(
        args.api_key_file.as_deref(),
        args.api_key_stdin,
        args.api_key_env.as_deref(),
    )?;
    let cluster_secret = load_optional_secret(
        args.secret_file.as_deref(),
        args.secret_stdin,
        args.secret_env.as_deref(),
        "ACCORD_CLUSTER_SECRET",
        "cluster secret",
    )?;

    let (max_prompt_tokens, max_output_tokens, max_context_tokens) = resolve_gateway_token_limits(
        args.ctx,
        args.max_prompt_tokens,
        args.max_output_tokens,
        args.max_context_tokens,
        args.manifest.is_none(),
    )?;

    let gw_cfg = GatewayConfig {
        bind: args.bind,
        api_keys,
        max_body_bytes: args.max_body_bytes,
        max_queue_len: args.max_queue,
        max_queue_bytes: args.max_queue_bytes,
        max_prompt_tokens,
        max_output_tokens,
        max_context_tokens,
        sse_write_timeout: Duration::from_millis(args.sse_write_timeout_ms),
        idle_unload: args.idle_unload,
        ..GatewayConfig::default()
    };
    gw_cfg.validate()?;
    let _ = crate::signal::install_signal_handlers();
    crate::run_state::guard_no_duplicate_up(&args.bind)?;

    if args.manifest.is_some() {
        return run_manual_manifest_up(&args, gw_cfg, cluster_secret.as_ref());
    }

    let model_path = args.model.clone().context(
        "live `accord up` requires `--model <GGUF>` (or `--manifest <PATH>` for manual stage mode)",
    )?;
    ensure!(args.ctx >= 64, "--ctx must be >= 64");

    println!("Inspecting model headers {} ...", model_path.display());
    let (sum, shards) = inspect_model(&model_path)?;
    ensure!(
        sum.is_complete_model(),
        "model {} is a partial slice rather than a complete GGUF model",
        model_path.display()
    );
    let model_id = model_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("accord-model")
        .to_string();
    let requested_drafter = RequestedDrafterMode::parse(args.drafter.as_deref(), args.no_draft)?;

    let (norm, _) = resolve_or_synthesize_cluster(args.config.as_deref())?;
    let wire_quant = map_wire_quant(norm.wire_quant);
    let ks = HostKeystore::load_or_init(&norm.host_island)?;
    let (norm, selection_outcome) =
        apply_island_selection_filter(&norm, Some(&ks), &selection)?;
    if !selection_outcome.excluded_islands.is_empty() {
        eprintln!(
            "accord: island selection '{}' excludes: {}",
            selection_outcome.label,
            selection_outcome.excluded_islands.join(", ")
        );
    }
    let keystore_group = match selection.group.as_deref().or(args.group.as_deref()) {
        Some(g) if !ks.all_islands().is_empty() => g.to_string(),
        _ => "default".to_string(),
    };
    let group_islands = ks.all_islands();

    let island_engines: BTreeMap<String, String> = norm
        .islands
        .iter()
        .filter_map(|(id, isl)| isl.engine.clone().map(|e| (id.clone(), e)))
        .collect();

    let host_preferred_engine =
        resolve_host_preferred_engine(&norm, &island_engines).map(str::to_string);

    // 1. Resolve capability-matched local engine & probe Host + remote compute islands.
    let (resolved_local_engine, local_engine_caps) = match resolve_engine_for_model(
        args.engine_bin.as_deref(),
        host_preferred_engine.as_deref(),
        args.local_engine.as_deref(),
        &sum.arch,
        args.backend.as_deref().or(args.local_backend.as_deref()),
    ) {
        Ok((bin, caps)) => (Some(bin), caps),
        Err(err) if args.engine_bin.is_some()
            || host_preferred_engine.is_some()
            || args
                .local_engine
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty() && !s.eq_ignore_ascii_case("auto")) =>
        {
            return Err(err);
        }
        Err(err) if err
            .to_string()
            .contains("multiple installed Accord engine plugins") =>
        {
            return Err(err);
        }
        Err(err) => {
            if norm.islands.len() <= 1 {
                return Err(err);
            }
            (None, None)
        }
    };
    let local_cfg = crate::local_cfg::load_local_config().unwrap_or_default();
    let mut island_overrides = crate::auto_up_spawn::resolve_cluster_island_overrides(
        &norm, &local_cfg, &args.cli_tune_pairs, &args.resource_box, &args.engine_args,
    )?;
    let budget_overrides = crate::auto_up_spawn::budget_overrides_map(&island_overrides);
    let effective_draft_engine_args =
        collect_effective_draft_engine_args(&norm, &local_cfg, &args.engine_args);
    let host_cache_dir_for_draft = norm
        .islands
        .get(&norm.host_island)
        .and_then(|i| {
            i.units
                .values()
                .find(|u| u.use_unit && u.kind == accord_config::UnitKind::CacheStorage)
                .and_then(|u| u.cache_dir.clone())
        })
        .or_else(|| crate::keystore::accord_default_cache_dir().ok());
    let mut draft_plan = discover_initial_draft_plan(
        requested_drafter,
        &model_path,
        args.explicit_draft_model.as_deref(),
        args.draft_model.as_deref(),
        sum.n_layers,
        sum.has_mtp_nextn,
        &effective_draft_engine_args,
        host_cache_dir_for_draft.as_deref(),
    )?;
    let external_drafter_bytes = draft_plan
        .companion_draft
        .as_ref()
        .map_or(0, |(_, d)| d.byte_size);
    let local_probe = run_local_probe_with_options(
        &[],
        &[],
        Duration::from_secs(1),
        &ProbeOptions {
            engine_bin: resolved_local_engine.clone(),
            ..Default::default()
        },
    )?;
    let default_budget_ov = accord_planner::MemoryBudgetOverrides::default();
    let mut hw_map = BTreeMap::new();
    if let Some(host_isl) = norm.islands.get(&norm.host_island) {
        let host_ov = budget_overrides.get(&norm.host_island).unwrap_or(&default_budget_ov);
        hw_map.insert(
            norm.host_island.clone(),
            probe_to_island_hw_with_overrides(host_isl, &local_probe, true, None, host_ov)?,
        );
    }

    let probed = plan_probe::probe_remote_islands(
        norm,
        hw_map,
        &args.stage_layers,
        group_islands,
        cluster_secret.as_ref(),
        args.strict,
        &budget_overrides,
    )?;
    crate::auto_up_spawn::attach_resolved_budgets(
        &mut island_overrides, &probed.norm, &probed.hw_map, &budget_overrides,
    );

    // 2. Plan stages and coalesce eligible adjacent same-island GPUs.
    let effective_max_chunk = resolve_effective_max_chunk(args.resource_box.max_chunk);
    let mut planned = plan_probe::plan_and_coalesce_stages(plan_probe::PlanStagesInput {
        args: &args,
        sum: &sum,
        shards: &shards,
        norm: &probed.norm,
        hw_map: &probed.hw_map,
        remote_agents: &probed.remote_agents,
        manual_pins: probed.manual_pins,
        skipped_offline: &probed.skipped_offline,
        island_engines: &island_engines,
        host_preferred_engine: host_preferred_engine.as_deref(),
        resolved_local_engine: resolved_local_engine.as_deref(),
        local_engine_caps: local_engine_caps.as_ref(),
        effective_max_chunk,
        external_drafter_bytes,
        budget_overrides: &budget_overrides,
    })?;
    if !planned.plan.stages.is_empty() && planned.plan.stages.iter().all(|s| s.compute_work == 0) {
        let overhead = crate::manual_plan::ManualFootprintOverhead {
            per_visit_kv_bytes: plan_probe::estimate_model_kv_per_visit_bytes(&sum, args.ctx, args.kv.as_deref()),
            device_base_scratch_bytes: accord_planner::estimate_device_base_scratch_bytes(&sum, args.ctx, effective_max_chunk),
            per_layer_snapshot_bytes: accord_planner::estimate_snapshot_bytes_per_layer(&sum),
            external_drafter_bytes,
        };
        crate::manual_plan::apply_overhead_to_manual_stages(
            &mut planned.coalesced_stages,
            &mut planned.effective_stages,
            &mut planned.plan,
            &sum,
            overhead,
            planned.head_output,
        );
    }

    // Validate drafter capabilities against the resolved output-owning stage engine (Stage 0 for
    // HeadOutput, final stage for TailOutput) and clamp max_window across all active stages.
    finalize_draft_plan_for_stages(
        &mut draft_plan,
        &planned.coalesced_stages,
        planned.head_output,
    )?;
    let draft_info = draft_plan.companion_draft;
    let draft_sha_hex = draft_info.as_ref().map(|(_, d)| hex_encode_32(&d.sha256));

    // 3. Slice / cache / stream artifacts & build canonical ClusterManifest.
    let prepared = launch::prepare_slices_and_manifest(launch::PrepareSlicesInput {
        norm: &probed.norm,
        model_path: &model_path,
        model_id: &model_id,
        sum: &sum,
        shards: &shards,
        wire_quant,
        head_output: planned.head_output,
        draft_info: draft_info.as_ref(),
        draft_sha_hex: draft_sha_hex.as_deref(),
        coalesced_stages: &planned.coalesced_stages,
        effective_stages: &planned.effective_stages,
        island_overrides,
        remote_agents: probed.remote_agents,
    })?;

    let max_window = crate::auto_up_spawn::resolve_stages_max_window(
        draft_plan.max_window,
        &planned.coalesced_stages,
        &prepared.island_overrides,
    );
    summary::emit_launch_summary(&probed.norm, &args, &planned, requested_drafter, draft_plan.owner_drafter_arg.as_deref(), max_window, draft_info.is_some(), &prepared);

    // 4-5. Spawn initial workers under SwappablePauseRuntime & serve HTTP/SSE Gateway.
    launch::launch_fleet_and_serve_gateway(launch::LaunchGatewayInput {
        args,
        gw_cfg,
        norm: probed.norm,
        selection_label: selection_outcome.label,
        keystore_group,
        cluster_secret,
        model_id,
        island_engines,
        resolved_local_engine,
        resolved_auto_local_engine: planned.resolved_auto_local_engine,
        wire_quant,
        head_output: planned.head_output,
        effective_max_chunk,
        max_window,
        require_stage_max_window: draft_plan.require_stage_max_window,
        owner_drafter_arg: draft_plan.owner_drafter_arg,
        other_stage_drafter_arg: draft_plan.other_stage_drafter_arg,
        draft_info,
        draft_sha_hex,
        plan: planned.plan,
        coalesced_stages: planned.coalesced_stages,
        effective_stages: planned.effective_stages,
        prepared,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gateway_token_limits_clamp_defaults_to_ctx_and_reject_explicit_exceeding_ctx() {
        // Default clamping when ctx < CLI defaults (32768 / 36864).
        assert_eq!(
            resolve_gateway_token_limits(4096, None, None, None, true).unwrap(),
            (4096, 4096, 4096)
        );
        assert_eq!(
            resolve_gateway_token_limits(2048, None, None, None, true).unwrap(),
            (2048, 2048, 2048)
        );
        // When ctx >= defaults, defaults are preserved.
        assert_eq!(
            resolve_gateway_token_limits(65536, None, None, None, true).unwrap(),
            (32_768, 4_096, 36_864)
        );
        // Explicit overrides exceeding ctx error clearly at startup.
        assert!(resolve_gateway_token_limits(4096, None, None, Some(8192), true).is_err());
        assert!(resolve_gateway_token_limits(4096, Some(8192), None, None, true).is_err());
        assert!(resolve_gateway_token_limits(2048, None, Some(4096), None, true).is_err());
        // Valid explicit overrides <= ctx succeed.
        assert_eq!(
            resolve_gateway_token_limits(8192, Some(6000), Some(2000), Some(8000), true).unwrap(),
            (6000, 2000, 8000)
        );
        // Manual manifest mode does not clamp to default --ctx.
        assert_eq!(
            resolve_gateway_token_limits(4096, None, None, None, false).unwrap(),
            (32_768, 4_096, 36_864)
        );
    }

    #[test]
    fn gateway_section_limits_unify_auto_up_and_manual_manifest_modes() {
        let empty = accord_config::GatewaySection::default();
        let (mp, mo, mc) = resolve_gateway_section_limits(65_536, &empty, true);
        assert_eq!(
            resolve_gateway_token_limits(65_536, mp, mo, mc, true).unwrap(),
            (65_280, 65_536, 65_536)
        );
        let explicit_out = accord_config::GatewaySection {
            max_output_tokens: Some(8_192),
            ..Default::default()
        };
        let (mp_e, mo_e, mc_e) = resolve_gateway_section_limits(65_536, &explicit_out, true);
        assert_eq!(
            resolve_gateway_token_limits(65_536, mp_e, mo_e, mc_e, true).unwrap(),
            (65_280, 8_192, 65_536)
        );

        let (mp_m, mo_m, mc_m) = resolve_gateway_section_limits(4_096, &empty, false);
        assert_eq!((mp_m, mo_m, mc_m), (None, None, None));
        assert_eq!(
            resolve_gateway_token_limits(4_096, mp_m, mo_m, mc_m, false).unwrap(),
            (32_768, 4_096, 36_864)
        );

        let custom = accord_config::GatewaySection {
            max_prompt_tokens: Some(12_000),
            max_output_tokens: Some(2_000),
            max_context_tokens: Some(16_000),
            ..Default::default()
        };
        let (mp_c, mo_c, mc_c) = resolve_gateway_section_limits(4_096, &custom, false);
        assert_eq!(
            resolve_gateway_token_limits(4_096, mp_c, mo_c, mc_c, false).unwrap(),
            (12_000, 2_000, 16_000)
        );
    }

    #[test]
    fn kv_per_visit_scales_with_kv_quantization_format() {
        const MIB: u64 = 1024 * 1024;
        assert_eq!(estimate_kv_per_visit_bytes(4096, None), 16 * MIB);
        assert_eq!(estimate_kv_per_visit_bytes(4096, Some("f16")), 16 * MIB);
        assert_eq!(estimate_kv_per_visit_bytes(4096, Some("q8")), 8 * MIB);
        assert_eq!(estimate_kv_per_visit_bytes(4096, Some("Q8_0")), 8 * MIB);
        assert_eq!(estimate_kv_per_visit_bytes(4096, Some("q4")), 4 * MIB);
        assert_eq!(estimate_kv_per_visit_bytes(4096, Some("turbo4")), 4 * MIB);
        assert_eq!(estimate_kv_per_visit_bytes(8192, Some("q8")), 16 * MIB);

        // Architecture-aware hybrid Qwen3.6-35B-A3B geometry (40L, full_attention_interval=4,
        // n_kv_heads=2, head_dim_k/v=256) at ctx=32768, q8_0: 10 full-attn layers * 32 MiB +
        // 30 recurrent layers * 4 MiB = 440 MiB / 40 = 11 MiB/layer (vs 64 MiB hardcoded!).
        let hybrid = accord_gguf::ModelSummary {
            arch: "qwen35moe".into(),
            n_layers: 40,
            n_kv_heads: 2,
            head_dim_k: 256,
            head_dim_v: 256,
            full_attention_interval: Some(4),
            recurrent_layer_count: 30,
            ..Default::default()
        };
        assert_eq!(
            estimate_model_kv_per_visit_bytes(&hybrid, 32_768, Some("q8_0")),
            11 * MIB
        );
        // Dense Llama-3-8B geometry (32L, n_kv_heads=8, head_dim=128) at ctx=4096, f16 = 16 MiB/L.
        let dense = accord_gguf::ModelSummary {
            arch: "llama".into(),
            n_layers: 32,
            n_kv_heads: 8,
            head_dim_k: 128,
            head_dim_v: 128,
            ..Default::default()
        };
        assert_eq!(estimate_model_kv_per_visit_bytes(&dense, 4096, None), 16 * MIB);
        assert_eq!(estimate_model_kv_per_visit_bytes(&dense, 4096, Some("q8_0")), 8 * MIB);
    }

    #[test]
    fn effective_max_chunk_scales_auto_dp_scratch_and_clamps_bounds() {
        assert_eq!(resolve_effective_max_chunk(None), DEFAULT_MAX_CHUNK);
        assert_eq!(resolve_effective_max_chunk(Some(0)), 16);
        assert_eq!(resolve_effective_max_chunk(Some(8)), 16);
        assert_eq!(resolve_effective_max_chunk(Some(256)), 256);

        let model = accord_gguf::ModelSummary {
            arch: "qwen3moe".into(),
            n_layers: 48,
            head_and_embed_bytes: 0,
            embed_bytes: 0,
            output_head_bytes: 0,
            tied_word_embeddings: false,
            dictionary_table_bytes: 0,
            layers: Vec::new(),
            shard_paths: Vec::new(),
            hidden_dim: 4096,
            hc_n: 1,
            loop_range: None,
            loop_visits: 1,
            has_qsa_indexer: false,
            has_mtp_nextn: false,
            max_ple_layer: None,
            shard_digests: Vec::new(),
            ..Default::default()
        };
        let chunk_256 = resolve_effective_max_chunk(Some(256));
        let chunk_default = resolve_effective_max_chunk(None);
        assert_eq!(chunk_256, 256);
        assert_eq!(chunk_default, DEFAULT_MAX_CHUNK);

        let scratch_256 = estimate_device_scratch_and_snapshot_bytes(&model, 8192, chunk_256);
        let scratch_default = estimate_device_scratch_and_snapshot_bytes(&model, 8192, chunk_default);
        assert_eq!(
            scratch_256,
            estimate_device_scratch_and_snapshot_bytes(&model, 8192, 256)
        );
        assert!(
            scratch_256 < scratch_default,
            "smaller max_chunk (256) must produce strictly smaller scratch ({scratch_256}) than default ({scratch_default})"
        );
        // FlashAttention-aware base scratch stays well below the old 4.25 GiB quadratic blowup
        // at ctx = 65536, chunk = 8192, hidden = 4096.
        let base_64k = accord_planner::estimate_device_base_scratch_bytes(&model, 65_536, 8192);
        assert!(
            base_64k < 1536 * 1024 * 1024,
            "base scratch at ctx=65536, chunk=8192 should be < 1.5 GiB, got {base_64k}"
        );
    }

    #[test]
    fn host_preferred_engine_prefers_local_leader_unit_engine_and_handles_heterogeneous_virtual_slice() {
        use accord_config::ClusterConfig;
        use accord_planner::{
            ComputeBacking, FourPoolUsage, StageAssignment, StageRole as PlannerStageRole,
        };

        let toml_local_leader = r#"
        [cluster]
        host = "dual_host"
        leader = "dual_host.gpu1"

        [islands.dual_host]
        address = "192.0.2.10:30550"
        engine = "accord-engine-island"
        [islands.dual_host.units]
        gpu1_vram = { use = true, budget = "14GiB", engine = "accord-engine-leader" }
        gpu2_vram = { use = true, budget = "10GiB", engine = "accord-engine-tail" }
        "#;
        let norm_local = ClusterConfig::parse_accord_toml(toml_local_leader)
            .unwrap()
            .validate()
            .unwrap();
        let eng_map_local: BTreeMap<String, String> = norm_local
            .islands
            .iter()
            .filter_map(|(id, isl)| isl.engine.clone().map(|e| (id.clone(), e)))
            .collect();
        assert_eq!(
            resolve_host_preferred_engine(&norm_local, &eng_map_local),
            Some("accord-engine-leader"),
            "must prefer Leader compute unit's engine when Leader is on host_island"
        );

        // When Leader is on a remote island, host_island must use its own island.engine (not remote leader's).
        let toml_remote_leader = r#"
        [cluster]
        host = "host_a"
        leader = "remote_b.gpu1"

        [islands.host_a]
        address = "192.0.2.10:30550"
        engine = "accord-engine-host"
        [islands.host_a.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.remote_b]
        address = "192.0.2.11:30550"
        [islands.remote_b.units]
        gpu1_vram = { use = true, budget = "12GiB", engine = "accord-engine-remote" }
        "#;
        let norm_remote = ClusterConfig::parse_accord_toml(toml_remote_leader)
            .unwrap()
            .validate()
            .unwrap();
        let eng_map_remote: BTreeMap<String, String> = norm_remote
            .islands
            .iter()
            .filter_map(|(id, isl)| isl.engine.clone().map(|e| (id.clone(), e)))
            .collect();
        assert_eq!(
            resolve_host_preferred_engine(&norm_remote, &eng_map_remote),
            Some("accord-engine-host")
        );

        // Heterogeneous local stages: stage 0 uses host/leader engine (virtual_slice = true),
        // stage 1 uses a different unit engine (legacy/non-virtual_slice dummy binary -> virtual_slice = false).
        let _guard = crate::ux_e2e_tests::ACCORD_HOME_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("accord_vs_map_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let plugins_dir = dir.join("plugins");
        std::fs::create_dir_all(&plugins_dir).unwrap();
        #[cfg(windows)]
        let (leader_fname, tail_fname) = ("accord-engine-leader.exe", "accord-engine-tail.exe");
        #[cfg(not(windows))]
        let (leader_fname, tail_fname) = ("accord-engine-leader", "accord-engine-tail");
        let leader_bin = plugins_dir.join(leader_fname);
        let tail_bin = plugins_dir.join(tail_fname);
        std::fs::write(&leader_bin, b"not-an-exe").unwrap();
        std::fs::write(&tail_bin, b"not-an-exe").unwrap();

        let prev_home = std::env::var_os("ACCORD_HOME");
        // SAFETY: serialized by ACCORD_HOME_LOCK.
        unsafe { std::env::set_var("ACCORD_HOME", &dir) };

        let mk_st = |cid: &str, idx: usize, first: usize, end: usize| StageAssignment {
            stage_id: format!("dual_host.{cid}"),
            island_id: "dual_host".into(),
            compute_id: cid.into(),
            address: "192.0.2.10:30550".into(),
            role: if idx == 0 {
                PlannerStageRole::Leader
            } else {
                PlannerStageRole::Worker
            },
            backing: ComputeBacking::DiscreteVram,
            tier: 1,
            is_uma: false,
            device_id: None,
            adapter_id: Some(format!("cuda:{idx}")),
            backend: Some("cuda".into()),
            device_index: idx,
            est_bw_bps: 500_000_000_000,
            first_layer: first,
            end_layer: end,
            pools: FourPoolUsage::default(),
            vram_used_bytes: 0,
            ram_used_bytes: 0,
            vram_cap_bytes: 10 * 1024 * 1024 * 1024,
            ram_cap_bytes: 0,
            cache_cap_bytes: None,
            compute_work: 1,
        };
        let stages = vec![mk_st("gpu1", 0, 0, 20), mk_st("gpu2", 1, 20, 40)];

        let (vs_map, auto_bin) = resolve_local_stage_virtual_slice_map(
            &norm_local,
            &eng_map_local,
            &stages,
            None,
            Some("accord-engine-leader"),
            Some(&leader_bin),
            true,
            None,
            "qwen3moe",
            None,
        )
        .unwrap();
        assert_eq!(
            vs_map.get(&0),
            Some(&true),
            "stage 0 (leader engine) keeps virtual_slice = true"
        );
        assert_eq!(
            vs_map.get(&1),
            Some(&false),
            "stage 1 (distinct engine without virtual_slice cap) must fall back to physical slice"
        );
        assert_eq!(auto_bin, None);

        // When CLI --engine overrides all local stages, every local stage shares the CLI engine's virtual_slice.
        let (vs_cli, _) = resolve_local_stage_virtual_slice_map(
            &norm_local,
            &eng_map_local,
            &stages,
            Some(&leader_bin),
            Some("accord-engine-leader"),
            Some(&leader_bin),
            true,
            None,
            "qwen3moe",
            None,
        )
        .unwrap();
        assert_eq!(vs_cli.get(&0), Some(&true));
        assert_eq!(vs_cli.get(&1), Some(&true));

        if let Some(prev) = prev_home {
            unsafe { std::env::set_var("ACCORD_HOME", prev) };
        } else {
            unsafe { std::env::remove_var("ACCORD_HOME") };
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn collect_effective_draft_engine_args_merges_host_args_and_excludes_remote_islands() {
        use accord_config::{ClusterConfig, LocalConfig};

        let toml = r#"
        [cluster]
        host = "host_a"
        leader = "host_a.gpu1"

        [local]
        engine_args = ["--from-cluster-local"]

        [islands.host_a]
        address = "192.0.2.10:30550"
        engine_args = ["--mtp", "/opt/host_mtp"]
        [islands.host_a.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.remote_b]
        address = "192.0.2.11:30550"
        engine_args = ["--no-draft", "--mtp", "/opt/remote_mtp"]
        [islands.remote_b.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        let mut local_cfg = LocalConfig::default();
        local_cfg.local.engine_args = vec!["--from-local-toml".to_string()];
        let cli_args = vec!["--drafter".to_string(), "mtp".to_string()];

        let merged = collect_effective_draft_engine_args(&norm, &local_cfg, &cli_args);
        assert_eq!(
            merged,
            vec![
                "--from-cluster-local",
                "--from-local-toml",
                "--mtp",
                "/opt/host_mtp",
                "--drafter",
                "mtp",
            ]
        );
        assert!(crate::draft_plan::engine_args_has_external_mtp(&merged));
        assert_eq!(
            crate::draft_plan::engine_args_drafter_override(&merged),
            Some(RequestedDrafterMode::Mtp)
        );

        // Remote-only `--no-draft` and `--mtp` MUST NOT bleed into Host draft planning.
        let toml_remote_only = r#"
        [cluster]
        host = "host_a"
        leader = "host_a.gpu1"

        [islands.host_a]
        address = "192.0.2.10:30550"
        [islands.host_a.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.remote_b]
        address = "192.0.2.11:30550"
        engine_args = ["--no-draft", "--mtp", "/opt/remote_mtp"]
        [islands.remote_b.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        "#;
        let norm_remote_only = ClusterConfig::parse_accord_toml(toml_remote_only)
            .unwrap()
            .validate()
            .unwrap();
        let empty_local = LocalConfig::default();
        let host_only = collect_effective_draft_engine_args(&norm_remote_only, &empty_local, &[]);
        assert!(host_only.is_empty(), "remote island engine_args must not bleed: {host_only:?}");
        assert!(!crate::draft_plan::engine_args_has_external_mtp(&host_only));
        assert_eq!(crate::draft_plan::engine_args_drafter_override(&host_only), None);
    }
}
