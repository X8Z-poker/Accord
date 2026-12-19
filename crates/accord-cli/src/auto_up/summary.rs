//! Startup and `--dry-run` decision summaries exposing Accord's split policy and automatic knobs.
//!
//! - **Inputs**: validated [`NormalizedCluster`], [`LocalProbeReport`], planned/manifest stages,
//!   resolved [`OutputOwnerMode`] / [`RequestedDrafterMode`], `wire_quant`, and remote agent maps.
//! - **Outputs**: concise two-line stdout startup summaries and additive JSON fields
//!   (`split_policy`, `auto_decisions`, `split_basis`) for `accord up --dry-run`.
//! - **Invariants**: pure formatting helpers perform no I/O or network calls; `--dry-run` always
//!   emits a single valid JSON document without fabricating remote hardware estimates.

use super::dry_run_budget::{
    resolve_dry_run_budget_overrides, resolve_dry_run_host_budget, try_offline_single_island_plan,
};
use super::launch::PreparedArtifacts;
use super::plan_probe::{PlannedClusterStages, resolve_dry_run_cluster_and_hw};
use super::{AutoUpArgs, resolve_effective_max_chunk, resolve_gateway_token_limits};
use crate::agent_cmd::{
    DryRunPlanOverrides, UpArgs, apply_dry_run_selection, run_up as run_legacy_up_dry_run,
};
use crate::auto_up_prep::{describe_upload_pacing_policy, select_slice_upload_pacing};
use crate::auto_up_spawn::RemoteAgentSession;
use crate::cli_args::OutputOwnerMode;
use crate::draft_plan::RequestedDrafterMode;
use crate::probe::{LocalProbeReport, run_local_probe};
use accord_config::{NormalizedCluster, WireQuant, format_bytes};
use accord_engine::{ManifestStageSpec, describe_prefill_subsplit};
use accord_gguf::{ModelSummary, ParsedShard, inspect_model};
use accord_planner::{MemoryBudgetOverrides, StageAssignment};
use anyhow::{Result, ensure};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

/// Human-readable label for automatic DP stage splitting.
pub(super) const AUTO_SPLIT_POLICY_LABEL: &str = "auto-dp (safe initial fallback)";

/// Human-readable label for explicitly pinned manual stage splitting.
pub(super) const MANUAL_SPLIT_POLICY_LABEL: &str = "manual";

/// Parameters describing finalized automatic decisions for startup summary formatting.
pub(super) struct StartupSummaryInput<'a> {
    pub(super) use_auto_dp: bool,
    pub(super) output_owner_mode: OutputOwnerMode,
    pub(super) head_output: bool,
    pub(super) wire_quant: WireQuant,
    pub(super) requested_drafter: RequestedDrafterMode,
    pub(super) owner_drafter_arg: Option<&'a str>,
    pub(super) max_window: u32,
    pub(super) has_companion_draft: bool,
    pub(super) stages: &'a [StageAssignment],
    pub(super) manifest_stages: &'a [ManifestStageSpec],
    pub(super) upload_pacing_entries: &'a [(String, &'static str)],
}

fn output_owner_mode_str(mode: OutputOwnerMode) -> &'static str {
    match mode {
        OutputOwnerMode::Auto => "auto",
        OutputOwnerMode::Tail => "tail",
        OutputOwnerMode::Head => "head",
    }
}

fn requested_drafter_str(mode: RequestedDrafterMode) -> &'static str {
    match mode {
        RequestedDrafterMode::Auto => "auto",
        RequestedDrafterMode::DFlash2 => "dflash2",
        RequestedDrafterMode::Mtp => "mtp",
        RequestedDrafterMode::None => "none",
    }
}

fn has_config_layer_pins(norm: &NormalizedCluster) -> bool {
    norm.islands
        .values()
        .any(|isl| isl.units.values().any(|u| u.layers.is_some()))
}

fn format_upload_pacing_summary(entries: &[(String, &'static str)]) -> String {
    if entries.is_empty() {
        return "none (local-only)".to_string();
    }
    if entries.len() == 1 {
        return format!("{}={}", entries[0].0, entries[0].1);
    }
    entries
        .iter()
        .map(|(island, profile)| format!("{island}={profile}"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn format_drafter_summary(
    requested: RequestedDrafterMode,
    owner_arg: Option<&str>,
    max_window: u32,
    has_companion: bool,
) -> String {
    let req = requested_drafter_str(requested);
    let eff = owner_arg.unwrap_or("engine-auto");
    let companion = if has_companion { ", companion=yes" } else { "" };
    format!("{eff} (requested={req}, max_window={max_window}{companion})")
}

/// Format the two-line startup decision and split-basis summary without reading process env.
pub(super) fn format_startup_summary_lines(
    input: &StartupSummaryInput<'_>,
    subsplit_policy: &str,
    allow_subsplit: bool,
    pacing_policy: &str,
) -> [String; 2] {
    let policy_label = if input.use_auto_dp {
        AUTO_SPLIT_POLICY_LABEL
    } else {
        MANUAL_SPLIT_POLICY_LABEL
    };
    let eff_owner = if input.head_output { "head" } else { "tail" };
    let req_owner = output_owner_mode_str(input.output_owner_mode);
    let any_disk_spill = input.manifest_stages.iter().any(|s| s.disk_spill)
        || input.stages.iter().any(|s| s.disk_spill_bytes() > 0);
    let subsplit_state = if allow_subsplit { "on" } else { "off" };
    let pacing_desc = format_upload_pacing_summary(input.upload_pacing_entries);
    let drafter_desc = format_drafter_summary(
        input.requested_drafter,
        input.owner_drafter_arg,
        input.max_window,
        input.has_companion_draft,
    );

    let mut vram_used = 0u64;
    let mut vram_cap = 0u64;
    let mut ram_used = 0u64;
    let mut ram_cap = 0u64;
    let mut disk_spill = 0u64;
    for st in input.stages {
        vram_used = vram_used.saturating_add(st.vram_used_bytes);
        vram_cap = vram_cap.saturating_add(st.vram_cap_bytes);
        ram_used = ram_used.saturating_add(st.ram_used_bytes);
        ram_cap = ram_cap.saturating_add(st.ram_cap_bytes);
        disk_spill = disk_spill.saturating_add(st.disk_spill_bytes());
    }

    let line_decisions = format!(
        "  Auto-decisions: output_owner={eff_owner} (requested={req_owner}) \
         | subsplit={subsplit_state} (policy={subsplit_policy}, any_disk_spill={any_disk_spill}) \
         | wire_quant={} | upload_pacing={pacing_desc} (policy={pacing_policy}) \
         | drafter={drafter_desc}",
        input.wire_quant
    );
    let line_basis = format!(
        "  Split basis ({policy_label}): vram={}/{} | ram={}/{} | disk_spill={}",
        format_bytes(vram_used),
        format_bytes(vram_cap),
        format_bytes(ram_used),
        format_bytes(ram_cap),
        format_bytes(disk_spill),
    );
    [line_decisions, line_basis]
}

fn collect_remote_upload_pacing(
    stages: &[StageAssignment],
    host_island: &str,
    remote_agents: &BTreeMap<String, Mutex<RemoteAgentSession>>,
) -> Vec<(String, &'static str)> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for st in stages {
        if st.island_id == host_island || !seen.insert(st.island_id.as_str()) {
            continue;
        }
        if let Some(mtx) = remote_agents.get(&st.island_id) {
            let rem = mtx.lock().unwrap_or_else(|e| e.into_inner());
            let pacing = select_slice_upload_pacing(Some(&rem.probe.os), Some(rem.peer_addr.ip()));
            out.push((st.island_id.clone(), pacing.profile_name()));
        }
    }
    out
}

/// Emit the startup decision and split-basis summary for a live `accord up` launch.
pub(super) fn emit_launch_summary(
    norm: &NormalizedCluster,
    args: &AutoUpArgs,
    planned: &PlannedClusterStages,
    requested_drafter: RequestedDrafterMode,
    owner_drafter_arg: Option<&str>,
    max_window: u32,
    has_companion_draft: bool,
    prepared: &PreparedArtifacts,
) {
    let pacing_entries = collect_remote_upload_pacing(
        &planned.effective_stages,
        &norm.host_island,
        &prepared.fleet.remote_agents,
    );
    let any_disk_spill = prepared.manifest.body.stages.iter().any(|s| s.disk_spill)
        || planned.effective_stages.iter().any(|s| s.disk_spill_bytes() > 0);
    let (subsplit_policy, allow_subsplit) = describe_prefill_subsplit(any_disk_spill);
    let pacing_policy = describe_upload_pacing_policy();
    let lines = format_startup_summary_lines(
        &StartupSummaryInput {
            use_auto_dp: planned.use_auto_dp,
            output_owner_mode: args.output_owner,
            head_output: planned.head_output,
            wire_quant: norm.wire_quant,
            requested_drafter,
            owner_drafter_arg,
            max_window,
            has_companion_draft,
            stages: &planned.effective_stages,
            manifest_stages: &prepared.manifest.body.stages,
            upload_pacing_entries: &pacing_entries,
        },
        subsplit_policy,
        allow_subsplit,
        pacing_policy,
    );
    for line in lines {
        println!("{line}");
    }
}

/// Insert `split_policy`, `auto_decisions`, `split_basis`, and `budget_breakdown` into a `--dry-run` JSON object.
#[allow(clippy::too_many_arguments)]
pub(crate) fn insert_dry_run_auto_fields(
    payload: &mut Map<String, Value>,
    norm: &NormalizedCluster,
    local_hw: &LocalProbeReport,
    output_owner_mode: OutputOwnerMode,
    requested_drafter: RequestedDrafterMode,
    has_cli_pins: bool,
    model_info: Option<&(ModelSummary, Vec<ParsedShard>)>,
    ctx: usize,
    kv: Option<&str>,
    max_chunk: u32,
    budget_overrides: &BTreeMap<String, MemoryBudgetOverrides>,
) {
    let use_auto_dp = !(has_cli_pins || has_config_layer_pins(norm));
    let split_policy = if use_auto_dp {
        AUTO_SPLIT_POLICY_LABEL
    } else {
        MANUAL_SPLIT_POLICY_LABEL
    };

    let host_budget = resolve_dry_run_host_budget(norm, local_hw, budget_overrides);
    let mut breakdown = Map::new();
    if let Some((ref id, _, ref budget)) = host_budget
        && let Ok(val) = serde_json::to_value(budget)
    {
        breakdown.insert(id.clone(), val);
    }

    let planned = match (use_auto_dp, model_info, host_budget.as_ref()) {
        (true, Some((sum, shards)), Some((_, host_hw, _))) => try_offline_single_island_plan(
            norm,
            host_hw,
            sum,
            shards,
            ctx,
            kv,
            max_chunk,
            budget_overrides,
        ),
        _ => None,
    };

    let local_vram_free: u64 = local_hw
        .gpus
        .iter()
        .fold(0u64, |acc, g| acc.saturating_add(g.vram_free_bytes));
    let local_ram_free = local_hw.ram_free_bytes;

    let (split_basis, any_disk_spill_opt) = if let Some(stages) = &planned {
        let mut vram_used = 0u64;
        let mut vram_cap = 0u64;
        let mut ram_used = 0u64;
        let mut ram_cap = 0u64;
        let mut disk_spill_bytes = 0u64;
        let mut stage_vals = Vec::with_capacity(stages.len());
        for st in stages {
            let ds = st.disk_spill_bytes();
            vram_used = vram_used.saturating_add(st.vram_used_bytes);
            vram_cap = vram_cap.saturating_add(st.vram_cap_bytes);
            ram_used = ram_used.saturating_add(st.ram_used_bytes);
            ram_cap = ram_cap.saturating_add(st.ram_cap_bytes);
            disk_spill_bytes = disk_spill_bytes.saturating_add(ds);
            stage_vals.push(json!({
                "stage_id": st.stage_id,
                "island_id": st.island_id,
                "first_layer": st.first_layer,
                "end_layer": st.end_layer,
                "vram_used_bytes": st.vram_used_bytes,
                "vram_cap_bytes": st.vram_cap_bytes,
                "ram_used_bytes": st.ram_used_bytes,
                "ram_cap_bytes": st.ram_cap_bytes,
                "disk_spill_bytes": ds,
                "disk_spill": ds > 0,
            }));
        }
        let any_ds = disk_spill_bytes > 0;
        (
            json!({
                "mode": "offline_local_estimate",
                "stages": stage_vals,
                "totals": {
                    "vram_used_bytes": vram_used,
                    "vram_cap_bytes": vram_cap,
                    "ram_used_bytes": ram_used,
                    "ram_cap_bytes": ram_cap,
                    "disk_spill_bytes": disk_spill_bytes,
                    "any_disk_spill": any_ds,
                },
            }),
            Some(any_ds),
        )
    } else {
        let mode = if model_info.is_none() {
            "unplanned_no_model"
        } else if !use_auto_dp {
            "manual_pinned_offline"
        } else {
            "offline_multi_island_unprobed"
        };
        (
            json!({
                "mode": mode,
                "stages": Value::Null,
                "local_available": {
                    "vram_free_bytes": local_vram_free,
                    "ram_free_bytes": local_ram_free,
                },
                "totals": {
                    "vram_used_bytes": Value::Null,
                    "ram_used_bytes": Value::Null,
                    "disk_spill_bytes": Value::Null,
                    "any_disk_spill": Value::Null,
                },
            }),
            None,
        )
    };

    let (subsplit_policy, allow_without_spill) = describe_prefill_subsplit(false);
    let (_, allow_with_spill) = describe_prefill_subsplit(true);
    let subsplit_json = match any_disk_spill_opt {
        Some(any_ds) => json!({
            "policy": subsplit_policy,
            "effective": if any_ds { allow_with_spill } else { allow_without_spill },
            "any_disk_spill": any_ds,
        }),
        None => json!({
            "policy": subsplit_policy,
            "effective_without_disk_spill": allow_without_spill,
            "effective_with_disk_spill": allow_with_spill,
        }),
    };

    let pacing_policy = describe_upload_pacing_policy();
    let default_pacing = if norm.islands.len() <= 1 {
        "none"
    } else {
        select_slice_upload_pacing(None, None).profile_name()
    };

    payload.insert("split_policy".to_string(), json!(split_policy));
    payload.insert(
        "auto_decisions".to_string(),
        json!({
            "output_owner": {
                "requested": output_owner_mode_str(output_owner_mode),
                "effective": match output_owner_mode {
                    OutputOwnerMode::Tail => "tail",
                    OutputOwnerMode::Head => "head",
                    OutputOwnerMode::Auto => "auto",
                },
            },
            "subsplit": subsplit_json,
            "wire_quant": norm.wire_quant.to_string(),
            "upload_pacing": {
                "policy": pacing_policy,
                "default_profile": default_pacing,
            },
            "drafter": {
                "requested": requested_drafter_str(requested_drafter),
                "effective": match requested_drafter {
                    RequestedDrafterMode::None => "none",
                    RequestedDrafterMode::Auto => "auto",
                    RequestedDrafterMode::DFlash2 => "dflash2",
                    RequestedDrafterMode::Mtp => "mtp",
                },
            },
        }),
    );
    payload.insert("split_basis".to_string(), split_basis);
    payload.insert("budget_breakdown".to_string(), Value::Object(breakdown));
}

/// Execute offline `accord up --dry-run`, emitting a single JSON object to stdout.
pub(super) fn run_auto_up_dry_run(
    args: AutoUpArgs,
    selection: crate::up_cluster_filter::IslandSelectionFilter,
) -> Result<()> {
    ensure!(args.ctx >= 64, "--ctx must be >= 64");
    let (max_prompt_tokens, max_output_tokens, max_context_tokens) = resolve_gateway_token_limits(
        args.ctx,
        args.max_prompt_tokens,
        args.max_output_tokens,
        args.max_context_tokens,
        args.manifest.is_none(),
    )?;
    if let Some(cfg_path) = args.config {
        let dry_run_overrides = Some(DryRunPlanOverrides {
            output_owner: args.output_owner,
            drafter: args.drafter,
            no_draft: args.no_draft,
            has_cli_pins: !args.stage_layers.is_empty(),
            ctx: args.ctx,
            kv: args.kv,
            max_chunk: args.resource_box.max_chunk,
            resource_box: args.resource_box,
            cli_tune_pairs: args.cli_tune_pairs,
            selection,
        });
        return run_legacy_up_dry_run(UpArgs {
            config: cfg_path,
            model: args.model,
            manifest: args.manifest,
            stages: args.stages,
            stage_secret_files: args.stage_secret_files,
            bind: args.bind,
            api_key_file: args.api_key_file,
            api_key_env: args.api_key_env,
            api_key_stdin: args.api_key_stdin,
            secret_file: args.secret_file,
            secret_env: args.secret_env,
            secret_stdin: args.secret_stdin,
            max_body_bytes: args.max_body_bytes,
            max_queue: args.max_queue,
            max_queue_bytes: args.max_queue_bytes,
            max_prompt_tokens,
            max_output_tokens,
            max_context_tokens,
            sse_write_timeout_ms: args.sse_write_timeout_ms,
            dry_run: true,
            dry_run_overrides,
        });
    }
    let cfg_cands: Vec<PathBuf> =
        crate::local_cfg::resolve_cluster_config_path(None, selection.group.as_deref())?
            .into_iter()
            .collect();
    let (norm, local_hw) = resolve_dry_run_cluster_and_hw(&cfg_cands, None, |disks| {
        run_local_probe(disks, &[], Duration::from_secs(1))
    })?;
    let norm = apply_dry_run_selection(&norm, &selection)?;
    let requested_drafter = RequestedDrafterMode::parse(args.drafter.as_deref(), args.no_draft)?;
    let model_info = args
        .model
        .as_deref()
        .map(inspect_model)
        .transpose()?;
    let mut payload = match json!({
        "mode": "up_dry_run",
        "host_island": norm.host_island,
        "leader": norm.leader_id(),
        "bind": args.bind.to_string(),
        "local_hardware": &local_hw,
    }) {
        Value::Object(map) => map,
        _ => unreachable!(),
    };
    let budget_overrides =
        resolve_dry_run_budget_overrides(&norm, &args.cli_tune_pairs, &args.resource_box)?;
    insert_dry_run_auto_fields(
        &mut payload,
        &norm,
        &local_hw,
        args.output_owner,
        requested_drafter,
        !args.stage_layers.is_empty(),
        model_info.as_ref(),
        args.ctx,
        args.kv.as_deref(),
        resolve_effective_max_chunk(args.resource_box.max_chunk),
        &budget_overrides,
    );
    println!("{}", serde_json::to_string_pretty(&Value::Object(payload))?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_config::ClusterConfig;
    use accord_planner::{ComputeBacking, FourPoolUsage, StageRole as PlannerStageRole};
    use accord_wire::StageRole as WireStageRole;

    fn sample_stage(vram: u64, vram_cap: u64, ram: u64, ram_cap: u64, spill: u64) -> StageAssignment {
        let mut pools = FourPoolUsage::default();
        pools.disk_spill_bytes = spill;
        StageAssignment {
            stage_id: "host.gpu1".into(),
            island_id: "host".into(),
            compute_id: "gpu1".into(),
            address: "192.0.2.10:30550".into(),
            role: PlannerStageRole::Leader,
            backing: ComputeBacking::DiscreteVram,
            tier: 1,
            is_uma: false,
            device_id: None,
            adapter_id: Some("cuda:0".into()),
            backend: Some("cuda".into()),
            device_index: 0,
            est_bw_bps: 256_000_000_000,
            first_layer: 0,
            end_layer: 32,
            pools,
            vram_used_bytes: vram,
            ram_used_bytes: ram,
            vram_cap_bytes: vram_cap,
            ram_cap_bytes: ram_cap,
            cache_cap_bytes: None,
            compute_work: 1,
        }
    }

    #[test]
    fn startup_summary_exposes_all_auto_decisions_and_split_basis() {
        let gib = 1024 * 1024 * 1024u64;
        let stages = vec![sample_stage(10 * gib, 12 * gib, 4 * gib, 16 * gib, 2 * gib)];
        let manifest_stages = vec![ManifestStageSpec {
            stage_id: 0,
            island_id: "host".into(),
            unit_id: "gpu1".into(),
            role: WireStageRole::Head,
            first_layer: 0,
            end_layer: 32,
            slice_sha256: "00".repeat(32),
            owned_tap_layers: vec![],
            disk_spill: true,
        }];
        let pacing = vec![("worker1".to_string(), "usb_ncm_safe")];
        let lines = format_startup_summary_lines(
            &StartupSummaryInput {
                use_auto_dp: true,
                output_owner_mode: OutputOwnerMode::Auto,
                head_output: true,
                wire_quant: WireQuant::F16,
                requested_drafter: RequestedDrafterMode::Auto,
                owner_drafter_arg: Some("mtp"),
                max_window: 4,
                has_companion_draft: false,
                stages: &stages,
                manifest_stages: &manifest_stages,
                upload_pacing_entries: &pacing,
            },
            "auto",
            false,
            "auto",
        );
        assert!(lines[0].contains("output_owner=head (requested=auto)"));
        assert!(lines[0].contains("subsplit=off (policy=auto, any_disk_spill=true)"));
        assert!(lines[0].contains("wire_quant=f16"));
        assert!(lines[0].contains("upload_pacing=worker1=usb_ncm_safe (policy=auto)"));
        assert!(lines[0].contains("drafter=mtp (requested=auto, max_window=4)"));
        assert!(lines[1].contains("auto-dp (safe initial fallback)"));
        assert!(lines[1].contains("vram="));
        assert!(lines[1].contains("ram="));
        assert!(lines[1].contains("disk_spill="));
    }

    #[test]
    fn dry_run_auto_fields_populate_expected_keys() {
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.cpu"
        wire_quant = "f16"
        [islands.pc]
        address = "127.0.0.1:30550"
        [islands.pc.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = LocalProbeReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_threads: 8,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 32 * 1024 * 1024 * 1024,
            ram_free_bytes: 24 * 1024 * 1024 * 1024,
            disks: vec![],
            gpus: vec![],
            peers: vec![],
        };
        let mut payload = Map::new();
        insert_dry_run_auto_fields(
            &mut payload,
            &norm,
            &hw,
            OutputOwnerMode::Auto,
            RequestedDrafterMode::Auto,
            false,
            None,
            4096,
            None,
            8192,
            &BTreeMap::new(),
        );
        assert_eq!(payload["split_policy"], AUTO_SPLIT_POLICY_LABEL);
        assert_eq!(payload["auto_decisions"]["wire_quant"], "f16");
        assert_eq!(payload["auto_decisions"]["output_owner"]["requested"], "auto");
        assert!(payload["auto_decisions"].get("subsplit").is_some());
        assert!(payload["auto_decisions"].get("upload_pacing").is_some());
        assert!(payload["auto_decisions"].get("drafter").is_some());
        assert_eq!(payload["split_basis"]["mode"], "unplanned_no_model");
    }

    #[test]
    fn dry_run_ctx_and_kv_scale_offline_single_island_memory_estimate() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "127.0.0.1:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "24GiB" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = LocalProbeReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_threads: 16,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 64 * GIB,
            ram_free_bytes: 48 * GIB,
            disks: vec![],
            gpus: vec![crate::probe::GpuDeviceReport {
                id: "gpu1".into(),
                uuid: "GPU-00000000-0000-0000-0000-000000000002".into(),
                pci_bus_id: "0000:01:00.0".into(),
                name: "Mock GPU".into(),
                vram_total_bytes: 24 * GIB,
                vram_free_bytes: 24 * GIB,
                adapter_id: "cuda:0".into(),
                backend: "cuda".into(),
                device_index: 0,
                vendor: crate::probe::GpuVendor::Nvidia,
                gen_id: crate::probe::GpuGenId::NvidiaAda,
                is_unified_memory: false,
                est_bw_bps: 500_000_000_000,
                has_dp4: true,
                subgroup_size: 32,
            }],
            peers: vec![],
        };
        let dir = std::env::temp_dir().join(format!("accord_dryrun_kv_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("tiny_kv.gguf");
        {
            let write_str = |out: &mut Vec<u8>, s: &[u8]| {
                out.extend_from_slice(&(s.len() as u64).to_le_bytes());
                out.extend_from_slice(s);
            };
            let n_layers = 32usize;
            let mut tensors: Vec<(String, usize)> = vec![
                ("token_embd.weight".into(), 128),
                ("output_norm.weight".into(), 128),
            ];
            for l in 0..n_layers {
                tensors.push((format!("blk.{l}.attn_q.weight"), 128));
                tensors.push((format!("blk.{l}.ffn_gate_exps.weight"), 128));
            }
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&3u64.to_le_bytes());
            for (k, s_val, u_val) in [
                ("general.architecture", Some("llama"), None),
                ("llama.block_count", None, Some(n_layers as u32)),
                ("llama.embedding_length", None, Some(4096u32)),
            ] {
                write_str(&mut out, k.as_bytes());
                if let Some(s) = s_val {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    write_str(&mut out, s.as_bytes());
                } else if let Some(u) = u_val {
                    out.extend_from_slice(&4u32.to_le_bytes());
                    out.extend_from_slice(&u.to_le_bytes());
                }
            }
            let mut cur = 0u64;
            let mut offsets = Vec::with_capacity(tensors.len());
            for (_, len) in &tensors {
                offsets.push(cur);
                cur += accord_gguf::align_up(*len as u64, 32).unwrap();
            }
            for ((name, _), &off) in tensors.iter().zip(&offsets) {
                write_str(&mut out, name.as_bytes());
                out.extend_from_slice(&1u32.to_le_bytes());
                out.extend_from_slice(&32u64.to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                out.extend_from_slice(&off.to_le_bytes());
            }
            let data_base = accord_gguf::align_up(out.len() as u64, 32).unwrap() as usize;
            out.resize(data_base + cur as usize, 0);
            std::fs::write(&gguf_path, out).unwrap();
        }
        let model = inspect_model(&gguf_path).unwrap();
        let mut p_small = Map::new();
        insert_dry_run_auto_fields(
            &mut p_small,
            &norm,
            &hw,
            OutputOwnerMode::Auto,
            RequestedDrafterMode::Auto,
            false,
            Some(&model),
            4096,
            Some("q8"),
            8192,
            &BTreeMap::new(),
        );
        let mut p_large = Map::new();
        insert_dry_run_auto_fields(
            &mut p_large,
            &norm,
            &hw,
            OutputOwnerMode::Auto,
            RequestedDrafterMode::Auto,
            false,
            Some(&model),
            32_768,
            None,
            8192,
            &BTreeMap::new(),
        );
        let vram_small = p_small["split_basis"]["totals"]["vram_used_bytes"].as_u64().unwrap();
        let vram_large = p_large["split_basis"]["totals"]["vram_used_bytes"].as_u64().unwrap();
        assert!(
            vram_large > vram_small,
            "ctx=32768 f16 ({vram_large}) must exceed ctx=4096 q8 ({vram_small})"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dry_run_applies_budget_overrides_and_emits_breakdown_for_single_and_multi_island() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let single_toml = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [islands.pc]
        address = "127.0.0.1:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "-1024MiB" }
        sys_ram = { use = true, budget = "32GiB", by = "gpu1" }
        "#;
        let single = ClusterConfig::parse_accord_toml(single_toml).unwrap().validate().unwrap();
        let hw = LocalProbeReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_threads: 8,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 64 * GIB,
            ram_free_bytes: 48 * GIB,
            disks: vec![],
            gpus: vec![crate::probe::GpuDeviceReport {
                id: "gpu1".into(),
                name: "Mock GPU".into(),
                vram_total_bytes: 16 * GIB,
                vram_free_bytes: 16 * GIB,
                adapter_id: "cuda:0".into(),
                backend: "cuda".into(),
                device_index: 0,
                vendor: crate::probe::GpuVendor::Nvidia,
                gen_id: crate::probe::GpuGenId::NvidiaAda,
                is_unified_memory: false,
                est_bw_bps: 500_000_000_000,
                ..Default::default()
            }],
            peers: vec![],
        };
        let mut overrides = BTreeMap::new();
        overrides.insert(
            "pc".to_string(),
            MemoryBudgetOverrides {
                vram_reserve_mib: Some(2048),
                ram_budget_bytes: Some(20 * GIB),
                ..Default::default()
            },
        );
        let mut payload = Map::new();
        insert_dry_run_auto_fields(
            &mut payload,
            &single,
            &hw,
            OutputOwnerMode::Auto,
            RequestedDrafterMode::Auto,
            false,
            None,
            4096,
            None,
            8192,
            &overrides,
        );
        let pc_bd = &payload["budget_breakdown"]["pc"];
        assert_eq!(pc_bd["vram"]["gpu1"]["effective_cap_bytes"], 16 * GIB - 2048 * MIB);
        assert_eq!(pc_bd["vram"]["gpu1"]["emit_reserve_mib"], 2048);
        assert_eq!(pc_bd["sys_ram"]["sys_ram"]["effective_cap_bytes"], 20 * GIB);

        let multi_toml = format!(
            "{single_toml}\n[islands.edge]\naddress = \"192.0.2.20:30550\"\n[islands.edge.units]\nsys_ram = {{ use = true, budget = \"16GiB\", by = \"cpu\" }}\n"
        );
        let multi = ClusterConfig::parse_accord_toml(&multi_toml).unwrap().validate().unwrap();
        let mut p_multi = Map::new();
        insert_dry_run_auto_fields(
            &mut p_multi,
            &multi,
            &hw,
            OutputOwnerMode::Auto,
            RequestedDrafterMode::Auto,
            false,
            None,
            4096,
            None,
            8192,
            &overrides,
        );
        assert!(p_multi["split_basis"]["stages"].is_null());
        assert_eq!(
            p_multi["budget_breakdown"]["pc"]["vram"]["gpu1"]["effective_cap_bytes"],
            16 * GIB - 2048 * MIB
        );
    }

    #[test]
    fn dry_run_rejects_ctx_below_64_and_over_ctx_token_limits() {
        let make_args = |ctx: usize, max_context_tokens: Option<usize>| AutoUpArgs {
            config: None,
            group: None,
            model: None,
            explicit_draft_model: None,
            draft_model: None,
            drafter: None,
            no_draft: false,
            manifest: None,
            stages: vec![],
            stage_secret_files: vec![],
            bind: "127.0.0.1:8080".parse().unwrap(),
            ctx,
            engine_bin: None,
            local_engine: None,
            backend: None,
            local_backend: None,
            stage_layers: vec![],
            auto_plan: false,
            no_coalesce_devices: false,
            output_owner: OutputOwnerMode::Auto,
            strict: false,
            trace: false,
            trace_stage_log: None,
            kv: None,
            resource_box: accord_wire::ResourceBox::default(),
            cli_tune_pairs: vec![],
            engine_args: vec![],
            api_key_file: None,
            api_key_env: None,
            api_key_stdin: false,
            secret_file: None,
            secret_env: None,
            secret_stdin: false,
            max_body_bytes: 8 * 1024 * 1024,
            max_queue: 32,
            max_queue_bytes: 32 * 1024 * 1024,
            max_prompt_tokens: None,
            max_output_tokens: None,
            max_context_tokens,
            sse_write_timeout_ms: 30_000,
            idle_unload: None,
            dry_run: true,
        };
        let err = run_auto_up_dry_run(make_args(32, None), Default::default())
            .unwrap_err()
            .to_string();
        assert!(err.contains("--ctx must be >= 64"), "got: {err}");

        let err_lim = run_auto_up_dry_run(make_args(2048, Some(4096)), Default::default())
            .unwrap_err()
            .to_string();
        assert!(
            err_lim.contains("max_context_tokens") || err_lim.contains("--ctx"),
            "got: {err_lim}"
        );
    }
}
