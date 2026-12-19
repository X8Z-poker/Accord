//! Runtime command handlers for `accord dev agent`, `accord dev up`, and `HandoffSecretFile`.
//!
//! Role: executes the low-level developer agent supervisor (`run_agent`) and explicit-stage
//! coordinator validation/startup (`run_up`), while re-exporting credential handoff and stage
//! parsing primitives from `handoff`.
//! Inputs: `AgentArgs`, `UpArgs`, cluster config files, stage manifests, and optional secrets.
//! Outputs: dry-run JSON diagnostics, supervised stage workers, and re-exported handoff helpers.
//! Invariants: non-loopback agent binds require a cluster secret; source model directories are
//! always protected from cache overlap before readiness checks succeed.

mod handoff;

pub(crate) use handoff::{
    HandoffSecretFile, map_wire_quant, parse_stage_secret_files, parse_stage_targets,
    spawn_with_credential_handoff, spawn_with_credential_handoff_and_extra_env,
};

use crate::gateway::GatewayConfig;
use crate::probe::run_local_probe;
use crate::secrets::{SecretString, load_optional_api_keys, load_optional_secret};
use accord_config::{
    ClusterConfig, NormalizedCluster, effective_parent_dir, validate_cluster_readiness,
};
use accord_engine::{
    ChildSpawnSpec, ClusterCoordinator, ClusterManifest, PipelineRoutingMode,
};
use accord_gguf::inspect_model_verified;
use accord_wire::{StageRole, hex_encode_32};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeSet;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub struct AgentArgs {
    pub config: Option<PathBuf>,
    pub island: Option<String>,
    pub bind: SocketAddr,
    pub engine_bin: Option<PathBuf>,
    pub engine_args: Vec<String>,
    pub secret_file: Option<PathBuf>,
    pub secret_env: Option<String>,
    pub secret_stdin: bool,
    pub dry_run: bool,
}

/// Optional planner and island-selection overrides forwarded from `accord up --dry-run`.
#[derive(Clone, Debug)]
pub struct DryRunPlanOverrides {
    pub output_owner: crate::cli_args::OutputOwnerMode,
    pub drafter: Option<String>,
    pub no_draft: bool,
    pub has_cli_pins: bool,
    pub ctx: usize,
    pub kv: Option<String>,
    pub max_chunk: Option<u32>,
    pub resource_box: accord_wire::ResourceBox,
    pub cli_tune_pairs: Vec<String>,
    pub selection: crate::up_cluster_filter::IslandSelectionFilter,
}

impl Default for DryRunPlanOverrides {
    fn default() -> Self {
        Self {
            output_owner: crate::cli_args::OutputOwnerMode::Auto,
            drafter: None,
            no_draft: false,
            has_cli_pins: false,
            ctx: 4096,
            kv: None,
            max_chunk: None,
            resource_box: accord_wire::ResourceBox::default(),
            cli_tune_pairs: Vec::new(),
            selection: crate::up_cluster_filter::IslandSelectionFilter::default(),
        }
    }
}

pub struct UpArgs {
    pub config: PathBuf,
    pub model: Option<PathBuf>,
    pub manifest: Option<PathBuf>,
    pub stages: Vec<String>,
    pub stage_secret_files: Vec<String>,
    pub bind: SocketAddr,
    pub api_key_file: Option<PathBuf>,
    pub api_key_env: Option<String>,
    pub api_key_stdin: bool,
    pub secret_file: Option<PathBuf>,
    pub secret_env: Option<String>,
    pub secret_stdin: bool,
    pub max_body_bytes: usize,
    pub max_queue: usize,
    pub max_queue_bytes: usize,
    pub max_prompt_tokens: usize,
    pub max_output_tokens: usize,
    pub max_context_tokens: usize,
    pub sse_write_timeout_ms: u64,
    pub dry_run: bool,
    pub dry_run_overrides: Option<DryRunPlanOverrides>,
}

/// Apply CLI island selection read-only during `--dry-run` (supports `#<slot>` without writing).
pub(crate) fn apply_dry_run_selection(
    norm: &NormalizedCluster,
    selection: &crate::up_cluster_filter::IslandSelectionFilter,
) -> Result<NormalizedCluster> {
    let ks = crate::keystore::HostKeystore::load_or_init(&norm.host_island).ok();
    let (filtered, _outcome) = crate::up_cluster_filter::apply_island_selection_filter(
        norm,
        ks.as_ref(),
        selection,
    )?;
    Ok(filtered)
}

#[allow(clippy::too_many_arguments)]
fn build_up_dry_run_payload(
    norm: &NormalizedCluster,
    local_hw: &crate::probe::LocalProbeReport,
    protected: &[PathBuf],
    bind: SocketAddr,
    api_auth_enabled: bool,
    cluster_auth_enabled: bool,
    inspected_model: Option<&(accord_gguf::ModelSummary, Vec<accord_gguf::ParsedShard>)>,
    overrides: &DryRunPlanOverrides,
) -> Result<serde_json::Map<String, serde_json::Value>> {
    let req_drafter = crate::draft_plan::RequestedDrafterMode::parse(
        overrides.drafter.as_deref(),
        overrides.no_draft,
    )?;
    let filtered = apply_dry_run_selection(norm, &overrides.selection)?;
    let selected_islands: BTreeSet<String> = filtered.islands.keys().cloned().collect();
    validate_cluster_readiness(&filtered, &selected_islands, protected)?;
    let mut payload = match serde_json::json!({
        "mode": "up_dry_run",
        "host_island": filtered.host_island,
        "leader": format!("{}.{}", filtered.leader_island, filtered.leader_compute_id),
        "bind": bind.to_string(),
        "api_auth_enabled": api_auth_enabled,
        "cluster_auth_enabled": cluster_auth_enabled,
        "checks_performed": {
            "config_validated": true,
            "gateway_config_validated": true,
            "local_hardware_probed": true,
            "source_cache_overlap_checked": true,
            "model_inspected_and_hashed": inspected_model.is_some(),
        },
        "unprobed": ["remote_islands", "stage_handshakes", "vault_reachability"],
        "local_hardware": local_hw,
    }) {
        serde_json::Value::Object(map) => map,
        _ => unreachable!(),
    };
    let budget_overrides = crate::auto_up::resolve_dry_run_budget_overrides(
        &filtered,
        &overrides.cli_tune_pairs,
        &overrides.resource_box,
    )?;
    crate::auto_up::insert_dry_run_auto_fields(
        &mut payload,
        &filtered,
        local_hw,
        overrides.output_owner,
        req_drafter,
        overrides.has_cli_pins,
        inspected_model,
        overrides.ctx,
        overrides.kv.as_deref(),
        crate::auto_up::resolve_effective_max_chunk(overrides.max_chunk),
        &budget_overrides,
    );
    Ok(payload)
}

pub fn run_agent(args: AgentArgs) -> Result<()> {
    let secret = load_optional_secret(
        args.secret_file.as_deref(),
        args.secret_stdin,
        args.secret_env.as_deref(),
        "ACCORD_CLUSTER_SECRET",
        "cluster secret",
    )?;

    if !args.bind.ip().is_loopback() && secret.is_none() {
        bail!(
            "refusing to bind non-loopback island agent {} without cluster secret (--secret-file, --secret-env, or --secret-stdin)",
            args.bind
        );
    }

    let mut config_validated = false;
    if let Some(cfg_path) = &args.config {
        let norm = ClusterConfig::load_path(cfg_path)?.validate()?;
        if let Some(island_id) = &args.island {
            ensure!(
                norm.islands.contains_key(island_id),
                "island {island_id:?} is not defined in {}",
                cfg_path.display()
            );
        }
        config_validated = true;
    }

    if let Some(bin) = &args.engine_bin {
        ensure!(
            bin.exists(),
            "configured --engine-bin {} does not exist",
            bin.display()
        );
    }

    let hw = run_local_probe(&[], &[], Duration::from_secs(1))?;
    let island_label = args.island.as_deref().unwrap_or("local");

    if args.dry_run {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "mode": "agent_dry_run",
                "island": island_label,
                "bind": args.bind.to_string(),
                "authenticated": secret.is_some(),
                "checks_performed": {
                    "config_validated": config_validated,
                    "secret_loaded": secret.is_some(),
                    "local_hardware_probed": true,
                    "engine_bin_present": args.engine_bin.is_some(),
                },
                "unprobed": ["remote_peers", "stage_handshake"],
                "hardware": hw,
            }))?
        );
        return Ok(());
    }

    let Some(engine_bin) = args.engine_bin else {
        bail!(
            "live `accord agent` requires `--engine-bin <PATH>` pointing to an `ACRD v1` stage engine plugin (pass `--dry-run` to inspect local hardware without launching a worker)"
        );
    };

    let handoff = match &secret {
        Some(sec) => Some(HandoffSecretFile::create(sec)?),
        None => None,
    };

    // Align child invocation with the standard ACRD worker CLI (`accord-worker --listen tcp://<bind>`).
    let mut spawn_args = vec![
        "accord-worker".to_string(),
        "--listen".to_string(),
        format!("tcp://{}", args.bind),
    ];
    let has_worker_id = args.engine_args.iter().any(|a| a == "--worker-id");
    if let Some(ref island_id) = args.island {
        if !has_worker_id {
            spawn_args.push("--worker-id".to_string());
            spawn_args.push(island_id.clone());
        }
    }
    spawn_args.extend(args.engine_args);

    let spec = ChildSpawnSpec::new(engine_bin.clone(), spawn_args);
    let mut child = spawn_with_credential_handoff(
        &spec,
        handoff.as_ref().map(|h| h.path()),
        args.secret_env.as_deref(),
    )?;
    println!(
        "accord agent ({island_label}) supervising {} (pid={}) for tcp://{}",
        engine_bin.display(),
        child.pid(),
        args.bind
    );

    loop {
        if let Some(code) = child.wait_timeout_ms(500)? {
            ensure!(
                code == 0,
                "supervised stage engine exited with status code {code}"
            );
            return Ok(());
        }
    }
}

pub fn run_up(args: UpArgs) -> Result<()> {
    let norm = ClusterConfig::load_path(&args.config)?.validate()?;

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

    let gw_cfg = GatewayConfig {
        bind: args.bind,
        api_keys,
        max_body_bytes: args.max_body_bytes,
        max_queue_len: args.max_queue,
        max_queue_bytes: args.max_queue_bytes,
        max_prompt_tokens: args.max_prompt_tokens,
        max_output_tokens: args.max_output_tokens,
        max_context_tokens: args.max_context_tokens,
        sse_write_timeout: Duration::from_millis(args.sse_write_timeout_ms),
        ..GatewayConfig::default()
    };
    gw_cfg.validate()?;

    let inspected_model = if let Some(model_path) = &args.model {
        let (sum, shards) = inspect_model_verified(model_path)?;
        ensure!(
            sum.is_complete_model(),
            "model {} is not a complete GGUF model",
            model_path.display()
        );
        Some((sum, shards))
    } else {
        None
    };

    let local_hw = run_local_probe(&[], &[], Duration::from_secs(1))?;
    let protected = protected_dirs_for_up(&norm, args.model.as_deref());

    if args.dry_run {
        let overrides = args.dry_run_overrides.unwrap_or_default();
        let payload = build_up_dry_run_payload(
            &norm,
            &local_hw,
            &protected,
            gw_cfg.bind,
            !gw_cfg.api_keys.is_empty(),
            cluster_secret.is_some(),
            inspected_model.as_ref(),
            &overrides,
        )?;
        println!("{}", serde_json::to_string_pretty(&serde_json::Value::Object(payload))?);
        return Ok(());
    }
    let verified_model_digests: Option<Vec<String>> = inspected_model
        .as_ref()
        .map(|(sum, _)| sum.shard_digests.iter().map(hex_encode_32).collect());

    let Some(manifest_path) = args.manifest else {
        bail!(
            "live `accord up` requires `--manifest <PATH>` and `--stage <stage_id>=<responder_id>@<host:port>` pointing to authenticated `ACRD v1` stage workers (use `--dry-run` for offline validation)"
        );
    };
    let per_stage_secrets = parse_stage_secret_files(&args.stage_secret_files)?;
    if cluster_secret.is_none() && per_stage_secrets.is_empty() {
        bail!(
            "live `accord up` requires per-stage edge secrets (--stage-secret-file <stage_id>=<path>) or a cluster secret (--secret-file, --secret-env, or --secret-stdin) for `ACRD v1` stage handshakes"
        );
    }

    let manifest_raw = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("failed to read stage manifest {}", manifest_path.display()))?;
    let manifest: ClusterManifest =
        serde_json::from_str(&manifest_raw).context("failed to parse stage manifest JSON")?;
    manifest.verify_id()?;
    manifest.body.validate()?;

    // Verify wire_quant, Leader placement, and local shard digests against the manifest!
    let expected_quant = map_wire_quant(norm.wire_quant);
    ensure!(
        manifest.body.wire_quant == expected_quant,
        "manifest wire_quant {:?} does not match cluster config wire_quant {:?}",
        manifest.body.wire_quant,
        expected_quant
    );
    let head_stage = manifest
        .body
        .stages
        .iter()
        .find(|s| s.role == StageRole::Head)
        .context("manifest is missing a Head stage")?;
    ensure!(
        head_stage.island_id == norm.leader_island && head_stage.unit_id == norm.leader_compute_id,
        "manifest Head stage ({}.{}) does not match configured cluster leader ({}.{})",
        head_stage.island_id,
        head_stage.unit_id,
        norm.leader_island,
        norm.leader_compute_id
    );
    if let Some(local_digests) = &verified_model_digests {
        ensure!(
            local_digests == &manifest.body.source_shard_digests,
            "local --model shard SHA-256 digests do not match manifest source_shard_digests"
        );
    }

    let targets = parse_stage_targets(
        &manifest,
        &args.stages,
        cluster_secret.as_ref().map(SecretString::as_bytes),
        &per_stage_secrets,
    )?;
    let connected_islands: BTreeSet<String> = std::iter::once(norm.host_island.clone())
        .chain(manifest.body.stages.iter().map(|s| s.island_id.clone()))
        .collect();

    let _coord = ClusterCoordinator::connect(
        norm.host_island.clone(),
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        512,
        16,
        Duration::from_secs(10),
    )?;

    // Validate cluster readiness & source-cache protection against Host + authenticated stages.
    validate_cluster_readiness(&norm, &connected_islands, &protected)?;

    // Fail explicitly rather than serving synthetic text over the public OpenAI gateway:
    // live text generation requires a real model tokenizer, embedding table, and output head
    // attached to the authenticated `ClusterCoordinator`.
    bail!(
        "all {} stage(s) passed ACRD v1 authentication, ReadyAck, and manifest/Vault checks, \
         but live OpenAI text completion requires a model tokenizer/embedding/head runtime \
         (synthetic generation is disabled in live `accord up`)"
        ,
        targets.len()
    )
}

fn protected_dirs_for_up(norm: &NormalizedCluster, model: Option<&Path>) -> Vec<PathBuf> {
    let mut protected = norm.protected_model_dirs();
    if let Some(m) = model {
        protected.push(effective_parent_dir(m));
    }
    protected
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protected_dirs_for_up_and_doctor_protect_bare_and_dot_relative_models() {
        let cfg_toml = r#"
[cluster]
host = "host"
leader = "host.gpu0"

[islands.host]
address = "192.0.2.10:30550"
[islands.host.units]
gpu0_vram = { use = true, budget = "16GiB" }
nvme_cache = { use = true, cache_dir = "." }
"#;
        let norm = ClusterConfig::parse_accord_toml(cfg_toml)
            .unwrap()
            .validate()
            .unwrap();
        let all: BTreeSet<String> = norm.islands.keys().cloned().collect();
        let cwd = std::env::current_dir().unwrap();

        // 1. `agent_cmd::protected_dirs_for_up` protects bare `"model.gguf"` and `"./model.gguf"`,
        //    so `validate_cluster_readiness` rejects overlapping `cache_dir = "."`!
        for raw in ["model.gguf", "./model.gguf"] {
            let dirs = protected_dirs_for_up(&norm, Some(Path::new(raw)));
            assert!(dirs.contains(&cwd), "{raw:?} must resolve to cwd");
            assert!(
                validate_cluster_readiness(&norm, &all, &dirs).is_err(),
                "{raw:?} with cache_dir = '.' must fail source-protection overlap check"
            );
        }

        // 2. `doctor_cmd` uses `collect_protected_model_dirs(None, &local_cfg, Some(&norm))`,
        //    which must also protect bare filenames in `local.toml` `[models.*]`.
        let mut local_cfg = accord_config::LocalConfig::default();
        local_cfg.models.insert(
            "m0".into(),
            accord_config::ModelEntry {
                path: PathBuf::from("bare_local.gguf"),
                draft: None,
                mmproj: None,
            },
        );
        let doc_dirs = crate::model_resolve::collect_protected_model_dirs(
            None,
            &local_cfg,
            Some(&norm),
        );
        assert!(doc_dirs.contains(&cwd));
        assert!(validate_cluster_readiness(&norm, &all, &doc_dirs).is_err());
    }

    #[test]
    fn dry_run_forwards_cli_overrides_and_local_selection_unlocks_single_island_plan() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let toml = r#"
[cluster]
host = "pc"
leader = "pc.gpu1"

[islands.pc]
address = "127.0.0.1:30550"
[islands.pc.units]
gpu1_vram = { use = true, budget = "14GiB" }

[islands.worker]
address = "192.0.2.20:30550"
[islands.worker.units]
sys_ram = { use = true, budget = "24GiB", by = "cpu" }
"#;
        let norm = ClusterConfig::parse_accord_toml(toml).unwrap().validate().unwrap();
        let hw = crate::probe::LocalProbeReport {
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
                uuid: "GPU-00000000-0000-0000-0000-000000000001".into(),
                pci_bus_id: "0000:01:00.0".into(),
                name: "Mock GPU".into(),
                vram_total_bytes: 16 * GIB,
                vram_free_bytes: 15 * GIB,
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
        let dir = std::env::temp_dir().join(format!("accord_dryrun_ov_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let gguf_path = dir.join("tiny_complete.gguf");
        {
            let write_str = |out: &mut Vec<u8>, s: &[u8]| {
                out.extend_from_slice(&(s.len() as u64).to_le_bytes());
                out.extend_from_slice(s);
            };
            let n_layers = 8usize;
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
                ("llama.embedding_length", None, Some(64u32)),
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
        let inspected = accord_gguf::inspect_model(&gguf_path).unwrap();
        let bind: SocketAddr = "127.0.0.1:8080".parse().unwrap();

        // 1. Multi-island with --local + CLI overrides unlocks single-island planning.
        let local_ov = DryRunPlanOverrides {
            output_owner: crate::cli_args::OutputOwnerMode::Head,
            drafter: None,
            no_draft: true,
            has_cli_pins: false,
            ctx: 32_768,
            kv: Some("q8".into()),
            max_chunk: Some(256),
            selection: crate::up_cluster_filter::IslandSelectionFilter {
                local_only: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let p_local = build_up_dry_run_payload(
            &norm,
            &hw,
            &[],
            bind,
            false,
            false,
            Some(&inspected),
            &local_ov,
        )
        .unwrap();
        assert_eq!(p_local["auto_decisions"]["output_owner"]["requested"], "head");
        assert_eq!(p_local["auto_decisions"]["drafter"]["requested"], "none");
        assert_eq!(p_local["split_basis"]["mode"], "offline_local_estimate");
        assert!(p_local["split_basis"]["stages"].is_array());

        // 2. Unfiltered multi-island stays unprobed (no fabricated remote estimates).
        let p_multi = build_up_dry_run_payload(
            &norm,
            &hw,
            &[],
            bind,
            false,
            false,
            Some(&inspected),
            &DryRunPlanOverrides::default(),
        )
        .unwrap();
        assert_eq!(p_multi["split_basis"]["mode"], "offline_multi_island_unprobed");
        assert!(p_multi["split_basis"]["stages"].is_null());
        assert!(p_multi["budget_breakdown"].get(&norm.host_island).is_some());

        // 3. CLI --stage-layers switches split_policy to manual.
        let pin_ov = DryRunPlanOverrides {
            has_cli_pins: true,
            ..local_ov
        };
        let p_pin = build_up_dry_run_payload(
            &norm,
            &hw,
            &[],
            bind,
            false,
            false,
            Some(&inspected),
            &pin_ov,
        )
        .unwrap();
        assert_eq!(p_pin["split_policy"], "manual");
        assert_eq!(p_pin["split_basis"]["mode"], "manual_pinned_offline");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
