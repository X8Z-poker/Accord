//! Model catalog listing, GGUF inspection, offline stage planning, and layer slicing
//! operations for `accord model <ls|inspect|plan|slice>`.
//!
//! Input: model paths, cluster config/group selectors, expected SHA-256 digests, and
//! `[first_layer..end_layer)` slice parameters.
//! Output: human-readable summaries or JSON reports, plus verified standalone GGUF v3 slices.
//! Invariants: enforces strict role bounds (`head` starts at 0, `tail` reaches `n_layers`)
//! and validates expected shard SHA-256 digests without silently skipping mismatches.

use crate::cli_args::CliSliceRole;
use crate::local_cfg::{
    load_local_config, load_optional_cluster_config, resolve_cluster_config_path,
};
use crate::model_resolve::merged_model_catalog;
use crate::plugin_caps::{discover_trusted_plugins, plugins_supporting_arch};
use crate::term_style::{Style, pad_right_visible, truncate_ellipsis};
use accord_config::{ClusterConfig, format_bytes, format_bytes_human, parse_byte_quantity};
use accord_gguf::{
    SliceOptions, SliceRole, inspect_model, inspect_model_verified, slice_stage_gguf_with_opts,
};
use accord_planner::{PlanOptions, StagePlan, plan_cluster_stages};
use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;
use std::path::Path;

#[derive(Serialize)]
struct ModelListRow {
    alias: String,
    is_default: bool,
    path: String,
    exists: bool,
    architecture: Option<String>,
    layers: Option<usize>,
    draft: Option<String>,
    supported_by: Vec<String>,
}

pub fn run_model_ls(config: Option<&Path>, group: Option<&str>, json: bool) -> Result<()> {
    let local_cfg = load_local_config()?;
    let cluster = load_optional_cluster_config(config, group)?;

    let catalog = merged_model_catalog(&local_cfg, cluster.as_ref());
    let default_alias = cluster
        .as_ref()
        .and_then(|c| c.default_model.as_deref())
        .or(local_cfg.default_model.as_deref());
    let plugins = discover_trusted_plugins();

    let mut rows = Vec::new();
    for (alias, entry) in &catalog {
        let exists = entry.path.is_file();
        let (arch, layers, supported_by) = if exists {
            match inspect_model(&entry.path) {
                Ok((sum, _)) => {
                    let sup = plugins_supporting_arch(&plugins, &sum.arch);
                    (Some(sum.arch), Some(sum.n_layers), sup)
                }
                Err(_) => (None, None, Vec::new()),
            }
        } else {
            (None, None, Vec::new())
        };
        rows.push(ModelListRow {
            alias: alias.clone(),
            is_default: default_alias == Some(alias.as_str()),
            path: entry.path.display().to_string(),
            exists,
            architecture: arch,
            layers,
            draft: entry.draft.as_ref().map(|p| p.display().to_string()),
            supported_by,
        });
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
    }
    if rows.is_empty() {
        println!("No models registered in [models]. Run `accord setup` or `accord model add <alias> <path>`.");
        return Ok(());
    }
    for r in &rows {
        let star = if r.is_default { "*" } else { " " };
        let status = if !r.exists {
            "MISSING".to_string()
        } else if !r.supported_by.is_empty() {
            format!(
                "arch={} L={} plugins=[{}]",
                r.architecture.as_deref().unwrap_or("?"),
                r.layers.unwrap_or(0),
                r.supported_by.join(",")
            )
        } else {
            format!("arch={} L={}", r.architecture.as_deref().unwrap_or("?"), r.layers.unwrap_or(0))
        };
        println!("{star} {:<16} {}  ({})", r.alias, r.path, status);
    }
    Ok(())
}

pub fn run_model_inspect(
    model: &Path,
    sha256: bool,
    expect_sha256: &[String],
    json: bool,
) -> Result<()> {
    let compute_sha = sha256 || !expect_sha256.is_empty();
    let (sum, shards) = if compute_sha {
        let (s, sh) = inspect_model_verified(model)?;
        if !expect_sha256.is_empty() {
            crate::verify_expected_digests(&s.shard_digests, expect_sha256)?;
        }
        (s, sh)
    } else {
        inspect_model(model)?
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&sum)?);
    } else {
        println!("Architecture   : {}", sum.arch);
        println!("Layers         : {}", sum.n_layers);
        println!("Shards         : {}", shards.len());
        println!("Total layers   : {}", format_bytes_human(sum.total_layer_bytes()));
        println!(
            "Head / Dict    : {} / {}",
            format_bytes_human(sum.head_and_embed_bytes),
            format_bytes_human(sum.dictionary_table_bytes)
        );
        for (i, d) in sum.shard_digests.iter().enumerate() {
            println!("Shard {}/{}     : {}", i + 1, sum.shard_digests.len(), accord_wire::hex_encode_32(d));
        }
    }
    Ok(())
}

fn load_filtered_cluster_for_model_plan(
    config: Option<&Path>,
    group: Option<&str>,
) -> Result<accord_config::NormalizedCluster> {
    let cfg_group_hint = group.filter(|g| !g.trim().eq_ignore_ascii_case("all"));
    let cfg_path = resolve_cluster_config_path(config, cfg_group_hint)?
        .context("`accord model plan` requires a cluster config (`-c <file>` or `-g <group>`)")?;
    let raw_norm = ClusterConfig::load_path(&cfg_path)?.validate()?;
    let selection_group = crate::up_dispatch::resolve_up_selection_group(
        config,
        group,
        Some(&cfg_path),
        Some(&raw_norm),
    );
    let selection = crate::up_cluster_filter::IslandSelectionFilter {
        group: selection_group,
        ..Default::default()
    };
    let (norm, _) =
        crate::up_cluster_filter::apply_island_selection_filter(&raw_norm, None, &selection)?;
    Ok(norm)
}

pub(crate) fn format_model_plan_human(plan: &StagePlan, style: Style) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{}: {} ({} layers, active tier {}, offline estimate)",
        style.bold("Model Plan"),
        style.cyan(&plan.arch),
        plan.total_layers,
        plan.active_max_tier
    );
    let stage_w = plan
        .stages
        .iter()
        .map(|s| s.stage_id.chars().count())
        .max()
        .unwrap_or(10)
        .clamp(10, 24);
    let _ = writeln!(
        out,
        "  {}  {}  {}  {}  {}  {}",
        pad_right_visible("STAGE", stage_w, &style.dim("STAGE")),
        pad_right_visible("ROLE", 6, &style.dim("ROLE")),
        pad_right_visible("TIER", 4, &style.dim("TIER")),
        pad_right_visible("LAYERS", 13, &style.dim("LAYERS")),
        pad_right_visible("VRAM", 16, &style.dim("VRAM")),
        style.dim("RAM"),
    );
    for st in &plan.stages {
        let stage_plain = truncate_ellipsis(&st.stage_id, stage_w);
        let stage_col = pad_right_visible(&stage_plain, stage_w, &stage_plain);
        let role_plain = format!("{:?}", st.role);
        let role_col = pad_right_visible(&role_plain, 6, &style.cyan(&role_plain));
        let tier_col = format!("t{:<3}", st.tier);
        let layers_col = format!(
            "L{}..{} ({})",
            st.first_layer,
            st.end_layer,
            st.layer_count()
        );
        let vram_col = format!(
            "{}/{}",
            format_bytes(st.vram_used_bytes),
            format_bytes(st.vram_cap_bytes)
        );
        let ram_col = format!(
            "{}/{}",
            format_bytes(st.ram_used_bytes),
            format_bytes(st.ram_cap_bytes)
        );
        let _ = writeln!(
            out,
            "  {stage_col}  {role_col}  {tier_col}  {layers_col:<13}  {vram_col:<16}  {ram_col}"
        );
    }
    out
}

pub fn run_model_plan(
    model: &Path,
    config: Option<&Path>,
    group: Option<&str>,
    kv_per_layer: &str,
    scratch_bytes: &str,
    json: bool,
) -> Result<()> {
    let norm = load_filtered_cluster_for_model_plan(config, group)?;
    let (sum, _) = inspect_model(model)?;
    ensure!(
        sum.is_complete_model(),
        "input {} is a partial stage slice rather than a complete model; pass the full model or first shard",
        model.display()
    );
    let opts = PlanOptions {
        per_visit_kv_bytes: parse_byte_quantity(kv_per_layer)?,
        scratch_and_snapshot_bytes: parse_byte_quantity(scratch_bytes)?,
        offline_estimate: true,
    };
    let plan = plan_cluster_stages(&sum, &norm, &BTreeMap::new(), &opts)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "estimate_mode": "offline_defaults",
                "plan": plan,
            }))?
        );
    } else {
        print!("{}", format_model_plan_human(&plan, Style::for_stdout(false)));
    }
    Ok(())
}

pub fn run_model_slice(
    model: &Path,
    first_layer: usize,
    end_layer: usize,
    role: CliSliceRole,
    out: &Path,
    overwrite: bool,
) -> Result<()> {
    let stats = crate::execute_slice_command(model, first_layer, end_layer, role, out, overwrite)?;
    println!(
        "Sliced L{}..{} ({:?}) -> {} ({} tensors, {}, sha256={})",
        first_layer,
        end_layer,
        role,
        out.display(),
        stats.tensors_written,
        format_bytes_human(stats.total_bytes_written),
        accord_wire::hex_encode_32(&stats.output_sha256)
    );
    Ok(())
}

pub(crate) fn execute_slice_command(
    model: &Path,
    first_layer: usize,
    end_layer: usize,
    role: CliSliceRole,
    out: &Path,
    overwrite: bool,
) -> Result<accord_gguf::SliceStats> {
    let (sum, shards) = inspect_model(model)?;
    ensure!(
        first_layer < end_layer && end_layer <= sum.n_layers,
        "layer range [{first_layer}..{end_layer}) out of bounds for {}-layer model",
        sum.n_layers
    );
    let gguf_role = match role {
        CliSliceRole::Head => {
            ensure!(
                first_layer == 0,
                "--role head requires --first-layer 0 (got {first_layer})"
            );
            SliceRole::Head
        }
        CliSliceRole::Stage => {
            ensure!(
                first_layer > 0,
                "--role stage requires --first-layer > 0 (use --role head for layer 0)"
            );
            SliceRole::Stage
        }
        CliSliceRole::Tail | CliSliceRole::TailOutput => {
            ensure!(
                first_layer > 0 && end_layer == sum.n_layers,
                "--role tail requires --first-layer > 0 and --end-layer {} (model n_layers), got [{first_layer}..{end_layer})",
                sum.n_layers
            );
            SliceRole::Tail
        }
    };
    slice_stage_gguf_with_opts(
        &shards,
        first_layer,
        end_layer,
        gguf_role,
        out,
        SliceOptions {
            overwrite,
            verify_output_sha256: true,
        },
    )
}

pub(crate) fn verify_expected_digests(actual: &[[u8; 32]], expected: &[String]) -> Result<()> {
    ensure!(
        actual.len() == expected.len(),
        "expected {} SHA-256 digest(s) matching model shard count, got {}",
        actual.len(),
        expected.len()
    );
    for (idx, (got, exp)) in actual.iter().zip(expected).enumerate() {
        let got_hex = hex_digest(got);
        let exp_norm = exp.trim().to_ascii_lowercase();
        if exp_norm.len() != 64 || !exp_norm.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("shard {idx}: invalid expected SHA-256 hex string {exp:?}");
        }
        if got_hex != exp_norm {
            bail!("shard {idx} SHA-256 mismatch: expected {exp_norm}, got {got_hex}");
        }
    }
    Ok(())
}

fn hex_digest(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn model_plan_cluster_loader_applies_cli_group_and_active_group_selection() {
        let dir = std::env::temp_dir().join(format!(
            "accord_model_plan_group_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let cfg_path = dir.join("cluster.toml");
        let doc = r#"
            [cluster]
            host = "host_pc"
            leader = "host_pc.gpu1"
            active_group = "duo"

            [islands.host_pc]
            address = "192.0.2.10:30550"
            [islands.host_pc.units]
            gpu1_vram = { use = true, budget = "14GiB" }

            [islands.edge_a]
            address = "192.0.2.11:30550"
            [islands.edge_a.units]
            sys_ram = { use = true, budget = "16GiB", by = "cpu" }

            [islands.edge_b]
            address = "192.0.2.12:30550"
            [islands.edge_b.units]
            sys_ram = { use = true, budget = "16GiB", by = "cpu" }

            [groups.duo]
            islands = ["edge_a"]

            [groups.solo]
            islands = []
        "#;
        fs::write(&cfg_path, doc).unwrap();

        // 1. Default omits -g -> respects `[cluster].active_group = "duo"`.
        let norm_active = load_filtered_cluster_for_model_plan(Some(&cfg_path), None).unwrap();
        assert_eq!(
            norm_active.islands.keys().cloned().collect::<Vec<_>>(),
            vec!["edge_a".to_string(), "host_pc".to_string()]
        );

        // 2. Explicit `-g solo` overrides `active_group`.
        let norm_solo =
            load_filtered_cluster_for_model_plan(Some(&cfg_path), Some("solo")).unwrap();
        assert_eq!(
            norm_solo.islands.keys().cloned().collect::<Vec<_>>(),
            vec!["host_pc".to_string()]
        );

        // 3. Explicit `-g all` includes all enabled islands.
        let norm_all =
            load_filtered_cluster_for_model_plan(Some(&cfg_path), Some("all")).unwrap();
        assert_eq!(
            norm_all.islands.keys().cloned().collect::<Vec<_>>(),
            vec![
                "edge_a".to_string(),
                "edge_b".to_string(),
                "host_pc".to_string()
            ]
        );

        // 4. Unknown group fails closed.
        assert!(load_filtered_cluster_for_model_plan(Some(&cfg_path), Some("ghost")).is_err());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn format_model_plan_human_aligns_columns_and_respects_plain_style() {
        use accord_planner::{
            ComputeBacking, FourPoolUsage, StageAssignment, StagePlan, StageRole,
        };

        const GIB: u64 = 1024 * 1024 * 1024;
        let plan = StagePlan {
            arch: "qwen3moe".into(),
            total_layers: 48,
            loop_range: None,
            loop_visits: 1,
            active_max_tier: 2,
            stages: vec![
                StageAssignment {
                    stage_id: "host_main.gpu1".into(),
                    island_id: "host_main".into(),
                    compute_id: "gpu1".into(),
                    address: "127.0.0.1:30550".into(),
                    role: StageRole::Leader,
                    backing: ComputeBacking::DiscreteVram,
                    tier: 1,
                    is_uma: false,
                    device_id: None,
                    adapter_id: Some("cuda:0".into()),
                    backend: Some("cuda".into()),
                    device_index: 0,
                    est_bw_bps: 500_000_000_000,
                    first_layer: 0,
                    end_layer: 40,
                    pools: FourPoolUsage::default(),
                    vram_used_bytes: 14 * GIB,
                    ram_used_bytes: 18 * GIB,
                    vram_cap_bytes: 16 * GIB,
                    ram_cap_bytes: 32 * GIB,
                    cache_cap_bytes: None,
                    compute_work: 1,
                },
                StageAssignment {
                    stage_id: "mini_pc.cpu".into(),
                    island_id: "mini_pc".into(),
                    compute_id: "cpu".into(),
                    address: "192.0.2.20:30550".into(),
                    role: StageRole::Worker,
                    backing: ComputeBacking::CpuRam,
                    tier: 2,
                    is_uma: true,
                    device_id: None,
                    adapter_id: None,
                    backend: Some("cpu".into()),
                    device_index: 0,
                    est_bw_bps: 40_000_000_000,
                    first_layer: 40,
                    end_layer: 48,
                    pools: FourPoolUsage::default(),
                    vram_used_bytes: 0,
                    ram_used_bytes: 9 * GIB,
                    vram_cap_bytes: 0,
                    ram_cap_bytes: 16 * GIB,
                    cache_cap_bytes: None,
                    compute_work: 1,
                },
            ],
            island_pools: BTreeMap::new(),
            bypassed_stages: vec![],
            bypassed_islands: vec![],
            output_at_head: false,
        };

        let plain = format_model_plan_human(&plan, Style::plain());
        assert!(!plain.contains('\x1b'));
        assert!(plain.contains("Model Plan: qwen3moe (48 layers, active tier 2, offline estimate)"));
        assert!(plain.contains("L0..40 (40)"));
        assert!(plain.contains("L40..48 (8)"));
        for line in plain.lines() {
            assert!(
                line.chars().count() <= 100,
                "model plan line exceeded 100 cols ({}): {line}",
                line.chars().count()
            );
        }

        // Colored header alignment must match plain output identically once ANSI SGR codes are stripped.
        let colored = format_model_plan_human(&plan, Style::colored());
        assert!(colored.contains("\x1b["));
        let stripped = strip_ansi_sgr(&colored);
        assert_eq!(stripped, plain, "colored header/row alignment drifted from plain");
    }

    fn strip_ansi_sgr(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\x1b' && chars.peek() == Some(&'[') {
                chars.next();
                for ch in chars.by_ref() {
                    if ch == 'm' {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }
}
