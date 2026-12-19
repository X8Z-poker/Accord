//! Accord cluster topology, local tuning, and model catalog configuration
//! (`[cluster]`, `[local]`, `[local.tune]`, `[gateway]`, `[models]`, `[islands]`, `[groups]`).

pub mod budget;
pub mod json_loader;
pub mod schema;
pub mod toml_parser;
pub mod validate;

pub use budget::{BudgetSpec, WeightSpec, format_bytes, format_bytes_human, parse_byte_quantity};
pub use schema::{
    ByBinding, ClusterConfig, ClusterSection, GatewaySection, GroupConfig, IslandConfig,
    IslandRole, LocalConfig, LocalSection, ModelEntry, NormalizedCluster, NormalizedIsland,
    NormalizedUnit, UnitConfig, UnitKind, WireQuant, is_valid_backend_name, is_valid_engine_name,
    parse_layer_range, validate_engine_args,
};
pub use validate::{
    check_cache_dir_against_protected, effective_parent_dir, is_sys_ram_unit_name,
    normalize_path_key, validate_cluster_readiness, validate_gateway_section,
    validate_local_section, validate_models_map,
};

use anyhow::Context;
use std::path::Path;

impl ClusterConfig {
    /// Load a `.toml` (or `.json`) configuration file from disk.
    pub fn load_path(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read config {}", path.display()))?;
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            Self::from_json_str(&text)
        } else {
            Self::parse_accord_toml(&text)
        }
    }

    /// Parse an Accord TOML-subset document.
    pub fn parse_accord_toml(src: &str) -> anyhow::Result<Self> {
        toml_parser::parse_accord_toml(src)
    }

    /// Parse an Accord JSON document with duplicate-key and unknown-field rejection.
    pub fn from_json_str(src: &str) -> anyhow::Result<Self> {
        json_loader::parse_accord_json(src)
    }
}

impl LocalConfig {
    /// Load `<ACCORD_HOME>/local.toml` if present, or return `Default` when missing.
    pub fn load_or_default(path: &Path) -> anyhow::Result<Self> {
        if !path.is_file() {
            return Ok(Self::default());
        }
        Self::load_path(path)
    }

    /// Load and validate a `local.toml` file from disk.
    pub fn load_path(path: &Path) -> anyhow::Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read local config {}", path.display()))?;
        let cfg = Self::parse_toml(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Parse a `local.toml` document (`[local]`, `[local.tune]`, `[models.<name>]`).
    pub fn parse_toml(src: &str) -> anyhow::Result<Self> {
        toml_parser::parse_local_toml(src)
    }

    /// Validate `[local]` and `[models.<name>]` entries.
    pub fn validate(&self) -> anyhow::Result<()> {
        validate_local_section(&self.local)?;
        validate_models_map(&self.models)?;
        if let Some(ref dm) = self.default_model {
            anyhow::ensure!(
                schema::is_valid_ident(dm.trim()),
                "default_model {dm:?} must be a valid model alias identifier"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn exact_u64_byte_quantity_percent_floor_and_utf8_safety() {
        // Exact integer arithmetic including u64::MAX without f64 loss.
        assert_eq!(parse_byte_quantity("18446744073709551615B").unwrap(), u64::MAX);
        assert!(parse_byte_quantity("18446744073709551616B").is_err());
        assert_eq!(parse_byte_quantity("1536MiB").unwrap(), 1536 * MIB);
        assert_eq!(parse_byte_quantity("1.5GiB").unwrap(), 1536 * MIB);
        assert_eq!(parse_byte_quantity("2GB").unwrap(), 2_000_000_000);
        assert_eq!(parse_byte_quantity("1.5KB").unwrap(), 1_500);
        assert_eq!(parse_byte_quantity("1TiB").unwrap(), 1024 * GIB);
        assert!(parse_byte_quantity("1.5B").is_err());
        assert!(parse_byte_quantity("-1GiB").is_err());
        // Fractional byte remainder MUST be rejected (cannot round to 0 and bypass spill=0!).
        assert!(parse_byte_quantity("0.0001KB").is_err());
        assert!(parse_byte_quantity("1.2GiB").is_err());

        // Non-ASCII UTF-8 strings must return Err cleanly (never panic on byte boundary!).
        assert!("あいうえお".parse::<BudgetSpec>().is_err());
        assert!("ééé:50%".parse::<BudgetSpec>().is_err());

        // Exact integer percentage floor: 29% of 100 == 29, 50% of u64::MAX == u64::MAX / 2!
        let p29: BudgetSpec = "29%".parse().unwrap();
        assert_eq!(p29.resolve(100, 100, true), 29);
        let p50: BudgetSpec = "total:50%".parse().unwrap();
        assert_eq!(p50.resolve(u64::MAX, u64::MAX, true), u64::MAX / 2);

        // TotalPercent vs FreePercent vs LeaveMargin.
        let total_90: BudgetSpec = "total:90%".parse().unwrap();
        assert_eq!(total_90, "90%".parse().unwrap());
        assert_eq!(total_90.resolve(10 * GIB, 8 * GIB, false), 9 * GIB);
        assert_eq!(total_90.resolve(10 * GIB, 8 * GIB, true), 8 * GIB);

        let free_65: BudgetSpec = "free:65%".parse().unwrap();
        assert_eq!(free_65.resolve(64 * GIB, 20 * GIB, true), 13 * GIB);

        let leave: BudgetSpec = "-1536MiB".parse().unwrap();
        assert_eq!(leave, BudgetSpec::LeaveMargin(1536 * MIB));
        assert_eq!(leave.resolve(16 * GIB, 4 * GIB, true), 2560 * MIB);
        assert_eq!(leave.resolve(16 * GIB, 4 * GIB, false), 2560 * MIB);
        assert_eq!(leave.resolve(16 * GIB, 1536 * MIB, true), 0);
        assert_eq!(leave.resolve(16 * GIB, 1024 * MIB, true), 0);
    }

    #[test]
    fn loads_and_validates_examples_cluster_toml() {
        let example_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("examples")
            .join("cluster.toml");
        let raw = ClusterConfig::load_path(&example_path).expect("load examples/cluster.toml");
        let norm = raw.validate().expect("validate examples/cluster.toml");

        assert_eq!(norm.host_island, "rtx_box");
        assert_eq!(norm.leader_island, "rtx_box");
        assert_eq!(norm.leader_compute_id, "gpu1");
        assert_eq!(norm.wire_quant, WireQuant::Q8_0);
        assert_eq!(norm.default_model.as_deref(), Some("qwen38"));
        assert!(norm.models.contains_key("qwen38"));
        assert_eq!(norm.local.engine, "auto");
        assert_eq!(norm.islands.len(), 2);
        assert_eq!(norm.islands["edge_minipc"].tier, 2);
        assert_eq!(
            norm.islands["edge_minipc"].engine.as_deref(),
            Some("accord-engine-llamacpp")
        );
        assert!(norm.islands["rtx_box"].units["nvme_c"].use_unit);
        assert_eq!(norm.islands["edge_minipc"].units["sys_ram"].by, ByBinding::Cpu);
        assert_eq!(
            norm.islands["rtx_box"].units["gpu1_vram"].budget,
            Some(BudgetSpec::LeaveMargin(1728 * MIB))
        );

        let reachable: BTreeSet<String> = ["rtx_box", "edge_minipc"]
            .into_iter()
            .map(str::to_string)
            .collect();
        validate_cluster_readiness(&norm, &reachable, &norm.protected_model_dirs()).unwrap();
    }

    #[test]
    fn toml_and_json_share_identical_scalar_decoding_rules() {
        let toml_doc = r#"
        [cluster]
        host = "box_a"
        leader = "box_a.gpu1"
        wire_quant = "Bf16"
        default_model = "demo"

        [local]
        engine = "accord-engine-example"
        backend = "cuda"

        [local.tune]
        max_chunk = 512

        [models.demo]
        path = "/models/demo.gguf"
        draft = "/models/draft.gguf"

        [islands.box_a]
        address = "192.0.2.11:30550"
        weight = "60%"
        [islands.box_a.units]
        gpu1_vram = { use = true, budget = -1610612736, spill = 0 }
        sys_ram = { use = true, budget = 1073741824, by = "gpu1" }
        "#;
        let json_doc = r#"{
            "cluster": { "host": "box_a", "leader": "box_a.gpu1", "wire_quant": "Bf16", "default_model": "demo" },
            "local": { "engine": "accord-engine-example", "backend": "cuda", "tune": { "max_chunk": "512" } },
            "models": { "demo": { "path": "/models/demo.gguf", "draft": "/models/draft.gguf" } },
            "islands": {
                "box_a": {
                    "address": "192.0.2.11:30550",
                    "weight": 0.6,
                    "units": {
                        "gpu1_vram": { "use": true, "budget": -1610612736, "spill": 0 },
                        "sys_ram": { "use": true, "budget": 1073741824, "by": "gpu1" }
                    }
                }
            }
        }"#;
        let from_toml = ClusterConfig::parse_accord_toml(toml_doc)
            .unwrap()
            .validate()
            .unwrap();
        let from_json = ClusterConfig::from_json_str(json_doc)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(from_toml, from_json);
        assert_eq!(from_toml.wire_quant, WireQuant::Bf16);
        for raw in ["f16", "F16", "fp16", "FP16"] {
            let q: WireQuant = raw.parse().unwrap();
            assert_eq!(q, WireQuant::F16);
            assert_eq!(q.to_string(), "f16");
            assert_eq!(serde_json::to_string(&q).unwrap(), "\"f16\"");
            assert_eq!(serde_json::from_str::<WireQuant>(&format!("\"{raw}\"")).unwrap(), WireQuant::F16);
        }
        for raw in ["q8_0", "Q8_0", "q8", "Q8"] {
            let q: WireQuant = raw.parse().unwrap();
            assert_eq!(q, WireQuant::Q8_0);
            assert_eq!(q.to_string(), "q8_0");
            assert_eq!(serde_json::to_string(&q).unwrap(), "\"q8_0\"");
            assert_eq!(serde_json::from_str::<WireQuant>(&format!("\"{raw}\"")).unwrap(), WireQuant::Q8_0);
        }
        for raw in ["f32", "F32", "fp32", "FP32"] {
            let q: WireQuant = raw.parse().unwrap();
            assert_eq!(q, WireQuant::F32);
            assert_eq!(q.to_string(), "f32");
            assert_eq!(serde_json::to_string(&q).unwrap(), "\"f32\"");
            assert_eq!(serde_json::from_str::<WireQuant>(&format!("\"{raw}\"")).unwrap(), WireQuant::F32);
        }
        assert_eq!(from_toml.local.tune["max_chunk"], "512");
        assert_eq!(
            from_toml.islands["box_a"].units["gpu1_vram"].budget,
            Some(BudgetSpec::LeaveMargin(1536 * MIB))
        );

        let bad_spill_toml = toml_doc.replace("spill = 0", "spill = 1");
        let bad_spill_json = json_doc.replace("\"spill\": 0", "\"spill\": 1");
        let e1 = ClusterConfig::parse_accord_toml(&bad_spill_toml)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        let e2 = ClusterConfig::from_json_str(&bad_spill_json)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(e1.contains("spill"), "got: {e1}");
        assert!(e2.contains("spill"), "got: {e2}");
    }

    #[test]
    fn rejects_legacy_duplicates_unknowns_nesting_and_disabled_or_duplicate_compute() {
        // Legacy [nodes] in TOML and `nodes` in JSON emit migration diagnostics.
        let err_toml = ClusterConfig::parse_accord_toml("[nodes.pc]\nrole = \"master\"\n")
            .unwrap_err()
            .to_string();
        assert!(err_toml.contains("legacy [nodes]"), "got: {err_toml}");

        let err_json = ClusterConfig::from_json_str(r#"{"nodes": {"pc": {}}}"#)
            .unwrap_err()
            .to_string();
        assert!(err_json.contains("legacy `nodes`"), "got: {err_json}");

        // Duplicate TOML section rejected with section name.
        let dup_sec = "[cluster]\nhost = \"a\"\n[cluster]\nleader = \"a.gpu1\"\n";
        let e_sec = ClusterConfig::parse_accord_toml(dup_sec)
            .unwrap_err()
            .to_string();
        assert!(e_sec.contains("duplicate section [cluster]"), "got: {e_sec}");

        // Duplicate key in TOML, inline table, and JSON.
        let e_dup_k = ClusterConfig::parse_accord_toml("[cluster]\nhost = \"a\"\nhost = \"b\"\n")
            .unwrap_err()
            .to_string();
        assert!(e_dup_k.contains("duplicate key \"host\""), "got: {e_dup_k}");

        let dup_inline = "[cluster]\nhost=\"a\"\nleader=\"a.gpu1\"\n[islands.a]\naddress=\"192.0.2.1:30550\"\n[islands.a.units]\ngpu1_vram={use=true,budget=\"8GiB\",budget=\"4GiB\"}\n";
        let e_inl = format!("{:#}", ClusterConfig::parse_accord_toml(dup_inline).unwrap_err());
        assert!(e_inl.contains("duplicate key \"budget\""), "got: {e_inl}");

        let dup_json = r#"{"cluster": {"host": "a", "host": "b", "leader": "a.gpu1"}, "islands": {}}"#;
        let e_dj = format!("{:#}", ClusterConfig::from_json_str(dup_json).unwrap_err());
        assert!(e_dj.contains("duplicate JSON key \"host\""), "got: {e_dj}");

        // Nested unknown field in JSON & TOML both name the offending field.
        let nested_unknown_json = r#"{
            "cluster": { "host": "a", "leader": "a.gpu1" },
            "islands": { "a": { "address": "192.0.2.1:30550", "units": { "gpu1_vram": { "use": true, "budget": "8GiB", "bogus_field": 1 } } } }
        }"#;
        let e_unk = format!("{:#}", ClusterConfig::from_json_str(nested_unknown_json).unwrap_err());
        assert!(e_unk.contains("bogus_field"), "got: {e_unk}");
        let nested_unknown_toml = "[cluster]\nhost=\"a\"\nleader=\"a.gpu1\"\n[islands.a]\naddress=\"192.0.2.1:30550\"\n[islands.a.units]\ngpu1_vram={use=true,budget=\"8GiB\",bogus_field=1}\n";
        let e_unk_t = format!("{:#}", ClusterConfig::parse_accord_toml(nested_unknown_toml).unwrap_err());
        assert!(e_unk_t.contains("bogus_field"), "got: {e_unk_t}");

        // Deeply nested malformed TOML hits nesting depth bound without stack overflow.
        let deep = format!(
            "[groups.g]\nislands = {}{}\n",
            "[".repeat(64),
            "]".repeat(64)
        );
        let e_depth = format!("{:#}", ClusterConfig::parse_accord_toml(&deep).unwrap_err());
        assert!(e_depth.contains("nesting depth"), "got: {e_depth}");

        // Disabled Leader MUST fail EVEN WHEN an enabled `sys_ram` has `by = "gpu1"`!
        let disabled_leader_with_ram = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.1:30550"
        [islands.a.units]
        gpu1_vram = { use = false, budget = "8GiB" }
        gpu2_vram = { use = true, budget = "8GiB" }
        sys_ram   = { use = true, budget = "16GiB", by = "gpu1" }
        "#;
        let e_dis = ClusterConfig::parse_accord_toml(disabled_leader_with_ram)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(e_dis.contains("disabled"), "got: {e_dis}");

        // Duplicate logical compute ID (`gpu1` and `gpu1_vram`) MUST be rejected!
        let dup_compute = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.1:30550"
        [islands.a.units]
        gpu1      = { use = true, budget = "8GiB" }
        gpu1_vram = { use = true, budget = "8GiB" }
        "#;
        let e_dc = ClusterConfig::parse_accord_toml(dup_compute)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(e_dc.contains("duplicate logical compute id"), "got: {e_dc}");
    }

    #[test]
    fn rejects_posix_root_dotdot_unc_and_bidirectional_dir_overlaps() {
        let cases = [
            ("/models/a.gguf", "/../models/cache"),
            ("/mnt/cache/models/a.gguf", "/mnt/cache"),
            (r"\\SERVER\Share\Models\a.gguf", r"\\server\share\models\cache"),
            (r"C:\accord\models\a.gguf", "c:/accord/models/"),
        ];
        for (mpath, cdir) in cases {
            let doc = format!(
                r#"
                [cluster]
                host = "a"
                leader = "a.gpu1"
                [models.m0]
                path = '{}'
                [islands.a]
                address = "192.0.2.1:30550"
                [islands.a.units]
                gpu1_vram = {{ use = true, budget = "8GiB" }}
                c0 = {{ use = true, cache_dir = '{}', max = "20GiB", by = "gpu1" }}
                "#,
                mpath, cdir
            );
            let err = ClusterConfig::parse_accord_toml(&doc)
                .unwrap()
                .validate()
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("overlaps") || err.contains("aliases"),
                "expected overlap/alias rejection for ({mpath}, {cdir}), got: {err}"
            );
        }

        // Legacy `model_dir` unit key is explicitly rejected with migration guidance.
        let legacy_mdir = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.1:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        v0 = { use = true, model_dir = "/models", by = "none" }
        "#;
        let err_mdir = format!("{:#}", ClusterConfig::parse_accord_toml(legacy_mdir).unwrap_err());
        assert!(err_mdir.contains("model_dir"), "got: {err_mdir}");

        // Drive-relative Windows path `C:cache` is explicitly rejected.
        assert!(normalize_path_key(Path::new("C:cache")).is_err());

        // Uncreated child under an existing directory still resolves via longest existing ancestor.
        let base = std::env::temp_dir().join(format!("accord_cfg_anc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        let uncreated_child = base.join("new_cache_not_yet_created");
        let doc_anc = format!(
            "[cluster]\nhost=\"a\"\nleader=\"a.gpu1\"\n[models.m0]\npath='{}'\n[islands.a]\naddress=\"192.0.2.1:30550\"\n\
             [islands.a.units]\ngpu1_vram={{use=true,budget=\"8GiB\"}}\n\
             c0={{use=true,cache_dir='{}',max=\"10GiB\",by=\"gpu1\"}}\n",
            base.join("m.gguf").display(),
            uncreated_child.display()
        );
        assert!(ClusterConfig::parse_accord_toml(&doc_anc).unwrap().validate().is_err());
        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn validates_cluster_readiness_and_local_toml() {
        let doc = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.1:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        c0 = { use = true, cache_dir = "/var/cache/accord", max = "20GiB", by = "gpu1" }
        [islands.b]
        address = "192.0.2.2:30550"
        [islands.b.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(doc)
            .unwrap()
            .validate()
            .unwrap();
        let all: BTreeSet<String> = ["a", "b"].into_iter().map(str::to_string).collect();
        let only_a: BTreeSet<String> = ["a"].into_iter().map(str::to_string).collect();

        assert!(validate_cluster_readiness(&norm, &only_a, &[]).is_err());
        assert!(validate_cluster_readiness(&norm, &all, &[PathBuf::from("/models")]).is_ok());
        assert!(
            validate_cluster_readiness(&norm, &all, &[PathBuf::from("/var/cache/accord")]).is_err()
        );

        let local_doc = r#"
        [local]
        engine = "accord-engine-cpu"
        backend = "cpu"
        default_model = "qwen38"

        [local.tune]
        max_chunk = 256
        vram_margin_mb = 1536

        [models.qwen38]
        path = "/models/qwen38.gguf"
        draft = "/models/dflash2.gguf"
        "#;
        let local = LocalConfig::parse_toml(local_doc).unwrap();
        local.validate().unwrap();
        assert_eq!(local.local.engine, "accord-engine-cpu");
        assert_eq!(local.local.tune["max_chunk"], "256");
        assert_eq!(local.default_model.as_deref(), Some("qwen38"));
        assert_eq!(local.models["qwen38"].path, PathBuf::from("/models/qwen38.gguf"));
    }

    #[test]
    fn handles_escaped_strings_and_comments_inside_strings() {
        let doc = r#"
        [cluster]
        host = "box_a" # inline comment
        leader = "box_a.gpu1"
        wire_quant = "f32"

        [models.escaped]
        path = "C:\\models\\dir#1\\\"quoted\"\\m.gguf"

        [islands.box_a]
        address = "192.0.2.99:30550"
        [islands.box_a.units]
        gpu1_vram = { use = true, budget = "10GiB" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(doc)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(
            norm.models["escaped"].path,
            PathBuf::from(r#"C:\models\dir#1\"quoted"\m.gguf"#)
        );
    }

    #[test]
    fn rejects_max_on_non_cache_units_while_allowing_on_cache_storage() {
        let vram_with_max = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.1:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "8GiB", max = "10GiB" }
        "#;
        let err_vram = ClusterConfig::parse_accord_toml(vram_with_max)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err_vram.contains("`max` is only valid on cache storage units"), "got: {err_vram}");

        let ram_with_max = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.1:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        sys_ram = { use = true, budget = "16GiB", max = "24GiB", by = "gpu1" }
        "#;
        let err_ram = ClusterConfig::parse_accord_toml(ram_with_max)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err_ram.contains("`max` is only valid on cache storage units"), "got: {err_ram}");

        let cache_with_max = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.1:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        nvme_0 = { use = true, cache_dir = "/var/cache/accord", max = "50GiB", by = "gpu1" }
        "#;
        assert!(ClusterConfig::parse_accord_toml(cache_with_max).unwrap().validate().is_ok());
    }

    #[test]
    fn island_engine_selector_validates_safe_names_and_rejects_traversal() {
        let ok_toml = r#"
        [cluster]
        host = "gpu_box"
        leader = "gpu_box.gpu1"
        [islands.gpu_box]
        address = "192.0.2.10:30550"
        engine = "accord-engine-example"
        [islands.gpu_box.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        [islands.cpu_box]
        address = "192.0.2.11:30550"
        engine = "accord-engine-cpu"
        [islands.cpu_box.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(ok_toml)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(
            norm.islands["gpu_box"].engine.as_deref(),
            Some("accord-engine-example")
        );
        assert_eq!(
            norm.islands["cpu_box"].engine.as_deref(),
            Some("accord-engine-cpu")
        );

        let bad_toml = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.10:30550"
        engine = "../evil-bin"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        "#;
        let err = ClusterConfig::parse_accord_toml(bad_toml)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err.contains("invalid engine plugin name"), "got: {err}");

        // Allowlist strictly requires `accord-engine-*` prefix (rejects arbitrary PATH binaries).
        assert!(is_valid_engine_name("accord-engine-example"));
        assert!(is_valid_engine_name("accord-engine-cpu.exe"));
        for bad in [
            "cmd",
            "sh",
            "python",
            "calc.exe",
            "accord-engine-",
            "accord-engine-.exe",
            "../accord-engine-example",
        ] {
            assert!(
                !is_valid_engine_name(bad),
                "arbitrary or malformed engine name {bad:?} must be rejected"
            );
        }
    }

    #[test]
    fn parses_island_tune_and_rejects_removed_tuning_and_engine_opts() {
        let doc = r#"
        [cluster]
        host = "gpu_box"
        leader = "gpu_box.gpu1"

        [local]
        engine = "auto"

        [local.tune]
        max_chunk = 512

        [islands.gpu_box]
        address = "192.0.2.10:30550"
        [islands.gpu_box.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        [islands.gpu_box.tune]
        max_chunk = 1024
        vram_margin_mb = 1536

        [islands.edge_box]
        address = "192.0.2.11:30550"
        [islands.edge_box.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }
        [islands.edge_box.tune]
        max_chunk = 256
        "#;
        let norm = ClusterConfig::parse_accord_toml(doc)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(norm.islands["gpu_box"].tune["max_chunk"], "1024");
        assert_eq!(norm.islands["gpu_box"].tune["vram_margin_mb"], "1536");
        assert_eq!(norm.islands["edge_box"].tune["max_chunk"], "256");

        // Removed [local].tuning and *engine_opts keys/sections fail closed in TOML & JSON.
        let removed_toml_cases = [
            "[cluster]\nhost=\"a\"\nleader=\"a.gpu1\"\n[local]\ntuning=\"auto\"\n[islands.a]\naddress=\"192.0.2.1:30550\"\n[islands.a.units]\ngpu1_vram={use=true,budget=\"8GiB\"}\n",
            "[cluster]\nhost=\"a\"\nleader=\"a.gpu1\"\n[local.engine_opts]\nkv=\"q8_0\"\n[islands.a]\naddress=\"192.0.2.1:30550\"\n[islands.a.units]\ngpu1_vram={use=true,budget=\"8GiB\"}\n",
            "[cluster]\nhost=\"a\"\nleader=\"a.gpu1\"\n[engine_opts]\nkv=\"q8_0\"\n[islands.a]\naddress=\"192.0.2.1:30550\"\n[islands.a.units]\ngpu1_vram={use=true,budget=\"8GiB\"}\n",
            "[cluster]\nhost=\"a\"\nleader=\"a.gpu1\"\n[islands.a]\naddress=\"192.0.2.1:30550\"\n[islands.a.units]\ngpu1_vram={use=true,budget=\"8GiB\"}\n[islands.a.engine_opts]\nkv=\"q8_0\"\n",
        ];
        for doc in removed_toml_cases {
            assert!(
                ClusterConfig::parse_accord_toml(doc).is_err(),
                "removed key/section must be rejected by cluster TOML parser:\n{doc}"
            );
        }
        for local_doc in [
            "[local]\ntuning = \"auto\"\n",
            "[local.engine_opts]\nkv = \"q8_0\"\n",
            "[engine_opts]\nkv = \"q8_0\"\n",
        ] {
            assert!(
                LocalConfig::parse_toml(local_doc).is_err(),
                "removed key/section must be rejected by local.toml parser:\n{local_doc}"
            );
        }
        let removed_json_cases = [
            r#"{"cluster":{"host":"a","leader":"a.gpu1"},"local":{"tuning":"auto"},"islands":{"a":{"address":"192.0.2.1:30550","units":{"gpu1_vram":{"use":true,"budget":"8GiB"}}}}}"#,
            r#"{"cluster":{"host":"a","leader":"a.gpu1"},"local":{"engine_opts":{"kv":"q8_0"}},"islands":{"a":{"address":"192.0.2.1:30550","units":{"gpu1_vram":{"use":true,"budget":"8GiB"}}}}}"#,
            r#"{"cluster":{"host":"a","leader":"a.gpu1"},"engine_opts":{"kv":"q8_0"},"islands":{"a":{"address":"192.0.2.1:30550","units":{"gpu1_vram":{"use":true,"budget":"8GiB"}}}}}"#,
            r#"{"cluster":{"host":"a","leader":"a.gpu1"},"islands":{"a":{"address":"192.0.2.1:30550","units":{"gpu1_vram":{"use":true,"budget":"8GiB"}},"engine_opts":{"kv":"q8_0"}}}}"#,
        ];
        for doc in removed_json_cases {
            assert!(
                ClusterConfig::from_json_str(doc).is_err(),
                "removed key/section must be rejected by JSON parser:\n{doc}"
            );
        }
    }

    #[test]
    fn parses_and_validates_local_and_island_engine_args() {
        let doc = r#"
        [cluster]
        host = "gpu_box"
        leader = "gpu_box.gpu1"
        [local]
        engine_args = ["--common-flag", "1"]
        [islands.gpu_box]
        address = "192.0.2.10:30550"
        engine_args = ["--adapt-every", "64", "--dflash-block", "8"]
        [islands.gpu_box.units]
        gpu1_vram = { use = true, budget = "-1728MiB" }
        "#;
        let norm = ClusterConfig::parse_accord_toml(doc)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(norm.local.engine_args, vec!["--common-flag", "1"]);
        assert_eq!(
            norm.islands["gpu_box"].engine_args,
            vec!["--adapt-every", "64", "--dflash-block", "8"]
        );

        let local_doc = r#"
        [local]
        engine = "auto"
        engine_args = ["--verbose"]
        "#;
        let local = LocalConfig::parse_toml(local_doc).unwrap();
        local.validate().unwrap();
        assert_eq!(local.local.engine_args, vec!["--verbose"]);
        assert!(local.local.accept_remote_engine_args);
        assert!(local.local.allowed_model_dirs.is_empty());

        let guarded_doc = r#"
        [local]
        accept_remote_engine_args = false
        allowed_model_dirs = ["/models", "/srv/gguf"]
        "#;
        let guarded = LocalConfig::parse_toml(guarded_doc).unwrap();
        guarded.validate().unwrap();
        assert!(!guarded.local.accept_remote_engine_args);
        assert_eq!(guarded.local.allowed_model_dirs, vec!["/models", "/srv/gguf"]);

        let bad_dir_doc = r#"
        [local]
        allowed_model_dirs = [""]
        "#;
        assert!(LocalConfig::parse_toml(bad_dir_doc).unwrap().validate().is_err());

        assert!(validate_engine_args("test", &["".to_string()]).is_err());
        assert!(validate_engine_args("test", &["bad\narg".to_string()]).is_err());
    }

    #[test]
    fn active_group_and_empty_host_only_group_validate_across_toml_and_json() {
        let toml_doc = r#"
        [cluster]
        host = "box_a"
        leader = "box_a.gpu1"
        active_group = "duo"

        [islands.box_a]
        address = "192.0.2.10:30550"
        [islands.box_a.units]
        gpu1_vram = { use = true, budget = "12GiB" }

        [islands.worker_1]
        address = "192.0.2.11:30550"
        [islands.worker_1.units]
        sys_ram = { use = true, budget = "16GiB", by = "cpu" }

        [groups.duo]
        islands = ["worker_1"]

        [groups.solo]
        islands = []
        "#;
        let json_doc = r#"{
            "cluster": { "host": "box_a", "leader": "box_a.gpu1", "active_group": "duo" },
            "islands": {
                "box_a": {
                    "address": "192.0.2.10:30550",
                    "units": { "gpu1_vram": { "use": true, "budget": "12GiB" } }
                },
                "worker_1": {
                    "address": "192.0.2.11:30550",
                    "units": { "sys_ram": { "use": true, "budget": "16GiB", "by": "cpu" } }
                }
            },
            "groups": {
                "duo": { "islands": ["worker_1"] },
                "solo": { "islands": [] }
            }
        }"#;

        let from_toml = ClusterConfig::parse_accord_toml(toml_doc)
            .unwrap()
            .validate()
            .unwrap();
        let from_json = ClusterConfig::from_json_str(json_doc)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(from_toml, from_json);
        assert_eq!(from_toml.active_group.as_deref(), Some("duo"));
        assert!(from_toml.groups["solo"].islands.is_empty());

        // Host-only empty group can be set as active_group.
        let solo_doc = toml_doc.replace("active_group = \"duo\"", "active_group = \"solo\"");
        let solo_norm = ClusterConfig::parse_accord_toml(&solo_doc)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(solo_norm.active_group.as_deref(), Some("solo"));

        // "all" (case-insensitive) and blank active_group normalize to None.
        for reset_val in ["all", "ALL", "  All ", ""] {
            let doc = toml_doc.replace(
                "active_group = \"duo\"",
                &format!("active_group = \"{reset_val}\""),
            );
            let norm = ClusterConfig::parse_accord_toml(&doc)
                .unwrap()
                .validate()
                .unwrap();
            assert_eq!(norm.active_group, None, "active_group={reset_val:?}");
        }

        // Unknown active_group is rejected.
        let bad_unknown = toml_doc.replace("active_group = \"duo\"", "active_group = \"ghost\"");
        let err_unknown = ClusterConfig::parse_accord_toml(&bad_unknown)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(
            err_unknown.contains("ghost") && err_unknown.contains("undefined group"),
            "got: {err_unknown}"
        );

        // Invalid active_group identifier is rejected.
        let bad_ident = toml_doc.replace("active_group = \"duo\"", "active_group = \"bad name!\"");
        let err_ident = ClusterConfig::parse_accord_toml(&bad_ident)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err_ident.contains("valid group identifier"), "got: {err_ident}");
    }

    #[test]
    fn unit_engine_parses_validates_looks_up_and_rejects_invalid_targets() {
        let toml_doc = r#"
        [cluster]
        host = "dual_gpu"
        leader = "dual_gpu.gpu1"

        [islands.dual_gpu]
        address = "192.0.2.20:30550"
        engine = "accord-engine-example"
        [islands.dual_gpu.units]
        gpu1_vram = { use = true, budget = "-1728MiB", engine = "accord-engine-example" }
        gpu2_vram = { use = true, budget = "10GiB", engine = " accord-engine-strata " }
        sys_ram   = { use = true, budget = "-16GiB", spill = "0", by = "gpu1" }
        nvme_0    = { use = true, cache_dir = "/var/cache/accord", max = "40GiB", by = "auto" }

        [islands.cpu_box]
        address = "192.0.2.21:30550"
        [islands.cpu_box.units]
        sys_ram = { use = true, budget = "20GiB", by = "cpu", engine = "accord-engine-cpu" }
        "#;
        let json_doc = r#"{
            "cluster": { "host": "dual_gpu", "leader": "dual_gpu.gpu1" },
            "islands": {
                "dual_gpu": {
                    "address": "192.0.2.20:30550",
                    "engine": "accord-engine-example",
                    "units": {
                        "gpu1_vram": { "use": true, "budget": "-1728MiB", "engine": "accord-engine-example" },
                        "gpu2_vram": { "use": true, "budget": "10GiB", "engine": " accord-engine-strata " },
                        "sys_ram": { "use": true, "budget": "-16GiB", "spill": "0", "by": "gpu1" },
                        "nvme_0": { "use": true, "cache_dir": "/var/cache/accord", "max": "40GiB", "by": "auto" }
                    }
                },
                "cpu_box": {
                    "address": "192.0.2.21:30550",
                    "units": {
                        "sys_ram": { "use": true, "budget": "20GiB", "by": "cpu", "engine": "accord-engine-cpu" }
                    }
                }
            }
        }"#;

        let from_toml = ClusterConfig::parse_accord_toml(toml_doc)
            .unwrap()
            .validate()
            .unwrap();
        let from_json = ClusterConfig::from_json_str(json_doc)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(from_toml, from_json);

        let dual = &from_toml.islands["dual_gpu"];
        assert_eq!(dual.units["gpu1_vram"].engine.as_deref(), Some("accord-engine-example"));
        assert_eq!(dual.units["gpu2_vram"].engine.as_deref(), Some("accord-engine-strata"));
        assert_eq!(dual.units["sys_ram"].engine, None);
        assert_eq!(dual.unit_engine_for_compute("gpu1"), Some("accord-engine-example"));
        assert_eq!(dual.unit_engine_for_compute("gpu2"), Some("accord-engine-strata"));
        assert_eq!(dual.unit_engine_for_compute("gpu3"), None);

        let cpu_box = &from_toml.islands["cpu_box"];
        assert_eq!(cpu_box.unit_engine_for_compute("cpu"), Some("accord-engine-cpu"));
        assert_eq!(cpu_box.unit_engine_for_compute("igpu"), None);

        // Reject invalid engine name / path traversal on a compute unit.
        let bad_name = toml_doc.replace("accord-engine-strata", "../evil-bin");
        let err_name = ClusterConfig::parse_accord_toml(&bad_name)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err_name.contains("invalid engine plugin name"), "got: {err_name}");

        // Reject arbitrary non-plugin binary name on a compute unit.
        let bad_cmd = toml_doc.replace("accord-engine-strata", "cmd.exe");
        let err_cmd = ClusterConfig::parse_accord_toml(&bad_cmd)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err_cmd.contains("invalid engine plugin name"), "got: {err_cmd}");

        // Reject `engine` on a CacheStorage unit.
        let on_cache = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.10:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        nvme_0    = { use = true, cache_dir = "/var/cache/accord", engine = "accord-engine-example" }
        "#;
        let err_cache = ClusterConfig::parse_accord_toml(on_cache)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(
            err_cache.contains("cache storage") || err_cache.contains("enabled compute units"),
            "got: {err_cache}"
        );

        // Reject `engine` on a Disabled unit (`use = false`).
        let on_disabled = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.10:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        gpu2_vram = { use = false, budget = "8GiB", engine = "accord-engine-strata" }
        "#;
        let err_dis = ClusterConfig::parse_accord_toml(on_disabled)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(
            err_dis.contains("disabled") || err_dis.contains("enabled compute units"),
            "got: {err_dis}"
        );
    }

    #[test]
    fn unit_and_island_backend_parse_validate_and_reject_invalid_targets() {
        let toml_doc = r#"
        [cluster]
        host = "dual_gpu"
        leader = "dual_gpu.gpu1"

        [islands.dual_gpu]
        address = "192.0.2.20:30550"
        engine = "accord-engine-example"
        backend = "cuda"

        [islands.dual_gpu.units]
        gpu1_vram = { use = true, budget = "14GiB", backend = "cuda13" }
        gpu2_vram = { use = true, budget = "10GiB", backend = "vulkan" }
        sys_ram   = { use = true, budget = "24GiB", by = "gpu1" }

        [islands.cpu_box]
        address = "192.0.2.21:30550"
        backend = "cpu"

        [islands.cpu_box.units]
        sys_ram = { use = true, budget = "20GiB", by = "cpu", backend = "cpu" }
        "#;

        let json_doc = r#"{
            "cluster": { "host": "dual_gpu", "leader": "dual_gpu.gpu1" },
            "islands": {
                "dual_gpu": {
                    "address": "192.0.2.20:30550",
                    "engine": "accord-engine-example",
                    "backend": "cuda",
                    "units": {
                        "gpu1_vram": { "use": true, "budget": "14GiB", "backend": "cuda13" },
                        "gpu2_vram": { "use": true, "budget": "10GiB", "backend": "vulkan" },
                        "sys_ram":   { "use": true, "budget": "24GiB", "by": "gpu1" }
                    }
                },
                "cpu_box": {
                    "address": "192.0.2.21:30550",
                    "backend": "cpu",
                    "units": {
                        "sys_ram": { "use": true, "budget": "20GiB", "by": "cpu", "backend": "cpu" }
                    }
                }
            }
        }"#;

        let from_toml = ClusterConfig::parse_accord_toml(toml_doc)
            .unwrap()
            .validate()
            .unwrap();
        let from_json = ClusterConfig::from_json_str(json_doc)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(from_toml, from_json);

        let dual = &from_toml.islands["dual_gpu"];
        assert_eq!(dual.backend.as_deref(), Some("cuda"));
        assert_eq!(dual.unit_backend_for_compute("gpu1"), Some("cuda13"));
        assert_eq!(dual.unit_backend_for_compute("gpu2"), Some("vulkan"));
        assert_eq!(dual.unit_backend_for_compute("gpu3"), None);
        assert_eq!(
            from_toml.islands["cpu_box"].unit_backend_for_compute("cpu"),
            Some("cpu")
        );

        let bad_unit = toml_doc.replace("cuda13", "../cuda");
        assert!(
            ClusterConfig::parse_accord_toml(&bad_unit)
                .unwrap()
                .validate()
                .unwrap_err()
                .to_string()
                .contains("invalid backend name")
        );

        let bad_island = toml_doc.replace("backend = \"cpu\"\n", "backend = \"bad backend\"\n");
        assert!(
            ClusterConfig::parse_accord_toml(&bad_island)
                .unwrap()
                .validate()
                .unwrap_err()
                .to_string()
                .contains("invalid backend name")
        );

        let on_cache = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.10:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        nvme_0    = { use = true, cache_dir = "/var/cache/accord", backend = "cuda" }
        "#;
        assert!(
            ClusterConfig::parse_accord_toml(on_cache)
                .unwrap()
                .validate()
                .unwrap_err()
                .to_string()
                .contains("enabled compute units")
        );

        let on_disabled = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [islands.a]
        address = "192.0.2.10:30550"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        gpu2_vram = { use = false, budget = "8GiB", backend = "vulkan" }
        "#;
        assert!(
            ClusterConfig::parse_accord_toml(on_disabled)
                .unwrap()
                .validate()
                .unwrap_err()
                .to_string()
                .contains("enabled compute units")
        );
    }

    #[test]
    fn parses_and_validates_local_stage_port_across_toml_and_json() {
        let local_ok = LocalConfig::parse_toml("[local]\nstage_port = 30561\n").unwrap();
        local_ok.validate().unwrap();
        assert_eq!(local_ok.local.stage_port, Some(30561));

        assert!(LocalConfig::parse_toml("[local]\nstage_port = 0\n").is_err());
        assert!(LocalConfig::parse_toml("[local]\nstage_port = 70000\n").is_err());

        let mut bad_sec = LocalSection::default();
        bad_sec.stage_port = Some(0);
        assert!(validate_local_section(&bad_sec).is_err());

        let toml_cluster = r#"
        [cluster]
        host = "a"
        leader = "a.gpu1"
        [local]
        stage_port = 30561
        [islands.a]
        address = "127.0.0.1:30560"
        [islands.a.units]
        gpu1_vram = { use = true, budget = "8GiB" }
        "#;
        let json_cluster = r#"{
            "cluster": { "host": "a", "leader": "a.gpu1" },
            "local": { "stage_port": 30561 },
            "islands": {
                "a": {
                    "address": "127.0.0.1:30560",
                    "units": { "gpu1_vram": { "use": true, "budget": "8GiB" } }
                }
            }
        }"#;
        let norm_t = ClusterConfig::parse_accord_toml(toml_cluster)
            .unwrap()
            .validate()
            .unwrap();
        let norm_j = ClusterConfig::from_json_str(json_cluster)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(norm_t.local.stage_port, Some(30561));
        assert_eq!(norm_t, norm_j);

        let bad_json = json_cluster.replace("30561", "0");
        assert!(
            ClusterConfig::from_json_str(&bad_json)
                .unwrap()
                .validate()
                .is_err()
        );
    }

    #[test]
    fn parses_and_validates_island_role_and_local_expert_port() {
        // 1. local.toml expert_port parsing and validation.
        let local_ok = LocalConfig::parse_toml("[local]\nexpert_port = 30562\n").unwrap();
        local_ok.validate().unwrap();
        assert_eq!(local_ok.local.expert_port, Some(30562));
        assert!(LocalConfig::parse_toml("[local]\nexpert_port = 0\n").is_err());
        assert!(LocalConfig::parse_toml("[local]\nexpert_port = 70000\n").is_err());
        let mut bad_sec = LocalSection::default();
        bad_sec.expert_port = Some(0);
        assert!(validate_local_section(&bad_sec).is_err());

        // 2. Island role defaults to Stage and accepts explicit "stage" / "expert" in TOML & JSON.
        let toml_ok = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [local]
        expert_port = 30562
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        [islands.ep_box]
        address = "192.0.2.20:30550"
        role = "expert"
        [islands.ep_box.units]
        sys_ram = { use = true, by = "cpu", budget = "20GiB" }
        "#;
        let json_ok = r#"{
            "cluster": { "host": "pc", "leader": "pc.gpu1" },
            "local": { "expert_port": 30562 },
            "islands": {
                "pc": {
                    "address": "192.0.2.10:30550",
                    "units": { "gpu1_vram": { "use": true, "budget": "12GiB" } }
                },
                "ep_box": {
                    "address": "192.0.2.20:30550",
                    "role": "expert",
                    "units": { "sys_ram": { "use": true, "by": "cpu", "budget": "20GiB" } }
                }
            }
        }"#;
        let norm_t = ClusterConfig::parse_accord_toml(toml_ok)
            .unwrap()
            .validate()
            .unwrap();
        let norm_j = ClusterConfig::from_json_str(json_ok)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(norm_t, norm_j);
        assert_eq!(norm_t.islands["pc"].role, IslandRole::Stage);
        assert_eq!(norm_t.islands["ep_box"].role, IslandRole::Expert);
        assert_eq!(norm_t.local.expert_port, Some(30562));

        // 3. Reject unknown role strings.
        let bad_role = toml_ok.replace(r#"role = "expert""#, r#"role = "router""#);
        assert!(ClusterConfig::parse_accord_toml(&bad_role).is_err());

        // 4. Fail-closed if [cluster].leader references an expert island.
        let bad_leader = r#"
        [cluster]
        host = "pc"
        leader = "ep_box.cpu"
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        [islands.ep_box]
        address = "192.0.2.20:30550"
        role = "expert"
        [islands.ep_box.units]
        sys_ram = { use = true, by = "cpu", budget = "20GiB" }
        "#;
        let err_leader = ClusterConfig::parse_accord_toml(bad_leader)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err_leader.contains("expert"), "err={err_leader}");

        // 5. Fail-closed if [cluster].host has role = "expert".
        let bad_host = r#"
        [cluster]
        host = "pc"
        leader = "worker.gpu1"
        [islands.pc]
        address = "192.0.2.10:30550"
        role = "expert"
        [islands.pc.units]
        sys_ram = { use = true, by = "cpu", budget = "20GiB" }
        [islands.worker]
        address = "192.0.2.20:30550"
        [islands.worker.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        "#;
        let err_host = ClusterConfig::parse_accord_toml(bad_host)
            .unwrap()
            .validate()
            .unwrap_err()
            .to_string();
        assert!(err_host.contains("expert"), "err={err_host}");
    }

    #[test]
    fn parses_and_validates_local_expert_threads_and_cache_fields() {
        // 1. Existing local.toml without new fields stays 100% backward-compatible.
        let legacy = LocalConfig::parse_toml("[local]\nbackend = \"cpu\"\n").unwrap();
        legacy.validate().unwrap();
        assert_eq!(legacy.local.expert_threads, None);
        assert_eq!(legacy.local.expert_cache_dir, None);
        assert_eq!(legacy.local.expert_cache_max_gib, None);

        // 2. Valid local.toml with all three fields (both float and integer max_gib).
        let local_float = LocalConfig::parse_toml(
            "[local]\nexpert_threads = 6\nexpert_cache_dir = \"/var/cache/accord-ep\"\nexpert_cache_max_gib = 12.5\n",
        )
        .unwrap();
        local_float.validate().unwrap();
        assert_eq!(local_float.local.expert_threads, Some(6));
        assert_eq!(
            local_float.local.expert_cache_dir.as_deref(),
            Some("/var/cache/accord-ep")
        );
        assert_eq!(local_float.local.expert_cache_max_gib, Some(12.5));

        let local_int =
            LocalConfig::parse_toml("[local]\nexpert_cache_max_gib = 16\n").unwrap();
        local_int.validate().unwrap();
        assert_eq!(local_int.local.expert_cache_max_gib, Some(16.0));

        // 3. Cluster TOML & JSON parity for the three [local] fields.
        let toml_cluster = r#"
        [cluster]
        host = "pc"
        leader = "pc.gpu1"
        [local]
        expert_threads = 8
        expert_cache_dir = "/var/cache/ep"
        expert_cache_max_gib = 24.5
        [islands.pc]
        address = "192.0.2.10:30550"
        [islands.pc.units]
        gpu1_vram = { use = true, budget = "12GiB" }
        "#;
        let json_cluster = r#"{
            "cluster": { "host": "pc", "leader": "pc.gpu1" },
            "local": {
                "expert_threads": 8,
                "expert_cache_dir": "/var/cache/ep",
                "expert_cache_max_gib": 24.5
            },
            "islands": {
                "pc": {
                    "address": "192.0.2.10:30550",
                    "units": { "gpu1_vram": { "use": true, "budget": "12GiB" } }
                }
            }
        }"#;
        let norm_t = ClusterConfig::parse_accord_toml(toml_cluster)
            .unwrap()
            .validate()
            .unwrap();
        let norm_j = ClusterConfig::from_json_str(json_cluster)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(norm_t, norm_j);
        assert_eq!(norm_t.local.expert_threads, Some(8));
        assert_eq!(
            norm_t.local.expert_cache_dir.as_deref(),
            Some("/var/cache/ep")
        );
        assert_eq!(norm_t.local.expert_cache_max_gib, Some(24.5));

        // 4. Reject invalid expert_threads, expert_cache_dir, and expert_cache_max_gib.
        assert!(LocalConfig::parse_toml("[local]\nexpert_threads = 0\n").is_err());
        assert!(LocalConfig::parse_toml("[local]\nexpert_threads = -4\n").is_err());
        assert!(LocalConfig::parse_toml("[local]\nexpert_cache_max_gib = 0\n").is_err());
        assert!(LocalConfig::parse_toml("[local]\nexpert_cache_max_gib = 0.0\n").is_err());
        assert!(LocalConfig::parse_toml("[local]\nexpert_cache_max_gib = -2.5\n").is_err());

        for bad_dir in ["", "   ", "/tmp/bad\0dir", "/tmp/bad\ndir"] {
            let mut sec = LocalSection::default();
            sec.expert_cache_dir = Some(bad_dir.to_string());
            assert!(
                validate_local_section(&sec).is_err(),
                "invalid expert_cache_dir {bad_dir:?} must fail validation"
            );
        }
        assert!(
            LocalConfig::parse_toml("[local]\nexpert_cache_dir = \"   \"\n")
                .unwrap()
                .validate()
                .is_err()
        );
        assert!(
            LocalConfig::parse_toml("[local]\nexpert_cache_dir = \"/tmp/a\\u0000b\"\n")
                .unwrap()
                .validate()
                .is_err()
        );

        let mut bad_threads = LocalSection::default();
        bad_threads.expert_threads = Some(0);
        assert!(validate_local_section(&bad_threads).is_err());

        for bad_gib in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut sec = LocalSection::default();
            sec.expert_cache_max_gib = Some(bad_gib);
            assert!(
                validate_local_section(&sec).is_err(),
                "invalid expert_cache_max_gib {bad_gib:?} must fail validation"
            );
        }

        let bad_json = json_cluster.replace("24.5", "0.0");
        assert!(
            ClusterConfig::from_json_str(&bad_json)
                .unwrap()
                .validate()
                .is_err()
        );
    }

    #[test]
    fn rejects_duplicate_default_model_invalid_local_backend_and_zero_gateway_token_limits() {
        // 1. Duplicate default_model in both [cluster] and [local] must fail closed.
        let dup_dm = r#"
[cluster]
host = "pc"
leader = "pc.gpu1"
default_model = "a"

[local]
default_model = "b"

[islands.pc]
address = "127.0.0.1:30550"
[islands.pc.units]
gpu1_vram = { use = true, budget = "8GiB" }
"#;
        let err = ClusterConfig::parse_accord_toml(dup_dm).unwrap_err().to_string();
        assert!(err.contains("duplicate default_model"), "got: {err}");

        // Single [local].default_model in local.toml remains valid.
        let loc_ok = LocalConfig::parse_toml("[local]\ndefault_model = \"qwen\"\n").unwrap();
        assert_eq!(loc_ok.default_model.as_deref(), Some("qwen"));
        loc_ok.validate().unwrap();

        // 2. [local].backend validates via is_valid_backend_name.
        for bad_backend in ["", "   ", "cuda;rm", "../bad", "foo bar"] {
            let mut sec = LocalSection::default();
            sec.backend = bad_backend.to_string();
            assert!(
                validate_local_section(&sec).is_err(),
                "invalid [local].backend {bad_backend:?} must fail validation"
            );
        }
        for ok_backend in ["auto", "cuda", "vulkan", "metal", "hip", "opencl", "hexagon", "cpu"] {
            let mut sec = LocalSection::default();
            sec.backend = ok_backend.to_string();
            validate_local_section(&sec).unwrap();
        }

        // 3. [gateway] max_prompt_tokens / max_output_tokens / max_context_tokens == Some(0) fail.
        for field in ["max_prompt_tokens", "max_output_tokens", "max_context_tokens"] {
            let mut gw = GatewaySection::default();
            match field {
                "max_prompt_tokens" => gw.max_prompt_tokens = Some(0),
                "max_output_tokens" => gw.max_output_tokens = Some(0),
                "max_context_tokens" => gw.max_context_tokens = Some(0),
                _ => unreachable!(),
            }
            let err = validate_gateway_section(&gw).unwrap_err().to_string();
            assert!(err.contains(field), "expected {field} error, got: {err}");
        }
    }
}
