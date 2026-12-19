//! Deterministic zero-dependency fuzz/mutation smoke suite for `accord-config`.
//!
//! Exercises `ClusterConfig::parse_accord_toml`, `LocalConfig::parse_toml`,
//! `ClusterConfig::from_json_str`, semantic validation, and budget/range parsers
//! over mutated valid TOML/JSON seeds, deep nesting, duplicate keys, escape edge
//! cases, and random UTF-8/ASCII strings to guarantee zero panics (`< 1s`).

use accord_config::{
    BudgetSpec, ClusterConfig, LocalConfig, parse_byte_quantity, parse_layer_range,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    fn random_text(&mut self, max_chars: usize) -> String {
        const ALPHABET: &[char] = &[
            'a', 'b', '0', '9', '_', '-', '.', ':', '/', '\\', '"', '\'', '[', ']', '{', '}', '=',
            ',', '#', ' ', '\t', '\n', '\r', '\0', '%', '+', 'u', 'n', 'r', 't', 'あ', 'é', '🚀',
        ];
        let len = self.gen_range(max_chars + 1);
        let mut s = String::with_capacity(len * 2);
        for _ in 0..len {
            s.push(ALPHABET[self.gen_range(ALPHABET.len())]);
        }
        s
    }

    fn mutate_text(&mut self, seed: &str) -> String {
        const TOKENS: &[&str] = &[
            "[",
            "]",
            "[[",
            "]]",
            "{",
            "}",
            "\"",
            "'",
            "\\",
            "\\\"",
            "\\u12",
            "\\uD800",
            "=",
            ":",
            ",",
            "#",
            "\n",
            "\0",
            "\u{feff}",
            "host = \"dup\"\n",
            "\"host\": \"dup\",",
            "192.0.2.99:30550",
            "99999999999999999999999999",
            "あいう",
            "🚀",
        ];
        let mut chars: Vec<char> = seed.chars().collect();
        match self.gen_range(7) {
            0 if !chars.is_empty() => {
                // Truncate at a random char boundary.
                let new_len = self.gen_range(chars.len());
                chars.truncate(new_len);
                chars.into_iter().collect()
            }
            1 if !chars.is_empty() => {
                // Insert a syntax/escape/UTF-8 token at a random char boundary.
                let idx = self.gen_range(chars.len() + 1);
                let tok = TOKENS[self.gen_range(TOKENS.len())];
                let mut out: String = chars[..idx].iter().collect();
                out.push_str(tok);
                out.extend(&chars[idx..]);
                out
            }
            2 if chars.len() >= 2 => {
                // Delete a random char slice.
                let start = self.gen_range(chars.len());
                let span = 1 + self.gen_range((chars.len() - start).min(24));
                chars.drain(start..start + span);
                chars.into_iter().collect()
            }
            3 if chars.len() >= 4 => {
                // Duplicate a random slice (exercises duplicate keys/sections).
                let start = self.gen_range(chars.len());
                let span = 1 + self.gen_range((chars.len() - start).min(48));
                let dup: Vec<char> = chars[start..start + span].to_vec();
                let pos = self.gen_range(chars.len() + 1);
                let mut out: String = chars[..pos].iter().collect();
                out.extend(dup);
                out.extend(&chars[pos..]);
                out
            }
            4 => {
                // Flip raw UTF-8 bytes and recover via lossy conversion.
                let mut bytes = seed.as_bytes().to_vec();
                if !bytes.is_empty() {
                    let flips = 1 + self.gen_range(4);
                    for _ in 0..flips {
                        let idx = self.gen_range(bytes.len());
                        bytes[idx] ^= (self.next_u64() as u8).max(1);
                    }
                }
                String::from_utf8_lossy(&bytes).into_owned()
            }
            5 => {
                // Replace 1..=3 chars with random syntax/UTF-8 characters.
                if !chars.is_empty() {
                    let edits = 1 + self.gen_range(3);
                    for _ in 0..edits {
                        let idx = self.gen_range(chars.len());
                        let repl = self.random_text(2);
                        if let Some(ch) = repl.chars().next() {
                            chars[idx] = ch;
                        }
                    }
                }
                chars.into_iter().collect()
            }
            _ => {
                // Prepend BOM or trailing noise.
                let mut out = String::new();
                if self.next_u64() % 2 == 0 {
                    out.push('\u{feff}');
                }
                out.push_str(seed);
                out.push_str(&self.random_text(24));
                out
            }
        }
    }
}

const VALID_CLUSTER_TOML: &str = r#"
[cluster]
host = "box_a"
leader = "box_a.gpu1"
wire_quant = "q8_0"
default_model = "demo"
active_group = "duo"

[local]
engine = "auto"
backend = "cuda"
engine_args = ["--verbose", "1"]

[local.tune]
max_chunk = 512

[gateway]
max_body_bytes = 1048576
max_queue = 16

[models.demo]
path = "/models/demo.gguf"
draft = "/models/draft.gguf"

[islands.box_a]
address = "192.0.2.10:30550"
weight = "60%"
[islands.box_a.units]
gpu1_vram = { use = true, budget = "-1728MiB", spill = 0 }
sys_ram = { use = true, budget = "free:65%", by = "gpu1" }

[islands.box_b]
address = "198.51.100.11:30550"
tier = 2
[islands.box_b.units]
sys_ram = { use = true, budget = "16GiB", by = "cpu" }

[groups.duo]
islands = ["box_b"]
"#;

const VALID_LOCAL_TOML: &str = r#"
[local]
engine = "accord-engine-cpu"
backend = "cpu"
default_model = "demo"
allowed_model_dirs = ["/models"]

[local.tune]
max_chunk = 256

[models.demo]
path = "/models/demo.gguf"
"#;

const VALID_CLUSTER_JSON: &str = r#"{
    "cluster": {
        "host": "box_a",
        "leader": "box_a.gpu1",
        "wire_quant": "Q8_0",
        "default_model": "demo"
    },
    "local": {
        "engine": "auto",
        "backend": "cuda",
        "tune": { "max_chunk": "512" }
    },
    "models": {
        "demo": { "path": "/models/demo.gguf" }
    },
    "islands": {
        "box_a": {
            "address": "192.0.2.10:30550",
            "units": {
                "gpu1_vram": { "use": true, "budget": "-1728MiB", "spill": 0 },
                "sys_ram": { "use": true, "budget": "16GiB", "by": "gpu1" }
            }
        }
    }
}"#;

fn exercise_all_parsers(input: &str) {
    if let Ok(cfg) = ClusterConfig::parse_accord_toml(input) {
        let _ = cfg.validate();
    }
    if let Ok(local) = LocalConfig::parse_toml(input) {
        let _ = local.validate();
    }
    if let Ok(cfg) = ClusterConfig::from_json_str(input) {
        let _ = cfg.validate();
    }
}

#[test]
fn fuzz_smoke_config_adversarial_nesting_duplicates_and_escapes() {
    // Valid seeds must parse and validate cleanly.
    ClusterConfig::parse_accord_toml(VALID_CLUSTER_TOML)
        .expect("valid cluster TOML seed")
        .validate()
        .expect("valid cluster TOML validates");
    LocalConfig::parse_toml(VALID_LOCAL_TOML)
        .expect("valid local TOML seed")
        .validate()
        .expect("valid local TOML validates");
    ClusterConfig::from_json_str(VALID_CLUSTER_JSON)
        .expect("valid cluster JSON seed")
        .validate()
        .expect("valid cluster JSON validates");

    // Deep nesting bombs (TOML arrays, TOML inline tables, JSON arrays, JSON objects).
    let deep_toml_arr = format!("[groups.g]\nislands = {}{}\n", "[".repeat(200), "]".repeat(200));
    assert!(ClusterConfig::parse_accord_toml(&deep_toml_arr).is_err());

    let deep_toml_tbl = format!(
        "[islands.a.units]\ngpu1_vram = {}{}\n",
        "{a=".repeat(120),
        "}".repeat(120)
    );
    assert!(ClusterConfig::parse_accord_toml(&deep_toml_tbl).is_err());

    let deep_json_arr = format!("{{\"a\":{}{}}}", "[".repeat(200), "]".repeat(200));
    assert!(ClusterConfig::from_json_str(&deep_json_arr).is_err());

    let deep_json_obj = format!("{}{}", "{\"a\":".repeat(120), "1".to_string() + &"}".repeat(120));
    assert!(ClusterConfig::from_json_str(&deep_json_obj).is_err());

    // Duplicate keys/sections and escape edge cases.
    let adversarial = [
        "[cluster]\nhost = \"a\"\nhost = \"b\"\n",
        "[cluster]\nhost = \"a\"\n[cluster]\nleader = \"a.gpu1\"\n",
        "[islands.a.units]\ngpu1 = { use = true, use = false }\n",
        "{\"cluster\":{\"host\":\"a\",\"host\":\"b\"},\"islands\":{}}",
        "[models.m]\npath = \"unterminated\\",
        "[models.m]\npath = \"bad\\qescape\"",
        "[models.m]\npath = \"\\u12\"",
        "[models.m]\npath = \"\\uZZZZ\"",
        "[models.m]\npath = \"\\uD800\"",
        "[models.m]\npath = 'unterminated",
        "[models.m]\npath = \"embedded\0nul\"",
        "{\"cluster\":{\"host\":\"\\uD800\"}}",
        "\u{feff}[local]\nengine = \"auto\"\n# 日本語コメント 🚀\n",
        "[local]\nengine = \"日本語\"\n",
        "[[islands]]\naddress = \"192.0.2.1:30550\"\n",
        "[nodes.legacy]\nrole = \"master\"\n",
        "{\"nodes\":{\"legacy\":{}}}",
    ];
    for case in adversarial {
        exercise_all_parsers(case);
    }
}

#[test]
fn fuzz_smoke_config_seed_mutations_and_random_utf8() {
    let mut rng = SplitMix64::new(0xC0FF_EE01_5EED_0001);
    let seeds = [VALID_CLUSTER_TOML, VALID_LOCAL_TOML, VALID_CLUSTER_JSON];

    for i in 0..2_000 {
        let input = match i % 5 {
            0 => rng.random_text(160),
            1..=3 => rng.mutate_text(seeds[i % seeds.len()]),
            _ => {
                let once = rng.mutate_text(seeds[i % seeds.len()]);
                rng.mutate_text(&once)
            }
        };
        exercise_all_parsers(&input);

        let short = rng.random_text(32);
        let _ = short.parse::<BudgetSpec>();
        let _ = parse_byte_quantity(&short);
        let _ = parse_layer_range(&short);
    }
}
