//! Accord TOML section key/value decoder and typed field extractors.
//!
//! Inputs: parsed [`Section`] tag, key name, and [`TomlVal`] value produced by `lexer`.
//! Outputs: mutations applied to [`ClusterConfig`], or schema errors.
//! Invariants: rejects unknown keys, type mismatches, non-positive tiers/weights, and removed
//! `model_dir` unit keys while preserving exact diagnostic messages.

use super::Section;
use super::lexer::TomlVal;
use crate::budget::{BudgetSpec, WeightSpec};
use crate::schema::{
    ByBinding, ClusterConfig, GroupConfig, IslandConfig, IslandRole, ModelEntry, UnitConfig,
    WireQuant, is_valid_ident,
};
use anyhow::{Context, bail, ensure};
use std::collections::BTreeMap;
use std::path::PathBuf;

fn scalar_to_string(val: TomlVal, ctx: &str) -> anyhow::Result<String> {
    match val {
        TomlVal::Str(s) => Ok(s),
        TomlVal::Int(n) => Ok(n.to_string()),
        TomlVal::Bool(b) => Ok(b.to_string()),
        TomlVal::Float(f) => Ok(f.to_string()),
        _ => bail!("{ctx} must be a scalar string, integer, float, or bool"),
    }
}

pub(super) fn apply_section_kv(
    cfg: &mut ClusterConfig,
    section: &Section,
    key: &str,
    val: TomlVal,
) -> anyhow::Result<()> {
    match section {
        Section::Cluster => match key {
            "host" => cfg.cluster.host = expect_str(val, "host")?,
            "leader" => cfg.cluster.leader = expect_str(val, "leader")?,
            "wire_quant" => {
                let s = expect_str(val, "wire_quant")?;
                cfg.cluster.wire_quant = s.parse::<WireQuant>()?;
            }
            "session_cache_ram" => {
                cfg.cluster.session_cache_ram = parse_budget_val(val, "session_cache_ram")?;
            }
            "default_model" => {
                cfg.cluster.default_model = Some(expect_str(val, "default_model")?);
            }
            "active_group" => {
                cfg.cluster.active_group = Some(expect_str(val, "active_group")?);
            }
            other => bail!("unknown [cluster] key {other:?}"),
        },
        Section::Local => match key {
            "engine" => cfg.local.engine = expect_str(val, "engine")?,
            "backend" => cfg.local.backend = expect_str(val, "backend")?,
            "engine_args" => cfg.local.engine_args = expect_str_array(val, "[local].engine_args")?,
            "accept_remote_engine_args" => {
                cfg.local.accept_remote_engine_args =
                    expect_bool(val, "[local].accept_remote_engine_args")?;
            }
            "allowed_model_dirs" => {
                cfg.local.allowed_model_dirs =
                    expect_str_array(val, "[local].allowed_model_dirs")?;
            }
            "stage_port" => {
                let p = expect_int(val, "[local].stage_port")?;
                ensure!(
                    (1..=65535).contains(&p),
                    "[local].stage_port must be in 1..=65535, got {p}"
                );
                cfg.local.stage_port = Some(p as u16);
            }
            "expert_port" => {
                let p = expect_int(val, "[local].expert_port")?;
                ensure!(
                    (1..=65535).contains(&p),
                    "[local].expert_port must be in 1..=65535, got {p}"
                );
                cfg.local.expert_port = Some(p as u16);
            }
            "expert_threads" => {
                let n = expect_int(val, "[local].expert_threads")?;
                ensure!(n > 0, "[local].expert_threads must be > 0, got {n}");
                cfg.local.expert_threads = Some(
                    usize::try_from(n).context("[local].expert_threads out of usize range")?,
                );
            }
            "expert_cache_dir" => {
                cfg.local.expert_cache_dir = Some(expect_str(val, "[local].expert_cache_dir")?);
            }
            "expert_cache_max_gib" => {
                let gib = match val {
                    TomlVal::Int(n) => {
                        ensure!(
                            n > 0,
                            "[local].expert_cache_max_gib must be > 0, got {n}"
                        );
                        n as f64
                    }
                    TomlVal::Float(f) => {
                        ensure!(
                            f.is_finite() && f > 0.0,
                            "[local].expert_cache_max_gib must be finite and > 0.0, got {f}"
                        );
                        f
                    }
                    _ => bail!("expected positive number for \"[local].expert_cache_max_gib\""),
                };
                cfg.local.expert_cache_max_gib = Some(gib);
            }
            "default_model" => {
                cfg.cluster.default_model = Some(expect_str(val, "default_model")?);
            }
            other => bail!("unknown [local] key {other:?}"),
        },
        Section::LocalTune => {
            ensure!(is_valid_ident(key), "invalid [local.tune] key {key:?}");
            let s = scalar_to_string(val, &format!("[local.tune].{key}"))?;
            cfg.local.tune.insert(key.to_string(), s);
        }
        Section::Gateway => {
            let to_usize = |v: TomlVal, f: &str| -> anyhow::Result<usize> {
                let n = expect_int(v, f)?;
                usize::try_from(n).with_context(|| format!("{f} must be >= 0, got {n}"))
            };
            match key {
                "max_body_bytes" => cfg.gateway.max_body_bytes = Some(to_usize(val, key)?),
                "max_queue" => cfg.gateway.max_queue = Some(to_usize(val, key)?),
                "max_queue_bytes" => cfg.gateway.max_queue_bytes = Some(to_usize(val, key)?),
                "max_prompt_tokens" => cfg.gateway.max_prompt_tokens = Some(to_usize(val, key)?),
                "max_output_tokens" => cfg.gateway.max_output_tokens = Some(to_usize(val, key)?),
                "max_context_tokens" => cfg.gateway.max_context_tokens = Some(to_usize(val, key)?),
                "sse_write_timeout_ms" => {
                    let n = expect_int(val, key)?;
                    cfg.gateway.sse_write_timeout_ms =
                        Some(u64::try_from(n).with_context(|| format!("{key} must be >= 0"))?);
                }
                other => bail!("unknown [gateway] key {other:?}"),
            }
        }
        Section::Model(id) => {
            let entry: &mut ModelEntry = cfg.models.entry(id.clone()).or_default();
            match key {
                "path" => entry.path = PathBuf::from(expect_str(val, "path")?),
                "draft" => entry.draft = Some(PathBuf::from(expect_str(val, "draft")?)),
                "mmproj" => entry.mmproj = Some(PathBuf::from(expect_str(val, "mmproj")?)),
                other => bail!("unknown [models.{id}] key {other:?}"),
            }
        }
        Section::Island(id) => {
            let island: &mut IslandConfig = cfg.islands.entry(id.clone()).or_default();
            match key {
                "address" => island.address = expect_str(val, "address")?,
                "role" => {
                    let s = expect_str(val, "role")?;
                    island.role = s.parse::<IslandRole>()?;
                }
                "tier" => {
                    let t = expect_int(val, "tier")?;
                    ensure!(t >= 1, "tier must be >= 1, got {t}");
                    island.tier = u32::try_from(t).context("tier out of u32 range")?;
                }
                "weight" => island.weight = parse_weight_val(val)?,
                "engine" => island.engine = Some(expect_str(val, "engine")?),
                "backend" => island.backend = Some(expect_str(val, "backend")?),
                "engine_args" => {
                    island.engine_args = expect_str_array(val, &format!("[islands.{id}].engine_args"))?;
                }
                other => bail!("unknown [islands.{id}] key {other:?}"),
            }
        }
        Section::IslandUnits(id) => {
            ensure!(is_valid_ident(key), "invalid unit id {key:?}");
            let table = match val {
                TomlVal::InlineTable(t) => t,
                _ => bail!("unit {key:?} must be an inline table `{{ ... }}`"),
            };
            let unit = decode_unit_table(table)?;
            let island = cfg.islands.entry(id.clone()).or_default();
            island.units.insert(key.to_string(), unit);
        }
        Section::IslandTune(id) => {
            ensure!(
                is_valid_ident(key),
                "invalid [islands.{id}.tune] key {key:?}"
            );
            let s = scalar_to_string(val, &format!("[islands.{id}.tune].{key}"))?;
            let island = cfg.islands.entry(id.clone()).or_default();
            island.tune.insert(key.to_string(), s);
        }
        Section::Group(id) => {
            let group: &mut GroupConfig = cfg.groups.entry(id.clone()).or_default();
            match key {
                "islands" => {
                    group.islands = expect_str_array(val, &format!("groups.{id}.islands"))?;
                }
                "use" => group.use_group = expect_bool(val, "use")?,
                "tier" => {
                    let t = expect_int(val, "tier")?;
                    ensure!(t >= 1, "group tier must be >= 1, got {t}");
                    group.tier = Some(u32::try_from(t).context("tier out of u32 range")?);
                }
                other => bail!("unknown [groups.{id}] key {other:?}"),
            }
        }
        Section::Root => bail!("unexpected root key {key:?}"),
    }
    Ok(())
}

fn expect_str_array(val: TomlVal, field: &str) -> anyhow::Result<Vec<String>> {
    let arr = match val {
        TomlVal::Array(a) => a,
        _ => bail!("{field} must be an array of strings"),
    };
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(expect_str(item, field)?);
    }
    Ok(out)
}

fn decode_unit_table(table: BTreeMap<String, TomlVal>) -> anyhow::Result<UnitConfig> {
    let mut unit = UnitConfig::default();
    for (k, v) in table {
        match k.as_str() {
            "use" => unit.use_unit = expect_bool(v, "use")?,
            "budget" => unit.budget = Some(parse_budget_val(v, "budget")?),
            "max" => unit.max = Some(parse_budget_val(v, "max")?),
            "spill" => unit.spill = parse_budget_val(v, "spill")?,
            "model_dir" => bail!(
                "unit key `model_dir` was removed; register explicit model paths under `[models.<name>]` instead"
            ),
            "cache_dir" => unit.cache_dir = Some(PathBuf::from(expect_str(v, "cache_dir")?)),
            "by" => {
                let s = expect_str(v, "by")?;
                unit.by = s.parse::<ByBinding>()?;
            }
            "layers" => unit.layers = Some(expect_str(v, "layers")?),
            "engine" => unit.engine = Some(expect_str(v, "engine")?),
            "backend" => unit.backend = Some(expect_str(v, "backend")?),
            other => bail!("unknown unit key {other:?}"),
        }
    }
    Ok(unit)
}

fn expect_str(v: TomlVal, field: &str) -> anyhow::Result<String> {
    match v {
        TomlVal::Str(s) => Ok(s),
        _ => bail!("expected string for {field:?}"),
    }
}

fn expect_bool(v: TomlVal, field: &str) -> anyhow::Result<bool> {
    match v {
        TomlVal::Bool(b) => Ok(b),
        _ => bail!("expected boolean for {field:?}"),
    }
}

fn expect_int(v: TomlVal, field: &str) -> anyhow::Result<i64> {
    match v {
        TomlVal::Int(n) => Ok(n),
        _ => bail!("expected integer for {field:?}"),
    }
}

fn parse_budget_val(v: TomlVal, field: &str) -> anyhow::Result<BudgetSpec> {
    match v {
        TomlVal::Str(s) => s.parse::<BudgetSpec>(),
        TomlVal::Int(n) => Ok(BudgetSpec::from_signed_int(n)),
        _ => bail!("expected budget string or integer for {field:?}"),
    }
}

fn parse_weight_val(v: TomlVal) -> anyhow::Result<WeightSpec> {
    match v {
        TomlVal::Str(s) => s.parse::<WeightSpec>(),
        TomlVal::Int(n) => {
            ensure!(n > 0, "weight must be > 0, got {n}");
            Ok(WeightSpec::Factor(n as f64))
        }
        TomlVal::Float(f) => {
            ensure!(f.is_finite() && f > 0.0, "weight must be finite and > 0, got {f}");
            Ok(WeightSpec::Factor(f))
        }
        _ => bail!("expected positive number or string for weight"),
    }
}
