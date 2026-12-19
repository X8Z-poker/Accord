//! `accord doctor` — unified diagnostic check for local.toml, cluster config, model catalog,
//! trusted engine plugin capabilities, keystore permissions, and cache/source overlap.

use crate::keystore::HostKeystore;
use crate::local_cfg::{
    KnownTuneOverrides, load_local_config, local_config_path, resolve_cluster_config_path,
};
use crate::model_resolve::merged_model_catalog;
use crate::plugin_caps::{discover_trusted_plugins, plugins_supporting_arch};
use accord_config::{ClusterConfig, validate_cluster_readiness};
use accord_gguf::inspect_model;
use anyhow::Result;
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::PathBuf;

pub struct DoctorArgs {
    pub config: Option<PathBuf>,
    pub group: Option<String>,
    pub json: bool,
}

#[derive(Serialize)]
pub(super) struct DoctorCheck {
    pub(super) name: String,
    pub(super) status: &'static str, // "ok" | "warn" | "fail"
    pub(super) detail: String,
}

pub fn run_doctor(args: DoctorArgs) -> Result<()> {
    let mut checks: Vec<DoctorCheck> = Vec::new();

    // 1. local.toml check
    let local_path = local_config_path()?;
    let local_cfg = match load_local_config() {
        Ok(cfg) => {
            let tune_ok = KnownTuneOverrides::from_map(&cfg.local.tune);
            match tune_ok {
                Ok(_) => checks.push(DoctorCheck {
                    name: "local.toml".into(),
                    status: "ok",
                    detail: format!(
                        "{} (engine={}, backend={})",
                        local_path.display(),
                        cfg.local.engine,
                        cfg.local.backend
                    ),
                }),
                Err(e) => checks.push(DoctorCheck {
                    name: "local.toml".into(),
                    status: "fail",
                    detail: format!("{e:#}"),
                }),
            }
            cfg
        }
        Err(e) => {
            checks.push(DoctorCheck {
                name: "local.toml".into(),
                status: "fail",
                detail: format!("{e:#}"),
            });
            Default::default()
        }
    };

    // 2. Trusted plugin discovery & capabilities
    let plugins = discover_trusted_plugins();
    if plugins.is_empty() {
        checks.push(DoctorCheck {
            name: "plugins".into(),
            status: "warn",
            detail: format!(
                "no accord-engine-* plugin found next to `accord` or in <ACCORD_HOME>/plugins/ ({})",
                crate::plugin_cmd::missing_plugin_hint()
            ),
        });
    } else {
        let desc: Vec<String> = plugins
            .iter()
            .map(|p| match &p.capabilities {
                Some(c) => format!("{} ({})", p.name, c.architectures.join("/")),
                None => format!("{} (legacy)", p.name),
            })
            .collect();
        checks.push(DoctorCheck {
            name: "plugins".into(),
            status: "ok",
            detail: desc.join(", "),
        });
    }

    // 3. Cluster group config validation
    let cfg_path = resolve_cluster_config_path(args.config.as_deref(), args.group.as_deref())?;
    let mut norm_cluster = None;
    if let Some(ref p) = cfg_path {
        match ClusterConfig::load_path(p).and_then(|c| c.validate()) {
            Ok(norm) => {
                let all: BTreeSet<String> = norm.islands.keys().cloned().collect();
                let protected = crate::model_resolve::collect_protected_model_dirs(
                    None,
                    &local_cfg,
                    Some(&norm),
                );
                match validate_cluster_readiness(&norm, &all, &protected) {
                    Ok(()) => checks.push(DoctorCheck {
                        name: "cluster_config".into(),
                        status: "ok",
                        detail: format!(
                            "{} (host={}, leader={}, islands={})",
                            p.display(),
                            norm.host_island,
                            norm.leader_id(),
                            norm.islands.len()
                        ),
                    }),
                    Err(e) => checks.push(DoctorCheck {
                        name: "cluster_config".into(),
                        status: "fail",
                        detail: format!("{e:#}"),
                    }),
                }
                norm_cluster = Some(norm);
            }
            Err(e) => checks.push(DoctorCheck {
                name: "cluster_config".into(),
                status: "fail",
                detail: format!("{}: {e:#}", p.display()),
            }),
        }
    } else {
        checks.push(DoctorCheck {
            name: "cluster_config".into(),
            status: "ok",
            detail: "no group config found (single-PC zero-config mode)".into(),
        });
    }

    // 4. Model catalog existence & plugin architecture compatibility check
    let catalog = merged_model_catalog(&local_cfg, norm_cluster.as_ref());
    for (alias, entry) in &catalog {
        if !entry.path.is_file() {
            checks.push(DoctorCheck {
                name: format!("model:{alias}"),
                status: "fail",
                detail: format!("file not found: {}", entry.path.display()),
            });
            continue;
        }
        match inspect_model(&entry.path) {
            Ok((sum, _)) => {
                let matching = plugins_supporting_arch(&plugins, &sum.arch);
                let has_legacy = plugins.iter().any(|p| p.capabilities.is_none());
                if !matching.is_empty() {
                    checks.push(DoctorCheck {
                        name: format!("model:{alias}"),
                        status: "ok",
                        detail: format!(
                            "arch={} layers={} supported_by=[{}]",
                            sum.arch,
                            sum.n_layers,
                            matching.join(", ")
                        ),
                    });
                } else if has_legacy || plugins.is_empty() {
                    let hint = if plugins.is_empty() {
                        format!("; {}", crate::plugin_cmd::missing_plugin_hint())
                    } else {
                        String::new()
                    };
                    checks.push(DoctorCheck {
                        name: format!("model:{alias}"),
                        status: "warn",
                        detail: format!(
                            "arch={} layers={} (no plugin declared --accord-capabilities for this arch{hint})",
                            sum.arch, sum.n_layers
                        ),
                    });
                } else {
                    checks.push(DoctorCheck {
                        name: format!("model:{alias}"),
                        status: "fail",
                        detail: format!(
                            "arch={} is NOT declared by any installed plugin ({})",
                            sum.arch,
                            crate::plugin_cmd::missing_plugin_hint()
                        ),
                    });
                }
            }
            Err(e) => checks.push(DoctorCheck {
                name: format!("model:{alias}"),
                status: "fail",
                detail: format!("invalid GGUF {}: {e:#}", entry.path.display()),
            }),
        }
    }

    // 5. Keystore presence
    if let Ok(ks_path) = HostKeystore::file_path() {
        if ks_path.exists() {
            checks.push(DoctorCheck {
                name: "keystore".into(),
                status: "ok",
                detail: format!("{}", ks_path.display()),
            });
        } else {
            checks.push(DoctorCheck {
                name: "keystore".into(),
                status: "ok",
                detail: "not initialized yet (created on `accord link`)".into(),
            });
        }
    }

    // 6. Read-only OS performance diagnostics (zero-subprocess, advisory only)
    #[cfg(windows)]
    {
        let snap = win_diag::probe_windows_perf_snapshot();
        checks.extend(win_eval::evaluate_windows_perf_diagnostics(&snap));
    }

    let has_fail = checks.iter().any(|c| c.status == "fail");
    if args.json {
        println!("{}", serde_json::to_string_pretty(&checks)?);
    } else {
        println!("Accord Doctor");
        for c in &checks {
            let tag = match c.status {
                "ok" => "[OK]  ",
                "warn" => "[WARN]",
                _ => "[FAIL]",
            };
            println!("  {tag} {:<16} {}", c.name, c.detail);
        }
    }
    if has_fail {
        anyhow::bail!("accord doctor found one or more failures");
    }
    Ok(())
}

#[cfg(any(windows, test))]
mod win_eval;

#[cfg(windows)]
mod win_diag;

#[cfg(test)]
mod tests {
    use super::win_eval::*;
    #[cfg(windows)]
    use super::win_diag;

    #[test]
    fn windows_perf_diagnostics_flags_power_saver_efficiency_and_core_parking_readonly() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // 1. Optimal Balanced + Best Performance + CPMINCORES1=100% + HAGS=2 + 64 GiB healthy RAM -> all "ok".
        let optimal = WindowsPerfSnapshot {
            hw_sch_mode: Some(2),
            active_scheme: Some(GUID_PLAN_BALANCED),
            overlay_ac_scheme: Some(format!("{{{OVERLAY_BEST_PERF}}}")),
            cpmincores_ac: Some(10),
            cpmincores1_ac: Some(100),
            ram_total_bytes: Some(64 * GIB),
            ram_free_bytes: Some(36 * GIB),
            discrete_gpu_count: None,
        };
        let checks = evaluate_windows_perf_diagnostics(&optimal);
        assert_eq!(checks.len(), 4);
        assert!(checks.iter().all(|c| c.status == "ok"), "got: {:?}", checks.iter().map(|c| (&c.name, c.status)).collect::<Vec<_>>());
        assert!(checks[0].detail.contains("HwSchMode=2"));
        assert!(checks[1].detail.contains("Best Performance"));
        assert!(checks[2].detail.contains("CPMINCORES1=100%"));
        assert_eq!(checks[3].name, "win_wddm_shared");
        assert!(checks[3].detail.contains("reserve=2048 MiB"));
        assert!(checks[3].detail.contains("ceiling=30 GiB"));

        // 2. Balanced + Best Power Efficiency + CPMINCORES1=4% + low free RAM on 64 GiB -> warns without failing.
        let throttled = WindowsPerfSnapshot {
            hw_sch_mode: Some(1),
            active_scheme: Some(GUID_PLAN_BALANCED),
            overlay_ac_scheme: Some(OVERLAY_BEST_EFFICIENCY.to_string()),
            cpmincores_ac: Some(10),
            cpmincores1_ac: Some(4),
            ram_total_bytes: Some(64 * GIB),
            ram_free_bytes: Some(10 * GIB),
            discrete_gpu_count: None,
        };
        let checks2 = evaluate_windows_perf_diagnostics(&throttled);
        assert_eq!(checks2[0].status, "ok");
        assert_eq!(checks2[1].status, "warn");
        assert!(checks2[1].detail.contains("Best Power Efficiency"));
        assert_eq!(checks2[2].status, "warn");
        assert!(checks2[2].detail.contains("CPMINCORES1=4%"));
        assert_eq!(checks2[3].status, "warn");
        assert!(checks2[3].detail.contains("low headroom on <= 64 GiB"));

        // 3. Power Saver & Ultimate Performance warn regardless of overlay; never "fail".
        for bad_plan in [GUID_PLAN_POWER_SAVER, GUID_PLAN_ULTIMATE_PERF] {
            let s = WindowsPerfSnapshot {
                hw_sch_mode: None,
                active_scheme: Some(bad_plan),
                overlay_ac_scheme: Some(OVERLAY_BEST_PERF.to_string()),
                cpmincores_ac: Some(50),
                cpmincores1_ac: None,
                ram_total_bytes: None,
                ram_free_bytes: None,
                discrete_gpu_count: None,
            };
            let cs = evaluate_windows_perf_diagnostics(&s);
            assert_eq!(cs[1].status, "warn");
            assert_eq!(cs[2].status, "warn");
            assert!(cs.iter().all(|c| c.status != "fail"));
        }

        // 3b. Multi-GPU WDDM reserve scales via compute_wddm_reserve_bytes(discrete_gpu_count).
        let multi_gpu = WindowsPerfSnapshot {
            ram_total_bytes: Some(64 * GIB),
            ram_free_bytes: Some(36 * GIB),
            discrete_gpu_count: Some(2),
            ..Default::default()
        };
        let multi_checks = evaluate_windows_perf_diagnostics(&multi_gpu);
        let wddm_chk = multi_checks.iter().find(|c| c.name == "win_wddm_shared").unwrap();
        assert!(
            wddm_chk.detail.contains("reserve=3072 MiB"),
            "2 discrete GPUs should reserve 3072 MiB, got: {}",
            wddm_chk.detail
        );

        // 4. On Windows hosts, live zero-subprocess probe runs cleanly and returns active scheme.
        #[cfg(windows)]
        {
            let live = win_diag::probe_windows_perf_snapshot();
            assert!(live.active_scheme.is_some(), "PowerGetActiveScheme should succeed on Windows");
            let live_checks = evaluate_windows_perf_diagnostics(&live);
            assert!(live_checks.iter().all(|c| c.status == "ok" || c.status == "warn"));
        }
    }
}
