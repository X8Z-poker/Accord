//! `accord status` — show local hardware, `[local]` settings, trusted plugins, and paired peers
//! with composable detail flags (`-u/--units`, `-v/--versions`, `-s/--service`, `-a/--all`,
//! `-w/--watch`, `--interval-ms`, `--json`).
//!
//! Inputs: `StatusArgs`, local config, cluster config, `HostKeystore`, and optional remote `Probe`.
//! Outputs: Concise 1-line-per-island summary by default, expanded sections per flag, or JSON/NDJSON.
//! Invariants:
//! - Default (no `-u/-v/-s/-a`) stays concise (1 line per island).
//! - 2-tier `VersionCompat` flags ACRD major.minor mismatches as `Incompatible` and CLI
//!   version differences as `MinorWarning` (heterogeneous engine plugins are `Compatible`).
//! - `--json` writes only valid JSON (or NDJSON with `--watch`) to stdout.

mod probe_peer;
mod telemetry;

#[allow(unused_imports)]
pub use crate::version_compat::{LOCAL_ACRD_PROTOCOL, LOCAL_CLI_VERSION, parse_major_minor};
#[allow(unused_imports)]
pub use probe_peer::{classify_version_compat, parse_remote_plugins_json};
pub(crate) use probe_peer::agent_rpc_call_addr;
pub(crate) use telemetry::write_telemetry_line;

use crate::keystore::{HostKeystore, local_hostname};
use crate::local_cfg::{load_local_config, load_optional_cluster_config};
use crate::plugin_caps::{DiscoveredPlugin, discover_trusted_plugins};
use crate::probe::{LocalProbeReport, run_local_probe};
use crate::status_watch::{
    LocalServiceSnapshot, UpServiceSummary, active_up_from_summary, clamp_watch_interval,
    collect_active_up_summary, collect_local_service_snapshot, emit_watch_frame,
    format_status_human_styled, run_watch_loop,
};
use crate::term_style::Style;
#[cfg(test)]
use accord_config::ClusterConfig;
use accord_wire::AgentTelemetryRsp;
use anyhow::Result;
use probe_peer::{
    build_unit_views, live_gpus_from_probe, probe_remote_agent, probe_tcp_rtt,
    resolve_status_probe_timeouts,
};
use serde::Serialize;
use std::io;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Clone, Debug)]
pub struct StatusArgs {
    pub config: Option<PathBuf>,
    pub group: Option<String>,
    pub local_only: bool,
    pub show_units: bool,
    pub show_versions: bool,
    pub show_service: bool,
    pub show_telemetry: bool,
    pub show_all: bool,
    pub watch: bool,
    pub interval_ms: u64,
    pub timeout_ms: u64,
    pub json: bool,
}

impl Default for StatusArgs {
    fn default() -> Self {
        Self {
            config: None,
            group: None,
            local_only: false,
            show_units: false,
            show_versions: false,
            show_service: false,
            show_telemetry: false,
            show_all: false,
            watch: false,
            interval_ms: 2000,
            timeout_ms: 2000,
            json: false,
        }
    }
}

impl StatusArgs {
    /// Resolve composable display flags `(show_units, show_versions, show_service)`
    /// where `-a/--all` implies all three.
    pub fn effective_flags(&self) -> (bool, bool, bool) {
        (
            self.show_all || self.show_units,
            self.show_all || self.show_versions,
            self.show_all || self.show_service,
        )
    }
}

/// 2-tier compatibility classification between local Host and a remote Island Agent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "level", content = "detail", rename_all = "snake_case")]
pub enum VersionCompat {
    Compatible,
    MinorWarning(String),
    Incompatible(String),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct UnitBudgetView {
    pub unit_id: String,
    pub kind: String,
    pub use_unit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max: Option<String>,
    pub spill: String,
    pub by: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layers: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LiveGpuView {
    pub id: String,
    pub name: String,
    pub backend: String,
    pub vram_free_bytes: u64,
    pub vram_total_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct LiveMemoryView {
    pub ram_free_bytes: u64,
    pub ram_total_bytes: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<LiveGpuView>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PeerVersionView {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub protocol_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accord_version: Option<String>,
    #[serde(default)]
    pub plugins: Vec<String>,
    #[serde(default)]
    pub worker_busy: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_group: Option<String>,
    pub compat: VersionCompat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_error: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PeerStatusRow {
    pub slot: u32,
    pub island_id: String,
    pub hostname: String,
    pub address: String,
    pub is_local: bool,
    pub reachable: bool,
    pub rtt_ms: Option<f64>,
    pub tier: u32,
    pub engine_override: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub units: Vec<UnitBudgetView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub live_memory: Option<LiveMemoryView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<PeerVersionView>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry: Option<AgentTelemetryRsp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub telemetry_error: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct StatusReport {
    pub accord_version: String,
    pub protocol_version: String,
    pub local_hostname: String,
    pub local_ram_total: u64,
    pub local_ram_free: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub local_gpus: Vec<LiveGpuView>,
    pub local_engine: String,
    pub local_backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_group: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub configured_groups: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_up_summary: Option<UpServiceSummary>,
    pub plugins: Vec<DiscoveredPlugin>,
    pub peers: Vec<PeerStatusRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service: Option<LocalServiceSnapshot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_telemetry: Option<AgentTelemetryRsp>,
}

/// Collect a single `StatusReport` snapshot honoring `StatusArgs` flags.
pub fn collect_status_report(args: &StatusArgs) -> Result<StatusReport> {
    let (show_units, show_versions, show_service) = args.effective_flags();
    let local_cfg = load_local_config()?;
    let probe = run_local_probe(&[], &[], Duration::from_millis(args.timeout_ms.max(100)))?;
    let plugins = discover_trusted_plugins();
    let local_plugin_names: Vec<String> = plugins.iter().map(|p| p.name.clone()).collect();
    let ks = HostKeystore::load_or_init("host_main").ok();
    let local_gpus = live_gpus_from_probe(&probe);
    let local_mem = LiveMemoryView {
        ram_free_bytes: probe.ram_free_bytes,
        ram_total_bytes: probe.ram_total_bytes,
        gpus: local_gpus.clone(),
    };

    let mut peers = Vec::new();
    let mut active_group = None;
    let mut configured_groups = Vec::new();
    if !args.local_only
        && let Some(norm) =
            load_optional_cluster_config(args.config.as_deref(), args.group.as_deref())?
    {
            active_group = norm.active_group.clone();
            configured_groups = norm.groups.keys().cloned().collect();
            let (connect_timeout, probe_read_timeout) =
                resolve_status_probe_timeouts(args.timeout_ms);
            let group_islands = ks.as_ref().map(|k| k.all_islands());
            let mut next_fallback_slot = group_islands
                .as_ref()
                .and_then(|m| m.values().filter_map(|e| e.slot_num).max())
                .unwrap_or(0)
                + 1;
            for (id, isl) in &norm.islands {
                let is_local = id == &norm.host_island;
                let ks_entry = group_islands.as_ref().and_then(|m| m.get(id));
                let slot = if is_local {
                    0
                } else if let Some(s) = ks_entry.and_then(|e| e.slot_num) {
                    s
                } else {
                    let s = next_fallback_slot;
                    next_fallback_slot += 1;
                    s
                };
                let hostname = if is_local {
                    let lh = local_hostname();
                    if is_placeholder_hostname(&lh) {
                        id.clone()
                    } else {
                        lh
                    }
                } else {
                    ks_entry
                        .and_then(|e| e.hostname.clone())
                        .filter(|h| !is_placeholder_hostname(h))
                        .unwrap_or_else(|| id.clone())
                };
                let (reachable, rtt_ms) = if is_local {
                    (true, Some(0.0))
                } else {
                    probe_tcp_rtt(&isl.address, connect_timeout)
                };

                let units = if show_units {
                    build_unit_views(isl)
                } else {
                    Vec::new()
                };

                let mut live_memory = if is_local && show_units {
                    Some(local_mem.clone())
                } else {
                    None
                };

                let mut version = if is_local && show_versions {
                    Some(PeerVersionView {
                        protocol_version: Some(LOCAL_ACRD_PROTOCOL.to_string()),
                        accord_version: Some(LOCAL_CLI_VERSION.to_string()),
                        plugins: local_plugin_names.clone(),
                        worker_busy: false,
                        active_group: args.group.clone().or_else(|| active_group.clone()),
                        compat: VersionCompat::Compatible,
                        probe_error: None,
                    })
                } else {
                    None
                };
                let mut probe_error = None;

                if !is_local
                    && reachable
                    && let (Some(ks_ref), Some(entry)) = (ks.as_ref(), ks_entry)
                    && let Ok(secret) = entry.secret_bytes()
                {
                    match probe_remote_agent(
                        &isl.address,
                        &ks_ref.host_id,
                        id,
                        &secret,
                        connect_timeout,
                        probe_read_timeout,
                    ) {
                        Ok(remote) => {
                            if show_units
                                && let Ok(hw) =
                                    serde_json::from_str::<LocalProbeReport>(&remote.hardware_json)
                            {
                                live_memory = Some(LiveMemoryView {
                                    ram_free_bytes: hw.ram_free_bytes,
                                    ram_total_bytes: hw.ram_total_bytes,
                                    gpus: live_gpus_from_probe(&hw),
                                });
                            }
                            if show_versions {
                                let remote_plugins =
                                    parse_remote_plugins_json(remote.plugins_json.as_deref());
                                let compat = classify_version_compat(
                                    LOCAL_ACRD_PROTOCOL,
                                    LOCAL_CLI_VERSION,
                                    &local_plugin_names,
                                    remote.protocol_version.as_deref(),
                                    remote.accord_version.as_deref(),
                                    &remote_plugins,
                                );
                                version = Some(PeerVersionView {
                                    protocol_version: remote.protocol_version,
                                    accord_version: remote.accord_version,
                                    plugins: remote_plugins,
                                    worker_busy: remote.worker_busy,
                                    active_group: remote.active_group,
                                    compat,
                                    probe_error: None,
                                });
                            }
                        }
                        Err(e) => {
                            let err_msg = format!("{e:#}");
                            probe_error = Some(err_msg.clone());
                            if show_versions {
                                version = Some(PeerVersionView {
                                    protocol_version: None,
                                    accord_version: None,
                                    plugins: Vec::new(),
                                    worker_busy: false,
                                    active_group: None,
                                    compat: VersionCompat::MinorWarning(format!(
                                        "remote probe failed: {err_msg}"
                                    )),
                                    probe_error: Some(err_msg),
                                });
                            }
                        }
                    }
                }

                peers.push(PeerStatusRow {
                    slot,
                    island_id: id.clone(),
                    hostname,
                    address: isl.address.clone(),
                    is_local,
                    reachable,
                    rtt_ms,
                    tier: isl.tier,
                    engine_override: isl.engine.clone(),
                    units,
                    live_memory,
                    version,
                    probe_error,
                    telemetry: None,
                    telemetry_error: None,
                });
            }
            peers.sort_by(|a, b| {
                b.is_local
                    .cmp(&a.is_local)
                    .then_with(|| a.slot.cmp(&b.slot))
                    .then_with(|| a.island_id.cmp(&b.island_id))
            });
    }

    let local_telemetry = if args.show_telemetry {
        let timeout = Duration::from_millis(args.timeout_ms.max(100));
        Some(telemetry::populate_status_telemetry(
            &mut peers,
            ks.as_ref(),
            timeout,
        ))
    } else {
        None
    };

    let (service, active_up_summary) = if show_service {
        let svc = collect_local_service_snapshot();
        let active = active_up_from_summary(&svc.up);
        (Some(svc), active)
    } else {
        (None, collect_active_up_summary())
    };

    Ok(StatusReport {
        accord_version: LOCAL_CLI_VERSION.to_string(),
        protocol_version: LOCAL_ACRD_PROTOCOL.to_string(),
        local_hostname: local_hostname(),
        local_ram_total: probe.ram_total_bytes,
        local_ram_free: probe.ram_free_bytes,
        local_gpus,
        local_engine: local_cfg.local.engine,
        local_backend: local_cfg.local.backend,
        active_group,
        configured_groups,
        active_up_summary,
        plugins,
        peers,
        service,
        local_telemetry,
    })
}

/// Execute `accord status` (single-shot or live `--watch` loop).
pub fn run_status(args: StatusArgs) -> Result<()> {
    let (show_units, show_versions, show_service) = args.effective_flags();
    if args.watch {
        let _ = crate::signal::install_signal_handlers();
        let interval = clamp_watch_interval(args.interval_ms);
        let mut stdout = io::stdout();
        let _ = run_watch_loop(
            interval,
            None,
            crate::signal::is_interrupted,
            |iteration| {
                let report = collect_status_report(&args)?;
                emit_watch_frame(
                    &mut stdout,
                    &report,
                    iteration,
                    args.json,
                    show_units,
                    show_versions,
                    show_service,
                )
            },
        )?;
        return Ok(());
    }

    let report = collect_status_report(&args)?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        let style = Style::for_stdout(false);
        print!(
            "{}",
            format_status_human_styled(&report, show_units, show_versions, show_service, style)
        );
    }
    Ok(())
}

pub(crate) fn is_placeholder_hostname(raw: &str) -> bool {
    let trimmed = raw.trim();
    trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("local")
        || trimmed.eq_ignore_ascii_case("localhost")
        || trimmed.eq_ignore_ascii_case("unknown")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::status_watch::format_status_human;
    use accord_wire::{AgentControlReq, AuthenticatedChannel, FrameBounds, StageRole, WireOp};
    use std::net::TcpListener;

    #[test]
    fn probe_tcp_rtt_resolves_hostnames_and_port_omitted_peers() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let (ok, rtt) = probe_tcp_rtt(&format!("localhost:{port}"), Duration::from_secs(1));
        assert!(ok, "hostname address `localhost:{port}` must resolve and report online");
        assert!(rtt.is_some());

        let resolved = crate::pair_cmd::parse_peer_socket_addr(
            "127.0.0.1",
            crate::pair_cmd::DEFAULT_AGENT_PORT,
        )
        .unwrap();
        assert_eq!(resolved.port(), crate::pair_cmd::DEFAULT_AGENT_PORT);
    }

    #[test]
    fn version_compat_classifies_incompatible_minor_warning_and_compatible() {
        let local_eng = vec!["accord-engine-example".to_string()];

        // 1. Exact match -> Compatible.
        assert_eq!(
            classify_version_compat(
                "0.6.0",
                "0.6.0",
                &local_eng,
                Some("0.6.0"),
                Some("0.6.0"),
                &local_eng,
            ),
            VersionCompat::Compatible
        );

        // 2. Patch-only ACRD difference (`0.6.0` vs `0.6.2`) with same CLI & engine -> Compatible.
        assert_eq!(
            classify_version_compat(
                "0.6.0",
                "0.6.0",
                &local_eng,
                Some("0.6.2"),
                Some("0.6.0"),
                &local_eng,
            ),
            VersionCompat::Compatible
        );

        // 3. Different ACRD major.minor (`0.5.0` vs `0.6.0`) -> Incompatible.
        let incompat = classify_version_compat(
            "0.6.0",
            "0.6.0",
            &local_eng,
            Some("0.5.0"),
            Some("0.5.0"),
            &local_eng,
        );
        match incompat {
            VersionCompat::Incompatible(msg) => {
                assert!(msg.contains("0.6.0") && msg.contains("0.5.0"));
            }
            other => panic!("expected Incompatible, got {other:?}"),
        }

        // 4. Same ACRD major.minor with different CLI version -> MinorWarning.
        let cli_warn = classify_version_compat(
            "0.6.0",
            "0.6.1",
            &local_eng,
            Some("0.6.0"),
            Some("0.6.0"),
            &local_eng,
        );
        match cli_warn {
            VersionCompat::MinorWarning(msg) => assert!(msg.contains("CLI version")),
            other => panic!("expected MinorWarning for CLI diff, got {other:?}"),
        }

        // 5. Same ACRD & CLI with different engine plugin -> Compatible (heterogeneous mixing).
        assert_eq!(
            classify_version_compat(
                "0.6.0",
                "0.6.0",
                &local_eng,
                Some("0.6.0"),
                Some("0.6.0"),
                &["accord-engine-llamacpp".to_string()],
            ),
            VersionCompat::Compatible
        );

        // 6. Legacy peer omitting optional fields -> Compatible.
        assert_eq!(
            classify_version_compat("0.6.0", "0.6.0", &local_eng, None, None, &[]),
            VersionCompat::Compatible
        );
    }

    #[test]
    fn status_args_composable_flags_and_default_concise_formatting() {
        let def = StatusArgs::default();
        assert_eq!(def.effective_flags(), (false, false, false));

        let all = StatusArgs {
            show_all: true,
            ..Default::default()
        };
        assert_eq!(all.effective_flags(), (true, true, true));

        let uv = StatusArgs {
            show_units: true,
            show_versions: true,
            ..Default::default()
        };
        assert_eq!(uv.effective_flags(), (true, true, false));

        let mut report = StatusReport {
            accord_version: "0.6.0".into(),
            protocol_version: "0.6.0".into(),
            local_hostname: "host-a".into(),
            local_ram_total: 64 * 1024 * 1024 * 1024,
            local_ram_free: 40 * 1024 * 1024 * 1024,
            local_gpus: vec![],
            local_engine: "auto".into(),
            local_backend: "auto".into(),
            active_group: None,
            configured_groups: vec![],
            active_up_summary: None,
            plugins: vec![DiscoveredPlugin {
                name: "accord-engine-example".into(),
                path: PathBuf::from("accord-engine-example"),
                capabilities: None,
                note: Some("legacy".into()),
            }],
            peers: vec![
                PeerStatusRow {
                    slot: 1,
                    island_id: "host_main".into(),
                    hostname: "host-a".into(),
                    address: "127.0.0.1:30550".into(),
                    is_local: true,
                    reachable: true,
                    rtt_ms: Some(0.0),
                    tier: 1,
                    engine_override: None,
                    units: vec![UnitBudgetView {
                        unit_id: "gpu1_vram".into(),
                        kind: "vram(gpu1)".into(),
                        use_unit: true,
                        budget: Some("14GiB".into()),
                        max: None,
                        spill: "0B".into(),
                        by: "auto".into(),
                        layers: None,
                    }],
                    live_memory: Some(LiveMemoryView {
                        ram_free_bytes: 40 * 1024 * 1024 * 1024,
                        ram_total_bytes: 64 * 1024 * 1024 * 1024,
                        gpus: vec![],
                    }),
                    version: Some(PeerVersionView {
                        protocol_version: Some("0.6.0".into()),
                        accord_version: Some("0.6.0".into()),
                        plugins: vec!["accord-engine-example".into()],
                        worker_busy: false,
                        active_group: None,
                        compat: VersionCompat::Compatible,
                        probe_error: None,
                    }),
                    probe_error: None,
                    telemetry: None,
                    telemetry_error: None,
                },
                PeerStatusRow {
                    slot: 2,
                    island_id: "mini_pc".into(),
                    hostname: "mini-b".into(),
                    address: "192.0.2.20:30550".into(),
                    is_local: false,
                    reachable: true,
                    rtt_ms: Some(1.2),
                    tier: 2,
                    engine_override: Some("accord-engine-cpu".into()),
                    units: vec![],
                    live_memory: None,
                    version: Some(PeerVersionView {
                        protocol_version: Some("0.5.0".into()),
                        accord_version: Some("0.5.0".into()),
                        plugins: vec!["accord-engine-cpu".into()],
                        worker_busy: false,
                        active_group: None,
                        compat: VersionCompat::Incompatible("ACRD protocol mismatch".into()),
                        probe_error: None,
                    }),
                    probe_error: None,
                    telemetry: None,
                    telemetry_error: None,
                },
            ],
            service: None,
            local_telemetry: None,
        };

        // When no `up` service is running: header + 1 line per island = 3 lines total.
        let concise_idle = format_status_human(&report, false, false, false);
        assert_eq!(concise_idle.lines().count(), 3, "concise:\n{concise_idle}");
        assert!(!concise_idle.contains("Active:"));
        assert!(!concise_idle.contains("unit gpu1_vram"));
        assert!(!concise_idle.contains("[INCOMPATIBLE]"));
        assert!(!concise_idle.contains("Services:"));

        // When `up` is running, default concise output adds 1 compact Active line (even without -s).
        let active_up = crate::status_watch::UpServiceSummary {
            state: "running".into(),
            pid: Some(4242),
            group: Some("duo".into()),
            model: Some("qwen".into()),
            gateway_bind: Some("127.0.0.1:8080".into()),
            idle_secs: Some(12),
            idle_unload_secs: Some(600),
            remaining_idle_secs: Some(588),
            stages: Vec::new(),
        };
        report.active_up_summary = Some(active_up.clone());
        report.service = Some(crate::status_watch::LocalServiceSnapshot {
            up: active_up,
            agent: crate::status_watch::AgentServiceSummary {
                state: "stopped".into(),
                pid: None,
                bind: None,
                groups: vec![],
            },
            keystore: crate::status_watch::KeystoreSummary {
                host_paired_islands: 1,
                worker_paired: false,
                worker_last_group: None,
            },
        });

        let concise = format_status_human(&report, false, false, false);
        assert_eq!(concise.lines().count(), 4, "concise:\n{concise}");
        assert!(concise.contains("Active:   up running (model=qwen, group=duo, 127.0.0.1:8080)"));
        assert!(concise.contains("accord ps"));
        assert!(!concise.contains("unit gpu1_vram"));
        assert!(!concise.contains("[INCOMPATIBLE]"));
        assert!(!concise.contains("Services:"));

        // Expanded `-a` output includes units, version compatibility badge, and services.
        let expanded = format_status_human(&report, true, true, true);
        assert!(expanded.contains("unit gpu1_vram"));
        assert!(expanded.contains("[INCOMPATIBLE]"));
        assert!(expanded.contains("Services:"));
        assert!(expanded.contains("pid=4242"));

        // JSON schema serialization validates cleanly and omits telemetry keys when disabled.
        let json_val: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
        assert_eq!(json_val["accord_version"], "0.6.0");
        assert_eq!(json_val["peers"].as_array().unwrap().len(), 2);
        assert_eq!(json_val["peers"][1]["version"]["compat"]["level"], "incompatible");
        assert_eq!(json_val["service"]["up"]["state"], "running");
        assert_eq!(json_val["active_up_summary"]["state"], "running");
        assert!(json_val.get("local_telemetry").is_none());
        assert!(json_val["peers"][0].get("telemetry").is_none());
        assert!(json_val["peers"][0].get("telemetry_error").is_none());
    }

    #[test]
    fn status_format_sorts_deterministically_hides_placeholder_local_and_avoids_false_engine_warn() {
        use crate::status_watch::format_status_human_styled;

        let mk_peer = |slot: u32, id: &str, host: &str, is_local: bool, remote_eng: &str| {
            PeerStatusRow {
                slot,
                island_id: id.into(),
                hostname: host.into(),
                address: format!("192.0.2.{}:30550", 10 + slot),
                is_local,
                reachable: true,
                rtt_ms: Some(1.5),
                tier: if is_local { 1 } else { 2 },
                engine_override: None,
                units: vec![],
                live_memory: None,
                version: Some(PeerVersionView {
                    protocol_version: Some("0.6.0".into()),
                    accord_version: Some("0.6.0".into()),
                    plugins: vec![remote_eng.into()],
                    worker_busy: false,
                    active_group: None,
                    compat: classify_version_compat(
                        "0.6.0",
                        "0.6.0",
                        &["accord-engine-strata".into()],
                        Some("0.6.0"),
                        Some("0.6.0"),
                        &[remote_eng.into()],
                    ),
                    probe_error: None,
                }),
                probe_error: None,
                telemetry: None,
                telemetry_error: None,
            }
        };

        // Intentionally supply unsorted slots (#5, #4, #7, #3, #1) plus local #0 and repeated
        // placeholder hostnames ("local") as produced by mobile/macOS workers.
        let report = StatusReport {
            accord_version: "0.6.0".into(),
            protocol_version: "0.6.0".into(),
            local_hostname: "workstation".into(),
            local_ram_total: 64 * 1024 * 1024 * 1024,
            local_ram_free: 40 * 1024 * 1024 * 1024,
            local_gpus: vec![],
            local_engine: "auto".into(),
            local_backend: "auto".into(),
            active_group: None,
            configured_groups: vec![],
            active_up_summary: None,
            plugins: vec![DiscoveredPlugin {
                name: "accord-engine-strata".into(),
                path: PathBuf::from("accord-engine-strata"),
                capabilities: None,
                note: None,
            }],
            peers: vec![
                mk_peer(5, "android_pixel", "local", false, "accord-engine-experimental-mobile"),
                mk_peer(4, "ipad_m4", "local", false, "accord-engine-experimental-mobile"),
                mk_peer(7, "mac_mini", "unknown", false, "accord-engine-llamacpp"),
                mk_peer(0, "host_main", "workstation", true, "accord-engine-strata"),
                mk_peer(3, "mini_pc", "ryzen-mini", false, "accord-engine-llamacpp"),
                mk_peer(1, "worker_cpu", "local", false, "accord-engine-llamacpp"),
            ],
            service: None,
            local_telemetry: None,
        };

        let plain = format_status_human(&report, false, true, false);
        assert!(!plain.contains('\x1b'), "plain output must have zero ANSI escapes");
        assert!(
            !plain.contains("[WARN]"),
            "heterogeneous engines must not emit false [WARN]:\n{plain}"
        );
        assert!(
            !plain.contains("engine plugins differ"),
            "must never emit legacy engine plugins differ warning:\n{plain}"
        );
        assert!(
            !plain.contains("  local  "),
            "placeholder 'local' hostname must be replaced with island_id:\n{plain}"
        );
        assert!(plain.contains("android_pixel"));
        assert!(plain.contains("ipad_m4"));
        assert!(plain.contains("mac_mini"));
        assert!(plain.contains("engine=accord-engine-llamacpp"));

        // Verify deterministic slot ordering: #0, #1, #3, #4, #5, #7.
        let slot_positions: Vec<usize> = ["#0 ", "#1 ", "#3 ", "#4 ", "#5 ", "#7 "]
            .iter()
            .map(|needle| plain.find(needle).unwrap_or_else(|| panic!("missing {needle} in:\n{plain}")))
            .collect();
        for pair in slot_positions.windows(2) {
            assert!(pair[0] < pair[1], "slots not in sorted order: {slot_positions:?}\n{plain}");
        }

        // Verify 80–100 column friendliness on all plain lines.
        for line in plain.lines() {
            assert!(
                line.chars().count() <= 100,
                "line exceeded 100 cols ({}): {line}",
                line.chars().count()
            );
        }

        // Colored mode emits ANSI escapes cleanly.
        let colored = format_status_human_styled(&report, false, true, false, Style::colored());
        assert!(colored.contains("\x1b[32m[OK]\x1b[0m"), "colored:\n{colored}");
    }

    #[test]
    fn normalized_cluster_active_group_and_groups_populate_status_metadata() {
        let toml = r#"
[cluster]
host = "host_main"
leader = "host_main.gpu1"
active_group = "studio"

[islands.host_main]
address = "192.0.2.10:30550"
[islands.host_main.units]
gpu1_vram = { use = true, budget = "8GiB" }

[islands.mini_pc]
address = "192.0.2.20:30550"
[islands.mini_pc.units]
sys_ram = { use = true, budget = "8GiB", by = "cpu" }

[groups.studio]
islands = ["mini_pc"]
[groups.solo]
islands = []
"#;
        let norm = ClusterConfig::parse_accord_toml(toml)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(norm.active_group.as_deref(), Some("studio"));
        let groups: Vec<String> = norm.groups.keys().cloned().collect();
        assert_eq!(groups, vec!["solo", "studio"]);

        let all_toml = toml.replace("active_group = \"studio\"", "active_group = \"all\"");
        let norm_all = ClusterConfig::parse_accord_toml(&all_toml)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(norm_all.active_group, None);
    }

    #[test]
    fn parse_remote_plugins_json_handles_strings_and_objects() {
        assert_eq!(
            parse_remote_plugins_json(Some(r#"["accord-engine-cpu","accord-engine-example"]"#)),
            vec!["accord-engine-cpu", "accord-engine-example"]
        );
        assert_eq!(
            parse_remote_plugins_json(Some(r#"[{"name":"accord-engine-cpu"}]"#)),
            vec!["accord-engine-cpu"]
        );
        assert!(parse_remote_plugins_json(None).is_empty());
        assert!(parse_remote_plugins_json(Some("not-json")).is_empty());
    }

    #[test]
    fn probe_remote_agent_decodes_extended_and_legacy_probe_payloads() {
        use accord_wire::{PeerCredentialPolicy, ReplayGuard};
        use std::thread;

        let secret = [0x42u8; 32];
        let cases = [
            // Extended Probe reply with incompatible protocol 0.5.0 and busy group.
            (
                r#"{"op":"probe","island_id":"mini_pc","cache_dir":"/tmp","has_engine_bin":true,"hardware_json":"{\"os\":\"linux\",\"arch\":\"x86_64\",\"cpu_threads\":8,\"os_page_bytes\":4096,\"ram_total_bytes\":34359738368,\"ram_free_bytes\":25769803776,\"disks\":[],\"gpus\":[],\"peers\":[]}","protocol_version":"0.5.0","accord_version":"0.5.0","plugins_json":"[\"accord-engine-cpu\"]","worker_busy":true,"active_group":"work"}"#,
                Some("0.5.0"),
                true,
                Some("work"),
                vec!["accord-engine-cpu"],
            ),
            // Legacy 0.6.0 Probe reply omitting all new optional fields.
            (
                r#"{"op":"probe","island_id":"mini_pc","cache_dir":"/tmp","has_engine_bin":true,"hardware_json":"{}"}"#,
                None,
                false,
                None,
                vec![],
            ),
        ];

        for (reply_json, exp_proto, exp_busy, exp_group, exp_plugins) in cases {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let payload_owned = reply_json.to_string();
            let srv = thread::spawn(move || {
                let (sock, _) = listener.accept().unwrap();
                let policy =
                    PeerCredentialPolicy::host_to_stage("host_main", "mini_pc", StageRole::Stage);
                let mut replay = ReplayGuard::new(16);
                let mut ch = AuthenticatedChannel::accept_responder(
                    sock,
                    &secret,
                    &policy,
                    FrameBounds::new(8192, 4, 4096, 16, 64).unwrap(),
                    &mut replay,
                )
                .unwrap();
                let (hdr, req) = ch.recv_frame().unwrap().unwrap();
                assert_eq!(hdr.op, WireOp::AgentRpc);
                assert_eq!(AgentControlReq::decode(req).unwrap(), AgentControlReq::Probe);
                ch.send_frame(WireOp::AgentRpc, 0, payload_owned.as_bytes())
                    .unwrap();
            });

            let res = probe_remote_agent(
                &addr.to_string(),
                "host_main",
                "mini_pc",
                &secret,
                Duration::from_secs(2),
                Duration::from_secs(8),
            )
            .unwrap();
            srv.join().unwrap();

            assert_eq!(res.protocol_version.as_deref(), exp_proto);
            assert_eq!(res.worker_busy, exp_busy);
            assert_eq!(res.active_group.as_deref(), exp_group);
            let plugins = parse_remote_plugins_json(res.plugins_json.as_deref());
            assert_eq!(plugins, exp_plugins);

            let compat = classify_version_compat(
                "0.6.0",
                "0.6.0",
                &["accord-engine-example".to_string()],
                res.protocol_version.as_deref(),
                res.accord_version.as_deref(),
                &plugins,
            );
            if exp_proto == Some("0.5.0") {
                assert!(matches!(compat, VersionCompat::Incompatible(_)));
            } else {
                assert_eq!(compat, VersionCompat::Compatible);
            }
        }
    }

    #[test]
    fn resolve_status_probe_timeouts_splits_connect_and_cold_probe_read() {
        assert_eq!(
            resolve_status_probe_timeouts(2_000),
            (Duration::from_millis(2_000), Duration::from_millis(8_000))
        );
        assert_eq!(
            resolve_status_probe_timeouts(500),
            (Duration::from_millis(500), Duration::from_millis(500))
        );
        assert_eq!(
            resolve_status_probe_timeouts(50),
            (Duration::from_millis(100), Duration::from_millis(100))
        );
        assert_eq!(
            resolve_status_probe_timeouts(5_000),
            (Duration::from_millis(5_000), Duration::from_millis(8_000))
        );
        assert_eq!(
            resolve_status_probe_timeouts(15_000),
            (Duration::from_millis(15_000), Duration::from_millis(15_000))
        );
    }

    #[test]
    fn probe_remote_agent_widens_read_timeout_beyond_connect_timeout_and_enforces_tight_limit() {
        use accord_wire::{PeerCredentialPolicy, ReplayGuard};
        use std::thread;

        let secret = [0x5Au8; 32];
        let reply = r#"{"op":"probe","island_id":"ipad_m3","cache_dir":"/tmp","has_engine_bin":true,"hardware_json":"{}"}"#;

        let spawn_delayed_probe_server = |delay: Duration| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let payload_owned = reply.to_string();
            let handle = thread::spawn(move || {
                let (sock, _) = listener.accept().unwrap();
                let policy =
                    PeerCredentialPolicy::host_to_stage("host_main", "ipad_m3", StageRole::Stage);
                let mut replay = ReplayGuard::new(16);
                let mut ch = AuthenticatedChannel::accept_responder(
                    sock,
                    &secret,
                    &policy,
                    FrameBounds::new(8192, 4, 4096, 16, 64).unwrap(),
                    &mut replay,
                )
                .unwrap();
                let (hdr, req) = ch.recv_frame().unwrap().unwrap();
                assert_eq!(hdr.op, WireOp::AgentRpc);
                assert_eq!(AgentControlReq::decode(req).unwrap(), AgentControlReq::Probe);
                thread::sleep(delay);
                let _ = ch.send_frame(WireOp::AgentRpc, 0, payload_owned.as_bytes());
            });
            (addr, handle)
        };

        // 1. Cold probe response takes longer than connect_timeout (150ms < 300ms),
        //    but finishes comfortably within widened read_timeout (1500ms) -> succeeds.
        let (addr_ok, srv_ok) = spawn_delayed_probe_server(Duration::from_millis(300));
        let ok_res = probe_remote_agent(
            &addr_ok.to_string(),
            "host_main",
            "ipad_m3",
            &secret,
            Duration::from_millis(150),
            Duration::from_millis(1_500),
        );
        srv_ok.join().unwrap();
        if let Err(err) = ok_res {
            panic!("cold probe within read_timeout must succeed: {err:#}");
        }

        // 2. Explicit tight read_timeout (150ms) fails when probe sleeps 450ms -> times out.
        let (addr_to, srv_to) = spawn_delayed_probe_server(Duration::from_millis(450));
        let err_res = probe_remote_agent(
            &addr_to.to_string(),
            "host_main",
            "ipad_m3",
            &secret,
            Duration::from_millis(150),
            Duration::from_millis(150),
        );
        srv_to.join().unwrap();
        assert!(err_res.is_err(), "probe exceeding explicit read_timeout must fail");
    }
}
