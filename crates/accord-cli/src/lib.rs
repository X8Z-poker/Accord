//! `accord-cli` library — core CLI command dispatch, Island Agent standby daemon, pairing,
//! keystore, hardware probe facade, and in-process worker embedding API.
//!
//! Role: exposes the `accord` CLI command runner (`run_cli`) alongside reusable library modules
//! (`agent_daemon`, `agent_rpc`, `inprocess_worker`, `keystore`, `link_cmd`, `cache_cmd`, `probe`)
//! so both the desktop `accord` binary and embedded mobile/iOS agents share one implementation.
//! Inputs: parsed CLI arguments or programmatic `ManagedAgentArgs` / `InProcessWorkerBackend`.
//! Outputs: executed CLI commands or running authenticated Island Agent instances.
//! Invariants: engine-neutral core; all `accord` binary commands and tests remain unchanged.

mod agent_auth;
mod agent_cmd;
pub mod agent_daemon;
mod agent_preauth;
pub mod agent_rpc;
mod auto_up;
mod auto_up_manual;
mod auto_up_prep;
mod auto_up_spawn;
pub mod cache_cmd;
mod chat_ui;
mod cli_args;
#[cfg(test)]
mod cluster_backend;
mod doctor_cmd;
mod down_cmd;
mod draft_plan;
mod fs_atomic;
mod gateway;
mod group_cmd;
pub mod inprocess_worker;
pub mod keystore;
pub mod link_cmd;
mod link_manage;
mod live_chat;
mod live_session;
pub mod local_cfg;
mod logs_cmd;
mod manual_plan;
mod model_cmd;
mod model_resolve;
pub mod pair_cmd;
mod pause_cmd;
mod pause_fleet;
pub mod plugin_caps;
mod plugin_cmd;
mod plugin_resolve;
pub mod probe;
mod run_state;
pub mod secrets;
mod setup_cmd;
mod signal;
mod stage_coalesce;
mod status_cmd;
mod status_watch;
mod term_style;
mod tui;
mod up_cluster_filter;
mod up_dispatch;
mod version_compat;
pub mod worker_launch;

#[cfg(test)]
mod cli_e2e_tests;
#[cfg(test)]
mod gateway_tests;
#[cfg(test)]
mod rel_cli_e2e_tests;
#[cfg(test)]
mod ux_e2e_tests;

use anyhow::Result;
use clap::Parser;
use cli_args::{
    CacheAction, Cli, Command, DevAction, GroupAction, LinkAction, ModelAction, PluginAction,
};

#[allow(unused_imports)]
pub(crate) use model_cmd::{execute_slice_command, verify_expected_digests};
#[cfg(test)]
pub(crate) use up_dispatch::{resolve_up_gateway_limits, resolve_up_selection_group};

/// Parse command-line arguments and execute the `accord` CLI command.
pub fn run_cli() -> Result<()> {
    let cli = Cli::parse();
    let Some(cmd) = cli.cmd else {
        // Bare `accord`: guide user to `setup` if local.toml is absent, else print concise help.
        let local_path = local_cfg::local_config_path()?;
        if !local_path.exists() {
            println!("Welcome to Accord! Running `accord setup` to initialize local.toml...");
            return setup_cmd::run_setup(setup_cmd::SetupArgs {
                group: "default".to_string(),
                non_interactive: false,
                force: false,
            });
        }
        println!("Accord — run `accord --help` for commands (`setup`, `link`, `group`, `up`, `status`, `ps`, `doctor`, `model`).");
        return Ok(());
    };

    match cmd {
        Command::Setup {
            group,
            non_interactive,
            force,
        } => setup_cmd::run_setup(setup_cmd::SetupArgs {
            group,
            non_interactive,
            force,
        })?,
        Command::Link {
            action,
            open,
            into_host,
            yes,
            group,
            bind,
            stage_port,
            expert_port,
            cache_dir,
            engine,
            non_interactive,
        } => match action {
            Some(LinkAction::Open {
                yes: y,
                bind: b,
                config,
                timeout,
                group: _,
            }) => link_cmd::run_link_open(link_cmd::LinkOpenArgs {
                auto_accept: y || yes,
                bind: b,
                config_override: config,
                max_accept: None,
                timeout_secs: timeout,
            })?,
            Some(LinkAction::Into {
                target,
                paircode,
                group: _,
                island,
                bind: b,
                stage_port: sp,
                expert_port: ep,
                cache_dir: cd,
                engine: into_engine,
                retry_secs,
            }) => link_cmd::run_link_into(link_cmd::LinkIntoArgs {
                target,
                code: paircode,
                island,
                bind: b,
                stage_port: sp.or(stage_port),
                expert_port: ep.or(expert_port),
                cache_dir: cd,
                engine_bin: into_engine.or(engine),
                retry_secs,
            })?,
            Some(LinkAction::Out { host, all, json }) => {
                link_manage::run_link_out(link_manage::LinkOutArgs {
                    island: host,
                    group: None,
                    all,
                    timeout_ms: 2000,
                    json,
                })?
            }
            Some(LinkAction::Rm {
                island,
                config,
                all,
                json,
            }) => link_manage::run_link_rm(link_manage::LinkRmArgs {
                island,
                config,
                all,
                json,
            })?,
            Some(LinkAction::Ls {
                group: g,
                config,
                json,
            }) => link_manage::run_link_ls(link_manage::LinkLsArgs {
                group: g.or(group),
                config,
                json,
            })?,
            None if open => link_cmd::run_link_open(link_cmd::LinkOpenArgs {
                auto_accept: yes,
                bind: (bind != std::net::SocketAddr::from(([0, 0, 0, 0], 30550))).then_some(bind),
                config_override: None,
                max_accept: None,
                timeout_secs: 300,
            })?,
            None if into_host.is_some() => link_cmd::run_link_into(link_cmd::LinkIntoArgs {
                target: into_host.unwrap(),
                code: None,
                island: None,
                bind,
                stage_port,
                expert_port,
                cache_dir,
                engine_bin: engine,
                retry_secs: 180,
            })?,
            None => link_cmd::run_link_default(
                link_cmd::LinkStandbyArgs {
                    bind,
                    stage_port,
                    expert_port,
                    cache_dir,
                    engine_bin: engine,
                },
                non_interactive,
            )?,
        },
        Command::Group {
            action,
            config,
            json,
        } => match action {
            None => group_cmd::run_group_ls(group_cmd::GroupLsArgs { config, json })?,
            Some(GroupAction::Ls {
                config: c,
                json: j,
            }) => group_cmd::run_group_ls(group_cmd::GroupLsArgs {
                config: c.or(config),
                json: j || json,
            })?,
            Some(GroupAction::Set {
                name,
                islands,
                config: c,
                json: j,
            }) => group_cmd::run_group_set(group_cmd::GroupSetArgs {
                name,
                islands,
                config: c.or(config),
                json: j || json,
            })?,
            Some(GroupAction::Use {
                name,
                config: c,
                json: j,
            }) => group_cmd::run_group_use(group_cmd::GroupUseArgs {
                name,
                config: c.or(config),
                json: j || json,
            })?,
            Some(GroupAction::Rm {
                name,
                config: c,
                json: j,
            }) => group_cmd::run_group_rm(group_cmd::GroupRmArgs {
                name,
                config: c.or(config),
                json: j || json,
            })?,
        },
        Command::Up(up_args) => up_dispatch::dispatch_up_command(*up_args)?,
        Command::Down {
            group,
            config,
            all,
            local,
            timeout_ms,
            json,
        } => down_cmd::run_down(down_cmd::DownArgs {
            group,
            config,
            all,
            local_only: local,
            timeout_ms,
            json,
        })?,
        Command::Pause { json } => pause_cmd::run_pause(json)?,
        Command::Resume { json } => pause_cmd::run_resume(json)?,
        Command::Status {
            config,
            group,
            local,
            units,
            versions,
            service,
            telemetry,
            all,
            watch,
            interval_ms,
            timeout_ms,
            json,
        } => status_cmd::run_status(status_cmd::StatusArgs {
            config,
            group,
            local_only: local,
            show_units: units,
            show_versions: versions,
            show_service: service,
            show_telemetry: telemetry,
            show_all: all,
            watch,
            interval_ms,
            timeout_ms,
            json,
        })?,
        Command::Ps { json } => status_watch::run_ps(json)?,
        Command::Logs {
            island,
            all,
            role,
            tail,
            follow,
            out,
            config,
            timeout_ms,
            json,
        } => logs_cmd::run_logs(logs_cmd::LogsArgs {
            island,
            all,
            role,
            tail,
            follow,
            out,
            config,
            timeout_ms,
            json,
        })?,
        Command::Plugin { action } => match action {
            PluginAction::Ls { json } => plugin_cmd::run_plugin_ls(json)?,
            PluginAction::Add { path, name, force } => {
                plugin_cmd::run_plugin_add(plugin_cmd::PluginAddArgs { path, name, force })?
            }
            PluginAction::Rm { name } => {
                plugin_cmd::run_plugin_rm(plugin_cmd::PluginRmArgs { name })?
            }
        },
        Command::Cache { action } => match action {
            CacheAction::Ls { json } => cache_cmd::run_cache_ls(json)?,
            CacheAction::Prune {
                older_than,
                all,
                dry_run,
                json,
            } => cache_cmd::run_cache_prune(cache_cmd::CachePruneArgs {
                older_than,
                all,
                dry_run,
                json,
            })?,
        },
        Command::Doctor {
            config,
            group,
            json,
        } => doctor_cmd::run_doctor(doctor_cmd::DoctorArgs {
            config,
            group,
            json,
        })?,
        Command::Model { action } => match action {
            ModelAction::Ls {
                config,
                group,
                json,
            } => model_cmd::run_model_ls(config.as_deref(), group.as_deref(), json)?,
            ModelAction::Add {
                alias,
                path,
                draft,
                mmproj,
                set_default,
                force,
                json,
            } => model_cmd::run_model_add(model_cmd::ModelAddArgs {
                alias,
                path,
                draft,
                mmproj,
                set_default,
                force,
                json,
            })?,
            ModelAction::Rm { alias, json } => model_cmd::run_model_rm(&alias, json)?,
            ModelAction::Default { alias, json } => model_cmd::run_model_default(&alias, json)?,
            ModelAction::Inspect {
                model,
                sha256,
                expect_sha256,
                json,
            } => model_cmd::run_model_inspect(&model, sha256, &expect_sha256, json)?,
            ModelAction::Plan {
                model,
                config,
                group,
                kv_per_layer,
                scratch_bytes,
                json,
            } => model_cmd::run_model_plan(
                &model,
                config.as_deref(),
                group.as_deref(),
                &kv_per_layer,
                &scratch_bytes,
                json,
            )?,
            ModelAction::Slice {
                model,
                first_layer,
                end_layer,
                role,
                out,
                overwrite,
            } => model_cmd::run_model_slice(&model, first_layer, end_layer, role, &out, overwrite)?,
        },
        Command::Dev { action } => match action {
            DevAction::Up { .. } => up_dispatch::dispatch_dev_up_command(action)?,
            DevAction::Agent {
                config,
                island,
                bind,
                engine_bin,
                engine_args,
                secret_file,
                secret_env,
                secret_stdin,
                dry_run,
            } => agent_cmd::run_agent(agent_cmd::AgentArgs {
                config,
                island,
                bind,
                engine_bin,
                engine_args,
                secret_file,
                secret_env,
                secret_stdin,
                dry_run,
            })?,
        },
    }
    Ok(())
}

#[cfg(test)]
mod doc_tests {
    use super::*;
    use accord_config::ClusterConfig;
    use std::path::PathBuf;

    #[test]
    fn gateway_limits_auto_track_ctx_32k_64k_128k_and_honor_explicit_overrides() {
        let empty = accord_config::GatewaySection::default();

        // 1. Auto-tracking at 32k, 64k (unblocks 48k!), 128k, and tiny ctx.
        for (ctx, exp_prompt, exp_out, exp_ctx) in [
            (32_768usize, 32_512usize, 32_768usize, 32_768usize),
            (65_536, 65_280, 65_536, 65_536),
            (131_072, 130_816, 131_072, 131_072),
            (256, 128, 256, 256),
            (1, 1, 1, 1),
        ] {
            let (mp, mo, mc) = resolve_up_gateway_limits(ctx, &empty);
            let resolved = auto_up::resolve_gateway_token_limits(ctx, mp, mo, mc, true).unwrap();
            assert_eq!(resolved, (exp_prompt, exp_out, exp_ctx), "ctx={ctx}");
            let cfg = gateway::GatewayConfig {
                max_prompt_tokens: resolved.0,
                max_output_tokens: resolved.1,
                max_context_tokens: resolved.2,
                ..gateway::GatewayConfig::default()
            };
            cfg.validate().unwrap();
        }

        // 2. Explicit `[gateway]` overrides are honored verbatim when within `--ctx`.
        let custom = accord_config::GatewaySection {
            max_prompt_tokens: Some(16_000),
            max_output_tokens: Some(2_048),
            max_context_tokens: Some(20_000),
            ..Default::default()
        };
        let (mp, mo, mc) = resolve_up_gateway_limits(65_536, &custom);
        assert_eq!(
            auto_up::resolve_gateway_token_limits(65_536, mp, mo, mc, true).unwrap(),
            (16_000, 2_048, 20_000)
        );

        // 3. Explicit `[gateway]` overrides larger than `--ctx` safely clamp instead of failing.
        let oversized = accord_config::GatewaySection {
            max_prompt_tokens: Some(100_000),
            max_output_tokens: Some(16_384),
            max_context_tokens: Some(131_072),
            ..Default::default()
        };
        let (mp2, mo2, mc2) = resolve_up_gateway_limits(8_192, &oversized);
        assert_eq!(
            auto_up::resolve_gateway_token_limits(8_192, mp2, mo2, mc2, true).unwrap(),
            (8_192, 8_192, 8_192)
        );
    }

    fn extract_toml_block(markdown: &str) -> String {
        let start = markdown
            .find("```toml\n")
            .or_else(|| markdown.find("```toml\r\n"))
            .expect("markdown must contain a ```toml code block");
        let after_fence = &markdown[start..];
        let body_start = after_fence.find('\n').unwrap() + 1;
        let rest = &after_fence[body_start..];
        let end = rest
            .find("\n```")
            .or_else(|| rest.find("\r\n```"))
            .expect("toml code block must be closed");
        rest[..end].to_string()
    }

    #[test]
    fn readme_and_readme_ja_config_examples_validate_and_match_cluster_toml() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let example = ClusterConfig::load_path(&root.join("examples").join("cluster.toml"))
            .expect("load examples/cluster.toml")
            .validate()
            .expect("validate examples/cluster.toml");
        for doc in ["README.md", "README.ja.md"] {
            let md = std::fs::read_to_string(root.join(doc)).expect(doc);
            let block = extract_toml_block(&md);
            let parsed = ClusterConfig::parse_accord_toml(&block)
                .unwrap_or_else(|e| panic!("{doc} toml failed to parse: {e:#}"))
                .validate()
                .unwrap_or_else(|e| panic!("{doc} toml failed to validate: {e:#}"));
            assert_eq!(parsed, example, "{doc} example TOML drifted from examples/cluster.toml");
        }
    }

    #[test]
    fn resolve_up_selection_group_handles_legacy_group_files_and_keeps_unknown_groups_fail_closed() {
        let legacy_toml = r#"
[cluster]
host = "host_main"
leader = "host_main.gpu1"

[islands.host_main]
address = "192.0.2.10:30550"
[islands.host_main.units]
gpu1_vram = { use = true, budget = "8GiB" }

[islands.worker_a]
address = "192.0.2.20:30550"
[islands.worker_a.units]
sys_ram = { use = true, budget = "8GiB", by = "cpu" }
"#;
        let norm = ClusterConfig::parse_accord_toml(legacy_toml)
            .unwrap()
            .validate()
            .unwrap();
        let legacy_default = PathBuf::from("/var/accord/groups/default.toml");
        let legacy_studio = PathBuf::from("/var/accord/groups/studio.toml");
        let modern_cluster = PathBuf::from("/var/accord/cluster.toml");

        assert_eq!(
            resolve_up_selection_group(None, Some("default"), Some(&legacy_default), Some(&norm)),
            None
        );
        assert_eq!(
            resolve_up_selection_group(None, Some("studio"), Some(&legacy_studio), Some(&norm)),
            None
        );
        assert_eq!(
            resolve_up_selection_group(None, Some("ghost"), Some(&legacy_default), Some(&norm))
                .as_deref(),
            Some("ghost")
        );
        assert_eq!(
            resolve_up_selection_group(None, Some("studio"), Some(&modern_cluster), Some(&norm))
                .as_deref(),
            Some("studio")
        );
        assert_eq!(
            resolve_up_selection_group(
                Some(&legacy_studio),
                Some("studio"),
                Some(&legacy_studio),
                Some(&norm)
            )
            .as_deref(),
            Some("studio")
        );
        assert_eq!(
            resolve_up_selection_group(None, Some("all"), Some(&legacy_default), Some(&norm))
                .as_deref(),
            Some("all")
        );
    }

    #[test]
    fn command_reference_docs_cover_every_public_cli_subcommand() {
        use clap::CommandFactory;

        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..");
        let cmd = Cli::command();
        let mut expected = Vec::new();
        for sub in cmd.get_subcommands() {
            if sub.is_hide_set() {
                continue;
            }
            let top = sub.get_name().to_string();
            expected.push(format!("accord {top}"));
            for nested in sub.get_subcommands() {
                if nested.is_hide_set() {
                    continue;
                }
                expected.push(format!("accord {top} {}", nested.get_name()));
            }
        }
        for doc in ["docs/COMMANDS.md", "docs/COMMANDS.ja.md"] {
            let text = std::fs::read_to_string(root.join(doc)).expect(doc);
            for needle in &expected {
                assert!(
                    text.contains(needle),
                    "{doc} is missing documentation for `{needle}`"
                );
            }
        }
    }
}
