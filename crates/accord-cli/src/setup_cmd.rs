//! `accord setup` — interactive (or `--non-interactive`) local configuration wizard writing
//! `<ACCORD_HOME>/local.toml` and `<ACCORD_HOME>/groups/<group>.toml`.

use crate::keystore::accord_default_cache_dir;
use crate::local_cfg::{
    group_config_path, load_local_config, local_config_path, save_local_config,
};
use crate::pair_cmd::{InitArgs, run_init};
use crate::plugin_caps::discover_trusted_plugins;
use crate::probe::{LocalProbeReport, run_local_probe};
use crate::tui::{is_interactive_tty, prompt_confirm, prompt_line};
use accord_config::ModelEntry;
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::time::Duration;

pub struct SetupArgs {
    pub group: String,
    pub non_interactive: bool,
    pub force: bool,
}

pub fn run_setup(args: SetupArgs) -> Result<()> {
    let mut local = load_local_config()?;
    let plugins = discover_trusted_plugins();

    if !args.non_interactive && is_interactive_tty() {
        println!("Accord Setup — local machine configuration");
        println!("  Local config : {}", local_config_path()?.display());
        if plugins.is_empty() {
            println!("  Plugins found: (none yet)");
            println!("  {}", crate::plugin_cmd::missing_plugin_hint());
        } else {
            let names: Vec<&str> = plugins.iter().map(|p| p.name.as_str()).collect();
            println!("  Plugins found: {}", names.join(", "));
        }
        println!();

        let eng = prompt_line(
            "Default engine plugin (`auto` or any `accord-engine-*` name)",
            Some(&local.local.engine),
        )?;
        let backend = prompt_line(
            "Default backend (auto, cuda, metal, vulkan, hip, opencl, hexagon, cpu)",
            Some(&local.local.backend),
        )?;
        local.local.engine = eng;
        local.local.backend = backend;

        if prompt_confirm("Register a local GGUF model alias now?", local.models.is_empty())? {
            let alias = prompt_line("Model alias (e.g. my-model)", Some("default"))?;
            let path_raw = prompt_line("Path to .gguf (or first shard)", None)?;
            if !path_raw.trim().is_empty() {
                let draft_raw = prompt_line("Optional draft model .gguf (leave empty for none)", None)?;
                let entry = ModelEntry {
                    path: PathBuf::from(path_raw.trim()),
                    draft: (!draft_raw.trim().is_empty())
                        .then(|| PathBuf::from(draft_raw.trim())),
                    mmproj: None,
                };
                local.models.insert(alias.clone(), entry);
                if local.default_model.is_none()
                    || prompt_confirm(&format!("Set `{alias}` as default_model?"), true)?
                {
                    local.default_model = Some(alias);
                }
            }
        }
    }

    let saved_local = save_local_config(&local)?;
    println!("Saved local configuration -> {}", saved_local.display());
    if plugins.is_empty() && (args.non_interactive || !is_interactive_tty()) {
        println!("{}", crate::plugin_cmd::missing_plugin_hint());
    }

    let group_path = group_config_path(&args.group)?;
    if !group_path.exists() || args.force {
        let _ = accord_default_cache_dir()?;
        let hw = run_local_probe(&[], &[], Duration::from_secs(1))?;
        maybe_init_group_for_hardware(&group_path, &hw, || {
            run_init(InitArgs {
                config: group_path.clone(),
                force: true,
            })
        })?;
    } else {
        println!(
            "Kept existing group config -> {} (pass --force to regenerate)",
            group_path.display()
        );
    }
    Ok(())
}

/// Skip automatic Host GPU group synthesis cleanly on 0-GPU / CPU-only machines while keeping
/// `synthesize_host_config_toml`'s fail-closed invariant intact.
pub(crate) fn maybe_init_group_for_hardware<F>(
    group_path: &Path,
    hw: &LocalProbeReport,
    init_fn: F,
) -> Result<bool>
where
    F: FnOnce() -> Result<()>,
{
    if hw.gpus.is_empty() {
        println!(
            "No local GPU/APU detected; skipped Host group config synthesis ({}).",
            group_path.display()
        );
        println!(
            "Hint: for a CPU-only worker, run `accord link into <host> [paircode]` \
             or configure a `sys_ram = {{ use = true, by = \"cpu\" }}` unit manually."
        );
        return Ok(false);
    }
    init_fn()?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pair_cmd::synthesize_host_config_toml;
    use crate::probe::{GpuDeviceReport, GpuGenId, GpuVendor};
    use std::net::SocketAddr;

    fn sample_probe(gpus: Vec<GpuDeviceReport>) -> LocalProbeReport {
        LocalProbeReport {
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_threads: 8,
            os_page_bytes: 4096,
            cpu: None,
            ram_total_bytes: 32 * 1024 * 1024 * 1024,
            ram_free_bytes: 24 * 1024 * 1024 * 1024,
            disks: vec![],
            gpus,
            peers: vec![],
        }
    }

    #[test]
    fn setup_skips_host_group_synthesis_on_zero_gpu_machine_while_init_stays_fail_closed() {
        let cpu_only = sample_probe(vec![]);
        let mut called = false;
        let synthesized = maybe_init_group_for_hardware(
            Path::new("default.toml"),
            &cpu_only,
            || {
                called = true;
                Ok(())
            },
        )
        .unwrap();
        assert!(!synthesized);
        assert!(!called, "run_init must be skipped cleanly when 0 GPUs are detected");

        // Fail-closed invariant of synthesize_host_config_toml remains intact.
        let addr: SocketAddr = "127.0.0.1:30550".parse().unwrap();
        assert!(synthesize_host_config_toml("host_main", addr, &cpu_only, Path::new("/tmp")).is_err());

        // Machines with a real GPU proceed normally.
        let with_gpu = sample_probe(vec![GpuDeviceReport {
            id: "gpu1".into(),
            uuid: String::new(),
            pci_bus_id: "0000:01:00.0".into(),
            name: "Test GPU".into(),
            vram_total_bytes: 16 * 1024 * 1024 * 1024,
            vram_free_bytes: 14 * 1024 * 1024 * 1024,
            adapter_id: "cuda:0".into(),
            backend: "cuda".into(),
            device_index: 0,
            vendor: GpuVendor::Nvidia,
            gen_id: GpuGenId::NvidiaAda,
            is_unified_memory: false,
            est_bw_bps: 672_000_000_000,
            has_dp4: true,
            subgroup_size: 32,
        }]);
        let synthesized_gpu = maybe_init_group_for_hardware(
            Path::new("default.toml"),
            &with_gpu,
            || {
                called = true;
                Ok(())
            },
        )
        .unwrap();
        assert!(synthesized_gpu);
        assert!(called);
    }
}
