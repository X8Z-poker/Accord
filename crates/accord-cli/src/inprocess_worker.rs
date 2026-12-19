//! In-process stage worker backend abstraction for embedded Accord Island Agent hosts (e.g. iOS).
//!
//! Role: defines `InProcessWorkerHandle` and `InProcessWorkerBackend` so `ManagedAgentServer` can
//! probe engine capabilities/hardware and run authenticated stage workers on an in-process thread
//! without spawning OS subprocesses or writing secret handoff files.
//! Inputs: `argv`, derived `edge_secret_hex`, shared `AtomicU8` cooperative stop flag, and cache dir.
//! Outputs: `InProcessWorkerHandle` with RAII stop-and-join cleanup and merged `LocalProbeReport`.
//! Invariants: `stop_and_join` is idempotent and runs on `Drop` so GPU/Metal resources are released
//! deterministically; `probe_inprocess_backend` never spawns external plugin processes.

use crate::plugin_caps::{DiscoveredPlugin, PluginCapabilities};
use crate::probe::{LocalProbeReport, ProbeOptions, run_local_probe_with_options};
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Running in-process stage worker thread state with cooperative stop flag and RAII join.
pub struct InProcessWorkerHandle {
    pub stop_flag: Arc<AtomicU8>,
    pub exited: Arc<AtomicBool>,
    pub exit_code: Arc<AtomicI32>,
    pub last_error: Arc<Mutex<Option<String>>>,
    pub join: Option<std::thread::JoinHandle<()>>,
}

impl InProcessWorkerHandle {
    /// Non-blocking liveness probe returning `true` once the worker thread has finished.
    pub fn has_exited(&self) -> bool {
        self.exited.load(Ordering::Acquire)
    }

    /// Last recorded return code from the in-process worker entrypoint.
    pub fn exit_code(&self) -> i32 {
        self.exit_code.load(Ordering::Acquire)
    }

    /// Optional error message reported by the in-process worker entrypoint.
    pub fn last_error_message(&self) -> Option<String> {
        self.last_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Signal cooperative stop (`stop_flag = 1`) and join the worker thread idempotently.
    pub fn stop_and_join(&mut self) {
        self.stop_flag.store(1, Ordering::Release);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for InProcessWorkerHandle {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

/// Engine-neutral in-process worker backend plugged into `ManagedAgentServer`.
pub trait InProcessWorkerBackend: Send + Sync + 'static {
    fn plugin_name(&self) -> &str;
    fn capabilities_json(&self) -> Result<String>;
    fn probe_json(&self) -> Result<String>;
    fn start_worker(
        &self,
        argv: Vec<String>,
        edge_secret_hex: String,
        stop_flag: Arc<AtomicU8>,
    ) -> Result<InProcessWorkerHandle>;

    /// Optional strictly on-demand telemetry override for embedded hosts (e.g. iOS).
    fn collect_telemetry(
        &self,
        _req: &accord_wire::AgentTelemetryReq,
    ) -> Option<accord_wire::AgentTelemetryRsp> {
        None
    }
}

/// Query an in-process backend's capabilities and hardware probe without spawning any subprocesses.
pub(crate) fn probe_inprocess_backend(
    backend: &dyn InProcessWorkerBackend,
    cache_dir: &Path,
) -> Result<(LocalProbeReport, Vec<DiscoveredPlugin>)> {
    let plugin_name = backend.plugin_name().to_string();
    let virtual_path = PathBuf::from(format!("inprocess://{plugin_name}"));

    let discovered = match backend.capabilities_json() {
        Ok(raw_caps) => match serde_json::from_str::<PluginCapabilities>(raw_caps.trim()) {
            Ok(caps) => DiscoveredPlugin {
                name: plugin_name,
                path: virtual_path,
                capabilities: Some(caps),
                note: None,
            },
            Err(err) => DiscoveredPlugin {
                name: plugin_name,
                path: virtual_path,
                capabilities: None,
                note: Some(format!("invalid in-process capabilities JSON: {err}")),
            },
        },
        Err(err) => DiscoveredPlugin {
            name: plugin_name,
            path: virtual_path,
            capabilities: None,
            note: Some(format!("in-process capabilities query failed: {err}")),
        },
    };

    let mut extra_raw_probes = Vec::new();
    if let Ok(raw_probe_json) = backend.probe_json()
        && let Ok(parsed) = accord_probe::parse_raw_engine_probe(raw_probe_json.as_bytes())
    {
        extra_raw_probes.push(parsed);
    }

    let mut hw = run_local_probe_with_options(
        &[cache_dir.to_path_buf()],
        &[],
        Duration::from_secs(1),
        &ProbeOptions {
            engine_bin: None,
            trusted_plugin_dir: None,
            plugin_timeout: None,
            disable_plugins: true,
            extra_raw_probes,
        },
    )?;
    let reclaimable = crate::auto_up_prep::dir_existing_gguf_bytes(cache_dir);
    if let Some(d) = hw.disks.first_mut() {
        d.free_bytes = d.free_bytes.saturating_add(reclaimable).min(d.total_bytes);
    }

    Ok((hw, vec![discovered]))
}
