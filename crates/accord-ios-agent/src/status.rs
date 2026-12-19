//! Agent status JSON snapshots, join payload serialization, and status polling for `accord-ios-agent`.
//!
//! Role: serializes `ManagedAgentServer` state and cache disk usage into NUL-free JSON payloads
//! for `accord_ios_agent_status_json` / `accord_ios_join_host`, and drives the optional status
//! polling thread when the Swift/C host registers `status_cb`.
//! Inputs: `&ManagedAgentServer` and `&Arc<CallbackSink>`.
//! Outputs: serialized JSON strings and an optional `JoinHandle<()>` for the background poller.
//! Invariants: poller exits promptly when `server.is_shutdown()` becomes true and never panics.

use crate::engine_bridge::CallbackSink;
use accord_cli::agent_daemon::ManagedAgentServer;
use accord_cli::cache_cmd::inspect_cache_dir;
use anyhow::{Context, Result};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime};

const CACHE_FALLBACK_TTL: Duration = Duration::from_secs(15);
const IDLE_STATUS_POLL_TICKS: usize = 10; // 10 * 50 ms = 500 ms
const BUSY_STATUS_POLL_TICKS: usize = 40; // 40 * 50 ms = 2000 ms

struct CachedCacheStats {
    dir: PathBuf,
    dir_mtime: Option<SystemTime>,
    scanned_at: Instant,
    bytes: u64,
    files: u64,
}

static CACHE_STATS_CACHE: OnceLock<Mutex<Option<CachedCacheStats>>> = OnceLock::new();

fn cached_cache_usage(cache_dir: &Path, skip_disk_walk: bool) -> (u64, u64) {
    let lock = CACHE_STATS_CACHE.get_or_init(|| Mutex::new(None));
    let dir_mtime = std::fs::metadata(cache_dir).and_then(|m| m.modified()).ok();
    let now = Instant::now();
    {
        let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref entry) = *guard
            && entry.dir == cache_dir
        {
            if skip_disk_walk {
                return (entry.bytes, entry.files);
            }
            let mtime_unchanged = dir_mtime.is_some() && entry.dir_mtime == dir_mtime;
            let ttl_valid = dir_mtime.is_none()
                && now.saturating_duration_since(entry.scanned_at) < CACHE_FALLBACK_TTL;
            if mtime_unchanged || ttl_valid {
                return (entry.bytes, entry.files);
            }
        }
    }

    let (bytes, files) = match inspect_cache_dir(cache_dir, SystemTime::now()) {
        Ok(rep) => (
            rep.total_bytes,
            (rep.slice_count + rep.temp_count + rep.other_count) as u64,
        ),
        Err(_) => (0, 0),
    };
    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(CachedCacheStats {
        dir: cache_dir.to_path_buf(),
        dir_mtime,
        scanned_at: now,
        bytes,
        files,
    });
    (bytes, files)
}

#[derive(Serialize)]
struct AgentStatusPayload {
    running: bool,
    listen_addr: String,
    island_id: String,
    paired_hosts: Vec<String>,
    worker_busy: bool,
    active_host: Option<String>,
    active_worker_role: Option<&'static str>,
    stage_port: Option<u16>,
    expert_port: Option<u16>,
    cache_bytes: u64,
    cache_files: u64,
}

#[derive(Serialize)]
pub(crate) struct JoinResultPayload {
    pub(crate) island_id: String,
    pub(crate) host_id: String,
    pub(crate) paired_hosts: Vec<String>,
}

pub(crate) fn build_agent_status_json(server: &ManagedAgentServer) -> Result<String> {
    build_agent_status_json_inner(server, false)
}

fn build_agent_status_json_inner(
    server: &ManagedAgentServer,
    defer_cache_walk_when_busy: bool,
) -> Result<String> {
    let (worker_busy, active_host, active_worker_role) = server.active_worker_snapshot();
    let (cache_bytes, cache_files) =
        cached_cache_usage(server.default_cache_dir(), defer_cache_walk_when_busy && worker_busy);
    let payload = AgentStatusPayload {
        running: !server.is_shutdown(),
        listen_addr: server.local_addr().to_string(),
        island_id: server.current_island_id(),
        paired_hosts: server.paired_host_names(),
        worker_busy,
        active_host,
        active_worker_role,
        stage_port: server.stage_port_override(),
        expert_port: server.expert_port_override(),
        cache_bytes,
        cache_files,
    };
    serde_json::to_string(&payload).context("serialize agent status JSON")
}

pub(crate) fn spawn_status_thread(
    server: &Arc<ManagedAgentServer>,
    callbacks: &Arc<CallbackSink>,
) -> Result<Option<JoinHandle<()>>> {
    if !callbacks.has_status_cb() {
        return Ok(None);
    }
    let srv_st = Arc::clone(server);
    let cb_st = Arc::clone(callbacks);
    let handle = std::thread::Builder::new()
        .name("accord-ios-status".into())
        .spawn(move || {
            let mut last_json = String::new();
            while !srv_st.is_shutdown() {
                let (worker_busy, _, _) = srv_st.active_worker_snapshot();
                if let Ok(json) = build_agent_status_json_inner(&srv_st, true)
                    && json != last_json
                {
                    cb_st.emit_status(&json);
                    last_json = json;
                }
                let ticks = if worker_busy {
                    BUSY_STATUS_POLL_TICKS
                } else {
                    IDLE_STATUS_POLL_TICKS
                };
                for _ in 0..ticks {
                    if srv_st.is_shutdown() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(50));
                }
            }
        })
        .context("failed to spawn accord-ios-status thread")?;
    Ok(Some(handle))
}
