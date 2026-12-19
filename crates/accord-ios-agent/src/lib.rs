//! Single-staticlib C-ABI bridge embedding Accord Island Agent and `accord-wire-c` for iOS/iPadOS.
//!
//! Role: exposes the 10 C-ABI entrypoints declared in `include/accord_ios_agent.h` alongside all 9
//! re-exported `accord-wire-c` C-ABI v4 symbols (`acrd_cabi_version`, `acrd_serve_stage_tcp`,
//! `acrd_serve_expert_tcp`, and `acrd_expert_client_{connect,destroy,assign,load,eval_begin,eval_finish}`)
//! so mobile apps link exactly one Rust static library with zero duplicate Rust `std` symbols.
//! Inputs: C-ABI strings, `accord_ios_engine_vtable_t`, and opaque `accord_ios_agent_handle_t`.
//! Outputs: NUL-terminated JSON payloads, return codes (`0`, `-1`, `-2`), and RAII agent handles.
//! Invariants: every `extern "C"` entrypoint guards panics with `catch_unwind`, validates pointers
//! and ABI headers before dereferencing, and stops/joins worker threads cleanly on shutdown.

mod engine_bridge;
pub mod ffi_types;
mod maintenance;
pub mod memory_diag;
mod status;
mod telemetry;

pub use accord_wire_c::{
    acrd_cabi_version, acrd_expert_client_assign, acrd_expert_client_connect,
    acrd_expert_client_destroy, acrd_expert_client_eval_begin, acrd_expert_client_eval_finish,
    acrd_expert_client_load, acrd_serve_expert_tcp, acrd_serve_stage_tcp,
};
pub use ffi_types::{
    ACCORD_IOS_AGENT_ABI_VERSION, AccordIosAbiHeader, AccordIosEngineVtable, AccordIosGetJsonFn,
    AccordIosLogCb, AccordIosRunWorkerFn, AccordIosStatusCb,
};
pub use telemetry::{
    ACCORD_IOS_LOG_ROLE_AGENT, ACCORD_IOS_LOG_ROLE_ALL, ACCORD_IOS_LOG_ROLE_EXPERT,
    ACCORD_IOS_LOG_ROLE_STAGE, accord_ios_agent_push_log, accord_ios_agent_set_device_telemetry,
};

use accord_cli::agent_daemon::{ManagedAgentArgs, ManagedAgentServer};
use accord_cli::inprocess_worker::InProcessWorkerBackend;
use accord_cli::keystore::{
    accord_default_cache_dir, is_safe_ident, set_accord_home_override,
};
use accord_cli::link_cmd::join_host_from_worker_inprocess;
use accord_cli::pair_cmd::DEFAULT_AGENT_PORT;
use accord_wire::AgentLogRing;
use accord_wire_c::{
    AcrdExpertAssignReq, AcrdExpertAssignRsp, AcrdExpertClient, AcrdExpertClientConfig,
    AcrdExpertEvalReq, AcrdExpertHello, AcrdExpertLoadReq, AcrdExpertLoadRsp,
    AcrdExpertServerCallbacks, AcrdServerConfig, AcrdStageCallbacks, AcrdStageConfig,
};
use anyhow::{Context, Result, ensure};
use engine_bridge::{CAbiEngineBackend, CallbackSink};
use ffi_types::{
    read_optional_c_str, read_required_c_str, resolve_ios_stage_port, write_c_err,
    write_c_out_optional, write_c_out_with_len,
};
use maintenance::{ActiveAgentGuard, clear_stage_cache_dir, unlink_all_hosts_and_clean_temps};
use status::{JoinResultPayload, build_agent_status_json, spawn_status_thread};
use std::ffi::{c_char, c_int, c_void};
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::AtomicU8;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

// Ensure the `staticlib` archive always retains all 9 `accord-wire-c` C-ABI v4 symbols.
#[used]
static _KEEP_ACRD_CABI_VERSION: extern "C" fn() -> u32 = acrd_cabi_version;
#[used]
static _KEEP_ACRD_SERVE_STAGE_TCP: unsafe extern "C" fn(
    *const AcrdServerConfig, *const AcrdStageConfig, *const AcrdStageCallbacks, *const AtomicU8,
) -> i32 = acrd_serve_stage_tcp;
#[used]
static _KEEP_ACRD_SERVE_EXPERT_TCP: unsafe extern "C" fn(
    *const AcrdServerConfig, *const AcrdExpertServerCallbacks, *const AtomicU8,
) -> i32 = acrd_serve_expert_tcp;
#[used]
static _KEEP_ACRD_EXPERT_CLIENT_CONNECT: unsafe extern "C" fn(
    *const AcrdExpertClientConfig, *mut AcrdExpertHello, *mut c_char, usize,
) -> *mut AcrdExpertClient = acrd_expert_client_connect;
#[used]
static _KEEP_ACRD_EXPERT_CLIENT_DESTROY: unsafe extern "C" fn(*mut AcrdExpertClient) =
    acrd_expert_client_destroy;
#[used]
static _KEEP_ACRD_EXPERT_CLIENT_ASSIGN: unsafe extern "C" fn(
    *mut AcrdExpertClient, *const AcrdExpertAssignReq, *mut AcrdExpertAssignRsp, *mut c_char, usize,
) -> i32 = acrd_expert_client_assign;
#[used]
static _KEEP_ACRD_EXPERT_CLIENT_LOAD: unsafe extern "C" fn(
    *mut AcrdExpertClient, *const AcrdExpertLoadReq, *mut AcrdExpertLoadRsp, *mut c_char, usize,
) -> i32 = acrd_expert_client_load;
#[used]
static _KEEP_ACRD_EXPERT_CLIENT_EVAL_BEGIN: unsafe extern "C" fn(
    *mut AcrdExpertClient, *const AcrdExpertEvalReq, *mut c_char, usize,
) -> i32 = acrd_expert_client_eval_begin;
#[used]
static _KEEP_ACRD_EXPERT_CLIENT_EVAL_FINISH: unsafe extern "C" fn(
    *mut AcrdExpertClient, *mut f32, u16, *mut u32, *mut u32, *mut c_char, usize,
) -> i32 = acrd_expert_client_eval_finish;

/// Opaque handle backing `accord_ios_agent_handle_t*`.
pub struct AccordIosAgentHandle {
    server: Arc<ManagedAgentServer>,
    #[allow(dead_code)]
    log_ring: AgentLogRing,
    serve_thread: Mutex<Option<JoinHandle<()>>>,
    status_thread: Mutex<Option<JoinHandle<()>>>,
    callbacks: Arc<CallbackSink>,
    _active_guard: ActiveAgentGuard,
}

/// Configure the writable Accord home directory inside the app container without mutating env vars.
///
/// # Safety
/// `home_dir_utf8` must be a valid NUL-terminated UTF-8 string. If `err_buf` is non-null and
/// `err_cap > 0`, it must point to `err_cap` writable bytes.
// SAFETY: Exported C-ABI symbol matching `include/accord_ios_agent.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn accord_ios_set_home_dir(
    home_dir_utf8: *const c_char,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let res: Result<()> = (|| {
            // SAFETY: Caller guarantees `home_dir_utf8` is null or a valid NUL-terminated C string.
            let raw = unsafe { read_required_c_str(home_dir_utf8, "home_dir_utf8")? };
            let trimmed = raw.trim();
            ensure!(!trimmed.is_empty(), "home_dir_utf8 must not be empty");
            let path = PathBuf::from(trimmed);
            fs::create_dir_all(&path)
                .with_context(|| format!("failed to create home dir {}", path.display()))?;
            ensure!(
                path.is_dir(),
                "home_dir_utf8 {} is not a directory",
                path.display()
            );
            set_accord_home_override(Some(path));
            Ok(())
        })();
        match res {
            Ok(()) => 0,
            Err(e) => {
                // SAFETY: Caller guarantees `err_buf` has `err_cap` writable bytes when non-null.
                unsafe { write_c_err(err_buf, err_cap, &format!("{e:#}")) };
                -1
            }
        }
    }))
    .unwrap_or(-2)
}

/// Query physical RAM, `os_proc_available_memory()`, safety-capped budget, and missing-entitlement flag.
///
/// # Safety
/// If `out_buf` is non-null and `out_cap > 0`, it must point to `out_cap` writable bytes.
/// If `out_len` is non-null, it must be aligned and writable for `usize`.
// SAFETY: Exported C-ABI symbol matching `include/accord_ios_agent.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn accord_ios_memory_diag_json(
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let res: Result<()> = (|| {
            let diag = memory_diag::query_memory_diag()?;
            let json = serde_json::to_string(&diag).context("serialize memory diag JSON")?;
            // SAFETY: `out_buf`, `out_cap`, and `out_len` validity are upheld by caller contract.
            unsafe { write_c_out_with_len(out_buf, out_cap, out_len, &json) }
        })();
        if res.is_ok() { 0 } else { -1 }
    }))
    .unwrap_or(-2)
}

/// Pair this worker with an open Accord Host (`accord link open`) and persist `agent_state.json`.
///
/// # Safety
/// `host_addr_utf8` and `join_code_utf8` must be valid NUL-terminated UTF-8 strings; `island_name_utf8`
/// may be null or a valid C string; output/error buffers must have their declared capacities when non-null.
// SAFETY: Exported C-ABI symbol matching `include/accord_ios_agent.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn accord_ios_join_host(
    host_addr_utf8: *const c_char,
    join_code_utf8: *const c_char,
    island_name_utf8: *const c_char,
    agent_listen_port: u16,
    out_result_json: *mut c_char,
    out_cap: usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let res: Result<()> = (|| {
            // SAFETY: Caller guarantees valid NUL-terminated C strings or null for optional args.
            let host_addr = unsafe { read_required_c_str(host_addr_utf8, "host_addr_utf8")? };
            // SAFETY: Caller guarantees valid NUL-terminated C string.
            let join_code = unsafe { read_required_c_str(join_code_utf8, "join_code_utf8")? };
            // SAFETY: Caller guarantees null or valid NUL-terminated C string.
            let island_opt = unsafe { read_optional_c_str(island_name_utf8, "island_name_utf8")? };
            if let Some(ref id) = island_opt {
                ensure!(is_safe_ident(id), "invalid island_name {id:?}");
            }
            let listen_port = if agent_listen_port == 0 {
                DEFAULT_AGENT_PORT
            } else {
                agent_listen_port
            };
            let cache_dir = accord_default_cache_dir()?;
            let state = join_host_from_worker_inprocess(
                host_addr.trim(),
                join_code.trim(),
                island_opt.as_deref(),
                listen_port,
                &cache_dir,
            )?;
            let paired_hosts: Vec<String> = state.hosts.keys().cloned().collect();
            let result_json = serde_json::to_string(&JoinResultPayload {
                island_id: state.island_id.clone(),
                host_id: state.host_id.clone(),
                paired_hosts,
            })
            .context("serialize join result JSON")?;
            // SAFETY: Caller guarantees `out_result_json` has `out_cap` writable bytes when non-null.
            unsafe { write_c_out_optional(out_result_json, out_cap, &result_json) }
        })();
        match res {
            Ok(()) => 0,
            Err(e) => {
                // SAFETY: Caller guarantees `err_buf` has `err_cap` writable bytes when non-null.
                unsafe { write_c_err(err_buf, err_cap, &format!("{e:#}")) };
                -1
            }
        }
    }))
    .unwrap_or(-2)
}

/// Start an embedded `ManagedAgentServer` backed by the caller's in-process engine vtable.
///
/// # Safety
/// `engine` must point to a valid, ABI-stamped `accord_ios_engine_vtable_t`. Its `user_ctx`,
/// function pointers, and `log_cb`/`status_cb`/`cb_ctx` must remain valid until
/// `accord_ios_agent_stop` returns on the handle produced by this function.
// SAFETY: Exported C-ABI symbol matching `include/accord_ios_agent.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn accord_ios_agent_start(
    bind_addr_utf8: *const c_char,
    island_name_utf8: *const c_char,
    stage_port_override: u16,
    expert_port_override: u16,
    engine: *const AccordIosEngineVtable,
    log_cb: Option<AccordIosLogCb>,
    status_cb: Option<AccordIosStatusCb>,
    cb_ctx: *mut c_void,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut AccordIosAgentHandle {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let res: Result<Box<AccordIosAgentHandle>> = (|| {
            let callbacks = Arc::new(CallbackSink::new(log_cb, status_cb, cb_ctx));
            // SAFETY: `CAbiEngineBackend::from_raw` validates non-null, alignment, `abi_version`,
            // and `struct_size` before reading `AccordIosEngineVtable`.
            let backend: Arc<dyn InProcessWorkerBackend> =
                Arc::new(unsafe { CAbiEngineBackend::from_raw(engine, Arc::clone(&callbacks))? });

            // SAFETY: Caller guarantees null or valid NUL-terminated C string.
            let bind_str = unsafe { read_optional_c_str(bind_addr_utf8, "bind_addr_utf8")? }
                .unwrap_or_else(|| format!("0.0.0.0:{DEFAULT_AGENT_PORT}"));
            let bind: SocketAddr = bind_str
                .parse()
                .with_context(|| format!("invalid bind_addr_utf8 {bind_str:?}"))?;
            // SAFETY: Caller guarantees null or valid NUL-terminated C string.
            let island = unsafe { read_optional_c_str(island_name_utf8, "island_name_utf8")? };
            let stage_port = resolve_ios_stage_port(bind.port(), stage_port_override);
            let expert_port = (expert_port_override != 0).then_some(expert_port_override);
            if let (Some(sp), Some(ep)) = (stage_port, expert_port) {
                ensure!(
                    sp != ep,
                    "expert_port ({ep}) must differ from effective stage_port ({sp})"
                );
            }
            let active_guard = ActiveAgentGuard::enter();

            let srv = ManagedAgentServer::bind(ManagedAgentArgs {
                island,
                bind,
                engine_bin: None,
                cache_dir: Some(accord_default_cache_dir()?),
                secret_file: None,
                secret_env: None,
                secret_stdin: false,
                join: None,
                join_code: None,
                join_code_stdin: false,
            })?
            .with_stage_port(stage_port)?
            .with_expert_port(expert_port)?
            .with_inprocess_backend(backend);

            let server = Arc::new(srv);
            telemetry::attach_active_rpc_state(server.rpc_state().clone());
            let log_ring = server.log_ring().clone();
            let listen_str = server.local_addr().to_string();
            callbacks.emit_log(0, &format!("Accord iOS Agent listening on {listen_str}"));

            let srv_bg = Arc::clone(&server);
            let cb_bg = Arc::clone(&callbacks);
            let serve_thread = match std::thread::Builder::new()
                .name("accord-ios-agent".into())
                .spawn(move || {
                    engine_bridge::boost_ios_qos_user_interactive();
                    if let Err(err) = srv_bg.serve_until_shutdown() {
                        cb_bg.emit_log(2, &format!("Accord agent loop error: {err:#}"));
                    }
                })
                .context("failed to spawn accord-ios-agent thread")
            {
                Ok(th) => th,
                Err(err) => {
                    telemetry::detach_active_rpc_state();
                    return Err(err);
                }
            };

            let status_thread = match spawn_status_thread(&server, &callbacks) {
                Ok(th) => th,
                Err(err) => {
                    callbacks.mark_stopped();
                    server.request_shutdown();
                    let _ = serve_thread.join();
                    telemetry::detach_active_rpc_state();
                    return Err(err);
                }
            };

            Ok(Box::new(AccordIosAgentHandle {
                server,
                log_ring,
                serve_thread: Mutex::new(Some(serve_thread)),
                status_thread: Mutex::new(status_thread),
                callbacks,
                _active_guard: active_guard,
            }))
        })();
        match res {
            Ok(boxed) => Box::into_raw(boxed),
            Err(e) => {
                // SAFETY: Caller guarantees `err_buf` has `err_cap` writable bytes when non-null.
                unsafe { write_c_err(err_buf, err_cap, &format!("{e:#}")) };
                std::ptr::null_mut()
            }
        }
    }))
    .unwrap_or(std::ptr::null_mut())
}

/// Snapshot current agent status JSON into `(out_buf, out_cap, out_len)`.
///
/// # Safety
/// `handle` must be a live handle returned by `accord_ios_agent_start` that has not yet been
/// passed to `accord_ios_agent_stop`. Output buffers must satisfy their declared capacities.
// SAFETY: Exported C-ABI symbol matching `include/accord_ios_agent.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn accord_ios_agent_status_json(
    handle: *const AccordIosAgentHandle,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let res: Result<()> = (|| {
            ensure!(
                !handle.is_null() && handle.is_aligned(),
                "accord_ios_agent_handle_t pointer is null or unaligned"
            );
            // SAFETY: `handle` is verified non-null and aligned and caller guarantees it is live.
            let agent = unsafe { &*handle };
            let json = build_agent_status_json(&agent.server)?;
            // SAFETY: Caller guarantees `out_buf`/`out_cap`/`out_len` validity.
            unsafe { write_c_out_with_len(out_buf, out_cap, out_len, &json) }
        })();
        if res.is_ok() { 0 } else { -1 }
    }))
    .unwrap_or(-2)
}

/// Gracefully shut down the agent, stop/join any active in-process worker, and free `handle`.
///
/// # Safety
/// `handle` must be null or a valid pointer returned by `accord_ios_agent_start` that has not
/// previously been stopped/freed. After this call returns, `handle` must not be used again.
// SAFETY: Exported C-ABI symbol matching `include/accord_ios_agent.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn accord_ios_agent_stop(handle: *mut AccordIosAgentHandle) {
    if handle.is_null() || !handle.is_aligned() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: `handle` was created via `Box::into_raw` in `accord_ios_agent_start`, checked
        // non-null and aligned, and caller transfers sole ownership back for cleanup.
        let agent = unsafe { Box::from_raw(handle) };
        agent.callbacks.emit_log(0, "Stopping Accord iOS Agent");
        agent.callbacks.mark_stopped();
        agent.server.request_shutdown();
        if let Some(th) = agent
            .serve_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = th.join();
        }
        if let Some(th) = agent
            .status_thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = th.join();
        }
        telemetry::detach_active_rpc_state();
        drop(agent);
    }));
}

/// Prune all Accord-managed cached stage slices and temporary upload artifacts.
///
/// # Safety
/// If `out_freed_bytes` is non-null, it must be aligned and writable for `u64`. If `err_buf` is
/// non-null and `err_cap > 0`, it must point to `err_cap` writable bytes.
// SAFETY: Exported C-ABI symbol matching `include/accord_ios_agent.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn accord_ios_clear_cache(
    out_freed_bytes: *mut u64,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let res: Result<()> = (|| {
            if !out_freed_bytes.is_null() {
                ensure!(
                    out_freed_bytes.is_aligned(),
                    "out_freed_bytes pointer is unaligned"
                );
            }
            let bytes_freed = clear_stage_cache_dir()?;
            if !out_freed_bytes.is_null() {
                // SAFETY: `out_freed_bytes` was verified non-null and aligned above.
                unsafe {
                    std::ptr::write(out_freed_bytes, bytes_freed);
                }
            }
            Ok(())
        })();
        match res {
            Ok(()) => 0,
            Err(e) => {
                // SAFETY: Caller guarantees `err_buf` has `err_cap` writable bytes when non-null.
                unsafe { write_c_err(err_buf, err_cap, &format!("{e:#}")) };
                -1
            }
        }
    }))
    .unwrap_or(-2)
}

/// Remove all persisted paired-host credentials (`agent_state.json`) from `<ACCORD_HOME>`.
///
/// # Safety
/// If `err_buf` is non-null and `err_cap > 0`, it must point to `err_cap` writable bytes.
// SAFETY: Exported C-ABI symbol matching `include/accord_ios_agent.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn accord_ios_unlink_all(err_buf: *mut c_char, err_cap: usize) -> c_int {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let res: Result<()> = unlink_all_hosts_and_clean_temps();
        match res {
            Ok(()) => 0,
            Err(e) => {
                // SAFETY: Caller guarantees `err_buf` has `err_cap` writable bytes when non-null.
                unsafe { write_c_err(err_buf, err_cap, &format!("{e:#}")) };
                -1
            }
        }
    }))
    .unwrap_or(-2)
}

#[cfg(test)]
mod tests;
