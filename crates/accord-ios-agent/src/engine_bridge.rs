//! C-ABI engine vtable validation and `InProcessWorkerBackend` bridge for `accord-ios-agent`.
//!
//! Role: validates `accord_ios_engine_vtable_t` ABI headers/callbacks, bridges JSON capability and
//! probe queries with bounded retry buffers, and spawns cooperative in-process worker threads that
//! pass `argc`/`argv`, `edge_secret_hex`, and `stop_flag` into the C engine callback.
//! Inputs: `*const AccordIosEngineVtable`, optional Swift/C log & status callbacks, and launch args.
//! Outputs: `CAbiEngineBackend` implementing `accord_cli::inprocess_worker::InProcessWorkerBackend`.
//! Invariants: `edge_secret_hex` bytes are zeroized on drop; `argv[0]` is always populated with
//! `plugin_name`; `exited` flag is guaranteed to be set on worker exit or panic via RAII guard.

use crate::ffi_types::{
    ACCORD_IOS_AGENT_ABI_VERSION, AccordIosAbiHeader, AccordIosEngineVtable, AccordIosGetJsonFn,
    AccordIosLogCb, AccordIosRunWorkerFn, AccordIosStatusCb, read_required_c_str,
};
use accord_cli::inprocess_worker::{InProcessWorkerBackend, InProcessWorkerHandle};
use accord_wire::{AgentLogRole, zeroize_bytes};
use anyhow::{Context, Result, bail, ensure};
use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

const INITIAL_JSON_BUF_CAP: usize = 64 * 1024;
const MAX_JSON_BUF_CAP: usize = 1024 * 1024;
const WORKER_ERR_BUF_CAP: usize = 1024;

/// Elevate the calling pthread to `QOS_CLASS_USER_INTERACTIVE` on iOS/iPadOS so XNU keeps
/// worker and agent I/O loops on P-cores without CLPC clock throttling during dimmed standby.
#[cfg(target_os = "ios")]
pub(crate) fn boost_ios_qos_user_interactive() {
    // QOS_CLASS_USER_INTERACTIVE = 0x21 (Darwin <sys/qos.h>).
    const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
    unsafe extern "C" {
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: c_int) -> c_int;
    }
    // SAFETY: `pthread_set_qos_class_self_np` operates strictly on the calling pthread with the
    // documented Darwin `QOS_CLASS_USER_INTERACTIVE` (0x21) class and relative priority 0.
    unsafe {
        let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    }
}

#[cfg(not(target_os = "ios"))]
pub(crate) fn boost_ios_qos_user_interactive() {}

/// Thread-safe holder for optional caller-supplied log and status C callbacks.
pub(crate) struct CallbackSink {
    log_cb: Option<AccordIosLogCb>,
    status_cb: Option<AccordIosStatusCb>,
    cb_ctx: usize,
    stopped: AtomicBool,
}

impl CallbackSink {
    pub(crate) fn new(
        log_cb: Option<AccordIosLogCb>,
        status_cb: Option<AccordIosStatusCb>,
        cb_ctx: *mut c_void,
    ) -> Self {
        Self {
            log_cb,
            status_cb,
            cb_ctx: cb_ctx as usize,
            stopped: AtomicBool::new(false),
        }
    }

    pub(crate) fn has_status_cb(&self) -> bool {
        self.status_cb.is_some()
    }

    pub(crate) fn mark_stopped(&self) {
        self.stopped.store(true, Ordering::SeqCst);
    }

    pub(crate) fn emit_log(&self, level: c_int, msg: &str) {
        self.emit_role_log(AgentLogRole::Agent, "ios-agent", level, msg);
    }

    pub(crate) fn emit_role_log(
        &self,
        role: AgentLogRole,
        source: &str,
        level: c_int,
        msg: &str,
    ) {
        crate::telemetry::push_internal_log(role, source, msg);
        if self.stopped.load(Ordering::Acquire) {
            return;
        }
        let Some(cb) = self.log_cb else {
            return;
        };
        let sanitized: String = msg
            .chars()
            .map(|c| if c == '\0' { ' ' } else { c })
            .collect();
        if let Ok(cmsg) = CString::new(sanitized) {
            // SAFETY: Caller guarantees `log_cb` and `cb_ctx` remain valid until `accord_ios_agent_stop`
            // returns; `cmsg` is a valid NUL-terminated UTF-8 C string for the duration of this call.
            unsafe {
                cb(self.cb_ctx as *mut c_void, level, cmsg.as_ptr());
            }
        }
    }

    pub(crate) fn emit_status(&self, json: &str) {
        if self.stopped.load(Ordering::Acquire) {
            return;
        }
        let Some(cb) = self.status_cb else {
            return;
        };
        if let Ok(cjson) = CString::new(json) {
            // SAFETY: Caller guarantees `status_cb` and `cb_ctx` remain valid until
            // `accord_ios_agent_stop` returns; `cjson` is a valid NUL-terminated C string.
            unsafe {
                cb(self.cb_ctx as *mut c_void, cjson.as_ptr());
            }
        }
    }
}

/// Validated copy of `AccordIosEngineVtable` implementing `InProcessWorkerBackend`.
pub(crate) struct CAbiEngineBackend {
    plugin_name: String,
    get_capabilities_json: AccordIosGetJsonFn,
    get_probe_json: AccordIosGetJsonFn,
    run_worker: AccordIosRunWorkerFn,
    user_ctx: usize,
    callbacks: Arc<CallbackSink>,
}

impl CAbiEngineBackend {
    /// Validate and copy `engine` using an 8-byte ABI header check before full struct read.
    ///
    /// # Safety
    /// If `engine` is non-null and aligned, caller must guarantee at least the 8-byte header is
    /// readable and, when `(abi_version, struct_size)` match `AccordIosEngineVtable`, the full
    /// struct and `plugin_name` string are initialized and valid, and `user_ctx` remains valid
    /// until `accord_ios_agent_stop` returns.
    pub(crate) unsafe fn from_raw(
        engine: *const AccordIosEngineVtable,
        callbacks: Arc<CallbackSink>,
    ) -> Result<Self> {
        ensure!(
            !engine.is_null() && engine.is_aligned(),
            "accord_ios_engine_vtable_t pointer is null or unaligned"
        );
        // SAFETY: `engine` is non-null and aligned for `AccordIosEngineVtable` (>= `AccordIosAbiHeader`),
        // and caller guarantees the leading 8-byte `(abi_version, struct_size)` header is readable.
        let hdr = unsafe { std::ptr::read(engine.cast::<AccordIosAbiHeader>()) };
        ensure!(
            hdr.abi_version == ACCORD_IOS_AGENT_ABI_VERSION,
            "accord_ios_engine_vtable_t abi_version mismatch: got {}, expected {}",
            hdr.abi_version,
            ACCORD_IOS_AGENT_ABI_VERSION
        );
        let expected_size = std::mem::size_of::<AccordIosEngineVtable>();
        ensure!(
            hdr.struct_size as usize == expected_size,
            "accord_ios_engine_vtable_t struct_size mismatch: got {}, expected {}",
            hdr.struct_size,
            expected_size
        );
        // SAFETY: `engine` is verified non-null, aligned, and stamped with `expected_size`.
        let vtable = unsafe { std::ptr::read(engine) };
        // SAFETY: Caller guarantees `vtable.plugin_name` is null or a valid NUL-terminated C string.
        let plugin_name = unsafe { read_required_c_str(vtable.plugin_name, "plugin_name")? };
        ensure!(
            !plugin_name.trim().is_empty(),
            "accord_ios_engine_vtable_t.plugin_name must not be empty"
        );
        let get_capabilities_json = vtable
            .get_capabilities_json
            .context("accord_ios_engine_vtable_t.get_capabilities_json is null")?;
        let get_probe_json = vtable
            .get_probe_json
            .context("accord_ios_engine_vtable_t.get_probe_json is null")?;
        let run_worker = vtable
            .run_worker
            .context("accord_ios_engine_vtable_t.run_worker is null")?;

        Ok(Self {
            plugin_name,
            get_capabilities_json,
            get_probe_json,
            run_worker,
            user_ctx: vtable.user_ctx as usize,
            callbacks,
        })
    }

    fn invoke_json_query(&self, func: AccordIosGetJsonFn, label: &str) -> Result<String> {
        let mut buf = vec![0u8; INITIAL_JSON_BUF_CAP];
        let mut out_len: usize = 0;

        // SAFETY: `buf` has `buf.len()` writable bytes, `out_len` is a valid aligned `usize`, and
        // `user_ctx` is guaranteed valid by the `accord_ios_agent_start` caller contract.
        let mut rc = unsafe {
            func(
                self.user_ctx as *mut c_void,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len(),
                &mut out_len,
            )
        };
        if rc != 0 && out_len >= buf.len() && out_len <= MAX_JSON_BUF_CAP {
            let new_cap = out_len.saturating_add(1).min(MAX_JSON_BUF_CAP + 1);
            buf.resize(new_cap, 0);
            out_len = 0;
            // SAFETY: Resized `buf` has `buf.len()` writable bytes and `out_len` is valid.
            rc = unsafe {
                func(
                    self.user_ctx as *mut c_void,
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len(),
                    &mut out_len,
                )
            };
        }
        if rc != 0 {
            bail!("{label} callback returned error code {rc}");
        }

        let slice = if out_len > 0 && out_len <= buf.len() {
            let raw = &buf[..out_len];
            let nul_pos = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            &raw[..nul_pos]
        } else {
            let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            &buf[..nul_pos]
        };
        let text = std::str::from_utf8(slice)
            .with_context(|| format!("{label} returned non-UTF-8 bytes"))?;
        Ok(text.to_owned())
    }
}

struct ZeroizeBytes(Vec<u8>);

impl Drop for ZeroizeBytes {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

struct ExitFlagGuard {
    exited: Arc<AtomicBool>,
}

impl Drop for ExitFlagGuard {
    fn drop(&mut self) {
        self.exited.store(true, Ordering::Release);
    }
}

/// Determine engine-neutral worker role (`"expert"` vs `"stage"`) from launch `argv`.
pub(crate) fn detect_worker_role_from_argv(argv: &[String]) -> &'static str {
    if argv.iter().any(|arg| arg == "--accord-expert-worker") {
        "expert"
    } else {
        "stage"
    }
}

impl InProcessWorkerBackend for CAbiEngineBackend {
    fn plugin_name(&self) -> &str {
        &self.plugin_name
    }

    fn capabilities_json(&self) -> Result<String> {
        self.invoke_json_query(self.get_capabilities_json, "get_capabilities_json")
    }

    fn probe_json(&self) -> Result<String> {
        self.invoke_json_query(self.get_probe_json, "get_probe_json")
    }

    fn start_worker(
        &self,
        argv: Vec<String>,
        edge_secret_hex: String,
        stop_flag: Arc<AtomicU8>,
    ) -> Result<InProcessWorkerHandle> {
        let worker_role = detect_worker_role_from_argv(&argv);
        let (log_role, log_source) = if worker_role == "expert" {
            (AgentLogRole::Expert, "ios-expert")
        } else {
            (AgentLogRole::Stage, "ios-stage")
        };
        let mut full_args: Vec<CString> = Vec::with_capacity(argv.len() + 1);
        if argv.first().map(String::as_str) != Some(self.plugin_name.as_str()) {
            full_args.push(
                CString::new(self.plugin_name.as_str())
                    .context("plugin_name contains interior NUL byte")?,
            );
        }
        for arg in argv {
            full_args.push(CString::new(arg).context("worker argv contains interior NUL byte")?);
        }
        let argc = c_int::try_from(full_args.len()).context("worker argc exceeds c_int::MAX")?;

        let mut secret_bytes = edge_secret_hex.into_bytes();
        ensure!(
            !secret_bytes.contains(&0),
            "edge_secret_hex contains interior NUL byte"
        );
        secret_bytes.push(0);
        let secret_buf = ZeroizeBytes(secret_bytes);

        let exited = Arc::new(AtomicBool::new(false));
        let exit_code = Arc::new(AtomicI32::new(0));
        let last_error = Arc::new(Mutex::new(None));

        let run_worker = self.run_worker;
        let user_ctx = self.user_ctx;
        let callbacks = Arc::clone(&self.callbacks);
        let stop_bg = Arc::clone(&stop_flag);
        let exited_bg = Arc::clone(&exited);
        let exit_code_bg = Arc::clone(&exit_code);
        let last_error_bg = Arc::clone(&last_error);

        let join = std::thread::Builder::new()
            .name("accord-ios-worker".into())
            .spawn(move || {
                boost_ios_qos_user_interactive();
                let _exit_guard = ExitFlagGuard { exited: exited_bg };
                let _secret_guard = secret_buf;
                let mut ptrs: Vec<*const c_char> =
                    full_args.iter().map(|s| s.as_ptr()).collect();
                ptrs.push(std::ptr::null());
                let mut err_buf = [0u8; WORKER_ERR_BUF_CAP];

                callbacks.emit_role_log(
                    log_role,
                    log_source,
                    0,
                    &format!("Starting in-process {worker_role} worker"),
                );
                let rc = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    // SAFETY: `ptrs` holds `argc` valid NUL-terminated C strings plus trailing NULL,
                    // `_secret_guard.0` is NUL-terminated and lives for the full call, `stop_bg`
                    // backs a stable heap `AtomicU8` address via `Arc::as_ptr`, `err_buf` has
                    // `WORKER_ERR_BUF_CAP` writable bytes, and caller guarantees `user_ctx` lives
                    // until `accord_ios_agent_stop` joins this thread.
                    unsafe {
                        run_worker(
                            user_ctx as *mut c_void,
                            argc,
                            ptrs.as_ptr(),
                            _secret_guard.0.as_ptr().cast::<c_char>(),
                            Arc::as_ptr(&stop_bg),
                            err_buf.as_mut_ptr().cast::<c_char>(),
                            err_buf.len(),
                        )
                    }
                }))
                .unwrap_or(-2);

                exit_code_bg.store(rc, Ordering::Release);
                let end = err_buf.iter().position(|&b| b == 0).unwrap_or(err_buf.len());
                let err_str = String::from_utf8_lossy(&err_buf[..end]).trim().to_owned();
                if !err_str.is_empty() {
                    *last_error_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                        Some(err_str.clone());
                    callbacks.emit_role_log(
                        log_role,
                        log_source,
                        2,
                        &format!("In-process {worker_role} worker error (rc={rc}): {err_str}"),
                    );
                } else {
                    callbacks.emit_role_log(
                        log_role,
                        log_source,
                        0,
                        &format!("In-process {worker_role} worker exited (rc={rc})"),
                    );
                }
            })
            .context("failed to spawn accord-ios-worker thread")?;

        Ok(InProcessWorkerHandle {
            stop_flag,
            exited,
            exit_code,
            last_error,
            join: Some(join),
        })
    }

    fn collect_telemetry(
        &self,
        req: &accord_wire::AgentTelemetryReq,
    ) -> Option<accord_wire::AgentTelemetryRsp> {
        Some(crate::telemetry::collect_ios_telemetry(req))
    }
}
