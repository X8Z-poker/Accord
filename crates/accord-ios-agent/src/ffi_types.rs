//! C-ABI struct definitions and validated C string/buffer helpers for `accord-ios-agent`.
//!
//! Role: mirrors `include/accord_ios_agent.h` with `#[repr(C)]` layouts (`AccordIosEngineVtable`,
//! `AccordIosAbiHeader`, callback typedefs) and centralizes bounded UTF-8 C buffer reads/writes.
//! Inputs: raw C pointers, buffer capacities, and optional output length pointers from Swift/C.
//! Outputs: validated Rust strings or NUL-terminated UTF-8 output buffers with exact byte counts.
//! Invariants: output buffers are always NUL-terminated when non-null with `cap > 0`; multi-byte
//! pointers are checked for both non-null and alignment before dereferencing.

use anyhow::{Context, Result, bail, ensure};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::sync::atomic::AtomicU8;

/// C-ABI version constant matching `ACCORD_IOS_AGENT_ABI_VERSION` in `include/accord_ios_agent.h`.
pub const ACCORD_IOS_AGENT_ABI_VERSION: u32 = 1;

/// Engine JSON query callback matching `accord_ios_engine_vtable_t::{get_capabilities_json,get_probe_json}`.
pub type AccordIosGetJsonFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
) -> c_int;

/// In-process engine worker loop callback matching `accord_ios_engine_vtable_t::run_worker`.
pub type AccordIosRunWorkerFn = unsafe extern "C" fn(
    ctx: *mut c_void,
    argc: c_int,
    argv: *const *const c_char,
    edge_secret_hex: *const c_char,
    stop_flag: *const AtomicU8,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int;

/// Optional host log callback (`level`: 0=info, 1=warn, 2=error).
pub type AccordIosLogCb =
    unsafe extern "C" fn(ctx: *mut c_void, level: c_int, msg_utf8: *const c_char);

/// Optional live JSON status callback.
pub type AccordIosStatusCb =
    unsafe extern "C" fn(ctx: *mut c_void, status_json_utf8: *const c_char);

/// Common 8-byte ABI header read first before inspecting full versioned structs.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AccordIosAbiHeader {
    pub abi_version: u32,
    pub struct_size: u32,
}

/// C-ABI engine vtable matching `accord_ios_engine_vtable_t` in `include/accord_ios_agent.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AccordIosEngineVtable {
    pub abi_version: u32,
    pub struct_size: u32,
    pub plugin_name: *const c_char,
    pub get_capabilities_json: Option<AccordIosGetJsonFn>,
    pub get_probe_json: Option<AccordIosGetJsonFn>,
    pub run_worker: Option<AccordIosRunWorkerFn>,
    pub user_ctx: *mut c_void,
}

/// Read a required non-null, valid UTF-8 C string.
///
/// # Safety
/// If `ptr` is non-null, caller must guarantee it points to a valid NUL-terminated C string
/// readable for the duration of this call.
pub(crate) unsafe fn read_required_c_str(ptr: *const c_char, label: &str) -> Result<String> {
    ensure!(!ptr.is_null(), "{label} pointer is null");
    // SAFETY: `ptr` was checked non-null and caller guarantees a valid NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .with_context(|| format!("{label} is not valid UTF-8"))?;
    Ok(s.to_owned())
}

/// Read an optional C string, returning `Ok(None)` when `ptr` is null or whitespace-only.
///
/// # Safety
/// If `ptr` is non-null, caller must guarantee it points to a valid NUL-terminated C string
/// readable for the duration of this call.
pub(crate) unsafe fn read_optional_c_str(
    ptr: *const c_char,
    label: &str,
) -> Result<Option<String>> {
    if ptr.is_null() {
        return Ok(None);
    }
    // SAFETY: `ptr` was checked non-null and caller guarantees a valid NUL-terminated C string.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .with_context(|| format!("{label} is not valid UTF-8"))?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_owned()))
    }
}

/// Copy a UTF-8 error string into a caller-provided C buffer, truncating on a UTF-8 char boundary
/// and always NUL-terminating when `err_buf` is non-null and `err_cap > 0`.
///
/// # Safety
/// If `err_buf` is non-null and `err_cap > 0`, caller must guarantee `err_buf` points to at least
/// `err_cap` writable bytes.
pub(crate) unsafe fn write_c_err(err_buf: *mut c_char, err_cap: usize, msg: &str) {
    if err_buf.is_null() || err_cap == 0 {
        return;
    }
    let clean: String = msg
        .chars()
        .map(|c| if c == '\0' { ' ' } else { c })
        .collect();
    let max_bytes = err_cap - 1;
    let mut end = clean.len().min(max_bytes);
    while end > 0 && !clean.is_char_boundary(end) {
        end -= 1;
    }
    // SAFETY: `err_buf` is non-null and caller guarantees `err_cap` writable bytes (`end < err_cap`).
    unsafe {
        let dst = std::slice::from_raw_parts_mut(err_buf as *mut u8, err_cap);
        dst[..end].copy_from_slice(&clean.as_bytes()[..end]);
        dst[end] = 0;
    }
}

/// Write a NUL-terminated UTF-8 payload into `(out_buf, out_cap)` and record its byte length
/// (excluding NUL) in `out_len` if provided. Returns `Ok(())` on success, or `Err` when the buffer
/// is null or too small (still populating `*out_len` so callers can retry with `*out_len + 1`).
///
/// # Safety
/// If `out_len` is non-null it must be aligned and writable for `usize`. If `out_buf` is non-null
/// and `out_cap > 0`, it must point to at least `out_cap` writable bytes.
pub(crate) unsafe fn write_c_out_with_len(
    out_buf: *mut c_char,
    out_cap: usize,
    out_len: *mut usize,
    data: &str,
) -> Result<()> {
    let bytes = data.as_bytes();
    ensure!(
        !bytes.contains(&0),
        "internal output payload contained embedded NUL byte"
    );
    if !out_len.is_null() {
        ensure!(out_len.is_aligned(), "out_len pointer is unaligned");
        // SAFETY: `out_len` was checked non-null and aligned; caller guarantees writable `usize`.
        unsafe {
            std::ptr::write(out_len, bytes.len());
        }
    }
    let needed_with_nul = bytes
        .len()
        .checked_add(1)
        .context("output length overflow")?;
    if out_buf.is_null() || out_cap < needed_with_nul {
        if !out_buf.is_null() && out_cap > 0 {
            // SAFETY: `out_buf` is non-null with `out_cap > 0`; writing leading NUL prevents reading garbage.
            unsafe {
                *out_buf = 0;
            }
        }
        bail!(
            "output buffer too small (need {} bytes including NUL, got cap={out_cap})",
            needed_with_nul
        );
    }
    // SAFETY: `out_buf` is non-null and `out_cap >= bytes.len() + 1` writable bytes.
    unsafe {
        let dst = std::slice::from_raw_parts_mut(out_buf as *mut u8, out_cap);
        dst[..bytes.len()].copy_from_slice(bytes);
        dst[bytes.len()] = 0;
    }
    Ok(())
}

/// Write an optional NUL-terminated UTF-8 payload into `(out_buf, out_cap)` without an `out_len`
/// out-parameter. Succeeds as a no-op when `out_buf` is null; fails when non-null and too small.
///
/// # Safety
/// If `out_buf` is non-null and `out_cap > 0`, caller must guarantee `out_cap` writable bytes.
pub(crate) unsafe fn write_c_out_optional(
    out_buf: *mut c_char,
    out_cap: usize,
    data: &str,
) -> Result<()> {
    if out_buf.is_null() {
        return Ok(());
    }
    // SAFETY: `out_len` is null and `out_buf`/`out_cap` safety preconditions match caller contract.
    unsafe { write_c_out_with_len(out_buf, out_cap, std::ptr::null_mut(), data) }
}

/// Resolve the iOS stage port: explicit override wins; otherwise pin `bind_port + 1` when
/// `bind_port != 0` so USB (`usbmuxd` / `iproxy`) port forwarding works out of the box.
pub(crate) fn resolve_ios_stage_port(bind_port: u16, stage_port_override: u16) -> Option<u16> {
    (stage_port_override != 0)
        .then_some(stage_port_override)
        .or_else(|| (bind_port != 0).then(|| bind_port.checked_add(1)).flatten())
}
