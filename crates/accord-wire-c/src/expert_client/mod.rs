//! Unified asynchronous Expert Fabric C-ABI v4 client (`acrd_expert_client_*`) with a
//! dedicated background I/O thread.
//!
//! Role: exports the 6 unified client symbols (`connect`, `destroy`, `assign`, `load`,
//! `eval_begin`, `eval_finish`) matching `include/accord_wire.h`. `eval_begin` copies compact
//! `[n_active_tokens, n_embd]` rows, pairs, and finite weights synchronously so callers may reuse
//! their buffers immediately, while `eval_finish` copies `[n_active_tokens, n_embd]` reduced rows.
//! Input: stamped C-ABI v4 config/request structs and output buffers.
//! Output: opaque `AcrdExpertClient` handle and `0` / `-1` / `-2` / `-3` status codes with error text.
//! Invariants: zero dangling pointers after `eval_begin`, deadlock-free teardown, zero panics.

mod assign;
mod eval;
mod worker;

pub use assign::acrd_expert_client_assign;
pub use eval::{acrd_expert_client_eval_begin, acrd_expert_client_eval_finish};
use crate::ffi_expert::{
    AcrdExpertClientConfig, AcrdExpertHello, AcrdExpertLoadItem, AcrdExpertLoadReq,
    AcrdExpertLoadRsp, clear_c_err, write_c_err,
};
use crate::ffi_types::{
    ACRD_ERR_TRANSPORT, read_extensible_struct, validate_extensible_struct_header,
    write_extensible_struct,
};
use accord_wire::{
    EXPERT_LOAD_FLAG_FINAL, ExpertAssignRsp, ExpertEvalPair, ExpertLoadItem, ExpertLoadReq,
    ExpertLoadRsp, HEADER_BYTES, MAC_BYTES, MAX_EXPERT_LOAD_FRAME_BYTES,
    MAX_EXPERT_LOAD_ITEMS_PER_FRAME, WireDType,
};
use anyhow::{Context, bail, ensure};
use std::ffi::c_char;
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use worker::{IoCmd, IoMailbox, IoResult, IoShared, connect_and_spawn};

const MAX_F32_SLICE_ELEMS: usize = (isize::MAX as usize) / std::mem::size_of::<f32>();
const MAX_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug)]
struct TransportError(String);

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TransportError {}

fn transport_err(msg: impl Into<String>) -> anyhow::Error {
    anyhow::Error::new(TransportError(msg.into()))
}

fn io_err_to_anyhow(msg: String, transport: bool) -> anyhow::Error {
    if transport {
        transport_err(msg)
    } else {
        anyhow::anyhow!(msg)
    }
}

fn is_transport_io_err(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause.downcast_ref::<std::io::Error>().is_some_and(|io_err| {
            !matches!(
                io_err.kind(),
                std::io::ErrorKind::InvalidData | std::io::ErrorKind::InvalidInput
            )
        })
    })
}

fn check_mailbox_alive(mb: &IoMailbox) -> anyhow::Result<()> {
    if let Some((ref fatal, is_transport)) = mb.fatal_err {
        return Err(io_err_to_anyhow(
            format!("Expert Fabric client connection poisoned: {fatal}"),
            is_transport,
        ));
    }
    if mb.worker_exited {
        return Err(transport_err("Expert Fabric I/O worker has exited"));
    }
    Ok(())
}

// SAFETY: Caller guarantees `err_buf` is valid for `err_cap` writable bytes when non-null.
unsafe fn finish_client_result(
    res: anyhow::Result<()>,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    match res {
        Ok(()) => 0,
        Err(e) => {
            // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
            unsafe { write_c_err(err_buf, err_cap, &format!("{e:#}")) };
            if e.chain().any(|c| c.is::<TransportError>()) {
                ACRD_ERR_TRANSPORT
            } else {
                -1
            }
        }
    }
}

fn connect_and_pre_auth_timeouts(io_timeout: Duration) -> (Duration, Duration) {
    (
        io_timeout.min(MAX_CONNECT_TIMEOUT),
        io_timeout.min(crate::tcp_server::PRE_AUTH_HANDSHAKE_TIMEOUT),
    )
}

fn connect_tcp_with_timeout(addr: &str, connect_timeout: Duration) -> anyhow::Result<TcpStream> {
    let addrs = addr
        .to_socket_addrs()
        .with_context(|| format!("resolve Expert Fabric worker address {addr}"))?;
    let mut last_err = None;
    for sa in addrs {
        match TcpStream::connect_timeout(&sa, connect_timeout) {
            Ok(stream) => return Ok(stream),
            Err(e) => last_err = Some(e),
        }
    }
    match last_err {
        Some(e) => Err(e).with_context(|| format!("connect to Expert Fabric worker at {addr}")),
        None => bail!("could not resolve Expert Fabric worker address {addr}"),
    }
}

/// Opaque C-ABI handle (`acrd_expert_client_t`) owning the background I/O worker thread.
pub struct AcrdExpertClient {
    wire_dtype: WireDType,
    shared: Arc<IoShared>,
    shutdown_stream: TcpStream,
    io_thread: Option<JoinHandle<()>>,
    in_flight: bool,
    pending_n_embd: usize,
    pending_n_active_tokens: u16,
    pending_start: Instant,
    pub(super) sync_buf: Vec<u8>,
    pub(super) eval_tx_buf: Vec<u8>,
    pub(super) eval_rx_buf: Vec<u8>,
    pub(super) eval_pairs_scratch: Vec<ExpertEvalPair>,
}

// SAFETY: Caller guarantees non-null `client` points to a live `AcrdExpertClient` returned by
// `acrd_expert_client_connect` with exclusive access during the call.
pub(super) unsafe fn client_mut<'a>(
    client: *mut AcrdExpertClient,
) -> anyhow::Result<&'a mut AcrdExpertClient> {
    ensure!(
        !client.is_null() && client.is_aligned(),
        "acrd_expert_client_t pointer is null or unaligned"
    );
    // SAFETY: Verified non-null and aligned; caller guarantees exclusive mutable access.
    Ok(unsafe { &mut *client })
}

fn read_opt_bytes<'a>(ptr: *const u8, len: usize, label: &str) -> anyhow::Result<&'a [u8]> {
    if len == 0 {
        return Ok(&[]);
    }
    ensure!(!ptr.is_null(), "{label} is null with len {len}");
    ensure!(len <= isize::MAX as usize, "{label} len {len} exceeds isize::MAX");
    // SAFETY: Verified non-null (`u8` alignment is 1) and bounded; caller guarantees readable bytes.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

fn encode_expert_load_prefixed(
    plan_epoch: u64,
    flags: u32,
    raw_items: &[AcrdExpertLoadItem],
    dst: &mut Vec<u8>,
) -> anyhow::Result<()> {
    ensure!(
        (flags & !EXPERT_LOAD_FLAG_FINAL) == 0,
        "ExpertLoadReq unknown flags 0x{flags:08x}"
    );
    ensure!(
        raw_items.len() <= MAX_EXPERT_LOAD_ITEMS_PER_FRAME,
        "n_items {} exceeds {MAX_EXPERT_LOAD_ITEMS_PER_FRAME}",
        raw_items.len()
    );
    let mut total = ExpertLoadReq::FIXED_BYTES;
    for it in raw_items {
        let g = read_opt_bytes(it.gate_ptr, it.gate_len as usize, "gate_ptr")?;
        let u = read_opt_bytes(it.up_ptr, it.up_len as usize, "up_ptr")?;
        let d = read_opt_bytes(it.down_ptr, it.down_len as usize, "down_ptr")?;
        let e = read_opt_bytes(it.extra_ptr, it.extra_len as usize, "extra_ptr")?;
        total = total
            .checked_add(ExpertLoadItem::HEADER_BYTES)
            .and_then(|v| v.checked_add(g.len()))
            .and_then(|v| v.checked_add(u.len()))
            .and_then(|v| v.checked_add(d.len()))
            .and_then(|v| v.checked_add(e.len()))
            .context("ExpertLoadReq total byte length overflow")?;
    }
    ensure!(
        total <= MAX_EXPERT_LOAD_FRAME_BYTES,
        "ExpertLoadReq total {total} exceeds max {MAX_EXPERT_LOAD_FRAME_BYTES}"
    );
    let frame_cap = HEADER_BYTES
        .checked_add(total)
        .and_then(|v| v.checked_add(MAC_BYTES))
        .context("ExpertLoadReq frame capacity overflow")?;
    dst.clear();
    dst.reserve(frame_cap);
    dst.resize(HEADER_BYTES, 0);
    dst.extend_from_slice(&plan_epoch.to_le_bytes());
    dst.extend_from_slice(&(raw_items.len() as u32).to_le_bytes());
    dst.extend_from_slice(&flags.to_le_bytes());
    for it in raw_items {
        let g = read_opt_bytes(it.gate_ptr, it.gate_len as usize, "gate_ptr")?;
        let u = read_opt_bytes(it.up_ptr, it.up_len as usize, "up_ptr")?;
        let d = read_opt_bytes(it.down_ptr, it.down_len as usize, "down_ptr")?;
        let e = read_opt_bytes(it.extra_ptr, it.extra_len as usize, "extra_ptr")?;
        dst.extend_from_slice(&it.layer_id.to_le_bytes());
        dst.extend_from_slice(&it.expert_id.to_le_bytes());
        dst.extend_from_slice(&it.gate_len.to_le_bytes());
        dst.extend_from_slice(&it.up_len.to_le_bytes());
        dst.extend_from_slice(&it.down_len.to_le_bytes());
        dst.extend_from_slice(&it.extra_len.to_le_bytes());
        dst.extend_from_slice(g);
        dst.extend_from_slice(u);
        dst.extend_from_slice(d);
        dst.extend_from_slice(e);
    }
    debug_assert_eq!(dst.len(), HEADER_BYTES + total);
    Ok(())
}

fn run_sync_cmd(cli: &mut AcrdExpertClient, cmd: IoCmd, label: &str) -> anyhow::Result<IoResult> {
    ensure!(
        !cli.in_flight,
        "cannot execute {label} while an ExpertEval is in flight"
    );
    let mut mb = cli.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
    check_mailbox_alive(&mb)?;
    std::mem::swap(&mut cli.sync_buf, &mut mb.sync_payload);
    mb.result_ready = false;
    mb.result = IoResult::None;
    mb.cmd = cmd;
    cli.shared.cv_worker.notify_one();

    while !mb.result_ready && !mb.worker_exited {
        mb = cli.shared.cv_caller.wait(mb).unwrap_or_else(|e| e.into_inner());
    }
    std::mem::swap(&mut cli.sync_buf, &mut mb.sync_payload);
    Ok(std::mem::replace(&mut mb.result, IoResult::None))
}

pub(super) fn run_sync_assign(
    cli: &mut AcrdExpertClient,
    expected_plan_epoch: u64,
    expect_keep_existing: bool,
    expected_n_assignments: usize,
) -> anyhow::Result<ExpertAssignRsp> {
    match run_sync_cmd(
        cli,
        IoCmd::SyncAssign {
            expected_plan_epoch,
            expect_keep_existing,
            expected_n_assignments,
        },
        "ExpertAssign",
    )? {
        IoResult::AssignOk(rsp) => Ok(rsp),
        IoResult::Err { msg, transport } => Err(io_err_to_anyhow(msg, transport)),
        _ => Err(transport_err(
            "Expert Fabric I/O worker exited before completing ExpertAssign",
        )),
    }
}

fn run_sync_load(cli: &mut AcrdExpertClient, expected_plan_epoch: u64) -> anyhow::Result<ExpertLoadRsp> {
    match run_sync_cmd(
        cli,
        IoCmd::SyncLoad {
            expected_plan_epoch,
        },
        "ExpertLoad",
    )? {
        IoResult::LoadOk(rsp) => Ok(rsp),
        IoResult::Err { msg, transport } => Err(io_err_to_anyhow(msg, transport)),
        _ => Err(transport_err(
            "Expert Fabric I/O worker exited before completing ExpertLoad",
        )),
    }
}

/// Connect to an Expert Fabric worker, perform 1-RTT mutual HMAC-SHA256 auth + `ExpertHello`,
/// and spawn the dedicated background I/O thread. Returns `NULL` on failure.
///
/// # Safety
/// `cfg` must point to a stamped `AcrdExpertClientConfig`; `out_hello` may be NULL or a stamped
/// writable `AcrdExpertHello`; `err_buf` may be NULL or point to `err_cap` writable bytes.
// SAFETY: Exported C-ABI symbol name `acrd_expert_client_connect` matches `include/accord_wire.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn acrd_expert_client_connect(
    cfg: *const AcrdExpertClientConfig,
    out_hello: *mut AcrdExpertHello,
    err_buf: *mut c_char,
    err_cap: usize,
) -> *mut AcrdExpertClient {
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
        unsafe { clear_c_err(err_buf, err_cap) };
        match connect_and_spawn(cfg, out_hello) {
            Ok((dtype, shared, shutdown_stream, io_thread)) => Box::into_raw(Box::new(AcrdExpertClient {
                wire_dtype: dtype,
                shared,
                shutdown_stream,
                io_thread: Some(io_thread),
                in_flight: false,
                pending_n_embd: 0,
                pending_n_active_tokens: 0,
                pending_start: Instant::now(),
                sync_buf: Vec::new(),
                eval_tx_buf: Vec::new(),
                eval_rx_buf: Vec::new(),
                eval_pairs_scratch: Vec::new(),
            })),
            Err(e) => {
                // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
                unsafe { write_c_err(err_buf, err_cap, &format!("{e:#}")) };
                std::ptr::null_mut()
            }
        }
    }));
    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
            unsafe {
                write_c_err(
                    err_buf,
                    err_cap,
                    "internal panic in acrd_expert_client_connect",
                )
            };
            std::ptr::null_mut()
        }
    }
}

/// Destroy an `acrd_expert_client_t` handle, cleanly shutting down its background I/O thread.
///
/// # Safety
/// `client` must be NULL or a live pointer returned by `acrd_expert_client_connect`.
// SAFETY: Exported C-ABI symbol name `acrd_expert_client_destroy` matches `include/accord_wire.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn acrd_expert_client_destroy(client: *mut AcrdExpertClient) {
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        if client.is_null() {
            return;
        }
        // SAFETY: Caller transfers unique ownership of a live `Box::into_raw` pointer.
        let mut cli = unsafe { Box::from_raw(client) };
        {
            let mut mb = cli.shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            mb.cmd = IoCmd::Shutdown;
        }
        cli.shared.cv_worker.notify_all();
        if cli.in_flight {
            let _ = cli.shutdown_stream.shutdown(Shutdown::Both);
        }
        if let Some(handle) = cli.io_thread.take() {
            let _ = handle.join();
        }
    }));
}

/// Synchronously stream quantized expert weights via `ExpertLoad` (`op = 26`).
///
/// # Safety
/// Caller must pass a valid `client` pointer, stamped `req` with readable item pointers, optional
/// stamped `out_rsp`, and optional `(err_buf, err_cap)`.
// SAFETY: Exported C-ABI symbol name `acrd_expert_client_load` matches `include/accord_wire.h`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn acrd_expert_client_load(
    client: *mut AcrdExpertClient,
    req_ptr: *const AcrdExpertLoadReq,
    out_rsp_ptr: *mut AcrdExpertLoadRsp,
    err_buf: *mut c_char,
    err_cap: usize,
) -> i32 {
    let res = std::panic::catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
        unsafe { clear_c_err(err_buf, err_cap) };
        let run = || -> anyhow::Result<()> {
            // SAFETY: Caller guarantees exclusive access to a live `AcrdExpertClient`.
            let cli = unsafe { client_mut(client)? };
            // SAFETY: `read_extensible_struct` validates null, alignment, version, and size.
            let req = unsafe {
                read_extensible_struct(
                    req_ptr,
                    AcrdExpertLoadReq::V4_BASE_SIZE,
                    "acrd_expert_load_req_t",
                )?
            };
            ensure!(
                req.reserved0 == 0,
                "acrd_expert_load_req_t.reserved0 must be 0, got {}",
                req.reserved0
            );
            if !out_rsp_ptr.is_null() {
                // SAFETY: Validate output struct header before executing the RPC.
                let _ = unsafe {
                    validate_extensible_struct_header(
                        out_rsp_ptr,
                        AcrdExpertLoadRsp::V4_BASE_SIZE,
                        "acrd_expert_load_rsp_t",
                    )?
                };
            }
            ensure!(
                req.n_items <= MAX_EXPERT_LOAD_ITEMS_PER_FRAME,
                "n_items {} exceeds {MAX_EXPERT_LOAD_ITEMS_PER_FRAME}",
                req.n_items
            );
            let raw_items: &[AcrdExpertLoadItem] = if req.n_items > 0 {
                ensure!(
                    !req.items.is_null() && req.items.is_aligned(),
                    "items is null or unaligned with n_items > 0"
                );
                // SAFETY: Verified non-null, aligned, and bounded; caller guarantees readable elements.
                unsafe { std::slice::from_raw_parts(req.items, req.n_items) }
            } else {
                &[]
            };
            encode_expert_load_prefixed(req.plan_epoch, req.flags, raw_items, &mut cli.sync_buf)?;
            let rsp = run_sync_load(cli, req.plan_epoch)?;
            if !out_rsp_ptr.is_null() {
                let c_rsp = AcrdExpertLoadRsp {
                    plan_epoch: rsp.plan_epoch,
                    loaded_items: rsp.loaded_items,
                    total_loaded: rsp.total_loaded,
                    loaded_bytes: rsp.loaded_bytes,
                    ..AcrdExpertLoadRsp::default()
                };
                // SAFETY: `out_rsp_ptr` was validated above.
                unsafe {
                    write_extensible_struct(
                        out_rsp_ptr,
                        c_rsp,
                        AcrdExpertLoadRsp::V4_BASE_SIZE,
                        "acrd_expert_load_rsp_t",
                    )?;
                }
            }
            Ok(())
        };
        // SAFETY: Caller guarantees `err_buf` is valid for `err_cap` bytes when non-null.
        unsafe { finish_client_result(run(), err_buf, err_cap) }
    }));
    res.unwrap_or(-2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_server::acrd_serve_expert_tcp;
    use crate::ffi_expert::{
        ACRD_ASSIGN_FLAG_HAS_MODEL_HASH, ACRD_ASSIGN_FLAG_KEEP_EXISTING, ACRD_ASSIGN_FLAG_RESET,
        ACRD_EXPERT_ACT_SWIGLU, ACRD_EXPERT_CLAMP_F16_SHIFT, ACRD_EXPERT_LOAD_FLAG_FINAL,
        AcrdExpertAssignReq, AcrdExpertAssignRsp, AcrdExpertEvalPair, AcrdExpertEvalReq,
        AcrdExpertIdPair, AcrdExpertLayerSpec, AcrdExpertLoadItem, AcrdExpertServerCallbacks,
    };
    use crate::ffi_types::{ACRD_CABI_VERSION, AcrdServerConfig};
    use accord_wire::{CAP_EXPERT_FABRIC, CAP_EXPERT_SWIGLU_CLAMP, StageRole, hex_encode_32};
    use std::collections::{HashMap, HashSet};
    use std::ffi::{CString, c_void};
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    struct MockExpertWorker {
        port_tx: Option<mpsc::Sender<u16>>,
        n_layers: u32,
        n_experts: u32,
        n_embd: u32,
        ff_dim: u32,
        model_hash: Option<[u8; 32]>,
        layer_specs: Vec<AcrdExpertLayerSpec>,
        loaded: HashMap<(u16, u16), (Vec<u8>, Vec<u8>)>,
        assigned: HashSet<(u16, u16)>,
        eval_calls: usize,
    }

    unsafe extern "C" fn mock_on_listening(ctx: *mut c_void, port: u16) {
        let w = unsafe { &mut *(ctx as *mut MockExpertWorker) };
        if let Some(tx) = w.port_tx.take() {
            let _ = tx.send(port);
        }
    }

    unsafe extern "C" fn mock_on_hello(_ud: *mut c_void, out_hello: *mut AcrdExpertHello) -> i32 {
        let h = unsafe { &mut *out_hello };
        h.server_version = 1;
        h.cpu_threads = 8;
        h.max_ram_bytes = 24u64 << 30;
        h.capabilities = CAP_EXPERT_FABRIC | CAP_EXPERT_SWIGLU_CLAMP;
        h.max_batch_tokens = 16;
        h.n_formats = 3;
        h.reserved0 = 0;
        h.format_ids[0] = 8;
        h.format_ids[1] = 12;
        h.format_ids[2] = 23;
        0
    }

    unsafe extern "C" fn mock_on_assign(
        ud: *mut c_void,
        _plan_epoch: u64,
        n_layers: u32,
        n_experts: u32,
        n_embd: u32,
        ff_dim: u32,
        flags: u32,
        model_hash_32: *const u8,
        layer_specs: *const AcrdExpertLayerSpec,
        n_layer_specs: usize,
        assignments: *const AcrdExpertIdPair,
        n_assignments: usize,
        out_total_assigned: *mut u32,
        out_allocated_bytes: *mut u64,
        out_reused_count: *mut u32,
        out_missing_bitmap: *mut u8,
        missing_bitmap_len: usize,
    ) -> i32 {
        let w = unsafe { &mut *(ud as *mut MockExpertWorker) };
        let keep_existing = (flags & ACRD_ASSIGN_FLAG_KEEP_EXISTING) != 0;
        let has_hash = (flags & ACRD_ASSIGN_FLAG_HAS_MODEL_HASH) != 0;
        let incoming_hash = if has_hash && !model_hash_32.is_null() {
            let s = unsafe { std::slice::from_raw_parts(model_hash_32, 32) };
            let mut h = [0u8; 32];
            h.copy_from_slice(s);
            Some(h)
        } else {
            None
        };
        let specs = if n_layer_specs > 0 {
            unsafe { std::slice::from_raw_parts(layer_specs, n_layer_specs) }.to_vec()
        } else {
            Vec::new()
        };
        let pairs = if n_assignments > 0 {
            unsafe { std::slice::from_raw_parts(assignments, n_assignments) }
        } else {
            &[]
        };

        let can_reuse = keep_existing
            && incoming_hash.is_some()
            && w.model_hash == incoming_hash
            && w.n_layers == n_layers
            && w.n_experts == n_experts
            && w.n_embd == n_embd
            && w.ff_dim == ff_dim
            && w.layer_specs == specs;

        if (flags & ACRD_ASSIGN_FLAG_RESET) != 0 {
            if !can_reuse {
                w.loaded.clear();
            }
            w.assigned.clear();
            w.n_layers = n_layers;
            w.n_experts = n_experts;
            w.n_embd = n_embd;
            w.ff_dim = ff_dim;
            w.model_hash = incoming_hash;
            w.layer_specs = specs;
        }
        let mut reused = 0u32;
        let bm = if keep_existing && missing_bitmap_len > 0 {
            Some(unsafe { std::slice::from_raw_parts_mut(out_missing_bitmap, missing_bitmap_len) })
        } else {
            None
        };
        for (i, p) in pairs.iter().enumerate() {
            let key = (p.layer_id, p.expert_id);
            w.assigned.insert(key);
            if can_reuse && w.loaded.contains_key(&key) {
                reused += 1;
            } else if let Some(ref b) = bm {
                // SAFETY: `i >> 3 < missing_bitmap_len`.
                unsafe {
                    *b.as_ptr().cast_mut().add(i >> 3) |= 1u8 << (i & 7);
                }
            }
        }
        unsafe {
            *out_total_assigned = w.assigned.len() as u32;
            *out_allocated_bytes = (w.assigned.len() as u64) * 1024;
            *out_reused_count = reused;
        }
        0
    }

    unsafe extern "C" fn mock_on_load(
        ud: *mut c_void,
        _plan_epoch: u64,
        _flags: u32,
        items: *const AcrdExpertLoadItem,
        n_items: usize,
        out_total_loaded: *mut u32,
        out_loaded_bytes: *mut u64,
    ) -> i32 {
        let w = unsafe { &mut *(ud as *mut MockExpertWorker) };
        let mut bytes = 0u64;
        if n_items > 0 {
            let slice = unsafe { std::slice::from_raw_parts(items, n_items) };
            for it in slice {
                let mut combined = Vec::new();
                for (ptr, len) in [
                    (it.gate_ptr, it.gate_len),
                    (it.up_ptr, it.up_len),
                    (it.down_ptr, it.down_len),
                ] {
                    if len > 0 {
                        combined.extend_from_slice(unsafe {
                            std::slice::from_raw_parts(ptr, len as usize)
                        });
                    }
                }
                let extra = if it.extra_len > 0 {
                    unsafe { std::slice::from_raw_parts(it.extra_ptr, it.extra_len as usize) }
                        .to_vec()
                } else {
                    Vec::new()
                };
                bytes += (combined.len() + extra.len()) as u64;
                w.loaded.insert((it.layer_id, it.expert_id), (combined, extra));
            }
        }
        unsafe {
            *out_total_loaded = w.loaded.len() as u32;
            *out_loaded_bytes = bytes;
        }
        0
    }

    unsafe extern "C" fn mock_on_eval(
        ud: *mut c_void,
        _plan_epoch: u64,
        layer_id: u32,
        n_embd: u32,
        n_active_tokens: u16,
        n_pairs: u16,
        pairs: *const AcrdExpertEvalPair,
        weights_f32: *const f32,
        x_f32: *const f32,
        out_f32: *mut f32,
        out_compute_us: *mut u32,
    ) -> i32 {
        let w = unsafe { &mut *(ud as *mut MockExpertWorker) };
        w.eval_calls += 1;
        let embd = n_embd as usize;
        let x = unsafe { std::slice::from_raw_parts(x_f32, n_active_tokens as usize * embd) };
        let pair_slice = unsafe { std::slice::from_raw_parts(pairs, n_pairs as usize) };
        let weights = unsafe { std::slice::from_raw_parts(weights_f32, n_pairs as usize) };
        let out = unsafe { std::slice::from_raw_parts_mut(out_f32, n_active_tokens as usize * embd) };
        for (p, &weight) in pair_slice.iter().zip(weights) {
            let Some((raw, _extra)) = w.loaded.get(&(layer_id as u16, p.expert_id)) else {
                return -1;
            };
            let bias = raw.first().copied().unwrap_or(0) as f32;
            let t = p.active_tok_idx as usize;
            let src = &x[t * embd..(t + 1) * embd];
            let dst = &mut out[t * embd..(t + 1) * embd];
            for (d, &s) in dst.iter_mut().zip(src) {
                *d += weight * (s * 1.5 + bias);
            }
        }
        unsafe { *out_compute_us = 321 };
        0
    }

    #[test]
    fn unified_v4_expert_loopback_secret_file_keep_existing_extra_bytes_and_weighted_eval() {
        let secret = [0x5Au8; 32];
        let secret_file = std::env::temp_dir().join(format!(
            "accord_v4_expert_secret_{}.hex",
            std::process::id()
        ));
        std::fs::write(&secret_file, format!("{}\n", hex_encode_32(&secret))).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&secret_file, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let secret_file_c = CString::new(secret_file.to_string_lossy().as_ref()).unwrap();

        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicU8::new(0));
        let stop_srv = Arc::clone(&stop);
        let sf_srv = secret_file_c.clone();

        let srv = std::thread::spawn(move || {
            let listen = CString::new("127.0.0.1:0").unwrap();
            let peer_id = CString::new("worker-eu-1").unwrap();
            let allowed_init = CString::new("tail-host-1").unwrap();
            let mut state = Box::new(MockExpertWorker {
                port_tx: Some(tx),
                n_layers: 0,
                n_experts: 0,
                n_embd: 0,
                ff_dim: 0,
                model_hash: None,
                layer_specs: Vec::new(),
                loaded: HashMap::new(),
                assigned: HashSet::new(),
                eval_calls: 0,
            });
            let state_ptr = (&mut *state as *mut MockExpertWorker) as *mut c_void;
            let srv_cfg = AcrdServerConfig {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
                listen_addr: listen.as_ptr(),
                peer_id: peer_id.as_ptr(),
                allowed_initiator_id: allowed_init.as_ptr(),
                secret: std::ptr::null(),
                secret_len: 0,
                secret_file_path: sf_srv.as_ptr(),
                io_timeout_secs: 10,
                reserved0: 0,
                on_listening: Some(mock_on_listening),
                on_listening_ctx: state_ptr,
            };
            let cbs = AcrdExpertServerCallbacks {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdExpertServerCallbacks>() as u32,
                user_data: state_ptr,
                on_hello: Some(mock_on_hello),
                on_assign: Some(mock_on_assign),
                on_load: Some(mock_on_load),
                on_eval: Some(mock_on_eval),
            };
            let rc = unsafe { acrd_serve_expert_tcp(&srv_cfg, &cbs, &*stop_srv) };
            assert_eq!(rc, 0);
            (state.eval_calls, state.layer_specs[0].flags)
        });

        let port = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let addr_c = CString::new(format!("127.0.0.1:{port}")).unwrap();
        let peer_c = CString::new("tail-host-1").unwrap();
        let exp_resp_c = CString::new("worker-eu-1").unwrap();
        let mut err = [0i8; 256];
        let mut hello = AcrdExpertHello::default();

        // Connect using Tail role and secret_file_path!
        let cli_cfg = AcrdExpertClientConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdExpertClientConfig>() as u32,
            addr: addr_c.as_ptr(),
            peer_id: peer_c.as_ptr(),
            expected_responder_id: exp_resp_c.as_ptr(),
            secret: std::ptr::null(),
            secret_len: 0,
            secret_file_path: secret_file_c.as_ptr(),
            wire_dtype: WireDType::F32 as u8,
            initiator_role: StageRole::Tail as u8,
            reserved0: 0,
            io_timeout_secs: 10,
        };
        let cli = unsafe { acrd_expert_client_connect(&cli_cfg, &mut hello, err.as_mut_ptr(), err.len()) };
        assert!(!cli.is_null(), "connect failed");
        assert_eq!(hello.n_formats, 3);
        assert_eq!(&hello.format_ids[..3], &[8, 12, 23]);
        assert_ne!(hello.capabilities & CAP_EXPERT_SWIGLU_CLAMP, 0);

        // Assign 2 experts with model_hash + KEEP_EXISTING + SwiGLU clamp (10.0f = 0x4900) -> both missing initially.
        let specs = [AcrdExpertLayerSpec {
            gate_format_id: 23,
            up_format_id: 23,
            down_format_id: 12,
            flags: (0x4900u32 << ACRD_EXPERT_CLAMP_F16_SHIFT) | ACRD_EXPERT_ACT_SWIGLU,
        }];
        let assigns = [
            AcrdExpertIdPair { layer_id: 0, expert_id: 1 },
            AcrdExpertIdPair { layer_id: 0, expert_id: 2 },
        ];
        let mut bm = [0u8; 4];
        let assign_req = AcrdExpertAssignReq {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdExpertAssignReq>() as u32,
            plan_epoch: 10,
            n_layers: 1,
            n_experts: 8,
            n_embd: 32,
            ff_dim: 16,
            flags: ACRD_ASSIGN_FLAG_RESET | ACRD_ASSIGN_FLAG_KEEP_EXISTING,
            has_model_hash: 1,
            reserved0: [0; 3],
            model_hash: [0x99u8; 32],
            layer_specs: specs.as_ptr(),
            n_layer_specs: specs.len(),
            assignments: assigns.as_ptr(),
            n_assignments: assigns.len(),
        };
        let mut assign_rsp = AcrdExpertAssignRsp {
            out_missing_bitmap: bm.as_mut_ptr(),
            missing_bitmap_cap: bm.len(),
            ..AcrdExpertAssignRsp::default()
        };
        assert_eq!(
            unsafe { acrd_expert_client_assign(cli, &assign_req, &mut assign_rsp, err.as_mut_ptr(), err.len()) },
            0
        );
        assert_eq!(assign_rsp.reused_count, 0);
        assert_eq!(assign_rsp.out_missing_bitmap_len, 1);
        assert_eq!(bm[0], 0b11);

        // Load expert 1 (no extra) and expert 2 (with extra_bytes).
        let g1 = [2u8; 8];
        let g2 = [4u8; 8];
        let extra2 = [0xAAu8; 4];
        let items = [
            AcrdExpertLoadItem {
                layer_id: 0,
                expert_id: 1,
                gate_ptr: g1.as_ptr(),
                gate_len: g1.len() as u32,
                up_ptr: std::ptr::null(),
                up_len: 0,
                down_ptr: std::ptr::null(),
                down_len: 0,
                extra_ptr: std::ptr::null(),
                extra_len: 0,
            },
            AcrdExpertLoadItem {
                layer_id: 0,
                expert_id: 2,
                gate_ptr: g2.as_ptr(),
                gate_len: g2.len() as u32,
                up_ptr: std::ptr::null(),
                up_len: 0,
                down_ptr: std::ptr::null(),
                down_len: 0,
                extra_ptr: extra2.as_ptr(),
                extra_len: extra2.len() as u32,
            },
        ];
        let load_req = AcrdExpertLoadReq {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdExpertLoadReq>() as u32,
            plan_epoch: 10,
            items: items.as_ptr(),
            n_items: items.len(),
            flags: ACRD_EXPERT_LOAD_FLAG_FINAL,
            reserved0: 0,
        };
        let mut load_rsp = AcrdExpertLoadRsp::default();
        assert_eq!(
            unsafe { acrd_expert_client_load(cli, &load_req, &mut load_rsp, err.as_mut_ptr(), err.len()) },
            0
        );
        assert_eq!(load_rsp.loaded_items, 2);
        assert_eq!(load_rsp.loaded_bytes, 20);

        // Re-assign with KEEP_EXISTING -> both reused!
        bm = [0u8; 4];
        assert_eq!(
            unsafe { acrd_expert_client_assign(cli, &assign_req, &mut assign_rsp, err.as_mut_ptr(), err.len()) },
            0
        );
        assert_eq!(assign_rsp.reused_count, 2);
        assert_eq!(bm[0], 0);

        // Eval 2 active tokens where token 1 has 0 pairs (must return exact zeros!).
        let pairs = [
            AcrdExpertEvalPair { active_tok_idx: 0, expert_id: 1 },
            AcrdExpertEvalPair { active_tok_idx: 0, expert_id: 2 },
        ];
        let weights = [0.25f32, 0.75f32];
        let x = [2.0f32; 64];
        let eval_req = AcrdExpertEvalReq {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdExpertEvalReq>() as u32,
            plan_epoch: 10,
            layer_id: 0,
            n_embd: 32,
            n_active_tokens: 2,
            n_pairs: 2,
            wire_dtype: 0,
            eval_flags: 0,
            reserved0: 0,
            pairs: pairs.as_ptr(),
            weights_f32: weights.as_ptr(),
            x_f32: x.as_ptr(),
        };
        assert_eq!(
            unsafe { acrd_expert_client_eval_begin(cli, &eval_req, err.as_mut_ptr(), err.len()) },
            0
        );
        let mut out = [999.0f32; 64];
        let mut comp_us = 0u32;
        let mut wall_us = 0u32;
        assert_eq!(
            unsafe {
                acrd_expert_client_eval_finish(
                    cli,
                    out.as_mut_ptr(),
                    2,
                    &mut comp_us,
                    &mut wall_us,
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            0
        );
        assert_eq!(comp_us, 321);
        // Token 0: 0.25 * (2*1.5 + 2) + 0.75 * (2*1.5 + 4) = 0.25*5 + 0.75*7 = 1.25 + 5.25 = 6.5
        for &v in &out[..32] {
            assert!((v - 6.5).abs() < 1e-5, "got {v}");
        }
        // Token 1 (0 pairs): exact zero!
        for &v in &out[32..] {
            assert_eq!(v, 0.0);
        }

        // Invalid ExpertLayerSpec clamp flags (non-SwiGLU clamp, NaN clamp, reserved bits) must be rejected before I/O.
        for bad_flags in [0x4900_0001u32, 0x7E00_0000u32, 0x4900_0010u32] {
            let bad_specs = [AcrdExpertLayerSpec {
                gate_format_id: 23,
                up_format_id: 23,
                down_format_id: 12,
                flags: bad_flags,
            }];
            let bad_req = AcrdExpertAssignReq {
                layer_specs: bad_specs.as_ptr(),
                n_layer_specs: bad_specs.len(),
                ..assign_req
            };
            assert_eq!(
                unsafe {
                    acrd_expert_client_assign(cli, &bad_req, &mut assign_rsp, err.as_mut_ptr(), err.len())
                },
                -1
            );
        }

        unsafe { acrd_expert_client_destroy(cli) };
        stop.store(1, Ordering::Release);
        let (eval_calls, last_spec_flags) = srv.join().unwrap();
        assert_eq!(eval_calls, 1);
        assert_eq!(last_spec_flags, 0x4900_0000);
        let _ = std::fs::remove_file(&secret_file);
    }

    #[test]
    fn rejects_raw_prefix_in_secret_file_and_bad_abi_version() {
        let bad_file = std::env::temp_dir().join(format!(
            "accord_v4_bad_raw_secret_{}.txt",
            std::process::id()
        ));
        std::fs::write(&bad_file, "raw:some-secret-that-should-be-rejected\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&bad_file, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        let bad_c = CString::new(bad_file.to_string_lossy().as_ref()).unwrap();
        let addr_c = CString::new("127.0.0.1:1").unwrap();
        let mut err = [0i8; 256];
        let cfg = AcrdExpertClientConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdExpertClientConfig>() as u32,
            addr: addr_c.as_ptr(),
            peer_id: std::ptr::null(),
            expected_responder_id: std::ptr::null(),
            secret: std::ptr::null(),
            secret_len: 0,
            secret_file_path: bad_c.as_ptr(),
            wire_dtype: WireDType::Q8_0 as u8,
            initiator_role: 0,
            reserved0: 0,
            io_timeout_secs: 1,
        };
        let cli = unsafe {
            acrd_expert_client_connect(&cfg, std::ptr::null_mut(), err.as_mut_ptr(), err.len())
        };
        assert!(cli.is_null());
        let _ = std::fs::remove_file(&bad_file);

        // Wrong ABI version rejected cleanly.
        let bad_ver = AcrdExpertClientConfig {
            abi_version: 3,
            ..cfg
        };
        let cli2 = unsafe {
            acrd_expert_client_connect(&bad_ver, std::ptr::null_mut(), err.as_mut_ptr(), err.len())
        };
        assert!(cli2.is_null());

        // Truncated struct_size rejected; larger zero-tailed forward-compat config passes header check.
        let too_small = AcrdExpertClientConfig {
            struct_size: (AcrdExpertClientConfig::V4_BASE_SIZE - 4) as u32,
            ..cfg
        };
        let cli3 = unsafe {
            acrd_expert_client_connect(&too_small, std::ptr::null_mut(), err.as_mut_ptr(), err.len())
        };
        assert!(cli3.is_null());
        let msg3 = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
        assert!(msg3.contains("struct_size"), "unexpected error: {msg3}");

        #[repr(C)]
        struct ExtendedClientCfg {
            base: AcrdExpertClientConfig,
            extra: [u8; 16],
        }
        let ext_ok = ExtendedClientCfg {
            base: AcrdExpertClientConfig {
                struct_size: std::mem::size_of::<ExtendedClientCfg>() as u32,
                addr: std::ptr::null(),
                ..cfg
            },
            extra: [0u8; 16],
        };
        let cli4 = unsafe {
            acrd_expert_client_connect(
                &ext_ok as *const ExtendedClientCfg as *const AcrdExpertClientConfig,
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        assert!(cli4.is_null());
        let msg4 = unsafe { std::ffi::CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
        assert!(!msg4.contains("struct_size"), "header should pass: {msg4}");
    }

    #[test]
    fn encode_expert_load_prefixed_matches_accord_wire_codec() {
        use accord_wire::{ExpertLoadItemRef, encode_expert_load_req_refs};

        let g1 = vec![0x11u8; 32];
        let u1 = vec![0x22u8; 48];
        let d1 = vec![0x33u8; 64];
        let e1 = vec![0x44u8; 12];
        let raw_items = [
            AcrdExpertLoadItem {
                layer_id: 3,
                expert_id: 17,
                gate_ptr: g1.as_ptr(),
                gate_len: g1.len() as u32,
                up_ptr: u1.as_ptr(),
                up_len: u1.len() as u32,
                down_ptr: d1.as_ptr(),
                down_len: d1.len() as u32,
                extra_ptr: e1.as_ptr(),
                extra_len: e1.len() as u32,
            },
            AcrdExpertLoadItem {
                layer_id: 4,
                expert_id: 2,
                gate_ptr: std::ptr::null(),
                gate_len: 0,
                up_ptr: u1.as_ptr(),
                up_len: u1.len() as u32,
                down_ptr: std::ptr::null(),
                down_len: 0,
                extra_ptr: std::ptr::null(),
                extra_len: 0,
            },
        ];
        let refs = [
            ExpertLoadItemRef {
                layer_id: 3,
                expert_id: 17,
                gate_bytes: &g1,
                up_bytes: &u1,
                down_bytes: &d1,
                extra_bytes: &e1,
            },
            ExpertLoadItemRef {
                layer_id: 4,
                expert_id: 2,
                gate_bytes: &[],
                up_bytes: &u1,
                down_bytes: &[],
                extra_bytes: &[],
            },
        ];
        let mut expected = Vec::new();
        encode_expert_load_req_refs(42, ACRD_EXPERT_LOAD_FLAG_FINAL, &refs, &mut expected).unwrap();
        let mut prefixed = Vec::new();
        encode_expert_load_prefixed(42, ACRD_EXPERT_LOAD_FLAG_FINAL, &raw_items, &mut prefixed)
            .unwrap();
        assert_eq!(&prefixed[..HEADER_BYTES], &[0u8; HEADER_BYTES]);
        assert_eq!(&prefixed[HEADER_BYTES..], expected.as_slice());
    }

    #[test]
    fn wire_io_loopback_microbench_decode_prefill_and_load() {
        struct BenchWorker {
            port_tx: Option<mpsc::Sender<u16>>,
            total_loaded: u32,
        }

        unsafe extern "C" fn bench_on_listening(ctx: *mut c_void, port: u16) {
            let w = unsafe { &mut *(ctx as *mut BenchWorker) };
            if let Some(tx) = w.port_tx.take() {
                let _ = tx.send(port);
            }
        }

        unsafe extern "C" fn bench_on_hello(
            _ud: *mut c_void,
            out_hello: *mut AcrdExpertHello,
        ) -> i32 {
            let h = unsafe { &mut *out_hello };
            h.server_version = 1;
            h.cpu_threads = 8;
            h.max_ram_bytes = 24u64 << 30;
            h.capabilities = CAP_EXPERT_FABRIC | CAP_EXPERT_SWIGLU_CLAMP;
            h.max_batch_tokens = 1024;
            h.n_formats = 1;
            h.reserved0 = 0;
            h.format_ids[0] = 12;
            0
        }

        unsafe extern "C" fn bench_on_assign(
            _ud: *mut c_void,
            _plan_epoch: u64,
            _n_layers: u32,
            _n_experts: u32,
            _n_embd: u32,
            _ff_dim: u32,
            _flags: u32,
            _model_hash_32: *const u8,
            _layer_specs: *const AcrdExpertLayerSpec,
            _n_layer_specs: usize,
            _assignments: *const AcrdExpertIdPair,
            n_assignments: usize,
            out_total_assigned: *mut u32,
            out_allocated_bytes: *mut u64,
            out_reused_count: *mut u32,
            _out_missing_bitmap: *mut u8,
            _missing_bitmap_len: usize,
        ) -> i32 {
            unsafe {
                *out_total_assigned = n_assignments as u32;
                *out_allocated_bytes = 0;
                *out_reused_count = 0;
            }
            0
        }

        unsafe extern "C" fn bench_on_load(
            ud: *mut c_void,
            _plan_epoch: u64,
            _flags: u32,
            items: *const AcrdExpertLoadItem,
            n_items: usize,
            out_total_loaded: *mut u32,
            out_loaded_bytes: *mut u64,
        ) -> i32 {
            let w = unsafe { &mut *(ud as *mut BenchWorker) };
            let mut bytes = 0u64;
            if n_items > 0 {
                let slice = unsafe { std::slice::from_raw_parts(items, n_items) };
                for it in slice {
                    bytes += it.gate_len as u64
                        + it.up_len as u64
                        + it.down_len as u64
                        + it.extra_len as u64;
                }
            }
            w.total_loaded = w.total_loaded.saturating_add(n_items as u32);
            unsafe {
                *out_total_loaded = w.total_loaded;
                *out_loaded_bytes = bytes;
            }
            0
        }

        unsafe extern "C" fn bench_on_eval(
            _ud: *mut c_void,
            _plan_epoch: u64,
            _layer_id: u32,
            n_embd: u32,
            n_active_tokens: u16,
            _n_pairs: u16,
            _pairs: *const AcrdExpertEvalPair,
            _weights_f32: *const f32,
            x_f32: *const f32,
            out_f32: *mut f32,
            out_compute_us: *mut u32,
        ) -> i32 {
            let elems = n_active_tokens as usize * n_embd as usize;
            unsafe {
                std::ptr::copy_nonoverlapping(x_f32, out_f32, elems);
                *out_compute_us = 1;
            }
            0
        }

        let secret = [0x7Bu8; 32];
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicU8::new(0));
        let stop_srv = Arc::clone(&stop);

        let srv = std::thread::spawn(move || {
            let listen = CString::new("127.0.0.1:0").unwrap();
            let peer_id = CString::new("bench-worker").unwrap();
            let mut state = Box::new(BenchWorker {
                port_tx: Some(tx),
                total_loaded: 0,
            });
            let state_ptr = (&mut *state as *mut BenchWorker) as *mut c_void;
            let srv_cfg = AcrdServerConfig {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
                listen_addr: listen.as_ptr(),
                peer_id: peer_id.as_ptr(),
                allowed_initiator_id: std::ptr::null(),
                secret: secret.as_ptr(),
                secret_len: secret.len(),
                secret_file_path: std::ptr::null(),
                io_timeout_secs: 30,
                reserved0: 0,
                on_listening: Some(bench_on_listening),
                on_listening_ctx: state_ptr,
            };
            let cbs = AcrdExpertServerCallbacks {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdExpertServerCallbacks>() as u32,
                user_data: state_ptr,
                on_hello: Some(bench_on_hello),
                on_assign: Some(bench_on_assign),
                on_load: Some(bench_on_load),
                on_eval: Some(bench_on_eval),
            };
            assert_eq!(unsafe { acrd_serve_expert_tcp(&srv_cfg, &cbs, &*stop_srv) }, 0);
        });

        let port = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let addr_c = CString::new(format!("127.0.0.1:{port}")).unwrap();
        let exp_resp_c = CString::new("bench-worker").unwrap();
        let mut err = [0i8; 256];
        let mut hello = AcrdExpertHello::default();
        let cli_cfg = AcrdExpertClientConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdExpertClientConfig>() as u32,
            addr: addr_c.as_ptr(),
            peer_id: std::ptr::null(),
            expected_responder_id: exp_resp_c.as_ptr(),
            secret: secret.as_ptr(),
            secret_len: secret.len(),
            secret_file_path: std::ptr::null(),
            wire_dtype: WireDType::Q8_0 as u8,
            initiator_role: StageRole::Host as u8,
            reserved0: 0,
            io_timeout_secs: 30,
        };
        let cli =
            unsafe { acrd_expert_client_connect(&cli_cfg, &mut hello, err.as_mut_ptr(), err.len()) };
        assert!(!cli.is_null());

        let n_embd: u32 = 2048;
        let decode_windows: usize = if cfg!(debug_assertions) { 2 } else { 10 };
        let prefill_layers: usize = if cfg!(debug_assertions) { 4 } else { 40 };
        let load_chunks: usize = if cfg!(debug_assertions) { 2 } else { 16 };
        let load_chunk_bytes: usize = 4 * 1024 * 1024;

        // 1. 40L T=8 Decode (n_active=8, n_pairs=32, n_embd=2048, Q8_0)
        let dec_t: u16 = 8;
        let dec_pairs: Vec<AcrdExpertEvalPair> = (0..32u16)
            .map(|i| AcrdExpertEvalPair {
                active_tok_idx: i % dec_t,
                expert_id: i,
            })
            .collect();
        let dec_weights = vec![0.25f32; dec_pairs.len()];
        let dec_x = vec![0.5f32; dec_t as usize * n_embd as usize];
        let mut dec_out = vec![0.0f32; dec_t as usize * n_embd as usize];
        let mut comp_us = 0u32;
        let mut wall_us = 0u32;

        // Warmup 4 layers
        for l in 0..4u32 {
            let req = AcrdExpertEvalReq {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdExpertEvalReq>() as u32,
                plan_epoch: 1,
                layer_id: l,
                n_embd,
                n_active_tokens: dec_t,
                n_pairs: dec_pairs.len() as u16,
                wire_dtype: 0,
                eval_flags: 0,
                reserved0: 0,
                pairs: dec_pairs.as_ptr(),
                weights_f32: dec_weights.as_ptr(),
                x_f32: dec_x.as_ptr(),
            };
            assert_eq!(unsafe { acrd_expert_client_eval_begin(cli, &req, err.as_mut_ptr(), err.len()) }, 0);
            assert_eq!(
                unsafe {
                    acrd_expert_client_eval_finish(
                        cli,
                        dec_out.as_mut_ptr(),
                        dec_t,
                        &mut comp_us,
                        &mut wall_us,
                        err.as_mut_ptr(),
                        err.len(),
                    )
                },
                0
            );
        }

        let t0 = Instant::now();
        for _w in 0..decode_windows {
            for l in 0..40u32 {
                let req = AcrdExpertEvalReq {
                    abi_version: ACRD_CABI_VERSION,
                    struct_size: std::mem::size_of::<AcrdExpertEvalReq>() as u32,
                    plan_epoch: 1,
                    layer_id: l,
                    n_embd,
                    n_active_tokens: dec_t,
                    n_pairs: dec_pairs.len() as u16,
                    wire_dtype: 0,
                    eval_flags: 0,
                    reserved0: 0,
                    pairs: dec_pairs.as_ptr(),
                    weights_f32: dec_weights.as_ptr(),
                    x_f32: dec_x.as_ptr(),
                };
                assert_eq!(
                    unsafe { acrd_expert_client_eval_begin(cli, &req, err.as_mut_ptr(), err.len()) },
                    0
                );
                assert_eq!(
                    unsafe {
                        acrd_expert_client_eval_finish(
                            cli,
                            dec_out.as_mut_ptr(),
                            dec_t,
                            &mut comp_us,
                            &mut wall_us,
                            err.as_mut_ptr(),
                            err.len(),
                        )
                    },
                    0
                );
            }
        }
        let dec_el = t0.elapsed();
        let dec_ms_per_40l = dec_el.as_secs_f64() * 1e3 / decode_windows as f64;
        let dec_us_per_layer = dec_el.as_secs_f64() * 1e6 / (decode_windows * 40) as f64;
        assert!((dec_out[0] - 0.5).abs() < 0.05);

        // 2. T=512 Prefill (n_active=512, n_pairs=1024, n_embd=2048, Q8_0)
        let pf_t: u16 = 512;
        let pf_pairs: Vec<AcrdExpertEvalPair> = (0..1024u16)
            .map(|i| AcrdExpertEvalPair {
                active_tok_idx: i % pf_t,
                expert_id: i % 32,
            })
            .collect();
        let pf_weights = vec![0.5f32; pf_pairs.len()];
        let pf_x = vec![0.25f32; pf_t as usize * n_embd as usize];
        let mut pf_out = vec![0.0f32; pf_t as usize * n_embd as usize];

        let t1 = Instant::now();
        for l in 0..prefill_layers as u32 {
            let req = AcrdExpertEvalReq {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdExpertEvalReq>() as u32,
                plan_epoch: 1,
                layer_id: l,
                n_embd,
                n_active_tokens: pf_t,
                n_pairs: pf_pairs.len() as u16,
                wire_dtype: 0,
                eval_flags: 0,
                reserved0: 0,
                pairs: pf_pairs.as_ptr(),
                weights_f32: pf_weights.as_ptr(),
                x_f32: pf_x.as_ptr(),
            };
            assert_eq!(
                unsafe { acrd_expert_client_eval_begin(cli, &req, err.as_mut_ptr(), err.len()) },
                0
            );
            assert_eq!(
                unsafe {
                    acrd_expert_client_eval_finish(
                        cli,
                        pf_out.as_mut_ptr(),
                        pf_t,
                        &mut comp_us,
                        &mut wall_us,
                        err.as_mut_ptr(),
                        err.len(),
                    )
                },
                0
            );
        }
        let pf_el = t1.elapsed();
        let pf_ms_per_layer = pf_el.as_secs_f64() * 1e3 / prefill_layers as f64;
        let pf_40l_ms = pf_ms_per_layer * 40.0;
        let pf_q8_bytes_roundtrip = (pf_t as f64) * (n_embd as f64 / 32.0 * 34.0) * 2.0;
        let pf_mb_s = (pf_q8_bytes_roundtrip * prefill_layers as f64) / (1024.0 * 1024.0) / pf_el.as_secs_f64();
        assert!((pf_out[0] - 0.25).abs() < 0.05);

        // 3. 4 MiB x 16 ExpertLoad (64 MiB total, verifying buffer reuse)
        let blob = vec![0xA5u8; load_chunk_bytes];
        let item = AcrdExpertLoadItem {
            layer_id: 0,
            expert_id: 0,
            gate_ptr: blob.as_ptr(),
            gate_len: load_chunk_bytes as u32,
            up_ptr: std::ptr::null(),
            up_len: 0,
            down_ptr: std::ptr::null(),
            down_len: 0,
            extra_ptr: std::ptr::null(),
            extra_len: 0,
        };
        let mut load_rsp = AcrdExpertLoadRsp::default();
        let t2 = Instant::now();
        for c in 0..load_chunks {
            let load_req = AcrdExpertLoadReq {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdExpertLoadReq>() as u32,
                plan_epoch: 1,
                items: &item,
                n_items: 1,
                flags: if c + 1 == load_chunks {
                    ACRD_EXPERT_LOAD_FLAG_FINAL
                } else {
                    0
                },
                reserved0: 0,
            };
            assert_eq!(
                unsafe {
                    acrd_expert_client_load(
                        cli,
                        &load_req,
                        &mut load_rsp,
                        err.as_mut_ptr(),
                        err.len(),
                    )
                },
                0
            );
            assert_eq!(load_rsp.loaded_bytes, load_chunk_bytes as u64);
        }
        let load_el = t2.elapsed();
        let load_mib = (load_chunks * load_chunk_bytes) as f64 / (1024.0 * 1024.0);
        let load_mb_s = load_mib / load_el.as_secs_f64();

        // Confirm sync_buf was reused (not re-allocated empty)
        let cli_ref = unsafe { &*cli };
        assert!(cli_ref.sync_buf.capacity() >= HEADER_BYTES + load_chunk_bytes + MAC_BYTES);

        println!(
            "[wire-io-bench] 40L T=8 Decode (Q8_0, n_embd=2048): {dec_ms_per_40l:.2} ms/40L ({dec_us_per_layer:.1} us/layer, {decode_windows} wins)"
        );
        println!(
            "[wire-io-bench] T=512 Prefill (Q8_0, n_embd=2048): {pf_ms_per_layer:.3} ms/layer ({pf_40l_ms:.2} ms/40L, {pf_mb_s:.1} MiB/s wire RT)"
        );
        println!(
            "[wire-io-bench] ExpertLoad (4 MiB x {load_chunks} = {load_mib:.0} MiB): {:.2} ms ({load_mb_s:.1} MiB/s)",
            load_el.as_secs_f64() * 1e3
        );

        unsafe { acrd_expert_client_destroy(cli) };
        stop.store(1, Ordering::Release);
        srv.join().unwrap();
    }

    struct FaultProxy {
        port: u16,
        mode: Arc<AtomicU8>,
        stop: Arc<AtomicU8>,
        handle: Option<JoinHandle<()>>,
    }

    impl FaultProxy {
        fn start(target_port: u16) -> Self {
            use std::io::{ErrorKind, Read, Write};
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let port = listener.local_addr().unwrap().port();
            let mode = Arc::new(AtomicU8::new(0));
            let stop = Arc::new(AtomicU8::new(0));
            let mode_bg = Arc::clone(&mode);
            let stop_bg = Arc::clone(&stop);
            let handle = std::thread::spawn(move || {
                let mut workers = Vec::new();
                while stop_bg.load(Ordering::Acquire) == 0 {
                    let (client, _) = match listener.accept() {
                        Ok(pair) => pair,
                        Err(e) if e.kind() == ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(10));
                            continue;
                        }
                        Err(_) => break,
                    };
                    let Ok(server) = TcpStream::connect(format!("127.0.0.1:{target_port}")) else {
                        break;
                    };
                    let _ = client.set_nonblocking(false);
                    let _ = client.set_read_timeout(Some(Duration::from_millis(50)));
                    let _ = server.set_read_timeout(Some(Duration::from_millis(50)));
                    let Ok(mut c_rd) = client.try_clone() else {
                        continue;
                    };
                    let Ok(mut s_wr) = server.try_clone() else {
                        continue;
                    };
                    let mut c_wr = client;
                    let mut s_rd = server;
                    let done = Arc::new(AtomicU8::new(0));
                    let done_c2s = Arc::clone(&done);
                    let stop_c2s = Arc::clone(&stop_bg);
                    let c2s = std::thread::spawn(move || {
                        let mut buf = [0u8; 4096];
                        while stop_c2s.load(Ordering::Acquire) == 0
                            && done_c2s.load(Ordering::Acquire) == 0
                        {
                            match c_rd.read(&mut buf) {
                                Ok(0) => break,
                                Ok(n) => {
                                    if s_wr.write_all(&buf[..n]).is_err() || s_wr.flush().is_err() {
                                        break;
                                    }
                                }
                                Err(e)
                                    if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                                Err(_) => break,
                            }
                        }
                        let _ = s_wr.shutdown(Shutdown::Both);
                    });
                    let mode_s2c = Arc::clone(&mode_bg);
                    let stop_s2c = Arc::clone(&stop_bg);
                    let s2c = std::thread::spawn(move || {
                        let mut buf = [0u8; 4096];
                        while stop_s2c.load(Ordering::Acquire) == 0 {
                            match s_rd.read(&mut buf) {
                                Ok(0) => break,
                                Ok(n) => {
                                    let action = mode_s2c.swap(0, Ordering::AcqRel);
                                    match action {
                                        1 => break, // clean TCP FIN before response frame
                                        2 => {
                                            let _ = c_wr.write_all(&buf[..n.min(4)]);
                                            let _ = c_wr.flush();
                                            break; // mid-frame EOF
                                        }
                                        3 => {
                                            let flip = n.saturating_sub(1);
                                            buf[flip] ^= 0xFF;
                                            let _ = c_wr.write_all(&buf[..n]);
                                            let _ = c_wr.flush();
                                            break; // corrupted MAC/payload byte
                                        }
                                        4 => {
                                            while stop_s2c.load(Ordering::Acquire) == 0 {
                                                std::thread::sleep(Duration::from_millis(20));
                                            }
                                            break;
                                        }
                                        _ => {
                                            if c_wr.write_all(&buf[..n]).is_err()
                                                || c_wr.flush().is_err()
                                            {
                                                break;
                                            }
                                        }
                                    }
                                }
                                Err(e)
                                    if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                                Err(_) => break,
                            }
                        }
                        done.store(1, Ordering::Release);
                        let _ = c_wr.shutdown(Shutdown::Both);
                        let _ = s_rd.shutdown(Shutdown::Both);
                    });
                    workers.push(c2s);
                    workers.push(s2c);
                }
                for w in workers {
                    let _ = w.join();
                }
            });
            Self {
                port,
                mode,
                stop,
                handle: Some(handle),
            }
        }
    }

    impl Drop for FaultProxy {
        fn drop(&mut self) {
            self.stop.store(1, Ordering::Release);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn spawn_test_expert_server(
        secret: [u8; 32],
        io_timeout_secs: u32,
    ) -> (u16, Arc<AtomicU8>, JoinHandle<()>) {
        let (tx, rx) = mpsc::channel();
        let stop = Arc::new(AtomicU8::new(0));
        let stop_srv = Arc::clone(&stop);
        let srv = std::thread::spawn(move || {
            let listen = CString::new("127.0.0.1:0").unwrap();
            let mut state = Box::new(MockExpertWorker {
                port_tx: Some(tx),
                n_layers: 1,
                n_experts: 2,
                n_embd: 4,
                ff_dim: 4,
                model_hash: None,
                layer_specs: Vec::new(),
                loaded: HashMap::from([((0, 0), (vec![1u8], Vec::new()))]),
                assigned: HashSet::from([(0, 0)]),
                eval_calls: 0,
            });
            let state_ptr = (&mut *state as *mut MockExpertWorker) as *mut c_void;
            let srv_cfg = AcrdServerConfig {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdServerConfig>() as u32,
                listen_addr: listen.as_ptr(),
                peer_id: std::ptr::null(),
                allowed_initiator_id: std::ptr::null(),
                secret: secret.as_ptr(),
                secret_len: secret.len(),
                secret_file_path: std::ptr::null(),
                io_timeout_secs,
                reserved0: 0,
                on_listening: Some(mock_on_listening),
                on_listening_ctx: state_ptr,
            };
            let cbs = AcrdExpertServerCallbacks {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdExpertServerCallbacks>() as u32,
                user_data: state_ptr,
                on_hello: Some(mock_on_hello),
                on_assign: Some(mock_on_assign),
                on_load: Some(mock_on_load),
                on_eval: Some(mock_on_eval),
            };
            assert_eq!(unsafe { acrd_serve_expert_tcp(&srv_cfg, &cbs, &*stop_srv) }, 0);
        });
        let port = rx.recv_timeout(Duration::from_secs(5)).unwrap();
        (port, stop, srv)
    }

    fn connect_test_client(port: u16, secret: &[u8; 32], io_timeout_secs: u32) -> *mut AcrdExpertClient {
        let addr_c = CString::new(format!("127.0.0.1:{port}")).unwrap();
        let mut err = [0i8; 256];
        let mut hello = AcrdExpertHello::default();
        let cfg = AcrdExpertClientConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdExpertClientConfig>() as u32,
            addr: addr_c.as_ptr(),
            peer_id: std::ptr::null(),
            expected_responder_id: std::ptr::null(),
            secret: secret.as_ptr(),
            secret_len: secret.len(),
            secret_file_path: std::ptr::null(),
            wire_dtype: WireDType::F32 as u8,
            initiator_role: StageRole::Host as u8,
            reserved0: 0,
            io_timeout_secs,
        };
        let cli = unsafe { acrd_expert_client_connect(&cfg, &mut hello, err.as_mut_ptr(), err.len()) };
        assert!(!cli.is_null(), "connect failed");
        cli
    }

    fn run_one_eval(cli: *mut AcrdExpertClient, expert_id: u16, err: &mut [i8; 256]) -> i32 {
        let pair = AcrdExpertEvalPair {
            active_tok_idx: 0,
            expert_id,
        };
        let weight = 1.0f32;
        let x = [1.0f32; 4];
        let mut out = [0.0f32; 4];
        let req = AcrdExpertEvalReq {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdExpertEvalReq>() as u32,
            plan_epoch: 1,
            layer_id: 0,
            n_embd: 4,
            n_active_tokens: 1,
            n_pairs: 1,
            wire_dtype: WireDType::F32 as u8,
            eval_flags: 0,
            reserved0: 0,
            pairs: &pair,
            weights_f32: &weight,
            x_f32: x.as_ptr(),
        };
        let brc = unsafe { acrd_expert_client_eval_begin(cli, &req, err.as_mut_ptr(), err.len()) };
        if brc != 0 {
            return brc;
        }
        unsafe {
            acrd_expert_client_eval_finish(
                cli,
                out.as_mut_ptr(),
                1,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                err.as_mut_ptr(),
                err.len(),
            )
        }
    }

    #[test]
    fn transport_errors_return_minus_three_and_clean_eof_poisons() {
        use std::io::ErrorKind;
        for kind in [
            ErrorKind::ConnectionReset,
            ErrorKind::BrokenPipe,
            ErrorKind::TimedOut,
            ErrorKind::WouldBlock,
            ErrorKind::ConnectionAborted,
            ErrorKind::UnexpectedEof,
        ] {
            let err: anyhow::Error = std::io::Error::new(kind, "io").into();
            assert!(is_transport_io_err(&err), "{kind:?} must be transport");
        }
        for kind in [ErrorKind::InvalidData, ErrorKind::InvalidInput] {
            let err: anyhow::Error = std::io::Error::new(kind, "bad").into();
            assert!(!is_transport_io_err(&err), "{kind:?} must not be transport");
        }

        let secret = [0x3Cu8; 32];
        let (srv_port, stop, srv) = spawn_test_expert_server(secret, 5);

        // 1 = clean TCP FIN (Ok(None)), 2 = mid-frame EOF, 4 = response timeout (1s)
        for fault_mode in [1u8, 2u8, 4u8] {
            let proxy = FaultProxy::start(srv_port);
            let cli = connect_test_client(proxy.port, &secret, if fault_mode == 4 { 1 } else { 5 });
            let mut err = [0i8; 256];
            assert_eq!(run_one_eval(cli, 0, &mut err), 0);

            proxy.mode.store(fault_mode, Ordering::Release);
            let rc = run_one_eval(cli, 0, &mut err);
            assert_eq!(rc, ACRD_ERR_TRANSPORT, "fault_mode={fault_mode}");

            // Handle must now be poisoned for subsequent eval_begin, assign, and load calls.
            assert_eq!(run_one_eval(cli, 0, &mut err), ACRD_ERR_TRANSPORT);
            let assign_req = AcrdExpertAssignReq {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdExpertAssignReq>() as u32,
                plan_epoch: 2,
                n_layers: 1,
                n_experts: 2,
                n_embd: 4,
                ff_dim: 4,
                flags: 0,
                has_model_hash: 0,
                reserved0: [0; 3],
                model_hash: [0; 32],
                layer_specs: std::ptr::null(),
                n_layer_specs: 0,
                assignments: std::ptr::null(),
                n_assignments: 0,
            };
            assert_eq!(
                unsafe {
                    acrd_expert_client_assign(
                        cli,
                        &assign_req,
                        std::ptr::null_mut(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                },
                ACRD_ERR_TRANSPORT
            );
            let load_req = AcrdExpertLoadReq {
                abi_version: ACRD_CABI_VERSION,
                struct_size: std::mem::size_of::<AcrdExpertLoadReq>() as u32,
                plan_epoch: 2,
                items: std::ptr::null(),
                n_items: 0,
                flags: 0,
                reserved0: 0,
            };
            assert_eq!(
                unsafe {
                    acrd_expert_client_load(
                        cli,
                        &load_req,
                        std::ptr::null_mut(),
                        err.as_mut_ptr(),
                        err.len(),
                    )
                },
                ACRD_ERR_TRANSPORT
            );
            unsafe { acrd_expert_client_destroy(cli) };
            drop(proxy);
        }

        stop.store(1, Ordering::Release);
        srv.join().unwrap();
    }

    #[test]
    fn remote_error_bad_args_and_mac_failure_return_minus_one() {
        let secret = [0x4Du8; 32];
        let (srv_port, stop, srv) = spawn_test_expert_server(secret, 5);
        let proxy = FaultProxy::start(srv_port);
        let cli = connect_test_client(proxy.port, &secret, 5);
        let mut err = [0i8; 256];

        // Bad args -> -1 (not -3)
        assert_eq!(
            unsafe {
                acrd_expert_client_eval_begin(cli, std::ptr::null(), err.as_mut_ptr(), err.len())
            },
            -1
        );
        let bad_load = AcrdExpertLoadReq {
            abi_version: ACRD_CABI_VERSION + 1,
            struct_size: std::mem::size_of::<AcrdExpertLoadReq>() as u32,
            plan_epoch: 1,
            items: std::ptr::null(),
            n_items: 0,
            flags: 0,
            reserved0: 0,
        };
        assert_eq!(
            unsafe {
                acrd_expert_client_load(
                    cli,
                    &bad_load,
                    std::ptr::null_mut(),
                    err.as_mut_ptr(),
                    err.len(),
                )
            },
            -1
        );

        // Remote ErrorRsp (unloaded expert_id=1) -> -1, and connection stays usable.
        assert_eq!(run_one_eval(cli, 1, &mut err), -1);
        assert_eq!(run_one_eval(cli, 0, &mut err), 0);

        // Corrupted MAC/payload -> -1 (not -3), and subsequent calls stay poisoned with -1.
        proxy.mode.store(3, Ordering::Release);
        assert_eq!(run_one_eval(cli, 0, &mut err), -1);
        assert_eq!(run_one_eval(cli, 0, &mut err), -1);

        unsafe { acrd_expert_client_destroy(cli) };
        drop(proxy);
        stop.store(1, Ordering::Release);
        srv.join().unwrap();
    }

    #[test]
    fn connect_and_handshake_timeouts_are_bounded_and_restored() {
        assert_eq!(
            connect_and_pre_auth_timeouts(Duration::from_secs(300)),
            (Duration::from_secs(5), Duration::from_secs(15))
        );
        assert_eq!(
            connect_and_pre_auth_timeouts(Duration::from_secs(10)),
            (Duration::from_secs(5), Duration::from_secs(10))
        );
        assert_eq!(
            connect_and_pre_auth_timeouts(Duration::from_secs(2)),
            (Duration::from_secs(2), Duration::from_secs(2))
        );

        // Listener accepts without sending AuthReply; connect with io_timeout_secs=1 fails fast.
        let stall = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let stall_port = stall.local_addr().unwrap().port();
        let acceptor = std::thread::spawn(move || {
            let _accepted = stall.accept().ok();
            std::thread::sleep(Duration::from_secs(3));
        });
        let secret = [0x6Eu8; 32];
        let addr_c = CString::new(format!("127.0.0.1:{stall_port}")).unwrap();
        let mut err = [0i8; 256];
        let cfg = AcrdExpertClientConfig {
            abi_version: ACRD_CABI_VERSION,
            struct_size: std::mem::size_of::<AcrdExpertClientConfig>() as u32,
            addr: addr_c.as_ptr(),
            peer_id: std::ptr::null(),
            expected_responder_id: std::ptr::null(),
            secret: secret.as_ptr(),
            secret_len: secret.len(),
            secret_file_path: std::ptr::null(),
            wire_dtype: WireDType::F32 as u8,
            initiator_role: StageRole::Host as u8,
            reserved0: 0,
            io_timeout_secs: 1,
        };
        let t0 = Instant::now();
        let cli = unsafe {
            acrd_expert_client_connect(&cfg, std::ptr::null_mut(), err.as_mut_ptr(), err.len())
        };
        assert!(cli.is_null());
        assert!(t0.elapsed() < Duration::from_secs(4));
        let _ = acceptor.join();

        // After successful ExpertHello, full io_timeout (> 15s pre-auth cap) is restored.
        let (srv_port, stop, srv) = spawn_test_expert_server(secret, 20);
        let live = connect_test_client(srv_port, &secret, 20);
        let live_ref = unsafe { &*live };
        assert_eq!(live_ref.shutdown_stream.read_timeout().unwrap(), Some(Duration::from_secs(20)));
        assert_eq!(live_ref.shutdown_stream.write_timeout().unwrap(), Some(Duration::from_secs(20)));
        unsafe { acrd_expert_client_destroy(live) };
        stop.store(1, Ordering::Release);
        srv.join().unwrap();
    }
}
