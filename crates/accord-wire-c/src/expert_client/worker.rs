//! Background I/O worker thread and synchronized mailbox for `AcrdExpertClient`.
//!
//! Role: executes authenticated TCP handshake + `ExpertHello` during connection, then owns the
//! `AuthenticatedChannel<BufferedTcpStream<TcpStream>>` on a dedicated worker thread to perform
//! overlapped single-copy `send_frame_prefixed`, zero-shrink `recv_frame_into_raw_on_recv`
//! (per-frame `TCP_QUICKACK` re-arm), and header validation while reusing all buffers.
//! Input: `IoCmd` jobs submitted through `IoShared` (`SyncAssign`, `SyncLoad`, `Eval`, `Shutdown`).
//! Output: `IoResult` completions and raw verified `eval_rx_payload` slices returned via `IoMailbox`.
//! Invariants: channel poisoning propagates into `fatal_err` so subsequent calls fail immediately;
//! `IoCmd::Shutdown` exits cleanly and signals waiting callers after releasing the mutex.

use super::{
    connect_and_pre_auth_timeouts, connect_tcp_with_timeout, is_transport_io_err,
};
use crate::buf_stream::BufferedTcpStream;
use crate::ffi_expert::{
    ACRD_EXPERT_MAX_FORMATS, AcrdExpertClientConfig, AcrdExpertHello, EXPERT_CLIENT_ID,
    EXPERT_RESPONDER_ID,
};
use crate::ffi_types::{
    read_extensible_struct, validate_extensible_struct_header, write_extensible_struct,
};
use crate::read_c_str;
use crate::tcp_server::load_secret_unified;
use accord_wire::{
    AuthenticatedChannel, EdgeKind, ErrorRspPayload, ExpertAssignRsp, ExpertEvalRspRef,
    ExpertHelloReq, ExpertHelloRsp, ExpertLoadRsp, FrameBounds, StageRole, WireDType, WireOp,
    tcp_tune,
};
use anyhow::{Context, bail, ensure};
use std::net::TcpStream;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

pub(super) enum IoCmd {
    Idle,
    SyncAssign {
        expected_plan_epoch: u64,
        expect_keep_existing: bool,
        expected_n_assignments: usize,
    },
    SyncLoad {
        expected_plan_epoch: u64,
    },
    Eval {
        plan_epoch: u64,
        layer_id: u32,
        n_embd: u32,
        n_active_tokens: u16,
        wire_dtype: WireDType,
    },
    Shutdown,
}

pub(super) enum IoResult {
    None,
    AssignOk(ExpertAssignRsp),
    LoadOk(ExpertLoadRsp),
    EvalOk {
        compute_us: u32,
        n_out_rows: u16,
        dtype: WireDType,
        rows_offset: usize,
        rows_len: usize,
    },
    Err {
        msg: String,
        transport: bool,
    },
}

pub(super) struct IoMailbox {
    pub(super) cmd: IoCmd,
    pub(super) result_ready: bool,
    pub(super) worker_exited: bool,
    pub(super) fatal_err: Option<(String, bool)>,
    pub(super) sync_payload: Vec<u8>,
    pub(super) eval_tx_buf: Vec<u8>,
    pub(super) eval_rx_payload: Vec<u8>,
    pub(super) result: IoResult,
}

impl IoMailbox {
    pub(super) fn new() -> Self {
        Self {
            cmd: IoCmd::Idle,
            result_ready: false,
            worker_exited: false,
            fatal_err: None,
            sync_payload: Vec::new(),
            eval_tx_buf: Vec::new(),
            eval_rx_payload: Vec::new(),
            result: IoResult::None,
        }
    }
}

pub(super) struct IoShared {
    pub(super) lock: Mutex<IoMailbox>,
    pub(super) cv_worker: Condvar,
    pub(super) cv_caller: Condvar,
}

fn recv_expected_rsp(
    ch: &mut AuthenticatedChannel<BufferedTcpStream<TcpStream>>,
    expected_op: WireOp,
    rx_payload: &mut Vec<u8>,
) -> anyhow::Result<(u32, usize)> {
    let Some((fh, rx_len)) = ch.recv_frame_into_raw_on_recv(rx_payload, |s| s.rearm_quickack())?
    else {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            format!("remote expert worker closed connection awaiting {expected_op:?}"),
        )
        .into());
    };
    if fh.op == WireOp::ErrorRsp {
        let msg = match ErrorRspPayload::decode(&rx_payload[..rx_len]) {
            Ok(err_rsp) => format!("remote error ({:?}): {}", err_rsp.code, err_rsp.message),
            Err(_) => "remote error (malformed ErrorRsp)".to_owned(),
        };
        bail!("{msg}");
    }
    ensure!(
        fh.op == expected_op,
        "unexpected response opcode {:?} (expected {expected_op:?})",
        fh.op
    );
    Ok((fh.flags, rx_len))
}

fn exec_assign_rpc(
    ch: &mut AuthenticatedChannel<BufferedTcpStream<TcpStream>>,
    expected_plan_epoch: u64,
    expect_keep_existing: bool,
    expected_n_assignments: usize,
    frame_buf: &mut Vec<u8>,
    rx_payload: &mut Vec<u8>,
) -> anyhow::Result<IoResult> {
    ch.send_frame_prefixed(WireOp::ExpertAssign, 0, frame_buf)?;
    let (_flags, rx_len) = recv_expected_rsp(ch, WireOp::ExpertAssign, rx_payload)?;
    let rsp = ExpertAssignRsp::decode_for_request(
        &rx_payload[..rx_len],
        expect_keep_existing,
        expected_n_assignments,
    )?;
    ensure!(
        rsp.plan_epoch == expected_plan_epoch,
        "ExpertAssignRsp plan_epoch {} != expected {expected_plan_epoch}",
        rsp.plan_epoch
    );
    Ok(IoResult::AssignOk(rsp))
}

fn exec_load_rpc(
    ch: &mut AuthenticatedChannel<BufferedTcpStream<TcpStream>>,
    expected_plan_epoch: u64,
    frame_buf: &mut Vec<u8>,
    rx_payload: &mut Vec<u8>,
) -> anyhow::Result<IoResult> {
    ch.send_frame_prefixed(WireOp::ExpertLoad, 0, frame_buf)?;
    let (_flags, rx_len) = recv_expected_rsp(ch, WireOp::ExpertLoad, rx_payload)?;
    let rsp = ExpertLoadRsp::decode(&rx_payload[..rx_len])?;
    ensure!(
        rsp.plan_epoch == expected_plan_epoch,
        "ExpertLoadRsp plan_epoch {} != expected {expected_plan_epoch}",
        rsp.plan_epoch
    );
    Ok(IoResult::LoadOk(rsp))
}

#[allow(clippy::too_many_arguments)]
fn exec_eval_rpc(
    ch: &mut AuthenticatedChannel<BufferedTcpStream<TcpStream>>,
    wire_dtype: WireDType,
    plan_epoch: u64,
    layer_id: u32,
    n_embd: u32,
    n_active_tokens: u16,
    tx_buf: &mut Vec<u8>,
    rx_payload: &mut Vec<u8>,
) -> anyhow::Result<IoResult> {
    ch.send_frame_prefixed(WireOp::ExpertEval, wire_dtype.flag_bits(), tx_buf)?;
    let (rsp_flags, rx_len) = recv_expected_rsp(ch, WireOp::ExpertEval, rx_payload)?;
    let rsp = ExpertEvalRspRef::decode(&rx_payload[..rx_len], rsp_flags)?;
    ensure!(
        rsp.plan_epoch == plan_epoch
            && rsp.layer_id == layer_id
            && rsp.n_embd == n_embd
            && rsp.n_out_rows == n_active_tokens
            && rsp.eval_flags == 0,
        "ExpertEvalRsp metadata mismatch (epoch={}, layer={}, embd={}, out_rows={}, flags=0x{:02x})",
        rsp.plan_epoch,
        rsp.layer_id,
        rsp.n_embd,
        rsp.n_out_rows,
        rsp.eval_flags
    );
    let rows_len = rsp.out_rows.len();
    let rows_offset = if rows_len == 0 {
        0
    } else {
        rsp.out_rows.as_ptr() as usize - rx_payload.as_ptr() as usize
    };
    Ok(IoResult::EvalOk {
        compute_us: rsp.compute_us,
        n_out_rows: rsp.n_out_rows,
        dtype: rsp.dtype,
        rows_offset,
        rows_len,
    })
}

fn run_io_worker(
    mut ch: AuthenticatedChannel<BufferedTcpStream<TcpStream>>,
    shared: Arc<IoShared>,
) {
    let mut rx_payload = Vec::new();
    let mut work_eval_tx = Vec::new();
    let mut work_sync_payload = Vec::new();

    loop {
        let cmd = {
            let mut mb = shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match mb.cmd {
                    IoCmd::Idle => {
                        mb = shared.cv_worker.wait(mb).unwrap_or_else(|e| e.into_inner());
                    }
                    IoCmd::Shutdown => {
                        mb.worker_exited = true;
                        drop(mb);
                        shared.cv_caller.notify_all();
                        return;
                    }
                    IoCmd::SyncAssign {
                        expected_plan_epoch,
                        expect_keep_existing,
                        expected_n_assignments,
                    } => {
                        std::mem::swap(&mut work_sync_payload, &mut mb.sync_payload);
                        mb.cmd = IoCmd::Idle;
                        break IoCmd::SyncAssign {
                            expected_plan_epoch,
                            expect_keep_existing,
                            expected_n_assignments,
                        };
                    }
                    IoCmd::SyncLoad {
                        expected_plan_epoch,
                    } => {
                        std::mem::swap(&mut work_sync_payload, &mut mb.sync_payload);
                        mb.cmd = IoCmd::Idle;
                        break IoCmd::SyncLoad {
                            expected_plan_epoch,
                        };
                    }
                    IoCmd::Eval {
                        plan_epoch,
                        layer_id,
                        n_embd,
                        n_active_tokens,
                        wire_dtype,
                    } => {
                        std::mem::swap(&mut work_eval_tx, &mut mb.eval_tx_buf);
                        mb.cmd = IoCmd::Idle;
                        break IoCmd::Eval {
                            plan_epoch,
                            layer_id,
                            n_embd,
                            n_active_tokens,
                            wire_dtype,
                        };
                    }
                }
            }
        };

        let is_eval = matches!(cmd, IoCmd::Eval { .. });
        let outcome = match cmd {
            IoCmd::SyncAssign {
                expected_plan_epoch,
                expect_keep_existing,
                expected_n_assignments,
            } => exec_assign_rpc(
                &mut ch,
                expected_plan_epoch,
                expect_keep_existing,
                expected_n_assignments,
                &mut work_sync_payload,
                &mut rx_payload,
            ),
            IoCmd::SyncLoad {
                expected_plan_epoch,
            } => exec_load_rpc(
                &mut ch,
                expected_plan_epoch,
                &mut work_sync_payload,
                &mut rx_payload,
            ),
            IoCmd::Eval {
                plan_epoch,
                layer_id,
                n_embd,
                n_active_tokens,
                wire_dtype,
            } => exec_eval_rpc(
                &mut ch,
                wire_dtype,
                plan_epoch,
                layer_id,
                n_embd,
                n_active_tokens,
                &mut work_eval_tx,
                &mut rx_payload,
            ),
            IoCmd::Idle | IoCmd::Shutdown => unreachable!(),
        };

        let poisoned = ch.is_poisoned();
        {
            let mut mb = shared.lock.lock().unwrap_or_else(|e| e.into_inner());
            if is_eval {
                std::mem::swap(&mut work_eval_tx, &mut mb.eval_tx_buf);
                std::mem::swap(&mut rx_payload, &mut mb.eval_rx_payload);
            } else {
                std::mem::swap(&mut work_sync_payload, &mut mb.sync_payload);
            }
            match outcome {
                Ok(res) => mb.result = res,
                Err(e) => {
                    let transport = is_transport_io_err(&e);
                    let msg = format!("{e:#}");
                    if poisoned || transport {
                        mb.fatal_err = Some((msg.clone(), transport));
                    }
                    mb.result = IoResult::Err { msg, transport };
                }
            }
            mb.result_ready = true;
        }
        shared.cv_caller.notify_one();
    }
}

pub(super) fn connect_and_spawn(
    cfg_ptr: *const AcrdExpertClientConfig,
    out_hello: *mut AcrdExpertHello,
) -> anyhow::Result<(WireDType, Arc<IoShared>, TcpStream, JoinHandle<()>)> {
    // SAFETY: `read_extensible_struct` checks null, alignment, `abi_version`, and `struct_size`.
    let cfg = unsafe {
        read_extensible_struct(
            cfg_ptr,
            AcrdExpertClientConfig::V4_BASE_SIZE,
            "acrd_expert_client_config_t",
        )?
    };
    ensure!(
        cfg.reserved0 == 0,
        "acrd_expert_client_config_t.reserved0 must be 0, got {}",
        cfg.reserved0
    );
    // SAFETY: Caller guarantees valid C strings / secret buffer per C-ABI contract.
    let addr_str = unsafe { read_c_str(cfg.addr, "addr")? };
    let peer_id = if cfg.peer_id.is_null() {
        EXPERT_CLIENT_ID.to_owned()
    } else {
        // SAFETY: Verified non-null; caller guarantees valid NUL-terminated UTF-8 string.
        let s = unsafe { read_c_str(cfg.peer_id, "peer_id")? };
        ensure!(!s.is_empty(), "acrd_expert_client_config_t.peer_id must not be empty");
        s
    };
    let expected_responder_id = if cfg.expected_responder_id.is_null() {
        EXPERT_RESPONDER_ID.to_owned()
    } else {
        // SAFETY: Verified non-null; caller guarantees valid NUL-terminated UTF-8 string.
        let s = unsafe { read_c_str(cfg.expected_responder_id, "expected_responder_id")? };
        ensure!(
            !s.is_empty(),
            "acrd_expert_client_config_t.expected_responder_id must not be empty"
        );
        s
    };
    // SAFETY: Caller guarantees valid secret pointer/length or secret file path.
    let secret =
        unsafe { load_secret_unified(cfg.secret, cfg.secret_len, cfg.secret_file_path)? };

    let dtype = WireDType::from_u8(cfg.wire_dtype)?;
    ensure!(
        dtype != WireDType::None,
        "wire_dtype must be numeric (F32=1, BF16=2, F16=3, Q8_0=4)"
    );
    let initiator_role = StageRole::from_u8(cfg.initiator_role)?;

    if !out_hello.is_null() {
        // Pre-validate output struct header before opening TCP so ABI mismatches fail fast.
        // SAFETY: Caller guarantees stamped header if non-null.
        let _ = unsafe {
            validate_extensible_struct_header(
                out_hello,
                AcrdExpertHello::V4_BASE_SIZE,
                "acrd_expert_hello_t",
            )?
        };
    }

    let timeout = Duration::from_secs(if cfg.io_timeout_secs == 0 {
        300
    } else {
        cfg.io_timeout_secs as u64
    });

    let (connect_timeout, pre_auth_timeout) = connect_and_pre_auth_timeouts(timeout);
    let stream = connect_tcp_with_timeout(&addr_str, connect_timeout)?;
    let _ = tcp_tune::tune_tcp_stream(&stream, Some(pre_auth_timeout), Some(pre_auth_timeout))?;

    let mut ch = AuthenticatedChannel::connect_initiator(
        BufferedTcpStream::new(stream),
        secret.as_slice(),
        EdgeKind::HostToWorker,
        initiator_role,
        StageRole::Stage,
        &peer_id,
        &expected_responder_id,
        FrameBounds::expert_worker(),
    )
    .context("Expert Fabric mutual HMAC-SHA256 handshake failed")?;

    let hello_req = ExpertHelloReq::new().encode()?;
    ch.send_frame(WireOp::ExpertHello, 0, &hello_req)?;
    let mut rx_buf = Vec::new();
    let (_, rx_len) = recv_expected_rsp(&mut ch, WireOp::ExpertHello, &mut rx_buf)?;
    let hello = ExpertHelloRsp::decode(&rx_buf[..rx_len])?;
    ch.stream_mut()
        .set_read_timeout(Some(timeout))
        .context("restore Expert Fabric client TCP read timeout")?;
    ch.stream_mut()
        .set_write_timeout(Some(timeout))
        .context("restore Expert Fabric client TCP write timeout")?;
    let shutdown_stream = ch
        .stream_mut()
        .try_clone()
        .context("clone Expert Fabric client TCP stream for teardown")?;

    if !out_hello.is_null() {
        let mut c_hello = AcrdExpertHello {
            server_version: hello.server_version,
            cpu_threads: hello.cpu_threads,
            max_ram_bytes: hello.max_ram_bytes,
            capabilities: hello.capabilities,
            max_batch_tokens: hello.max_batch_tokens,
            n_formats: hello.format_ids.len() as u16,
            reserved0: hello.reserved,
            ..AcrdExpertHello::default()
        };
        let n = hello.format_ids.len().min(ACRD_EXPERT_MAX_FORMATS);
        c_hello.format_ids[..n].copy_from_slice(&hello.format_ids[..n]);
        // SAFETY: `out_hello` was verified non-null, aligned, and stamped above.
        unsafe {
            write_extensible_struct(
                out_hello,
                c_hello,
                AcrdExpertHello::V4_BASE_SIZE,
                "acrd_expert_hello_t",
            )?;
        }
    }

    let shared = Arc::new(IoShared {
        lock: Mutex::new(IoMailbox::new()),
        cv_worker: Condvar::new(),
        cv_caller: Condvar::new(),
    });
    let worker_shared = Arc::clone(&shared);
    let io_thread = std::thread::Builder::new()
        .name("acrd-expert-io".to_owned())
        .spawn(move || run_io_worker(ch, worker_shared))
        .context("spawn Expert Fabric I/O worker thread")?;

    Ok((dtype, shared, shutdown_stream, io_thread))
}
