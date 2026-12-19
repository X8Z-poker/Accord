//! Authenticated control session loop for `ManagedAgentServer`.
//!
//! Role: processes framed `Ping`, `SliceChunk`, `AgentRpc`, and `Shutdown` traffic on an
//! already-authenticated TCP channel while enforcing single-session and cross-host worker leases.
//! Inputs: `AuthenticatedChannel<TcpStream>` and `AuthSessionContext` from mutual auth.
//! Outputs: encoded `AgentControlRsp` / `ShutdownRsp` frames and updated worker/upload state.
//! Invariants: `Probe` and `StopWorker` bypass session-lease contention; `ShutdownAgent` checks
//! cross-host worker ownership before terminating; `SessionWorkerLease` cleans up on disconnect.

use super::ManagedAgentServer;
use crate::agent_auth::{
    ActiveSessionLease, AuthSessionContext, SessionWorkerLease, process_active_slice_chunk,
    send_busy_and_drain,
};
use crate::agent_rpc::{
    ActiveSliceUpload, check_worker_slot_busy_for_host, dispatch_agent_rpc_with_state,
};
use accord_wire::{AgentControlReq, AgentControlRsp, AuthenticatedChannel, ShutdownReq, WireOp};
use anyhow::{Result, bail};
use std::fs;
use std::io::{self, Write};
use std::net::TcpStream;
use std::sync::atomic::Ordering;

impl ManagedAgentServer {
    pub(super) fn run_authenticated_session(
        &self,
        mut ch: AuthenticatedChannel<TcpStream>,
        ctx: AuthSessionContext,
    ) -> Result<()> {
        if self.shutdown.load(Ordering::Relaxed) {
            return Ok(());
        }

        let mut session_lease = ActiveSessionLease::new(&self.active_session);
        let mut worker_lease = SessionWorkerLease::new(&self.worker_slot);
        let mut active_upload: Option<ActiveSliceUpload> = None;

        fs::create_dir_all(&ctx.cache_dir)?;

        loop {
            let Some((hdr, payload_ref)) = ch.recv_frame()? else {
                break;
            };
            // Hot path: process up to 4 MiB SliceChunk frames directly from borrowed `payload_ref`
            // without cloning into a heap `Vec<u8>`.
            if hdr.op == WireOp::SliceChunk {
                if !session_lease.try_acquire() {
                    send_busy_and_drain(&mut ch);
                    return Ok(());
                }
                if let Some(up) = active_upload.as_mut() {
                    process_active_slice_chunk(up, payload_ref);
                    continue;
                }
                let rsp = AgentControlRsp::Error {
                    message: "SliceChunk received without BeginSliceUpload".to_string(),
                };
                send_rpc_rsp(&mut ch, &rsp)?;
                continue;
            }
            let payload = payload_ref.to_vec();
            match hdr.op {
                WireOp::Ping => {
                    ch.send_frame(WireOp::Ping, 0, &payload)?;
                }
                WireOp::AgentRpc => {
                    let req = AgentControlReq::decode(&payload)?;
                    match req {
                        AgentControlReq::ShutdownAgent => {
                            if let Err(busy_err) =
                                check_worker_slot_busy_for_host(&self.worker_slot, &ctx.host_id)
                            {
                                send_rpc_rsp(
                                    &mut ch,
                                    &AgentControlRsp::Error {
                                        message: format!("{busy_err:#}"),
                                    },
                                )?;
                                continue;
                            }
                            if let Some(mut prev) =
                                self.worker_slot.lock().unwrap_or_else(|e| e.into_inner()).take()
                            {
                                prev.stop();
                            }
                            self.rpc_state.push_agent_log(format!(
                                "ShutdownAgent requested by host '{}'",
                                ctx.host_id
                            ));
                            worker_lease.owned_worker_gen = None;
                            self.shutdown.store(true, Ordering::SeqCst);
                            let _ = send_rpc_rsp(&mut ch, &AgentControlRsp::AgentShuttingDown);
                            let _ = ch.stream_mut().shutdown(std::net::Shutdown::Write);
                            break;
                        }
                        AgentControlReq::RevokeLink { group } => {
                            let rsp = match self.handle_revoke_link(&ctx.host_id, group.as_deref()) {
                                Ok(()) => {
                                    self.rpc_state.push_agent_log(format!(
                                        "RevokeLink completed for host '{}'",
                                        ctx.host_id
                                    ));
                                    worker_lease.owned_worker_gen = None;
                                    AgentControlRsp::LinkRevoked
                                }
                                Err(e) => {
                                    self.rpc_state.push_agent_log(format!(
                                        "RevokeLink error for host '{}': {e:#}",
                                        ctx.host_id
                                    ));
                                    AgentControlRsp::Error {
                                        message: format!("{e:#}"),
                                    }
                                }
                            };
                            send_rpc_rsp(&mut ch, &rsp)?;
                            if matches!(rsp, AgentControlRsp::LinkRevoked) {
                                let _ = ch.stream_mut().shutdown(std::net::Shutdown::Write);
                                break;
                            }
                        }
                        AgentControlReq::Probe
                        | AgentControlReq::StopWorker
                        | AgentControlReq::GetLogs(_)
                        | AgentControlReq::GetTelemetry(_) => {
                            let is_stop = matches!(req, AgentControlReq::StopWorker);
                            let rsp = match dispatch_agent_rpc_with_state(
                                req,
                                &ctx.island_id,
                                &ctx.host_id,
                                &ctx.island_secret.0,
                                &ctx.cache_dir,
                                ctx.local_conn_ip,
                                self.engine_bin.as_deref(),
                                self.secret_env_name.as_deref(),
                                self.stage_port,
                                self.expert_port,
                                &self.worker_slot,
                                &mut active_upload,
                                self.inprocess_backend.as_ref(),
                                Some(&self.rpc_state),
                            ) {
                                Ok(r) => {
                                    if is_stop {
                                        worker_lease.owned_worker_gen = None;
                                    }
                                    r
                                }
                                Err(e) => {
                                    self.rpc_state.push_agent_log(format!(
                                        "RPC error for host '{}': {e:#}",
                                        ctx.host_id
                                    ));
                                    AgentControlRsp::Error {
                                        message: format!("{e:#}"),
                                    }
                                }
                            };
                            send_rpc_rsp(&mut ch, &rsp)?;
                        }
                        other => {
                            if let Err(busy_err) =
                                check_worker_slot_busy_for_host(&self.worker_slot, &ctx.host_id)
                            {
                                send_rpc_rsp(
                                    &mut ch,
                                    &AgentControlRsp::Error {
                                        message: format!("{busy_err:#}"),
                                    },
                                )?;
                                continue;
                            }
                            if !session_lease.try_acquire() {
                                send_busy_and_drain(&mut ch);
                                return Ok(());
                            }
                            let rsp = match dispatch_agent_rpc_with_state(
                                other,
                                &ctx.island_id,
                                &ctx.host_id,
                                &ctx.island_secret.0,
                                &ctx.cache_dir,
                                ctx.local_conn_ip,
                                self.engine_bin.as_deref(),
                                self.secret_env_name.as_deref(),
                                self.stage_port,
                                self.expert_port,
                                &self.worker_slot,
                                &mut active_upload,
                                self.inprocess_backend.as_ref(),
                                Some(&self.rpc_state),
                            ) {
                                Ok(r) => {
                                    if matches!(r, AgentControlRsp::WorkerStarted { .. }) {
                                        worker_lease.owned_worker_gen = self
                                            .worker_slot
                                            .lock()
                                            .unwrap_or_else(|e| e.into_inner())
                                            .as_ref()
                                            .map(|s| s.worker_gen);
                                    }
                                    r
                                }
                                Err(e) => {
                                    self.rpc_state.push_agent_log(format!(
                                        "RPC error for host '{}': {e:#}",
                                        ctx.host_id
                                    ));
                                    AgentControlRsp::Error {
                                        message: format!("{e:#}"),
                                    }
                                }
                            };
                            send_rpc_rsp(&mut ch, &rsp)?;
                        }
                    }
                }
                WireOp::Shutdown => {
                    let req = ShutdownReq::decode(&payload)?;
                    let rsp = accord_wire::ShutdownRsp {
                        hdr: accord_wire::OpHeader::control(
                            0,
                            req.hdr.req_id,
                            req.hdr.op_seq,
                            0,
                            req.hdr.slot_id,
                        ),
                    };
                    ch.send_frame(WireOp::Shutdown, 0, &rsp.encode()?)?;
                    let _ = ch.stream_mut().shutdown(std::net::Shutdown::Write);
                    break;
                }
                other => bail!("unsupported op {other:?} on Agent control channel"),
            }
        }
        Ok(())
    }
}

fn send_rpc_rsp<S: io::Read + Write>(
    ch: &mut AuthenticatedChannel<S>,
    rsp: &AgentControlRsp,
) -> Result<()> {
    ch.send_frame(WireOp::AgentRpc, 0, &rsp.encode()?)?;
    Ok(())
}
