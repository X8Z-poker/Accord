//! Authenticated remote agent session tracking, background heartbeat probing, and RAII
//! worker fleet supervision for `accord up`.
//!
//! - **Inputs**: authenticated [`AuthenticatedChannel`] sessions and spawned local
//!   [`SupervisedProcess`] children.
//! - **Outputs**: [`RemoteAgentSession`] health/lifecycle state and [`LiveWorkerFleet`] teardown.
//! - **Invariants**: `RemoteAgentSession::drop` zeroizes `island_secret`; `LiveWorkerFleet::drop`
//!   always terminates local GPU children first before stopping the heartbeat thread and sending
//!   bounded `StopWorker`/`Shutdown` notifications to healthy remotes.

use crate::agent_cmd::HandoffSecretFile;
use crate::auto_up_prep::agent_rpc_call;
use crate::plugin_caps::DiscoveredPlugin;
use crate::probe::LocalProbeReport;
use accord_engine::SupervisedProcess;
use accord_wire::{
    AgentControlReq, AuthenticatedChannel, OpHeader, ShutdownReq, WireOp, zeroize_bytes,
};
use anyhow::{Result, bail};
use std::collections::BTreeMap;
use std::net::{SocketAddr, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub(crate) struct RemoteAgentSession {
    pub(crate) peer_addr: SocketAddr,
    pub(crate) channel: AuthenticatedChannel<TcpStream>,
    pub(crate) probe: LocalProbeReport,
    pub(crate) plugins: Vec<DiscoveredPlugin>,
    pub(crate) island_secret: Vec<u8>,
    pub(crate) broken_reason: Option<String>,
}

impl RemoteAgentSession {
    pub(crate) fn is_broken(&self) -> bool {
        self.broken_reason.is_some() || self.channel.is_poisoned()
    }

    pub(crate) fn ensure_healthy(&self) -> Result<()> {
        if let Some(ref reason) = self.broken_reason {
            bail!(
                "remote Island Agent ({}) control channel is broken: {reason}",
                self.peer_addr
            );
        }
        if self.channel.is_poisoned() {
            bail!(
                "remote Island Agent ({}) control channel is poisoned",
                self.peer_addr
            );
        }
        Ok(())
    }

    pub(crate) fn mark_broken(&mut self, island_id: &str, reason: impl Into<String>) {
        let reason = reason.into();
        if self.broken_reason.is_none() {
            eprintln!(
                "accord remote agent '{island_id}' ({}) control channel broken: {reason}",
                self.peer_addr
            );
            self.broken_reason = Some(reason);
        }
        let _ = self
            .channel
            .stream_mut()
            .shutdown(std::net::Shutdown::Both);
    }
}

impl Drop for RemoteAgentSession {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.island_secret);
    }
}

pub(super) fn probe_session_heartbeat(
    island_id: &str,
    session: &mut RemoteAgentSession,
    io_timeout: Duration,
) {
    if session.is_broken() {
        return;
    }
    let sock = session.channel.stream_mut();
    let prev_rt = sock.read_timeout().ok().flatten();
    let prev_wt = sock.write_timeout().ok().flatten();
    let _ = sock.set_read_timeout(Some(io_timeout));
    let _ = sock.set_write_timeout(Some(io_timeout));

    let failure = match session.channel.send_frame(WireOp::Ping, 0, b"hb") {
        Err(err) => Some(format!("heartbeat Ping send failed: {err:#}")),
        Ok(_) => match session.channel.recv_frame() {
            Ok(Some((hdr, _))) if hdr.op == WireOp::Ping => None,
            Ok(Some((hdr, _))) => {
                Some(format!("heartbeat expected Ping reply, got {:?}", hdr.op))
            }
            Ok(None) => Some("heartbeat hit EOF on remote agent control channel".to_string()),
            Err(err) => Some(format!("heartbeat Ping recv failed: {err:#}")),
        },
    };

    if let Some(reason) = failure {
        session.mark_broken(island_id, reason);
    } else {
        let sock = session.channel.stream_mut();
        let _ = sock.set_read_timeout(prev_rt);
        let _ = sock.set_write_timeout(prev_wt);
    }
}

pub(crate) struct LiveWorkerFleet {
    pub(crate) local_children: Vec<(SupervisedProcess, HandoffSecretFile)>,
    pub(crate) remote_agents: Arc<BTreeMap<String, Mutex<RemoteAgentSession>>>,
    pub(crate) extra_handoff_files: Vec<HandoffSecretFile>,
    hb_stop: Arc<AtomicBool>,
    hb_handle: Option<std::thread::JoinHandle<()>>,
}

impl LiveWorkerFleet {
    pub(crate) fn new(remote_agents: BTreeMap<String, RemoteAgentSession>) -> Self {
        let per_island = remote_agents
            .into_iter()
            .map(|(k, v)| (k, Mutex::new(v)))
            .collect();
        Self {
            local_children: Vec::new(),
            remote_agents: Arc::new(per_island),
            extra_handoff_files: Vec::new(),
            hb_stop: Arc::new(AtomicBool::new(false)),
            hb_handle: None,
        }
    }

    pub(crate) fn start_heartbeat(&mut self) {
        // Send heartbeat every 10s (well within 45s lease timeout).
        self.start_heartbeat_with_interval(Duration::from_secs(10), Duration::from_secs(5));
    }

    pub(crate) fn start_heartbeat_with_interval(
        &mut self,
        interval: Duration,
        io_timeout: Duration,
    ) {
        if self.remote_agents.is_empty() {
            return;
        }
        let agents = Arc::clone(&self.remote_agents);
        let stop = Arc::clone(&self.hb_stop);
        let poll_step = interval
            .min(Duration::from_millis(200))
            .max(Duration::from_millis(10));
        if let Ok(h) = std::thread::Builder::new()
            .name("accord-agent-hb".into())
            .spawn(move || {
                let mut next_beat = std::time::Instant::now() + interval;
                while !stop.load(Ordering::Relaxed) {
                    let now = std::time::Instant::now();
                    if now < next_beat {
                        std::thread::sleep((next_beat - now).min(poll_step));
                        continue;
                    }
                    next_beat = std::time::Instant::now() + interval;
                    for (island_id, session_mtx) in agents.iter() {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        if let Ok(mut session) = session_mtx.try_lock() {
                            probe_session_heartbeat(island_id, &mut session, io_timeout);
                        }
                    }
                }
            })
        {
            self.hb_handle = Some(h);
        }
    }
}

impl Drop for LiveWorkerFleet {
    fn drop(&mut self) {
        // Terminate local children FIRST so a blackholed remote never delays local GPU cleanup.
        for (child, _secret) in &mut self.local_children {
            let log_path = child.stderr_log_path().map(Path::to_path_buf);
            let _ = child.terminate_and_wait();
            if let Some(p) = log_path {
                let _ = std::fs::remove_file(p);
            }
        }
        self.hb_stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.hb_handle.take() {
            let _ = h.join();
        }
        let teardown_timeout = Duration::from_secs(5);
        for agent_mtx in self.remote_agents.values() {
            let mut agent = agent_mtx.lock().unwrap_or_else(|e| e.into_inner());
            if agent.is_broken() {
                let _ = agent
                    .channel
                    .stream_mut()
                    .shutdown(std::net::Shutdown::Both);
                continue;
            }
            let _ = agent
                .channel
                .stream_mut()
                .set_read_timeout(Some(teardown_timeout));
            let _ = agent
                .channel
                .stream_mut()
                .set_write_timeout(Some(teardown_timeout));
            if agent_rpc_call(&mut agent.channel, &AgentControlReq::StopWorker).is_ok() {
                let shut = ShutdownReq {
                    hdr: OpHeader::control(0, 0, 0, 0, 0),
                }
                .encode()
                .unwrap_or_default();
                let _ = agent.channel.send_frame(WireOp::Shutdown, 0, &shut);
            } else {
                let _ = agent
                    .channel
                    .stream_mut()
                    .shutdown(std::net::Shutdown::Both);
            }
        }
        // Drop and zeroize/unlink all EP & stage handoff secret files strictly AFTER local
        // children and remote stage/expert workers have stopped.
        self.extra_handoff_files.clear();
        self.local_children.clear();
    }
}
