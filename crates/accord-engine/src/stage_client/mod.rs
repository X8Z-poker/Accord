//! Per-stage authenticated `ACRD v1` client wrapper, transport/routing configuration,
//! `SecurityProfile` binding, `ReadyAck` enforcement, and `OpHeader` + `TapBlock` correlation.
//!
//! Input: cluster manifest specs, stage targets, and per-edge credentials.
//! Output: authenticated `ConnectedStage` sessions and verified `ReadyAck` capabilities.
//! Invariants: redacts edge secrets in `Debug`, binds `SecurityProfile::TrustedBus`, and drops
//! channels on transport/protocol mismatch.

mod exchange;

use crate::vault_cache::{ClusterManifest, ManifestStageSpec, parse_hex_sha256};
use crate::worker::tune_tcp_stream;
use accord_wire::tcp_tune::BufferedTcpStream;
use accord_wire::{
    AuthenticatedChannel, EdgeKind, FrameBounds, ReadyAck, SecurityProfile, StageRole, TapBlock,
    TapDescriptor, WireOp,
};
use anyhow::{Context, ensure};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

pub(crate) use exchange::correlate_op_header;

/// Pipeline activation routing mode negotiated at startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineRoutingMode {
    HostRelay,
    DirectRing,
}

/// Transport endpoint for a stage worker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageTransport {
    Tcp(SocketAddr),
    Shm {
        control_addr: SocketAddr,
        shm_uri: String,
        payload_cap: usize,
    },
}

impl StageTransport {
    pub fn control_addr(&self) -> SocketAddr {
        match self {
            Self::Tcp(a) => *a,
            Self::Shm { control_addr, .. } => *control_addr,
        }
    }
}

/// Cooperative cancellation handle checked across activation & control loops.
#[derive(Clone, Default, Debug)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// Per-stage connection, `SecurityProfile`, and per-edge credential descriptor (redacts `edge_secret` in `Debug`).
#[derive(Clone)]
pub struct StageConnectTarget {
    pub stage_id: u16,
    pub island_id: String,
    pub responder_id: String,
    pub role: StageRole,
    pub transport: StageTransport,
    pub security_profile: SecurityProfile,
    /// Per-edge secret bound exclusively to `(host_id, StageRole::Host, responder_id, role)`.
    pub edge_secret: Vec<u8>,
}

impl std::fmt::Debug for StageConnectTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StageConnectTarget")
            .field("stage_id", &self.stage_id)
            .field("island_id", &self.island_id)
            .field("responder_id", &self.responder_id)
            .field("role", &self.role)
            .field("transport", &self.transport)
            .field("security_profile", &self.security_profile)
            .field("edge_secret", &"[REDACTED]")
            .finish()
    }
}

impl StageConnectTarget {
    pub fn tcp(
        stage_id: u16,
        island_id: impl Into<String>,
        responder_id: impl Into<String>,
        role: StageRole,
        addr: SocketAddr,
        edge_secret: Vec<u8>,
    ) -> Self {
        Self {
            stage_id,
            island_id: island_id.into(),
            responder_id: responder_id.into(),
            role,
            transport: StageTransport::Tcp(addr),
            security_profile: SecurityProfile::TrustedBus,
            edge_secret,
        }
    }
}

pub(crate) enum ControlReply {
    Ok(Vec<u8>),
    SnapshotMissing,
}

pub(crate) struct ConnectedStage {
    pub target: StageConnectTarget,
    pub spec: ManifestStageSpec,
    pub ready: ReadyAck,
    pub channel: Option<AuthenticatedChannel<BufferedTcpStream<TcpStream>>>,
    pub resident_ram_bytes: u64,
    pub last_verified_epoch: u64,
    pub highest_dispatched_reset_epoch: Option<u64>,
}

impl ConnectedStage {
    /// Route taps strictly by `owned_tap_layers` from the verified `ReadyAck` / manifest.
    pub(crate) fn filter_owned_taps(&self, req_taps: &[TapDescriptor]) -> Vec<TapDescriptor> {
        req_taps
            .iter()
            .copied()
            .filter(|t| self.ready.owned_tap_layers.contains(&t.layer_id))
            .collect()
    }

    /// Reconnect TCP link AND enforce full `HelloReady` capability + recovery epoch validation.
    pub(crate) fn reconnect_and_verify_ready(
        &mut self,
        host_id: &str,
        manifest: &ClusterManifest,
        accepted_epochs: &[u64],
        max_chunk: u32,
        max_window: u32,
        timeout: Duration,
    ) -> anyhow::Result<()> {
        if self.channel.is_some() {
            return Ok(());
        }
        let total_manifest_taps: usize = manifest
            .body
            .stages
            .iter()
            .map(|s| s.owned_tap_layers.len())
            .sum::<usize>()
            .min(accord_wire::MAX_OWNED_TAPS);
        let bound_taps = if matches!(self.spec.role, StageRole::Tail | StageRole::Head) {
            self.spec.owned_tap_layers.len().max(total_manifest_taps)
        } else {
            self.spec.owned_tap_layers.len()
        };
        let bounds = FrameBounds::new(
            manifest.body.hidden_dim,
            manifest.body.hc_n,
            max_chunk,
            max_window,
            bound_taps,
        )?;
        let min_stage_chunk = max_chunk.min(16).max(1).max(max_window.min(max_chunk));
        let mut ch = dial_stage(host_id, &self.target, bounds, timeout)?;
        let ready = fetch_and_verify_ready(
            &mut ch,
            &self.spec,
            manifest,
            accepted_epochs,
            min_stage_chunk,
            max_window,
        )?;
        self.ready = ready;
        self.last_verified_epoch = self.ready.plan_epoch;
        self.channel = Some(ch);
        Ok(())
    }
}

pub(crate) fn fetch_and_verify_ready(
    ch: &mut AuthenticatedChannel<BufferedTcpStream<TcpStream>>,
    spec: &ManifestStageSpec,
    manifest: &ClusterManifest,
    accepted_epochs: &[u64],
    min_max_chunk: u32,
    max_window: u32,
) -> anyhow::Result<ReadyAck> {
    ch.send_frame(WireOp::HelloReady, 0, &[])?;
    let (hdr, pay) = ch
        .recv_frame_on_recv(|s| s.rearm_quickack())?
        .context("EOF awaiting HelloReady")?;
    ensure!(hdr.op == WireOp::HelloReady && hdr.flags == 0, "bad HelloReady frame");
    let ready = ReadyAck::decode(pay)?;
    ensure!(ready.stage_id == spec.stage_id, "ReadyAck stage_id mismatch");
    ensure!(ready.role == spec.role, "ReadyAck role mismatch");
    ensure!(ready.max_slots >= 1, "ReadyAck max_slots must be >= 1");
    ensure!(
        ready.first_layer == spec.first_layer && ready.end_layer == spec.end_layer,
        "ReadyAck layer range mismatch"
    );
    let expected_slice_sha = parse_hex_sha256(&spec.slice_sha256)?;
    ensure!(
        ready.slice_sha256 == expected_slice_sha,
        "ReadyAck slice_sha256 mismatch"
    );
    ensure!(
        ready.manifest_id == manifest.manifest_id,
        "ReadyAck manifest_id mismatch"
    );
    ensure!(
        accepted_epochs.contains(&ready.plan_epoch),
        "ReadyAck plan_epoch {} not in accepted recovery set {:?}",
        ready.plan_epoch,
        accepted_epochs
    );
    ensure!(
        ready.hidden_dim == manifest.body.hidden_dim && ready.hc_n == manifest.body.hc_n,
        "ReadyAck geometry mismatch"
    );
    ensure!(
        ready.max_chunk >= min_max_chunk && ready.max_window >= max_window,
        "ReadyAck chunk/window limits below coordinator requirement (ready.max_chunk={} < {min_max_chunk} or ready.max_window={} < {max_window})",
        ready.max_chunk,
        ready.max_window
    );
    ensure!(
        ready.owned_tap_layers == spec.owned_tap_layers,
        "ReadyAck owned_tap_layers mismatch against manifest"
    );
    Ok(ready)
}

pub(crate) fn dial_stage(
    host_id: &str,
    target: &StageConnectTarget,
    bounds: FrameBounds,
    timeout: Duration,
) -> anyhow::Result<AuthenticatedChannel<BufferedTcpStream<TcpStream>>> {
    ensure!(
        target.security_profile == SecurityProfile::TrustedBus,
        "unsupported SecurityProfile {:?} on stage {}",
        target.security_profile,
        target.stage_id
    );
    let connect_timeout = timeout.min(Duration::from_secs(5));
    let pre_auth_timeout = timeout.min(Duration::from_secs(15));
    let addr = target.transport.control_addr();
    let sock = TcpStream::connect_timeout(&addr, connect_timeout)
        .with_context(|| format!("failed to connect to stage {} at {addr}", target.stage_id))?;
    let _ = tune_tcp_stream(&sock, Some(pre_auth_timeout), Some(pre_auth_timeout))?;
    let mut ch = AuthenticatedChannel::connect_initiator(
        BufferedTcpStream::new(sock),
        &target.edge_secret,
        EdgeKind::HostToWorker,
        StageRole::Host,
        target.role,
        host_id,
        &target.responder_id,
        bounds,
    )?;
    ch.stream_mut()
        .set_read_timeout(Some(timeout))
        .with_context(|| format!("failed to restore stage {} read timeout", target.stage_id))?;
    ch.stream_mut()
        .set_write_timeout(Some(timeout))
        .with_context(|| format!("failed to restore stage {} write timeout", target.stage_id))?;
    Ok(ch)
}

pub(crate) fn decode_taps(
    taps: &[TapBlock],
    out: &mut Vec<(TapDescriptor, Vec<f32>)>,
) -> anyhow::Result<()> {
    for tp in taps {
        out.push((tp.desc, tp.decode_f32()?));
    }
    Ok(())
}
