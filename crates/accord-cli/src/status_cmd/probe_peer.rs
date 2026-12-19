//! Remote peer TCP RTT probing, authenticated `AgentControlReq::Probe` RPC client, and
//! 2-tier protocol/CLI/plugin version compatibility classifier for `accord status`.
//!
//! Input: peer address strings, Host/Island credentials, and remote probe version/plugin metadata.
//! Output: `(reachable, rtt_ms)` measurements, `RemoteProbeData`, and `VersionCompat` verdicts.
//! Invariants: prefers IPv4 addresses ahead of IPv6 to avoid dual-stack SYN stalls on loopback;
//! ACRD major.minor mismatches always classify as `VersionCompat::Incompatible`.

use super::{LiveGpuView, UnitBudgetView, VersionCompat};
use crate::probe::LocalProbeReport;
use crate::version_compat::parse_major_minor;
use accord_config::{NormalizedIsland, UnitKind};
use accord_wire::{
    AgentControlReq, AgentControlRsp, AuthenticatedChannel, EdgeKind, FrameBounds, StageRole,
    WireOp,
};
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

/// Classify compatibility between local Host and a remote Island Agent in 2 tiers:
/// 1. `Incompatible`: different `ACRD` protocol `major.minor` (fail-closed; must update).
/// 2. `MinorWarning`: same `ACRD` protocol `major.minor` (or omitted on legacy peer), but
///    different CLI version (runnable with notice).
/// 3. `Compatible`: matching protocol and CLI version. Heterogeneous engine plugins across
///    machines are first-class in Accord and never trigger a warning.
pub fn classify_version_compat(
    local_acrd: &str,
    local_cli: &str,
    _local_engines: &[String],
    remote_acrd: Option<&str>,
    remote_cli: Option<&str>,
    _remote_engines: &[String],
) -> VersionCompat {
    if let Some(r_acrd) = remote_acrd.map(str::trim).filter(|s| !s.is_empty()) {
        let same_proto = match (parse_major_minor(local_acrd), parse_major_minor(r_acrd)) {
            (Some(l), Some(r)) => l == r,
            _ => local_acrd.trim().eq_ignore_ascii_case(r_acrd),
        };
        if !same_proto {
            return VersionCompat::Incompatible(format!(
                "ACRD protocol mismatch (local {local_acrd} vs remote {r_acrd}); update Accord on both machines"
            ));
        }
    }

    if let Some(r_cli) = remote_cli.map(str::trim).filter(|s| !s.is_empty())
        && !r_cli.eq_ignore_ascii_case(local_cli.trim())
    {
        return VersionCompat::MinorWarning(format!(
            "CLI version differs (local {local_cli} vs remote {r_cli})"
        ));
    }

    VersionCompat::Compatible
}

/// Parse optional `plugins_json` payload emitted by remote `AgentControlRsp::Probe`
/// (accepts either a JSON array of plugin name strings or objects with a `"name"` field).
pub fn parse_remote_plugins_json(raw: Option<&str>) -> Vec<String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(s) else {
        return Vec::new();
    };
    let Some(arr) = val.as_array() else {
        return Vec::new();
    };
    let mut names = Vec::new();
    for item in arr {
        if let Some(name) = item.as_str() {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                names.push(trimmed.to_string());
            }
        } else if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                names.push(trimmed.to_string());
            }
        }
    }
    names
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum WireAgentProbeRsp {
    Probe {
        #[serde(default)]
        hardware_json: String,
        #[serde(default)]
        protocol_version: Option<String>,
        #[serde(default)]
        accord_version: Option<String>,
        #[serde(default)]
        plugins_json: Option<String>,
        #[serde(default)]
        worker_busy: bool,
        #[serde(default)]
        active_group: Option<String>,
    },
    Error {
        message: String,
    },
    #[serde(other)]
    Other,
}

pub(super) struct RemoteProbeData {
    pub(super) hardware_json: String,
    pub(super) protocol_version: Option<String>,
    pub(super) accord_version: Option<String>,
    pub(super) plugins_json: Option<String>,
    pub(super) worker_busy: bool,
    pub(super) active_group: Option<String>,
}

pub(crate) fn connect_agent_channel(
    addr: &str,
    host_id: &str,
    island_id: &str,
    secret: &[u8; 32],
    timeout: Duration,
) -> Result<AuthenticatedChannel<TcpStream>> {
    let sock_addr = resolve_peer_addr(addr)?;
    let sock = TcpStream::connect_timeout(&sock_addr, timeout)
        .with_context(|| format!("connect {sock_addr} failed"))?;
    let _ = sock.set_read_timeout(Some(timeout));
    let _ = sock.set_write_timeout(Some(timeout));
    AuthenticatedChannel::connect_initiator(
        sock,
        secret,
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        host_id,
        island_id,
        FrameBounds::new(8192, 4, 4096, 16, 64)?,
    )
}

/// Send one authenticated `WireOp::AgentRpc` request to a remote Island Agent and decode its reply.
pub(crate) fn agent_rpc_call_addr(
    addr: &str,
    host_id: &str,
    island_id: &str,
    secret: &[u8; 32],
    req: &AgentControlReq,
    timeout: Duration,
) -> Result<AgentControlRsp> {
    let mut ch = connect_agent_channel(addr, host_id, island_id, secret, timeout)?;
    let req_bytes = req.encode()?;
    ch.send_frame(WireOp::AgentRpc, 0, &req_bytes)?;
    let Some((hdr, payload)) = ch.recv_frame()? else {
        bail!("remote agent closed connection during AgentRpc");
    };
    if hdr.op != WireOp::AgentRpc {
        bail!("unexpected opcode {:?}", hdr.op);
    }
    AgentControlRsp::decode(payload).context("decode remote AgentRpc response")
}

/// Default TCP connect timeout used by `accord status` when `--timeout-ms` is not overridden.
pub(crate) const DEFAULT_STATUS_TIMEOUT_MS: u64 = 2_000;
/// Minimum read timeout for `AgentControlReq::Probe` once a peer is online and authenticated,
/// giving cold GPU/Metal shader compilation on first launch enough headroom without slowing
/// offline TCP connect checks.
pub(crate) const COLD_PROBE_READ_TIMEOUT_MS: u64 = 8_000;

/// Split `accord status --timeout-ms` into `(connect_timeout, probe_read_timeout)`.
///
/// Offline/unreachable TCP connect checks always stay bounded by `timeout_ms` (floored at 100 ms).
/// Under the default timeout (`2000 ms`) or any larger value, `AgentControlReq::Probe` receives
/// at least `8000 ms` of read headroom once connected so cold Metal/GPU shader compilation does
/// not spuriously fail with a read timeout. Explicit smaller `--timeout-ms` values (`< 2000 ms`)
/// are respected for both connect and read.
pub(crate) fn resolve_status_probe_timeouts(timeout_ms: u64) -> (Duration, Duration) {
    let connect_ms = timeout_ms.max(100);
    let read_ms = if timeout_ms < DEFAULT_STATUS_TIMEOUT_MS {
        connect_ms
    } else {
        connect_ms.max(COLD_PROBE_READ_TIMEOUT_MS)
    };
    (
        Duration::from_millis(connect_ms),
        Duration::from_millis(read_ms),
    )
}

pub(super) fn probe_remote_agent(
    addr: &str,
    host_id: &str,
    island_id: &str,
    secret: &[u8; 32],
    connect_timeout: Duration,
    read_timeout: Duration,
) -> Result<RemoteProbeData> {
    let mut ch = connect_agent_channel(addr, host_id, island_id, secret, connect_timeout)?;
    let _ = ch.stream_mut().set_read_timeout(Some(read_timeout));
    let req_bytes = AgentControlReq::Probe.encode()?;
    ch.send_frame(WireOp::AgentRpc, 0, &req_bytes)?;
    let Some((hdr, payload)) = ch.recv_frame()? else {
        bail!("remote agent closed connection during Probe");
    };
    if hdr.op != WireOp::AgentRpc {
        bail!("unexpected opcode {:?}", hdr.op);
    }
    match serde_json::from_slice::<WireAgentProbeRsp>(payload)
        .context("decode remote Probe response")?
    {
        WireAgentProbeRsp::Probe {
            hardware_json,
            protocol_version,
            accord_version,
            plugins_json,
            worker_busy,
            active_group,
        } => Ok(RemoteProbeData {
            hardware_json,
            protocol_version,
            accord_version,
            plugins_json,
            worker_busy,
            active_group,
        }),
        WireAgentProbeRsp::Error { message } => bail!("remote agent error: {message}"),
        WireAgentProbeRsp::Other => bail!("unexpected remote agent reply variant"),
    }
}

pub(super) fn live_gpus_from_probe(probe: &LocalProbeReport) -> Vec<LiveGpuView> {
    probe
        .gpus
        .iter()
        .map(|g| LiveGpuView {
            id: g.id.clone(),
            name: g.name.clone(),
            backend: g.backend.clone(),
            vram_free_bytes: g.vram_free_bytes,
            vram_total_bytes: g.vram_total_bytes,
        })
        .collect()
}

pub(super) fn build_unit_views(isl: &NormalizedIsland) -> Vec<UnitBudgetView> {
    isl.units
        .values()
        .map(|u| {
            let kind = match &u.kind {
                UnitKind::Vram { compute_id } => format!("vram({compute_id})"),
                UnitKind::SysRam => "sys_ram".to_string(),
                UnitKind::CacheStorage => "cache_dir".to_string(),
                UnitKind::Disabled => "disabled".to_string(),
            };
            UnitBudgetView {
                unit_id: u.unit_id.clone(),
                kind,
                use_unit: u.use_unit,
                budget: u.budget.as_ref().map(ToString::to_string),
                max: u.max.as_ref().map(ToString::to_string),
                spill: u.spill.to_string(),
                by: u.by.to_string(),
                layers: u.layers.map(|(s, e)| format!("{s}..{e}")),
            }
        })
        .collect()
}

fn resolve_peer_addrs(addr: &str) -> Vec<SocketAddr> {
    let trimmed = addr.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let with_port = if trimmed.parse::<SocketAddr>().is_ok() {
        trimmed.to_string()
    } else if (trimmed.starts_with('[') && trimmed.ends_with(']')) || !trimmed.contains(':') {
        format!("{trimmed}:{}", crate::pair_cmd::DEFAULT_AGENT_PORT)
    } else {
        trimmed.to_string()
    };
    let mut addrs: Vec<SocketAddr> = if let Ok(sa) = with_port.parse::<SocketAddr>() {
        vec![sa]
    } else if let Ok(iter) = with_port.as_str().to_socket_addrs() {
        iter.collect()
    } else if let Ok(sa) =
        crate::pair_cmd::parse_peer_socket_addr(trimmed, crate::pair_cmd::DEFAULT_AGENT_PORT)
    {
        vec![sa]
    } else {
        return Vec::new();
    };
    // Prefer IPv4 first (matches Accord's default `0.0.0.0:30550` bind) so Windows dual-stack
    // `[::1]` SYN-retry latency (~1s) never starves an active IPv4 listener.
    addrs.sort_by_key(|a| if a.is_ipv4() { 0u8 } else { 1u8 });
    addrs
}

fn resolve_peer_addr(addr: &str) -> Result<SocketAddr> {
    resolve_peer_addrs(addr)
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("cannot resolve peer address {addr:?}"))
}

pub(super) fn probe_tcp_rtt(addr: &str, timeout: Duration) -> (bool, Option<f64>) {
    let addrs = resolve_peer_addrs(addr);
    if addrs.is_empty() {
        return (false, None);
    }
    let t0 = Instant::now();
    let deadline = t0 + timeout;
    let total = addrs.len();
    for (idx, sock_addr) in addrs.into_iter().enumerate() {
        let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
            break;
        };
        if remaining.is_zero() {
            break;
        }
        let left = (total - idx) as u32;
        let per_try = (remaining / left)
            .max(Duration::from_millis(100))
            .min(remaining);
        if TcpStream::connect_timeout(&sock_addr, per_try).is_ok() {
            return (true, Some(t0.elapsed().as_secs_f64() * 1000.0));
        }
    }
    (false, None)
}
