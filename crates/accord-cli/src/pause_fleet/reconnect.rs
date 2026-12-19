//! Remote agent authentication, RAM budget derivation, and cluster reconnection for `pause_fleet`.
//!
//! Role: authenticates and probes remote Island Agents, computes per-island session cache RAM
//! budgets, and implements `LiveClusterReconnector` for initial startup and `accord resume`.
//! Inputs: cluster manifests, planned/coalesced stages, keystore credentials, and slice specs.
//! Outputs: `ProbedRemoteAgent`, `LiveClusterReconnector`, and `FleetRespawnFn` closures.
//! Invariants: island secret buffers are zeroized on all failure paths; `session_cache_ram`
//! zero budgets are honored strictly; remote slices are verified or re-uploaded before launch.

use super::{ActiveFleetBundle, FleetRespawnFn, lock_or_recover};
use crate::auto_up_prep::{
    agent_rpc_call, ensure_remote_slice_cached_with_pacing, select_slice_upload_pacing,
};
use crate::auto_up_spawn::{
    IslandSpawnOverrides, LiveWorkerFleet, ParallelSpawnContext, RemoteAgentSession,
    resolve_coordinator_io_timeout, resolve_coordinator_max_chunk,
    spawn_cluster_workers_parallel_with_overrides,
};
use crate::keystore::HostKeystore;
use crate::live_chat::LiveClusterBackend;
use crate::pair_cmd::{DEFAULT_AGENT_PORT, parse_peer_socket_addr};
use crate::plugin_caps::DiscoveredPlugin;
use crate::probe::LocalProbeReport;
use crate::secrets::SecretString;
use crate::stage_coalesce::CoalescedStageLaunch;
use crate::up_cluster_filter::{LOCAL_ACRD_PROTOCOL_VERSION, check_remote_protocol_compat};
use accord_config::{IslandRole, NormalizedCluster, NormalizedIsland};
use accord_engine::{ClusterCoordinator, ClusterManifest, PipelineRoutingMode};
use accord_planner::{StageAssignment, StagePlan};
use accord_wire::{
    ActivationQuant, AgentControlReq, AgentControlRsp, AuthenticatedChannel, EdgeKind, FrameBounds,
    StageRole, zeroize_bytes,
};
use anyhow::{Context, Result, bail};
use std::collections::{BTreeMap, BTreeSet};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

struct ZeroizeSecretVec(Vec<u8>);

impl ZeroizeSecretVec {
    fn as_slice(&self) -> &[u8] {
        &self.0
    }

    fn into_inner(mut self) -> Vec<u8> {
        std::mem::take(&mut self.0)
    }
}

impl Drop for ZeroizeSecretVec {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

/// Result of mutual authentication and initial `Probe` RPC against a remote Island Agent.
pub(crate) struct ProbedRemoteAgent {
    pub(crate) session: RemoteAgentSession,
    pub(crate) max_active_stages: u32,
    pub(crate) version_warning: Option<String>,
}

/// Authenticate a connected TCP socket to a remote Island Agent, run `AgentControlReq::Probe`,
/// check protocol compatibility, verify an engine plugin is present, and parse its hardware report.
///
/// Always zeroizes `secret_bytes` on any failure path.
pub(crate) fn authenticate_and_probe_remote_agent(
    sock: TcpStream,
    peer_addr: SocketAddr,
    host_island: &str,
    island_id: &str,
    secret_bytes: Vec<u8>,
    agent_bounds: FrameBounds,
) -> Result<ProbedRemoteAgent> {
    let secret_guard = ZeroizeSecretVec(secret_bytes);
    let _ = sock.set_nodelay(true);
    let _ = sock.set_read_timeout(Some(Duration::from_secs(600)));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(600)));

    let mut ch = AuthenticatedChannel::connect_initiator(
        sock,
        secret_guard.as_slice(),
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        host_island,
        island_id,
        agent_bounds,
    )
    .with_context(|| {
        format!("mutual authentication failed with Island Agent '{island_id}' at {peer_addr}")
    })?;

    let (has_engine, hw_json, max_active_stages, remote_acrd, remote_cli, plugins_json) =
        match agent_rpc_call(&mut ch, &AgentControlReq::Probe)? {
            AgentControlRsp::Probe {
                has_engine_bin,
                hardware_json,
                max_active_stages,
                protocol_version,
                accord_version,
                plugins_json,
                ..
            } => (
                has_engine_bin,
                hardware_json,
                max_active_stages,
                protocol_version,
                accord_version,
                plugins_json,
            ),
            other => bail!("unexpected Probe reply from '{island_id}': {other:?}"),
        };

    let version_warning = check_remote_protocol_compat(
        island_id,
        LOCAL_ACRD_PROTOCOL_VERSION,
        remote_acrd.as_deref(),
        remote_cli.as_deref(),
    )?;
    if !has_engine {
        bail!("remote island '{island_id}' does not have an Accord engine plugin installed");
    }
    let probe: LocalProbeReport = serde_json::from_str(&hw_json)
        .with_context(|| format!("invalid hardware_json from '{island_id}'"))?;
    let plugins: Vec<DiscoveredPlugin> = plugins_json
        .as_deref()
        .and_then(|raw| serde_json::from_str::<Vec<DiscoveredPlugin>>(raw).ok())
        .unwrap_or_default();
    Ok(ProbedRemoteAgent {
        session: RemoteAgentSession {
            peer_addr,
            channel: ch,
            probe,
            plugins,
            island_secret: secret_guard.into_inner(),
            broken_reason: None,
        },
        max_active_stages,
        version_warning,
    })
}

/// Derive per-island and minimum session cache RAM budgets from a planned cluster, strictly
/// honoring `session_cache_ram.is_guaranteed_zero()` (never substituting a hidden floor).
pub(crate) fn compute_session_ram_budgets(
    plan: &StagePlan,
    norm: &NormalizedCluster,
) -> (BTreeMap<String, u64>, u64) {
    let guaranteed_zero = norm.session_cache_ram.is_guaranteed_zero();
    let island_ram_budgets: BTreeMap<String, u64> = plan
        .island_pools
        .iter()
        .map(|(id, pool)| {
            let cap = if guaranteed_zero {
                0
            } else {
                pool.session_cache_reserved_bytes
            };
            (id.clone(), cap)
        })
        .collect();
    let session_ram = if guaranteed_zero {
        0
    } else {
        plan.island_pools
            .values()
            .map(|pool| pool.session_cache_reserved_bytes)
            .min()
            .unwrap_or(0)
    };
    (island_ram_budgets, session_ram)
}

/// Cached slice metadata retained per remote stage so `accord resume` verifies cache presence
/// and automatically re-streams if a remote cache was pruned while paused.
#[derive(Clone, Debug)]
pub(crate) struct RemoteSliceSpec {
    pub(crate) island_id: String,
    pub(crate) slice_path: PathBuf,
    pub(crate) slice_sha256: String,
    pub(crate) slice_bytes: u64,
}

/// Immutable cluster launch specification shared between initial `accord up` startup and
/// subsequent `accord resume` reconnect/respawn cycles.
pub(crate) struct LiveClusterReconnector {
    pub(crate) host_island: String,
    pub(crate) active_group: String,
    pub(crate) islands: BTreeMap<String, NormalizedIsland>,
    pub(crate) cluster_secret: Option<SecretString>,
    pub(crate) manifest: ClusterManifest,
    pub(crate) manifest_id_hex: String,
    pub(crate) planned_stages: Vec<StageAssignment>,
    pub(crate) coalesced_stages: Vec<CoalescedStageLaunch>,
    pub(crate) local_slice_paths: BTreeMap<u16, PathBuf>,
    pub(crate) remote_slices: Vec<RemoteSliceSpec>,
    pub(crate) island_engines: BTreeMap<String, String>,
    pub(crate) engine_bin_override: Option<PathBuf>,
    pub(crate) local_engine_default: Option<String>,
    pub(crate) backend_override: Option<String>,
    pub(crate) secret_env: Option<String>,
    pub(crate) wire_quant: ActivationQuant,
    pub(crate) wire_quant_str: String,
    pub(crate) head_output: bool,
    pub(crate) ctx_len: usize,
    pub(crate) effective_max_chunk: u32,
    pub(crate) max_window: u32,
    pub(crate) required_max_window: Option<u32>,
    pub(crate) owner_drafter_str: Option<String>,
    pub(crate) other_drafter_str: Option<String>,
    pub(crate) draft_info: Option<(PathBuf, String)>,
    pub(crate) kv_cache: Option<String>,
    pub(crate) trace_window: bool,
    pub(crate) trace_stage_log: Option<PathBuf>,
    pub(crate) island_overrides: BTreeMap<String, IslandSpawnOverrides>,
    pub(crate) island_ram_budgets: BTreeMap<String, u64>,
    pub(crate) session_ram: u64,
}

impl LiveClusterReconnector {
    /// Spawn local and remote stage workers on an already-connected [`LiveWorkerFleet`], attach
    /// [`ClusterCoordinator`], and wrap them into an [`ActiveFleetBundle`].
    pub(crate) fn launch_with_fleet(
        &self,
        mut fleet: LiveWorkerFleet,
    ) -> Result<ActiveFleetBundle> {
        let draft_pair = self
            .draft_info
            .as_ref()
            .map(|(path, hex)| (path.as_path(), hex.as_str()));
        let spawn_ctx = ParallelSpawnContext {
            host_island: &self.host_island,
            group: Some(&self.active_group),
            islands: &self.islands,
            manifest: &self.manifest,
            manifest_id_hex: &self.manifest_id_hex,
            planned_stages: &self.planned_stages,
            coalesced_stages: &self.coalesced_stages,
            local_slice_paths: &self.local_slice_paths,
            island_engines: &self.island_engines,
            engine_bin_override: self.engine_bin_override.as_deref(),
            local_engine_default: self.local_engine_default.as_deref(),
            backend_override: self.backend_override.as_deref(),
            secret_env: self.secret_env.as_deref(),
            wire_quant_str: &self.wire_quant_str,
            head_output: self.head_output,
            ctx_len: self.ctx_len,
            required_max_window: self.required_max_window,
            owner_drafter_str: self.owner_drafter_str.as_deref(),
            other_drafter_str: self.other_drafter_str.as_deref(),
            draft_info: draft_pair,
            kv_cache: self.kv_cache.as_deref(),
            trace_stage_log: self.trace_stage_log.as_deref(),
        };
        let connect_targets = spawn_cluster_workers_parallel_with_overrides(
            &spawn_ctx,
            &self.island_overrides,
            &mut fleet,
        )?;
        let active_stage_islands: Vec<&str> = self
            .manifest
            .body
            .stages
            .iter()
            .map(|s| s.island_id.as_str())
            .collect();
        let coord_max_chunk = resolve_coordinator_max_chunk(
            self.effective_max_chunk,
            &active_stage_islands,
            &self.island_overrides,
        );
        let coord_io_timeout = resolve_coordinator_io_timeout(
            600,
            &active_stage_islands,
            &self.island_overrides,
        );
        let mut coord = ClusterCoordinator::connect(
            self.host_island.clone(),
            self.manifest.clone(),
            1,
            &connect_targets,
            PipelineRoutingMode::HostRelay,
            coord_max_chunk,
            self.max_window,
            coord_io_timeout,
        )?;
        coord.set_island_ram_budgets(self.island_ram_budgets.clone());
        let live_backend =
            LiveClusterBackend::new(coord, self.wire_quant, self.session_ram, self.session_ram)?
                .with_trace_window(self.trace_window)
                .with_max_context_tokens(self.ctx_len);
        if let Some(req_drafter) = self.owner_drafter_str.as_deref()
            && !req_drafter.eq_ignore_ascii_case("none")
            && !req_drafter.eq_ignore_ascii_case("auto")
            && live_backend.speculative_max_draft().is_none()
        {
            eprintln!(
                "accord: warning: --drafter {req_drafter} was requested, but stage reported no active drafter (falling back to non-speculative nt=1 decode)"
            );
        }
        let backend = Arc::new(live_backend);
        Ok(ActiveFleetBundle::new(backend, Box::new(fleet)))
    }

    /// Reconnect authenticated remote Island Agents for every remote stage in the active manifest,
    /// verify cached remote slices, spawn all workers, and connect a fresh `ClusterCoordinator`.
    pub(crate) fn reconnect_and_launch(&self) -> Result<ActiveFleetBundle> {
        let remote_agents = self.reconnect_remote_agents()?;
        let mut fleet = LiveWorkerFleet::new(remote_agents);
        fleet.start_heartbeat();

        for spec in &self.remote_slices {
            let rem_mtx = fleet
                .remote_agents
                .get(&spec.island_id)
                .with_context(|| {
                    format!(
                        "missing reconnected remote agent channel for '{}'",
                        spec.island_id
                    )
                })?;
            let mut rem = lock_or_recover(rem_mtx);
            rem.ensure_healthy()?;
            let pacing = select_slice_upload_pacing(Some(&rem.probe.os), Some(rem.peer_addr.ip()));
            if let Err(err) = ensure_remote_slice_cached_with_pacing(
                &mut rem.channel,
                &spec.island_id,
                &spec.slice_path,
                &spec.slice_sha256,
                spec.slice_bytes,
                pacing,
            ) {
                if rem.channel.is_poisoned() {
                    rem.mark_broken(
                        &spec.island_id,
                        format!("resume slice verify/upload failed: {err:#}"),
                    );
                }
                return Err(err);
            }
        }

        self.launch_with_fleet(fleet)
    }

    fn reconnect_remote_agents(&self) -> Result<BTreeMap<String, RemoteAgentSession>> {
        let mut remote_ids: BTreeSet<&str> = self
            .manifest
            .body
            .stages
            .iter()
            .filter(|st| st.island_id != self.host_island)
            .map(|st| st.island_id.as_str())
            .collect();
        for (id, isl) in &self.islands {
            if id != &self.host_island && isl.enabled && isl.role == IslandRole::Expert {
                remote_ids.insert(id.as_str());
            }
        }
        if remote_ids.is_empty() {
            return Ok(BTreeMap::new());
        }

        let ks = HostKeystore::load_or_init(&self.host_island)?;
        let group_islands = ks.all_islands();
        let agent_bounds = FrameBounds::new(8192, 4, 4096, 16, 64)?;
        let mut sessions = BTreeMap::new();

        for island_id in remote_ids {
            let (peer_addr, secret_bytes) = if let Some(entry) = group_islands.get(island_id) {
                (entry.address, entry.secret_bytes()?.to_vec())
            } else if let Some(ref sec) = self.cluster_secret {
                let isl = self.islands.get(island_id).with_context(|| {
                    format!("remote island '{island_id}' missing from cluster configuration")
                })?;
                let addr = parse_peer_socket_addr(&isl.address, DEFAULT_AGENT_PORT)?;
                (addr, sec.as_bytes().to_vec())
            } else {
                bail!(
                    "remote island '{island_id}' is not paired in group '{}'; reconnect or re-pair before running `accord resume`",
                    self.active_group
                );
            };

            let secret_guard = ZeroizeSecretVec(secret_bytes);
            let sock = TcpStream::connect_timeout(&peer_addr, Duration::from_secs(10))
                .with_context(|| {
                    format!(
                        "failed to reconnect remote Island Agent '{island_id}' at {peer_addr} during resume"
                    )
                })?;
            let probed = authenticate_and_probe_remote_agent(
                sock,
                peer_addr,
                &self.host_island,
                island_id,
                secret_guard.into_inner(),
                agent_bounds,
            )?;
            if let Some(warn) = probed.version_warning {
                eprintln!("{warn}");
            }
            sessions.insert(island_id.to_string(), probed.session);
        }

        Ok(sessions)
    }
}

/// Build a [`FleetRespawnFn`] backed by [`LiveClusterReconnector::reconnect_and_launch`].
pub(crate) fn build_cluster_respawn_fn(reconnector: Arc<LiveClusterReconnector>) -> FleetRespawnFn {
    Box::new(move || reconnector.reconnect_and_launch())
}
