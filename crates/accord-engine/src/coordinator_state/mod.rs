//! Session recovery (`ResetSession`), graceful `Shutdown`, active-slot reset, and bounded control I/O.
//!
//! Inputs: recovery epochs, snapshot-clear flags, and per-stage control timeouts.
//! Outputs: synchronized cluster recovery epochs, cleared slot states, and bounded control replies.
//! Invariants: single fault-boundary taint quarantine and socket timeout restoration on exit.

mod checkpoint;
mod stage_ops;

use crate::coordinator::{CancellationToken, ClusterCoordinator};
use crate::stage_client::{ConnectedStage, ControlReply};
use accord_wire::{OpHeader, RESET_ALL_SLOTS, ResetSessionReq, ShutdownReq, WireDType, WireOp};
use anyhow::ensure;
use stage_ops::{join_stage_results, ping_one_stage, send_reset_one_stage};
use std::time::Duration;

/// Default bounded per-stage I/O timeout for `WireOp::SaveState` (`Park` / checkpoint save)
/// so an unresponsive stage never stalls callers for the full inference `io_timeout`.
pub(crate) const STAGE_SAVE_STATE_TIMEOUT: Duration = Duration::from_secs(30);

/// Default bounded per-stage I/O timeout for lightweight `WireOp::Ping` keepalive probes so an
/// unresponsive stage never stalls callers for the full inference `io_timeout`.
pub(crate) const STAGE_PING_TIMEOUT: Duration = Duration::from_secs(5);

pub(super) fn send_and_recv_control_bounded(
    stage: &mut ConnectedStage,
    op: WireOp,
    req_flags: u32,
    expected_rsp_flags: u32,
    req_hdr: &OpHeader,
    payload: &[u8],
    timeout: Duration,
) -> anyhow::Result<ControlReply> {
    ensure!(!timeout.is_zero(), "bounded control timeout must be non-zero");
    let (prev_rt, prev_wt) = {
        let ch = stage
            .channel
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("stage {} channel disconnected", stage.spec.stage_id))?;
        let prev_rt = ch.stream_mut().read_timeout().ok().flatten();
        let prev_wt = ch.stream_mut().write_timeout().ok().flatten();
        let eff_rt = match prev_rt {
            Some(prev) if prev < timeout => prev,
            _ => timeout,
        };
        let eff_wt = match prev_wt {
            Some(prev) if prev < timeout => prev,
            _ => timeout,
        };
        if let Err(e) = ch
            .stream_mut()
            .set_read_timeout(Some(eff_rt))
            .and_then(|()| ch.stream_mut().set_write_timeout(Some(eff_wt)))
        {
            stage.channel = None;
            return Err(e.into());
        }
        (prev_rt, prev_wt)
    };

    let res = stage.send_and_recv_control(op, req_flags, expected_rsp_flags, req_hdr, payload);
    match res {
        Ok(reply) => {
            if let Some(ch) = stage.channel.as_mut()
                && let Err(e) = ch
                    .stream_mut()
                    .set_read_timeout(prev_rt)
                    .and_then(|()| ch.stream_mut().set_write_timeout(prev_wt))
            {
                stage.channel = None;
                return Err(e.into());
            }
            Ok(reply)
        }
        Err(e) => {
            if let Some(ch) = stage.channel.as_mut()
                && ch
                    .stream_mut()
                    .set_read_timeout(prev_rt)
                    .and_then(|()| ch.stream_mut().set_write_timeout(prev_wt))
                    .is_err()
            {
                stage.channel = None;
            }
            Err(e)
        }
    }
}

impl ClusterCoordinator {
    /// Return the strictly newer recovery epoch (`max_known_epoch + 1`) across `self.plan_epoch`
    /// and every stage's `last_verified_epoch` and `highest_dispatched_reset_epoch`.
    pub fn next_recovery_epoch(&self) -> anyhow::Result<u64> {
        let max_known_epoch = self.plan_epoch.max(
            self.stages
                .iter()
                .map(|s| {
                    s.last_verified_epoch
                        .max(s.highest_dispatched_reset_epoch.unwrap_or(0))
                })
                .max()
                .unwrap_or(0),
        );
        max_known_epoch
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("recovery plan_epoch overflow"))
    }

    /// Lift a `tainted` quarantine (reconnecting dropped stages AND re-verifying `HelloReady`
    /// against known recovery epochs, including any previously dispatched unconfirmed reset epoch)
    /// by broadcasting `ResetSession(new_epoch, slot_id = RESET_ALL_SLOTS)` across ALL stages.
    pub fn reset_session(&mut self, new_epoch: u64, clear_snapshots: bool) -> anyhow::Result<()> {
        ensure!(
            !self.requires_snapshot_clear || clear_snapshots,
            "unconfirmed snapshot reclamation requires reset_session(new_epoch, true)"
        );
        let max_known_epoch = self.plan_epoch.max(
            self.stages
                .iter()
                .map(|s| {
                    s.last_verified_epoch
                        .max(s.highest_dispatched_reset_epoch.unwrap_or(0))
                })
                .max()
                .unwrap_or(0),
        );
        ensure!(
            new_epoch > max_known_epoch,
            "reset_session requires strictly newer new_epoch ({new_epoch} <= {max_known_epoch})"
        );
        self.req_id = self
            .req_id
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("req_id overflow"))?;
        self.op_seq = 0;
        self.cancel_token = CancellationToken::new();

        let mut mutated = false;
        let res = (|| -> anyhow::Result<()> {
            let accepted_per_stage: Vec<Vec<u64>> = self
                .stages
                .iter()
                .map(|st| {
                    let mut accepted = Vec::with_capacity(4);
                    accepted.push(self.plan_epoch);
                    accepted.push(st.last_verified_epoch);
                    accepted.push(new_epoch);
                    if let Some(hi) = st.highest_dispatched_reset_epoch {
                        accepted.push(hi);
                    }
                    accepted
                })
                .collect();
            let host_id = &self.host_id;
            let manifest = &self.manifest;
            let max_chunk = self.max_chunk;
            let max_window = self.max_window;
            let io_timeout = self.io_timeout;

            if self.stages.len() <= 1 {
                if let Some((st, accepted)) = self.stages.first_mut().zip(accepted_per_stage.first()) {
                    st.reconnect_and_verify_ready(
                        host_id, manifest, accepted, max_chunk, max_window, io_timeout,
                    )?;
                }
            } else {
                let recons = std::thread::scope(|sc| {
                    let handles: Vec<_> = self
                        .stages
                        .iter_mut()
                        .zip(&accepted_per_stage)
                        .map(|(st, accepted)| {
                            sc.spawn(move || {
                                st.reconnect_and_verify_ready(
                                    host_id, manifest, accepted, max_chunk, max_window, io_timeout,
                                )
                            })
                        })
                        .collect();
                    join_stage_results(handles, "ResetSession reconnect")
                });
                for r in recons {
                    r?;
                }
            }

            let mut reqs = Vec::with_capacity(self.stages.len());
            for st in &mut self.stages {
                let op_seq = self
                    .op_seq
                    .checked_add(1)
                    .ok_or_else(|| anyhow::anyhow!("op_seq overflow"))?;
                self.op_seq = op_seq;
                let base_hdr =
                    OpHeader::control(new_epoch, self.req_id, op_seq, 0, RESET_ALL_SLOTS);
                let req = ResetSessionReq::new(base_hdr, clear_snapshots);
                let payload = req.encode()?;
                let prev_hi = st.highest_dispatched_reset_epoch.unwrap_or(0);
                st.highest_dispatched_reset_epoch = Some(prev_hi.max(new_epoch));
                reqs.push((req, payload));
            }
            mutated = true;

            if self.stages.len() <= 1 {
                if let Some((st, (req, payload))) = self.stages.first_mut().zip(reqs.first()) {
                    send_reset_one_stage(st, req, payload, clear_snapshots, Some(new_epoch))?;
                }
            } else {
                let results = std::thread::scope(|sc| {
                    let handles: Vec<_> = self
                        .stages
                        .iter_mut()
                        .zip(&reqs)
                        .map(|(st, (req, payload))| {
                            sc.spawn(move || {
                                send_reset_one_stage(
                                    st,
                                    req,
                                    payload,
                                    clear_snapshots,
                                    Some(new_epoch),
                                )
                            })
                        })
                        .collect();
                    join_stage_results(handles, "ResetSession")
                });
                for r in results {
                    r?;
                }
            }
            Ok(())
        })();

        self.finish_mutated(res, mutated)?;

        if clear_snapshots {
            self.checkpoints.clear_all();
            for st in &mut self.stages {
                st.resident_ram_bytes = 0;
            }
            self.requires_snapshot_clear = false;
        } else {
            self.checkpoints.retag_epoch(new_epoch);
        }
        for st in &mut self.stages {
            st.last_verified_epoch = new_epoch;
            st.highest_dispatched_reset_epoch = None;
        }
        self.plan_epoch = new_epoch;
        self.max_slots = self
            .stages
            .iter()
            .map(|s| s.ready.max_slots.max(1))
            .min()
            .unwrap_or(1);
        self.slots
            .resize_with(self.max_slots as usize, Default::default);
        self.reset_all_slots_state();
        if self.active_slot >= self.max_slots {
            self.active_slot = 0;
        }
        self.tainted = false;
        Ok(())
    }

    pub fn shutdown_all(&mut self) {
        if let Ok(seq) = self.next_op_seq() {
            let req = ShutdownReq {
                hdr: OpHeader::control(self.plan_epoch, self.req_id, seq, 0, 0),
            };
            if let Ok(payload) = req.encode() {
                if self.stages.len() <= 1 {
                    if let Some(mut ch) = self.stages.first_mut().and_then(|s| s.channel.take()) {
                        let _ = ch.send_frame(WireOp::Shutdown, 0, &payload);
                        let _ = ch.recv_frame();
                    }
                } else {
                    let payload_ref = &payload;
                    std::thread::scope(|sc| {
                        for st in &mut self.stages {
                            if let Some(mut ch) = st.channel.take() {
                                sc.spawn(move || {
                                    let _ = ch.send_frame(WireOp::Shutdown, 0, payload_ref);
                                    let _ = ch.recv_frame();
                                });
                            }
                        }
                    });
                }
            }
        }
    }

    pub(crate) fn reset_active_state_all_stages(&mut self) -> anyhow::Result<()> {
        self.reset_active_state_all_stages_with_quarantine(false)
    }

    pub(super) fn reset_active_state_all_stages_with_quarantine(
        &mut self,
        already_mutated: bool,
    ) -> anyhow::Result<()> {
        let mut mutated = already_mutated;
        let res = (|| -> anyhow::Result<()> {
            ensure!(!self.cancel_token.is_cancelled(), "active reset cancelled");
            let mut reqs = Vec::with_capacity(self.stages.len());
            for _ in 0..self.stages.len() {
                let hdr = self.next_op_header_at(0, WireDType::None, 0)?;
                let req = ResetSessionReq::new(hdr, false);
                let payload = req.encode()?;
                reqs.push((req, payload));
            }
            mutated = true;
            if self.stages.len() <= 1 {
                if let Some((st, (req, payload))) = self.stages.first_mut().zip(reqs.first()) {
                    send_reset_one_stage(st, req, payload, false, None)?;
                }
            } else {
                let results = std::thread::scope(|sc| {
                    let handles: Vec<_> = self
                        .stages
                        .iter_mut()
                        .zip(&reqs)
                        .map(|(st, (req, payload))| {
                            sc.spawn(move || send_reset_one_stage(st, req, payload, false, None))
                        })
                        .collect();
                    join_stage_results(handles, "active ResetSession")
                });
                for r in results {
                    r?;
                }
            }
            Ok(())
        })();
        self.finish_mutated(res, mutated)?;
        self.reset_active_slot_state();
        Ok(())
    }

    /// Send a lightweight authenticated `WireOp::Ping` to all connected stage workers,
    /// bounded by [`STAGE_PING_TIMEOUT`] so an unresponsive stage never stalls callers for
    /// the full inference `io_timeout`.
    pub fn ping_all_stages(&mut self) -> anyhow::Result<()> {
        self.ping_all_stages_with_timeout(STAGE_PING_TIMEOUT)
    }

    /// Send a lightweight authenticated `WireOp::Ping` to all connected stage workers using
    /// a bounded per-stage read/write timeout (never lengthening a tighter existing timeout),
    /// restoring the original socket timeouts on success.
    pub fn ping_all_stages_with_timeout(&mut self, timeout: Duration) -> anyhow::Result<()> {
        ensure!(!timeout.is_zero(), "ping timeout must be non-zero");
        if self.tainted {
            return Ok(());
        }
        let first_err = if self.stages.len() <= 1 {
            self.stages
                .first_mut()
                .and_then(|st| ping_one_stage(st, timeout).err())
        } else {
            let results = std::thread::scope(|sc| {
                let handles: Vec<_> = self
                    .stages
                    .iter_mut()
                    .map(|st| sc.spawn(move || ping_one_stage(st, timeout)))
                    .collect();
                join_stage_results(handles, "Ping")
            });
            results.into_iter().find_map(Result::err)
        };
        if let Some(e) = first_err {
            self.tainted = true;
            return Err(e);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix_index::{CheckpointRecord, compute_prefix_hash};
    use std::collections::BTreeMap;
    use crate::coordinator::{PipelineRoutingMode, StageConnectTarget};
    use crate::ref_backend::ReferenceStageBackend;
    use crate::vault_cache::{ClusterManifest, ManifestBody, ManifestStageSpec};
    use crate::worker::{StageWorkerConfig, StageWorkerSession};
    use accord_wire::{
        ACRD_VERSION, ActivationQuant, AuthenticatedChannel, PeerCredentialPolicy, ReplayGuard,
        StageRole, hex_encode_32, sha256,
    };
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Instant;

    #[test]
    fn reset_session_retags_preserved_checkpoints_and_clears_all_epochs_on_clear() {
        let sha0 = sha256(b"ckpt-retag-slice");
        let secret = b"ckpt-retag-secret-32-bytes------".to_vec();
        let manifest = ClusterManifest::from_body(ManifestBody {
            protocol_version: ACRD_VERSION,
            model_id: "ckpt-retag".into(),
            arch: "qwen3moe".into(),
            source_shard_digests: vec![hex_encode_32(&sha0)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 1,
            wire_quant: ActivationQuant::Q8_0,
            stages: vec![ManifestStageSpec {
                stage_id: 0,
                island_id: "host".into(),
                unit_id: "gpu1".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: vec![],
                disk_spill: false,
            }],
        })
        .unwrap();
        let cfg = StageWorkerConfig {
            stage_id: 0,
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 2,
            slice_sha256: sha0,
            manifest_id: manifest.manifest_id,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 16,
            max_window: 4,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let sec_srv = secret.clone();
        let srv = thread::spawn(move || {
            let bounds = cfg.frame_bounds().unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host", "host.s0", StageRole::Head);
            let mut replay = ReplayGuard::new(32);
            let (sock, _) = listener.accept().unwrap();
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            let mut sess = StageWorkerSession::new(cfg, ReferenceStageBackend::new(0, 0, 2, 32));
            let _ = sess.serve(&mut ch);
        });

        let targets = vec![StageConnectTarget::tcp(
            0, "host", "host.s0", StageRole::Head, addr, secret,
        )];
        let mut coord = ClusterCoordinator::connect(
            "host",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            16,
            4,
            Duration::from_secs(3),
        )
        .unwrap();

        let prompt = [10u32, 11, 12, 13, 14, 15];
        let _ = coord
            .prefill_with_prefix_cache(
                "alice",
                &prompt,
                &[14, 15],
                |ch, rw| vec![0.25f32; ch.len() * rw],
                ActivationQuant::Q8_0,
                &[],
                1024 * 1024,
                true,
            )
            .unwrap();
        assert_eq!(coord.checkpoints().len(), 1);

        let ep2 = coord.next_recovery_epoch().unwrap();
        assert_eq!(ep2, 2);
        coord.reset_session(ep2, false).unwrap();
        assert_eq!(coord.plan_epoch(), 2);
        let found = coord.checkpoints().find_longest_exact_prefix(
            "alice",
            &coord.manifest.manifest_id,
            2,
            &[10, 11, 12, 13, 99],
        );
        assert!(
            found.is_some(),
            "preserved checkpoint MUST be re-tagged to new_epoch=2 and remain reachable"
        );

        coord.checkpoints.publish(CheckpointRecord {
            snapshot_id: 999,
            owner_id: "alice".into(),
            manifest_id: coord.manifest.manifest_id,
            plan_epoch: 1,
            saved_ids: vec![10, 11],
            forwarded_pos: 2,
            prefix_hash: compute_prefix_hash(&[10, 11]),
            is_parked: false,
            total_ram_bytes: 64,
            terminal_hidden: None,
            terminal_out_rows: 0,
        });
        assert_eq!(coord.checkpoints().len(), 2);

        let ep3 = coord.next_recovery_epoch().unwrap();
        assert_eq!(ep3, 3);
        coord.reset_session(ep3, true).unwrap();
        assert!(
            coord.checkpoints().is_empty(),
            "reset_session(_, true) MUST clear checkpoints across all epochs"
        );

        coord.shutdown_all();
        srv.join().unwrap();
    }

    #[test]
    fn save_state_bounds_timeout_and_restores_socket_timeouts() {
        let sha0 = sha256(b"save-timeout-slice-0");
        let sha1 = sha256(b"save-timeout-slice-1");
        let sec0 = b"save-timeout-sec-0-head-32bytes!".to_vec();
        let sec1 = b"save-timeout-sec-1-tail-32bytes!".to_vec();
        let long_timeout = Duration::from_secs(60);
        let save_timeout = Duration::from_millis(200);

        // 1. Responsive stage: SaveState succeeds and restores both 60s read/write timeouts.
        let manifest_ok = ClusterManifest::from_body(ManifestBody {
            protocol_version: ACRD_VERSION,
            model_id: "save-timeout-ok".into(),
            arch: "qwen3moe".into(),
            source_shard_digests: vec![hex_encode_32(&sha0)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 1,
            wire_quant: ActivationQuant::Q8_0,
            stages: vec![ManifestStageSpec {
                stage_id: 0,
                island_id: "host".into(),
                unit_id: "gpu1".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: vec![],
                disk_spill: false,
            }],
        })
        .unwrap();
        let cfg_ok = StageWorkerConfig {
            stage_id: 0,
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 2,
            slice_sha256: sha0,
            manifest_id: manifest_ok.manifest_id,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 16,
            max_window: 4,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let listener_ok = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr_ok = listener_ok.local_addr().unwrap();
        let sec_ok = sec0.clone();
        let h_ok = thread::spawn(move || -> anyhow::Result<()> {
            let bounds = cfg_ok.frame_bounds()?;
            let policy = PeerCredentialPolicy::host_to_stage("host", "host.s0", StageRole::Head);
            let mut replay = ReplayGuard::new(32);
            let (sock, _) = listener_ok.accept()?;
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec_ok, &policy, bounds, &mut replay,
            )?;
            let mut sess =
                StageWorkerSession::new(cfg_ok, ReferenceStageBackend::new(0, 0, 2, 32));
            sess.serve(&mut ch)
        });
        let targets_ok = vec![StageConnectTarget::tcp(
            0, "host", "host.s0", StageRole::Head, addr_ok, sec0.clone(),
        )];
        let mut coord_ok = ClusterCoordinator::connect(
            "host",
            manifest_ok,
            1,
            &targets_ok,
            PipelineRoutingMode::HostRelay,
            16,
            4,
            long_timeout,
        )
        .unwrap();
        let snap = coord_ok
            .try_save_all_stages_with_timeout(
                "alice",
                &[10, 11],
                0,
                1024 * 1024,
                true,
                None,
                save_timeout,
            )
            .expect("responsive stage should complete bounded SaveState");
        assert!(snap.is_some());
        assert!(!coord_ok.is_tainted());
        {
            let ch = coord_ok.stages[0].channel.as_mut().expect("channel alive");
            assert_eq!(ch.stream_mut().read_timeout().unwrap(), Some(long_timeout));
            assert_eq!(ch.stream_mut().write_timeout().unwrap(), Some(long_timeout));
        }
        coord_ok.shutdown_all();
        h_ok.join().unwrap().unwrap();

        // 2. Stage 0 responsive + Stage 1 silent on SaveState: times out promptly (<2s),
        //    aborts Stage 0 partial save cleanly (restoring Stage 0's 60s timeout), and taints.
        let manifest_silent = ClusterManifest::from_body(ManifestBody {
            protocol_version: ACRD_VERSION,
            model_id: "save-timeout-silent".into(),
            arch: "qwen3moe".into(),
            source_shard_digests: vec![hex_encode_32(&sha0)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 1,
            wire_quant: ActivationQuant::Q8_0,
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "host".into(),
                    unit_id: "gpu1".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 2,
                    slice_sha256: hex_encode_32(&sha0),
                    owned_tap_layers: vec![],
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "w1".into(),
                    unit_id: "gpu1".into(),
                    role: StageRole::Tail,
                    first_layer: 2,
                    end_layer: 4,
                    slice_sha256: hex_encode_32(&sha1),
                    owned_tap_layers: vec![],
                    disk_spill: false,
                },
            ],
        })
        .unwrap();
        let mid = manifest_silent.manifest_id;

        let cfg0 = StageWorkerConfig {
            stage_id: 0,
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 2,
            slice_sha256: sha0,
            manifest_id: mid,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 16,
            max_window: 4,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let listener0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr0 = listener0.local_addr().unwrap();
        let sec0_srv = sec0.clone();
        let h0 = thread::spawn(move || -> anyhow::Result<()> {
            let bounds = cfg0.frame_bounds()?;
            let policy = PeerCredentialPolicy::host_to_stage("host", "host.s0", StageRole::Head);
            let mut replay = ReplayGuard::new(32);
            let (sock, _) = listener0.accept()?;
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec0_srv, &policy, bounds, &mut replay,
            )?;
            let mut sess = StageWorkerSession::new(cfg0, ReferenceStageBackend::new(0, 0, 2, 32));
            sess.serve(&mut ch)
        });

        let listener1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr1 = listener1.local_addr().unwrap();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let sec1_srv = sec1.clone();
        let h1 = thread::spawn(move || -> anyhow::Result<()> {
            let (sock, _) = listener1.accept()?;
            let cfg1 = StageWorkerConfig {
                stage_id: 1,
                role: StageRole::Tail,
                first_layer: 2,
                end_layer: 4,
                slice_sha256: sha1,
                manifest_id: mid,
                initial_plan_epoch: 1,
                hidden_dim: 32,
                hc_n: 1,
                max_chunk: 16,
                max_window: 4,
                max_slots: 1,
                owned_tap_layers: vec![],
            };
            let bounds = cfg1.frame_bounds()?;
            let policy = PeerCredentialPolicy::host_to_stage("host", "w1.s1", StageRole::Tail);
            let mut replay = ReplayGuard::new(32);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock, &sec1_srv, &policy, bounds, &mut replay,
            )?;
            let (hdr, _) = ch
                .recv_frame()?
                .ok_or_else(|| anyhow::anyhow!("EOF awaiting HelloReady"))?;
            ensure!(hdr.op == WireOp::HelloReady, "expected HelloReady");
            let ready_pay = cfg1.ready_ack(1).encode()?;
            ch.send_frame(WireOp::HelloReady, 0, &ready_pay)?;
            let (save_hdr, _) = ch
                .recv_frame()?
                .ok_or_else(|| anyhow::anyhow!("EOF awaiting SaveState"))?;
            ensure!(save_hdr.op == WireOp::SaveState, "expected SaveState");
            // Stay silent until test releases us so coordinator hits bounded SaveState timeout.
            let _ = release_rx.recv();
            Ok(())
        });

        let targets_silent = vec![
            StageConnectTarget::tcp(0, "host", "host.s0", StageRole::Head, addr0, sec0),
            StageConnectTarget::tcp(1, "w1", "w1.s1", StageRole::Tail, addr1, sec1),
        ];
        let mut coord_silent = ClusterCoordinator::connect(
            "host",
            manifest_silent,
            1,
            &targets_silent,
            PipelineRoutingMode::HostRelay,
            16,
            4,
            long_timeout,
        )
        .unwrap();

        let started = Instant::now();
        let res = coord_silent.try_save_all_stages_with_timeout(
            "alice",
            &[10, 11],
            0,
            1024 * 1024,
            true,
            None,
            save_timeout,
        );
        let elapsed = started.elapsed();

        assert!(res.is_err(), "silent stage SaveState should fail on timeout");
        assert!(
            elapsed < Duration::from_secs(2),
            "bounded SaveState took {:?}, expected well under 2s (not 60s)",
            elapsed
        );
        assert!(coord_silent.is_tainted());
        assert!(coord_silent.requires_snapshot_clear);
        assert!(coord_silent.stages[1].channel.is_none());
        {
            let ch0 = coord_silent.stages[0]
                .channel
                .as_mut()
                .expect("stage 0 channel alive after partial-save abort");
            assert_eq!(ch0.stream_mut().read_timeout().unwrap(), Some(long_timeout));
            assert_eq!(ch0.stream_mut().write_timeout().unwrap(), Some(long_timeout));
        }

        let _ = release_tx.send(());
        coord_silent.shutdown_all();
        h0.join().unwrap().unwrap();
        h1.join().unwrap().unwrap();
    }
}
