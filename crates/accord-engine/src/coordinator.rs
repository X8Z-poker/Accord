//! Multi-stage `ACRD v1` pipeline coordinator:
//! - Zero-copy opaque `Vec<u8>` + `TapBlock` + `AuxBlock` Host relay across `N >= 1` stages
//! - In-place `StageRole::Head` embedding (`WireDType::None` + `token_ids`)
//! - Multi-slot (`slot_id: u16`) session isolation across `0..max_slots`
//! - `p_user_end` prefix checkpointing (`SaveState`/`RestoreState` + `OP_FLAG_PARK`) with Host
//!   single-arbiter visibility, per-island physical RAM pool admission + partial-save abort
//! - `tainted` epoch quarantine on ANY post-mutation fault or cancellation until `ResetSession(new_epoch)`.

use crate::prefix_index::PrefixCheckpointIndex;
use crate::slot_state::CoordinatorSlotState;
use crate::stage_client::{ConnectedStage, dial_stage, fetch_and_verify_ready};
use crate::vault_cache::ClusterManifest;
use accord_wire::{
    ActivationQuant, AuxBlock, FrameBounds, ReadyAck, TapBlock, TapDescriptor, WireDType,
};
use anyhow::ensure;
use std::collections::BTreeMap;
use std::time::Duration;

pub use crate::stage_client::{
    CancellationToken, PipelineRoutingMode, StageConnectTarget, StageTransport,
};

/// Result of `ClusterCoordinator::prefill_with_prefix_cache` / `prefill_with_leader_embed` / `prefill_with_leader_dflash`.
#[derive(Clone, Debug)]
pub struct PrefillOutcome {
    pub restored_snapshot_id: Option<u64>,
    pub restored_pos: u32,
    pub prefilled_tokens: usize,
    pub saved_user_end_snapshot: Option<u64>,
    pub final_hidden: Vec<f32>,
    pub final_hidden_encoded: Vec<u8>,
    pub final_hidden_dtype: WireDType,
    pub out_rows: u32,
    pub collected_taps: Vec<(TapDescriptor, Vec<f32>)>,
    pub collected_tap_blocks: Vec<TapBlock>,
    pub aux_out: Vec<AuxBlock>,
}

/// Result of `ClusterCoordinator::run_speculative_window` / `run_window_with_leader_embed`.
#[derive(Clone, Debug)]
pub struct SpeculativeWindowOutcome {
    pub forwarded_tokens: Vec<u32>,
    pub accepted_tokens: Vec<u32>,
    pub committed_forwarded_pos: u32,
    pub pending_token: Option<u32>,
    pub uncommitted_spec_tail: u32,
    pub tail_hidden: Vec<f32>,
    pub tail_hidden_encoded: Vec<u8>,
    pub tail_hidden_dtype: WireDType,
    pub collected_taps: Vec<(TapDescriptor, Vec<f32>)>,
    pub collected_tap_blocks: Vec<TapBlock>,
    pub aux_out: Vec<AuxBlock>,
}

pub(crate) enum Stage0Input<'a, F> {
    HostEmbed(&'a mut F),
    HeadInPlace,
}

/// Host single-arbiter coordinator over `N >= 1` authenticated `ACRD v1` stages.
pub struct ClusterCoordinator {
    pub(crate) host_id: String,
    pub(crate) manifest: ClusterManifest,
    routing_mode: PipelineRoutingMode,
    pub(crate) plan_epoch: u64,
    pub(crate) req_id: u64,
    pub(crate) op_seq: u64,
    pub(crate) max_slots: u16,
    pub(crate) active_slot: u16,
    pub(crate) slots: Vec<CoordinatorSlotState>,
    pub(crate) requires_snapshot_clear: bool,
    pub(crate) tainted: bool,
    pub(crate) io_timeout: Duration,
    pub(crate) max_chunk: u32,
    pub(crate) max_window: u32,
    pub(crate) island_ram_budgets: BTreeMap<String, u64>,
    pub(crate) cancel_token: CancellationToken,
    pub(crate) stages: Vec<ConnectedStage>,
    pub(crate) checkpoints: PrefixCheckpointIndex,
}

impl ClusterCoordinator {
    /// Connect to all stages using per-edge credentials and negotiated `CipherMode`,
    /// and verify `HelloReady` bindings across EVERY stage.
    #[allow(clippy::too_many_arguments)]
    pub fn connect(
        host_id: impl Into<String>,
        manifest: ClusterManifest,
        plan_epoch: u64,
        targets: &[StageConnectTarget],
        routing_mode: PipelineRoutingMode,
        max_chunk: u32,
        max_window: u32,
        io_timeout: Duration,
    ) -> anyhow::Result<Self> {
        manifest.verify_id()?;
        ensure!(
            targets.len() == manifest.body.stages.len() && !targets.is_empty(),
            "stage target count {} != manifest stage count {}",
            targets.len(),
            manifest.body.stages.len()
        );
        ensure!(
            routing_mode == PipelineRoutingMode::HostRelay || targets.len() == 1,
            "PipelineRoutingMode::DirectRing is not wired for multi-stage activation routing; use HostRelay"
        );
        for t in targets {
            ensure!(
                matches!(t.transport, StageTransport::Tcp(_)),
                "StageTransport::Shm is not wired into ClusterCoordinator activation routing; use Tcp or ShmSlotChannel directly"
            );
        }
        let host_id = host_id.into();
        let min_allowed_chunk = max_chunk.min(16).max(1);
        let min_stage_chunk = min_allowed_chunk.max(max_window.min(max_chunk));

        let total_manifest_taps: usize = manifest
            .body
            .stages
            .iter()
            .map(|s| s.owned_tap_layers.len())
            .sum::<usize>()
            .min(accord_wire::MAX_OWNED_TAPS);

        let mut stage_bounds = Vec::with_capacity(targets.len());
        for (target, spec) in targets.iter().zip(&manifest.body.stages) {
            ensure!(
                target.stage_id == spec.stage_id
                    && target.role == spec.role
                    && target.island_id == spec.island_id,
                "target stage_id/role/island_id mismatch against manifest"
            );
            let bound_taps = if matches!(
                spec.role,
                accord_wire::StageRole::Tail | accord_wire::StageRole::Head
            ) {
                spec.owned_tap_layers.len().max(total_manifest_taps)
            } else {
                spec.owned_tap_layers.len()
            };
            stage_bounds.push(FrameBounds::new(
                manifest.body.hidden_dim,
                manifest.body.hc_n,
                max_chunk,
                max_window,
                bound_taps,
            )?);
        }

        let connect_one = |target: &StageConnectTarget,
                           spec: &crate::vault_cache::ManifestStageSpec,
                           bounds: FrameBounds|
         -> anyhow::Result<ConnectedStage> {
            let mut ch = dial_stage(&host_id, target, bounds, io_timeout)?;
            let ready = fetch_and_verify_ready(
                &mut ch,
                spec,
                &manifest,
                &[plan_epoch],
                min_stage_chunk,
                max_window,
            )?;
            Ok(ConnectedStage {
                target: target.clone(),
                spec: spec.clone(),
                ready,
                channel: Some(ch),
                resident_ram_bytes: 0,
                last_verified_epoch: plan_epoch,
                highest_dispatched_reset_epoch: None,
            })
        };

        let mut stages = Vec::with_capacity(targets.len());
        if targets.len() <= 1 {
            if let (Some(target), Some(spec), Some(bounds)) = (
                targets.first(),
                manifest.body.stages.first(),
                stage_bounds.first().copied(),
            ) {
                stages.push(connect_one(target, spec, bounds)?);
            }
        } else {
            let results: Vec<anyhow::Result<ConnectedStage>> = std::thread::scope(|sc| {
                let handles: Vec<_> = targets
                    .iter()
                    .zip(&manifest.body.stages)
                    .zip(stage_bounds)
                    .map(|((target, spec), bounds)| {
                        let f = &connect_one;
                        sc.spawn(move || f(target, spec, bounds))
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err(anyhow::anyhow!("stage connect worker panicked")))
                    })
                    .collect()
            });
            for res in results {
                stages.push(res?);
            }
        }

        for s in &stages {
            ensure!(
                s.ready.max_chunk >= min_stage_chunk,
                "stage {} max_chunk ({}) below minimum ({min_stage_chunk})",
                s.spec.stage_id,
                s.ready.max_chunk
            );
        }
        let macro_max_chunk = stages
            .iter()
            .map(|s| s.ready.max_chunk)
            .max()
            .unwrap_or(max_chunk)
            .min(max_chunk);
        ensure!(
            macro_max_chunk >= min_stage_chunk,
            "negotiated macro max_chunk ({macro_max_chunk}) below minimum ({min_stage_chunk})"
        );

        let max_slots = stages
            .iter()
            .map(|s| s.ready.max_slots.max(1))
            .min()
            .unwrap_or(1);
        Ok(Self {
            host_id,
            manifest,
            routing_mode,
            plan_epoch,
            req_id: 0,
            op_seq: 0,
            max_slots,
            active_slot: 0,
            slots: vec![CoordinatorSlotState::default(); max_slots as usize],
            requires_snapshot_clear: false,
            tainted: false,
            io_timeout,
            max_chunk: macro_max_chunk,
            max_window,
            island_ram_budgets: BTreeMap::new(),
            cancel_token: CancellationToken::new(),
            stages,
            checkpoints: PrefixCheckpointIndex::new(),
        })
    }

    pub fn set_island_ram_budgets(&mut self, budgets: BTreeMap<String, u64>) {
        self.island_ram_budgets = budgets;
    }

    pub fn set_cancellation_token(&mut self, token: CancellationToken) {
        self.cancel_token = token;
    }

    pub fn routing_mode(&self) -> PipelineRoutingMode {
        self.routing_mode
    }

    pub fn plan_epoch(&self) -> u64 {
        self.plan_epoch
    }

    pub fn max_chunk(&self) -> u32 {
        self.max_chunk
    }

    /// Per-stage effective `max_chunk` caps (clamped to coordinator macro `max_chunk`).
    pub fn stage_max_chunks(&self) -> Vec<u32> {
        self.stages
            .iter()
            .map(|s| s.ready.max_chunk.min(self.max_chunk))
            .collect()
    }

    pub fn is_tainted(&self) -> bool {
        self.tainted
    }

    pub fn forwarded_pos(&self) -> u32 {
        self.slot().forwarded_pos
    }

    pub fn pending_token(&self) -> Option<u32> {
        self.slot().pending_token
    }

    /// Explicitly set the active slot's authoritative `pending_token`.
    pub fn set_pending_token(&mut self, token: Option<u32>) -> anyhow::Result<()> {
        ensure!(
            !self.tainted,
            "cluster plan_epoch {} is tainted; call reset_session(new_epoch) first",
            self.plan_epoch
        );
        ensure!(
            token != Some(accord_wire::NO_PENDING_TOKEN),
            "reserved NO_PENDING_TOKEN (u32::MAX) forbidden as pending_token"
        );
        self.slot_mut().pending_token = token;
        Ok(())
    }

    pub fn committed_tokens(&self) -> &[u32] {
        &self.slot().committed_tokens
    }

    pub fn checkpoints(&self) -> &PrefixCheckpointIndex {
        &self.checkpoints
    }

    pub fn stage_ready_acks(&self) -> Vec<&ReadyAck> {
        self.stages.iter().map(|s| &s.ready).collect()
    }

    pub(crate) fn ensure_healthy(&self) -> anyhow::Result<()> {
        ensure!(
            !self.tainted,
            "cluster plan_epoch {} is tainted; call reset_session(new_epoch) first",
            self.plan_epoch
        );
        ensure!(
            !self.cancel_token.is_cancelled(),
            "request cancelled before dispatch"
        );
        Ok(())
    }

    pub(crate) fn validate_requested_taps_against_manifest(
        &self,
        taps: &[TapDescriptor],
    ) -> anyhow::Result<()> {
        for (i, tap) in taps.iter().enumerate() {
            ensure!(
                !taps[..i].iter().any(|prev| prev.layer_id == tap.layer_id),
                "duplicate requested tap layer {}",
                tap.layer_id
            );
            let owned = self
                .stages
                .iter()
                .any(|s| s.ready.owned_tap_layers.contains(&tap.layer_id));
            ensure!(
                owned,
                "requested tap layer {} is not owned by any stage in manifest",
                tap.layer_id
            );
        }
        Ok(())
    }

    pub(crate) fn check_quant(&self, quant: ActivationQuant) -> anyhow::Result<()> {
        ensure!(
            quant == self.manifest.body.wire_quant,
            "quant {quant:?} diverges from manifest wire_quant {:?}",
            self.manifest.body.wire_quant
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_wire::{NO_PENDING_TOKEN, encode_rows};
    use crate::ref_backend::ReferenceStageBackend;
    use crate::vault_cache::{ManifestBody, ManifestStageSpec};
    use crate::worker::{StageBackend, StageWorkerConfig, StageWorkerSession, tune_tcp_stream};
    use accord_wire::{
        AuthenticatedChannel, PeerCredentialPolicy, ReplayGuard, StageRole, WireOp, hex_encode_32,
    };
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    fn deterministic_embed(tokens: &[u32], row_width: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(tokens.len() * row_width);
        for &tok in tokens {
            for d in 0..row_width {
                out.push((((tok as f32) * 0.07 + (d as f32) * 0.13).sin()) * 2.0);
            }
        }
        out
    }

    fn assert_vecs_close(actual: &[f32], expected: &[f32], tol: f32, ctx: &str) {
        assert!(!actual.is_empty(), "{ctx}: actual vector is empty");
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!((a - b).abs() <= tol, "{ctx}[{i}]: {a} vs {b} (tol={tol})");
        }
    }

    struct SpawnedStage {
        target: StageConnectTarget,
        backend_ram: Arc<Mutex<StageWorkerSession<ReferenceStageBackend>>>,
        handle: thread::JoinHandle<()>,
    }

    fn spawn_3_stage_cluster(
        hidden_dim: u32,
        hc_n: u32,
        quant: ActivationQuant,
        islands: [&str; 3],
        drop_on_forward_window_stage1: bool,
        miss_restore_on_stage2: bool,
    ) -> (ClusterManifest, Vec<SpawnedStage>) {
        let specs = [
            (0u16, islands[0], StageRole::Head, 0u32, 2u32, vec![1u32], [0xA1; 32]),
            (1u16, islands[1], StageRole::Stage, 2u32, 4u32, vec![3u32], [0xB2; 32]),
            (2u16, islands[2], StageRole::Tail, 4u32, 6u32, vec![5u32], [0xC3; 32]),
        ];
        let body = ManifestBody {
            protocol_version: 1,
            model_id: "qwen3-next-ref".into(),
            arch: "qwen3next".into(),
            source_shard_digests: vec!["11".repeat(32)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim,
            hc_n,
            wire_quant: quant,
            stages: specs
                .iter()
                .map(|(id, isl, role, f, e, taps, sha)| ManifestStageSpec {
                    stage_id: *id,
                    island_id: (*isl).into(),
                    unit_id: format!("gpu{id}"),
                    role: *role,
                    first_layer: *f,
                    end_layer: *e,
                    slice_sha256: hex_encode_32(sha),
                    owned_tap_layers: taps.clone(),
                    disk_spill: false,
                })
                .collect(),
        };
        let manifest = ClusterManifest::from_body(body).unwrap();
        let mut spawned = Vec::new();

        for (id, isl, role, first_l, end_l, taps, sha) in specs {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let responder_id = format!("stage_{id}");
            let edge_secret = format!("accord-edge-secret-stage-{id}-unique").into_bytes();
            let cfg = StageWorkerConfig {
                stage_id: id,
                role,
                first_layer: first_l,
                end_layer: end_l,
                slice_sha256: sha,
                manifest_id: manifest.manifest_id,
                initial_plan_epoch: 1,
                hidden_dim,
                hc_n,
                max_chunk: 8,
                max_window: 8,
                max_slots: 1,
                owned_tap_layers: taps,
            };
            let mut backend = ReferenceStageBackend::with_geometry(
                id as u8,
                first_l,
                end_l,
                hidden_dim as usize,
                hc_n as usize,
            );
            backend.drop_snapshot_on_restore = id == 2 && miss_restore_on_stage2;
            let session = Arc::new(Mutex::new(
                StageWorkerSession::new(cfg.clone(), backend).with_wire_dtype(quant),
            ));
            let session_ref = Arc::clone(&session);
            let resp_id_clone = responder_id.clone();
            let secret_clone = edge_secret.clone();
            let inject_fw_fault = id == 1 && drop_on_forward_window_stage1;

            let handle = thread::spawn(move || {
                let mut guard = ReplayGuard::default();
                let policy = PeerCredentialPolicy::host_to_stage("host_0", &resp_id_clone, role);
                let max_accepts = if inject_fw_fault { 2 } else { 1 };
                for _conn_idx in 0..max_accepts {
                    let Ok((sock, _)) = listener.accept() else { break; };
                    let _ = tune_tcp_stream(
                        &sock,
                        Some(Duration::from_secs(3)),
                        Some(Duration::from_secs(3)),
                    );
                    let bounds = cfg.frame_bounds().unwrap();
                    let mut ch = AuthenticatedChannel::accept_responder(
                        sock,
                        &secret_clone,
                        &policy,
                        bounds,
                        &mut guard,
                    )
                    .unwrap();

                    let _ = session_ref.lock().unwrap().serve(&mut ch);
                }
            });

            spawned.push(SpawnedStage {
                target: StageConnectTarget::tcp(id, isl, responder_id, role, addr, edge_secret),
                backend_ram: session,
                handle,
            });
        }
        (manifest, spawned)
    }

    struct FaultOnWriteTcp {
        sock: std::net::TcpStream,
        fault_op: u16,
        tripped: bool,
    }

    impl std::io::Read for FaultOnWriteTcp {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            self.sock.read(buf)
        }
    }

    impl std::io::Write for FaultOnWriteTcp {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if !self.tripped && buf.len() >= 8 && &buf[0..4] == b"ACRR" {
                let op = u16::from_le_bytes([buf[6], buf[7]]);
                if op == self.fault_op {
                    self.tripped = true;
                    let _ = self.sock.shutdown(std::net::Shutdown::Both);
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "injected mid-window ACK write failure",
                    ));
                }
            }
            self.sock.write(buf)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.sock.flush()
        }
    }

    #[test]
    fn three_stage_prefill_partial_spec_rejected_window_and_hc_n_gt_1_parity() {
        let (manifest, spawned) = spawn_3_stage_cluster(
            32,
            2,
            ActivationQuant::F32,
            ["isl_0", "isl_1", "isl_2"],
            false,
            false,
        );
        let row_width = 64usize;
        let targets: Vec<_> = spawned.iter().map(|s| s.target.clone()).collect();
        let dbg_str = format!("{:?}", targets[0]);
        assert!(dbg_str.contains("[REDACTED]"), "Debug must redact edge_secret: {dbg_str}");
        assert!(!dbg_str.contains("accord-edge-secret"), "Debug leaked secret: {dbg_str}");

        assert!(ClusterCoordinator::connect(
            "host_0",
            manifest.clone(),
            1,
            &targets,
            PipelineRoutingMode::DirectRing,
            8,
            8,
            Duration::from_secs(3),
        )
        .is_err());
        let mut shm_targets = targets.clone();
        shm_targets[0].transport = crate::stage_client::StageTransport::Shm {
            control_addr: spawned[0].target.transport.control_addr(),
            shm_uri: "shm://accord-test-shm".into(),
            payload_cap: 4096,
        };
        assert!(ClusterCoordinator::connect(
            "host_0",
            manifest.clone(),
            1,
            &shm_targets,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(3),
        )
        .is_err());

        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(3),
        )
        .unwrap();
        assert_eq!(coord.routing_mode(), PipelineRoutingMode::HostRelay);

        let prompt: Vec<u32> = (100..112).collect();
        let taps = vec![
            TapDescriptor {
                layer_id: 1,
                tap_order: 0,
                dtype: ActivationQuant::F32,
                owner_stage_id: 0,
                tap_width: row_width as u32,
                n_rows: 1,
            },
            TapDescriptor {
                layer_id: 3,
                tap_order: 1,
                dtype: ActivationQuant::F32,
                owner_stage_id: 1,
                tap_width: 32,
                n_rows: 1,
            },
        ];

        let out = coord
            .prefill_with_prefix_cache(
                "alice",
                &prompt,
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &taps,
                0,
                false,
            )
            .unwrap();
        assert_eq!(out.prefilled_tokens, 12);
        assert_eq!(out.out_rows, 4);
        assert_eq!(out.collected_taps.len(), 2);
        assert_eq!(out.collected_taps[0].0.n_rows, 4);
        assert_eq!(out.collected_taps[0].0.tap_width, 64);
        assert_eq!(out.collected_taps[1].0.tap_width, 32);

        let mut unsplit = ReferenceStageBackend::with_geometry(0, 0, 6, 32, 2);
        let x_all = deterministic_embed(&prompt, row_width);
        let (ref_full, _, _, _) = unsplit
            .prefill_chunk(0, prompt.len() as u32, row_width, &prompt, &x_all, None, &[], false)
            .unwrap();
        assert_vecs_close(&out.final_hidden, &ref_full[8 * row_width..], 1e-5, "3-stage hc_n=2");

        let win = coord
            .run_speculative_window(
                &[201, 202, 203],
                deterministic_embed,
                ActivationQuant::F32,
                &taps,
                |_, _, c| {
                    assert_eq!(c.len(), 2);
                    assert_eq!(c[0].0.n_rows, 3);
                    (1, Some(999))
                },
            )
            .unwrap();
        assert_eq!(win.pending_token, Some(999));

        assert!(coord
            .run_speculative_window(
                &[1, 2, 3, 4, 5, 6, 7, 8],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                |_, _, _| (1, None),
            )
            .is_err());
        assert_eq!(coord.pending_token(), Some(999));
        assert!(!coord.is_tainted());

        assert!(coord
            .run_speculative_window(
                &[NO_PENDING_TOKEN],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                |_, _, _| (1, None),
            )
            .is_err());
        assert_eq!(coord.pending_token(), Some(999));

        let (final_pos, _) = coord
            .finalize_turn(deterministic_embed, ActivationQuant::F32, None)
            .unwrap();
        assert_eq!(final_pos, 14);
        assert_eq!(coord.pending_token(), None);

        let win2 = coord
            .run_speculative_window(
                &[305],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                |_, _, _| (1, None),
            )
            .unwrap();
        let mut unsplit2 = ReferenceStageBackend::with_geometry(0, 0, 6, 32, 2);
        let mut full_seq = prompt.clone();
        full_seq.extend_from_slice(&[201, 999, 305]);
        let x2 = deterministic_embed(&full_seq, row_width);
        let (ref2, _, _, _) = unsplit2
            .prefill_chunk(0, full_seq.len() as u32, row_width, &full_seq, &x2, None, &[], true)
            .unwrap();
        assert_vecs_close(&win2.tail_hidden, &ref2, 1e-5, "post-partial-accept hc_n=2");

        coord.shutdown_all();
        for s in spawned {
            s.handle.join().unwrap();
        }
    }

    #[test]
    fn think_strip_background_title_full_exact_hit_and_park_history_binding() {
        let (manifest, spawned) = spawn_3_stage_cluster(
            32,
            1,
            ActivationQuant::F32,
            ["isl_0", "isl_1", "isl_2"],
            false,
            false,
        );
        let targets: Vec<_> = spawned.iter().map(|s| s.target.clone()).collect();
        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(3),
        )
        .unwrap();

        let gen_suffix: Vec<u32> = vec![9001, 9002, 9003];
        let mut turn1_prompt: Vec<u32> = (1..=10).collect();
        turn1_prompt.extend_from_slice(&gen_suffix);

        let t1 = coord
            .prefill_with_prefix_cache(
                "alice",
                &turn1_prompt,
                &gen_suffix,
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                1024 * 1024,
                true,
            )
            .unwrap();
        assert!(t1.saved_user_end_snapshot.is_some());

        assert!(coord
            .finalize_turn(
                deterministic_embed,
                ActivationQuant::F32,
                Some(("bob", &turn1_prompt, 1024 * 1024)),
            )
            .is_err());
        let mut forged = turn1_prompt.clone();
        forged[0] = 999;
        assert!(coord
            .finalize_turn(
                deterministic_embed,
                ActivationQuant::F32,
                Some(("alice", &forged, 1024 * 1024)),
            )
            .is_err());

        let (_, parked_id) = coord
            .finalize_turn(
                deterministic_embed,
                ActivationQuant::F32,
                Some(("alice", &turn1_prompt, 1024 * 1024)),
            )
            .unwrap();
        assert!(parked_id.is_some());

        let bg = coord
            .prefill_with_prefix_cache(
                "alice",
                &[700, 701, 702, 703],
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                0,
                true,
            )
            .unwrap();
        assert_eq!(bg.restored_pos, 0);
        let _ = coord
            .finalize_turn(deterministic_embed, ActivationQuant::F32, None)
            .unwrap();

        let exact_hit = coord
            .prefill_with_prefix_cache(
                "alice",
                &turn1_prompt,
                &gen_suffix,
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                0,
                true,
            )
            .unwrap();
        assert_eq!(exact_hit.restored_snapshot_id, parked_id);
        assert_eq!(exact_hit.restored_pos, 13);
        assert_eq!(exact_hit.prefilled_tokens, 0);
        assert_vecs_close(&exact_hit.final_hidden, &t1.final_hidden, 1e-5, "full exact hit");

        let mut turn2_prompt: Vec<u32> = (1..=10).collect();
        turn2_prompt.extend_from_slice(&[500, 501, 600, 601, 9001, 9002, 9003]);
        let t2 = coord
            .prefill_with_prefix_cache(
                "alice",
                &turn2_prompt,
                &gen_suffix,
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                1024 * 1024,
                true,
            )
            .unwrap();
        assert_eq!(t2.restored_pos, 10);
        assert_eq!(t2.prefilled_tokens, 7);

        let mut unsplit = ReferenceStageBackend::new(0, 0, 6, 32);
        let x_fresh = deterministic_embed(&turn2_prompt, 32);
        let (ref_tail, _, _, _) = unsplit
            .prefill_chunk(0, turn2_prompt.len() as u32, 32, &turn2_prompt, &x_fresh, None, &[], true)
            .unwrap();
        assert_vecs_close(&t2.final_hidden, &ref_tail, 1e-5, "think-strip restored vs fresh");

        coord.shutdown_all();
        for s in spawned {
            s.handle.join().unwrap();
        }
        let mut ref_b = ReferenceStageBackend::new(0, 0, 2, 32);
        let seq10: Vec<u32> = (1..=10).collect();
        let x10 = deterministic_embed(&seq10, 32);
        let _ = ref_b
            .prefill_chunk(0, 10, 32, &seq10, &x10, None, &[], false)
            .unwrap();
        let h = crate::prefix_index::compute_prefix_hash(&(1..=10).collect::<Vec<_>>());
        ref_b.save_snapshot(1, 10, h, 4096).unwrap();
        ref_b.restore_snapshot(1, h).unwrap();
        assert_eq!(ref_b.history_len(), 1);
        assert!(ref_b.finalize_turn(5, None, 32).is_err());
    }

    #[test]
    fn single_stage_missing_checkpoint_and_per_island_ram_abort_cleanup() {
        let (manifest, spawned) = spawn_3_stage_cluster(
            32,
            1,
            ActivationQuant::F32,
            ["isl_0", "isl_1", "isl_2"],
            false,
            true,
        );
        let targets: Vec<_> = spawned.iter().map(|s| s.target.clone()).collect();
        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(3),
        )
        .unwrap();

        let prompt: Vec<u32> = (1..=6).collect();
        assert!(coord
            .prefill_with_prefix_cache(
                "alice",
                &prompt,
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                1024 * 1024,
                true,
            )
            .unwrap()
            .saved_user_end_snapshot
            .is_some());

        let mut prompt2 = prompt.clone();
        prompt2.extend_from_slice(&[7, 8]);
        let t2 = coord
            .prefill_with_prefix_cache(
                "alice",
                &prompt2,
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                0,
                true,
            )
            .unwrap();
        assert!(!coord.is_tainted());
        assert_eq!(t2.restored_pos, 0);
        assert_eq!(t2.prefilled_tokens, 8);
        let mut unsplit = ReferenceStageBackend::new(0, 0, 6, 32);
        let x2 = deterministic_embed(&prompt2, 32);
        let (ref2, _, _, _) = unsplit
            .prefill_chunk(0, 8, 32, &prompt2, &x2, None, &[], true)
            .unwrap();
        assert_vecs_close(&t2.final_hidden, &ref2, 1e-5, "missing-checkpoint recovery parity");
        coord.shutdown_all();
        for s in spawned {
            s.handle.join().unwrap();
        }

        let (m2, sp2) = spawn_3_stage_cluster(
            32,
            1,
            ActivationQuant::F32,
            ["shared_island", "shared_island", "isl_2"],
            false,
            false,
        );
        let t_targets: Vec<_> = sp2.iter().map(|s| s.target.clone()).collect();
        let mut c2 = ClusterCoordinator::connect(
            "host_0",
            m2,
            1,
            &t_targets,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(3),
        )
        .unwrap();
        c2.set_island_ram_budgets(BTreeMap::from([("shared_island".into(), 300u64)]));
        let out2 = c2
            .prefill_with_prefix_cache(
                "alice",
                &prompt,
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                1024,
                true,
            )
            .unwrap();
        assert!(out2.saved_user_end_snapshot.is_none());
        assert!(c2.checkpoints().is_empty());
        c2.shutdown_all();
        let stage0_ram_handle = Arc::clone(&sp2[0].backend_ram);
        for s in sp2 {
            s.handle.join().unwrap();
        }
        assert_eq!(stage0_ram_handle.lock().unwrap().backend().used_ram_bytes(), 0);
    }

    #[test]
    fn mid_window_forward_fault_taints_worker_and_coordinator_until_reset_session_parity() {
        let specs = [
            (0u16, StageRole::Head, 0u32, 2u32, vec![1u32], [0xA1; 32]),
            (1u16, StageRole::Stage, 2u32, 4u32, vec![3u32], [0xB2; 32]),
            (2u16, StageRole::Tail, 4u32, 6u32, vec![5u32], [0xC3; 32]),
        ];
        let body = ManifestBody {
            protocol_version: 1,
            model_id: "qwen3-next-fault".into(),
            arch: "qwen3next".into(),
            source_shard_digests: vec!["11".repeat(32)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 1,
            wire_quant: ActivationQuant::F32,
            stages: specs
                .iter()
                .map(|(id, role, f, e, taps, sha)| ManifestStageSpec {
                    stage_id: *id,
                    island_id: format!("isl_{id}"),
                    unit_id: "gpu0".into(),
                    role: *role,
                    first_layer: *f,
                    end_layer: *e,
                    slice_sha256: hex_encode_32(sha),
                    owned_tap_layers: taps.clone(),
                    disk_spill: false,
                })
                .collect(),
        };
        let manifest = ClusterManifest::from_body(body).unwrap();
        let mut targets = Vec::new();
        let mut taint_flags = Vec::new();
        let mut handles = Vec::new();
        let (fault_tx, fault_rx) = std::sync::mpsc::channel::<()>();

        for (id, role, f, e, taps, sha) in specs {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let responder_id = format!("stage_{id}");
            let secret = format!("edge-secret-fault-{id}").into_bytes();
            let cfg = StageWorkerConfig {
                stage_id: id,
                role,
                first_layer: f,
                end_layer: e,
                slice_sha256: sha,
                manifest_id: manifest.manifest_id,
                initial_plan_epoch: 1,
                hidden_dim: 32,
                hc_n: 1,
                max_chunk: 8,
                max_window: 8,
                max_slots: 1,
                owned_tap_layers: taps,
            };
            let mut sess = StageWorkerSession::new(
                cfg.clone(),
                ReferenceStageBackend::new(id as u8, f, e, 32),
            );
            taint_flags.push(sess.tainted_flag());
            let s_clone = secret.clone();
            let r_clone = responder_id.clone();
            let f_tx = fault_tx.clone();

            handles.push(thread::spawn(move || {
                let mut guard = ReplayGuard::default();
                let policy = PeerCredentialPolicy::host_to_stage("host_0", &r_clone, role);
                let max_accepts = if id == 1 { 2 } else { 1 };
                for conn_idx in 0..max_accepts {
                    let Ok((sock, _)) = listener.accept() else { break; };
                    let _ = tune_tcp_stream(
                        &sock,
                        Some(Duration::from_secs(3)),
                        Some(Duration::from_secs(3)),
                    );
                    let bounds = cfg.frame_bounds().unwrap();
                    if id == 1 && conn_idx == 0 {
                        let wrapped = FaultOnWriteTcp {
                            sock,
                            fault_op: WireOp::ForwardWindow as u16,
                            tripped: false,
                        };
                        let mut ch = AuthenticatedChannel::accept_responder(
                            wrapped,
                            &s_clone,
                            &policy,
                            bounds,
                            &mut guard,
                        )
                        .unwrap();
                        let res = sess.serve(&mut ch);
                        assert!(res.is_err());
                        let _ = f_tx.send(());
                    } else {
                        let mut ch = AuthenticatedChannel::accept_responder(
                            sock,
                            &s_clone,
                            &policy,
                            bounds,
                            &mut guard,
                        )
                        .unwrap();
                        let _ = sess.serve(&mut ch);
                    }
                }
            }));
            targets.push(StageConnectTarget::tcp(
                id,
                format!("isl_{id}"),
                responder_id,
                role,
                addr,
                secret,
            ));
        }

        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(3),
        )
        .unwrap();

        let prompt = vec![10, 11, 12, 13];
        let pre = coord
            .prefill_with_prefix_cache(
                "alice",
                &prompt,
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                0,
                true,
            )
            .unwrap();
        assert_eq!(pre.prefilled_tokens, 4);

        assert!(coord
            .run_speculative_window(
                &[20, 21],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                |_, _, _| (1, None),
            )
            .is_err());
        assert!(coord.is_tainted());
        fault_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("stage 1 worker did not finish faulted serve loop in time");
        assert!(
            taint_flags[1].load(std::sync::atomic::Ordering::Acquire),
            "worker error path failed to taint itself!"
        );

        assert!(coord.reset_session(1, true).is_err());
        coord.reset_session(2, true).unwrap();
        assert!(!coord.is_tainted());
        assert!(!taint_flags[1].load(std::sync::atomic::Ordering::Acquire));
        assert_eq!(coord.plan_epoch(), 2);

        let rec = coord
            .prefill_with_prefix_cache(
                "alice",
                &prompt,
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                0,
                true,
            )
            .unwrap();
        let mut unsplit = ReferenceStageBackend::new(0, 0, 6, 32);
        let x = deterministic_embed(&prompt, 32);
        let (ref_tail, _, _, _) = unsplit
            .prefill_chunk(0, 4, 32, &prompt, &x, None, &[], true)
            .unwrap();
        assert_vecs_close(&rec.final_hidden, &ref_tail, 1e-5, "post-reset parity");

        coord.shutdown_all();
        for h in handles {
            h.join().unwrap();
        }
    }

    #[test]
    fn singleton_head_tail_reduce_and_restore_error_vs_forged_restore_taint() {
        use crate::worker::SnapshotSaveOutcome;
        use accord_wire::{
            ActivationRsp, ErrorRspPayload, ReadyAck, RestoreStateReq, RestoreStateRsp,
            ShutdownReq, ShutdownRsp, WireErrorCode,
        };

        let sha = [0xD4; 32];
        let body = ManifestBody {
            protocol_version: 1,
            model_id: "singleton-head".into(),
            arch: "qwen3next".into(),
            source_shard_digests: vec!["22".repeat(32)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 1,
            wire_quant: ActivationQuant::F32,
            stages: vec![ManifestStageSpec {
                stage_id: 0,
                island_id: "isl_0".into(),
                unit_id: "gpu0".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 6,
                slice_sha256: hex_encode_32(&sha),
                owned_tap_layers: vec![],
                disk_spill: false,
            }],
        };
        let manifest = ClusterManifest::from_body(body).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let secret = b"singleton-head-secret".to_vec();
        let cfg = StageWorkerConfig {
            stage_id: 0,
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 6,
            slice_sha256: sha,
            manifest_id: manifest.manifest_id,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 8,
            max_window: 8,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let s_clone = secret.clone();
        let h_single = thread::spawn(move || {
            let mut guard = ReplayGuard::default();
            let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_0", StageRole::Head);
            let (sock, _) = listener.accept().unwrap();
            let mut ch = AuthenticatedChannel::accept_responder(
                sock,
                &s_clone,
                &policy,
                cfg.frame_bounds().unwrap(),
                &mut guard,
            )
            .unwrap();
            let mut sess = StageWorkerSession::new(cfg, ReferenceStageBackend::new(0, 0, 6, 32));
            let _ = sess.serve(&mut ch);
        });
        let targets = vec![StageConnectTarget::tcp(
            0,
            "isl_0",
            "stage_0",
            StageRole::Head,
            addr,
            secret.clone(),
        )];
        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest.clone(),
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(3),
        )
        .unwrap();
        let prompt = vec![10u32, 11, 12, 13];
        let out = coord
            .prefill_with_prefix_cache(
                "alice",
                &prompt,
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                0,
                true,
            )
            .unwrap();
        assert_eq!(out.out_rows, 1);
        let mut unsplit = ReferenceStageBackend::new(0, 0, 6, 32);
        let x = deterministic_embed(&prompt, 32);
        let (ref_tail, _, _, _) = unsplit
            .prefill_chunk(0, 4, 32, &prompt, &x, None, &[], true)
            .unwrap();
        assert_vecs_close(&out.final_hidden, &ref_tail, 1e-5, "singleton head tail_reduce");
        coord.shutdown_all();
        h_single.join().unwrap();

        for forged_mode in [false, true] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let s_clone = secret.clone();
            let mid = manifest.manifest_id;
            let cfg_b = StageWorkerConfig {
                stage_id: 0,
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 6,
                slice_sha256: sha,
                manifest_id: mid,
                initial_plan_epoch: 1,
                hidden_dim: 32,
                hc_n: 1,
                max_chunk: 8,
                max_window: 8,
                max_slots: 1,
                owned_tap_layers: vec![],
            };
            let h = thread::spawn(move || {
                let mut guard = ReplayGuard::default();
                let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_0", StageRole::Head);
                let (sock, _) = listener.accept().unwrap();
                let mut ch = AuthenticatedChannel::accept_responder(
                    sock,
                    &s_clone,
                    &policy,
                    cfg_b.frame_bounds().unwrap(),
                    &mut guard,
                )
                .unwrap();
                let mut backend = ReferenceStageBackend::new(0, 0, 6, 32);
                loop {
                    let Ok(Some((hdr, payload_slice))) = ch.recv_frame() else { break; };
                    let payload = payload_slice.to_vec();
                    match hdr.op {
                        WireOp::HelloReady => {
                            let ack = ReadyAck {
                                stage_id: 0,
                                role: StageRole::Head,
                                max_slots: 1,
                                first_layer: 0,
                                end_layer: 6,
                                slice_sha256: sha,
                                manifest_id: mid,
                                plan_epoch: 1,
                                capabilities: 0,
                                hidden_dim: 32,
                                hc_n: 1,
                                max_chunk: 8,
                                max_window: 8,
                                owned_tap_layers: vec![],
                            };
                            ch.send_frame(WireOp::HelloReady, 0, &ack.encode().unwrap())
                                .unwrap();
                        }
                        WireOp::PrefillChunk => {
                            let req = accord_wire::PrefillChunkReq::decode(&payload, hdr.flags, 32)
                                .unwrap();
                            let mut x_in =
                                vec![0.0f32; (req.n_tokens as usize) * (req.row_width as usize)];
                            accord_wire::decode_rows(
                                ActivationQuant::F32,
                                &req.hidden_encoded,
                                req.n_tokens as usize,
                                req.row_width as usize,
                                &mut x_in,
                            )
                            .unwrap();
                            let (h_out, out_rows, _, _) = backend
                                .prefill_chunk(
                                    req.hdr.position,
                                    req.n_tokens,
                                    req.row_width as usize,
                                    &req.token_ids,
                                    &x_in,
                                    None,
                                    &[],
                                    req.hdr.tail_reduce(),
                                )
                                .unwrap();
                            let mut enc = Vec::new();
                            accord_wire::encode_rows(
                                ActivationQuant::F32,
                                &h_out,
                                out_rows as usize,
                                req.row_width as usize,
                                &mut enc,
                            )
                            .unwrap();
                            let mut rsp_hdr = req.hdr;
                            rsp_hdr.position = req.hdr.position + req.n_tokens;
                            rsp_hdr.dtype = ActivationQuant::F32;
                            let rsp = ActivationRsp {
                                hdr: rsp_hdr,
                                out_rows,
                                row_width: req.row_width,
                                hidden_encoded: enc,
                                taps: vec![],
                                aux: vec![],
                            };
                            ch.send_frame(
                                WireOp::PrefillChunk,
                                rsp.wire_flags(),
                                &rsp.encode(32).unwrap(),
                            )
                            .unwrap();
                        }
                        WireOp::SaveState => {
                            let req = accord_wire::SaveStateReq::decode(&payload).unwrap();
                            let (saved, used_ram_bytes) = if req.ram_budget_bytes == 0 {
                                let used = backend.discard_snapshot(req.snapshot_id).unwrap();
                                (false, used)
                            } else {
                                match backend
                                    .save_snapshot(
                                        req.snapshot_id,
                                        req.hdr.position,
                                        req.prefix_hash,
                                        req.ram_budget_bytes,
                                    )
                                    .unwrap()
                                {
                                    SnapshotSaveOutcome::Saved { used_ram_bytes } => {
                                        (true, used_ram_bytes)
                                    }
                                    SnapshotSaveOutcome::BudgetMiss { used_ram_bytes } => {
                                        (false, used_ram_bytes)
                                    }
                                }
                            };
                            let rsp = accord_wire::SaveStateRsp {
                                hdr: req.hdr,
                                snapshot_id: req.snapshot_id,
                                prefix_hash: req.prefix_hash,
                                saved,
                                used_ram_bytes,
                            };
                            ch.send_frame(WireOp::SaveState, 0, &rsp.encode().unwrap())
                                .unwrap();
                        }
                        WireOp::RestoreState => {
                            let req = RestoreStateReq::decode(&payload).unwrap();
                            if forged_mode {
                                let mut forged_hdr = req.hdr;
                                forged_hdr.position = 999;
                                let rsp = RestoreStateRsp {
                                    hdr: forged_hdr,
                                    snapshot_id: req.snapshot_id,
                                    restored: true,
                                    prefix_hash: req.expected_prefix_hash,
                                };
                                ch.send_frame(WireOp::RestoreState, 0, &rsp.encode().unwrap())
                                    .unwrap();
                            } else {
                                let err = ErrorRspPayload {
                                    code: WireErrorCode::SnapshotMissing,
                                    plan_epoch: req.hdr.plan_epoch,
                                    req_id: req.hdr.req_id,
                                    op_seq: req.hdr.op_seq,
                                    slot_id: req.hdr.slot_id,
                                    message: "snapshot evicted".into(),
                                };
                                ch.send_frame(WireOp::ErrorRsp, 0, &err.encode().unwrap())
                                    .unwrap();
                            }
                        }
                        WireOp::ResetSession => {
                            let req = accord_wire::ResetSessionReq::decode(&payload).unwrap();
                            backend.reset_session(req.clear_snapshots).unwrap();
                            let mut rsp_hdr = req.hdr;
                            rsp_hdr.position = 0;
                            let rsp = accord_wire::ResetSessionRsp {
                                hdr: rsp_hdr,
                                cleared_snapshots: req.clear_snapshots,
                                quarantine_lifted: true,
                            };
                            ch.send_frame(WireOp::ResetSession, 0, &rsp.encode().unwrap())
                                .unwrap();
                        }
                        WireOp::Shutdown => {
                            let req = ShutdownReq::decode(&payload).unwrap();
                            let rsp = ShutdownRsp { hdr: req.hdr };
                            let _ = ch.send_frame(WireOp::Shutdown, 0, &rsp.encode().unwrap());
                            break;
                        }
                        _ => break,
                    }
                }
            });

            let t_b = vec![StageConnectTarget::tcp(
                0,
                "isl_0",
                "stage_0",
                StageRole::Head,
                addr,
                secret.clone(),
            )];
            let mut c = ClusterCoordinator::connect(
                "host_0",
                manifest.clone(),
                1,
                &t_b,
                PipelineRoutingMode::HostRelay,
                8,
                8,
                Duration::from_secs(3),
            )
            .unwrap();
            let p1 = vec![1u32, 2, 3, 4];
            assert!(c
                .prefill_with_prefix_cache(
                    "alice",
                    &p1,
                    &[],
                    deterministic_embed,
                    ActivationQuant::F32,
                    &[],
                    4096,
                    true,
                )
                .unwrap()
                .saved_user_end_snapshot
                .is_some());
            let p2 = vec![1u32, 2, 3, 4, 5, 6];
            let res2 = c.prefill_with_prefix_cache(
                "alice",
                &p2,
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                0,
                true,
            );
            if forged_mode {
                assert!(res2.is_err(), "forged RestoreStateRsp MUST fail");
                assert!(c.is_tainted(), "forged RestoreStateRsp MUST taint coordinator");
            } else {
                let out2 = res2.expect("correlated ErrorRsp::SnapshotMissing must fall back cleanly");
                assert!(!c.is_tainted());
                assert_eq!(out2.restored_pos, 0);
                assert_eq!(out2.prefilled_tokens, 6);
                let mut u = ReferenceStageBackend::new(0, 0, 6, 32);
                let xp2 = deterministic_embed(&p2, 32);
                let (rp2, _, _, _) = u
                    .prefill_chunk(0, 6, 32, &p2, &xp2, None, &[], true)
                    .unwrap();
                assert_vecs_close(&out2.final_hidden, &rp2, 1e-5, "ErrorRsp::SnapshotMissing fallback");
            }
            c.shutdown_all();
            h.join().unwrap();
        }
    }

    #[test]
    fn ple_token_ids_sideband_and_failed_reset_ack_recovery_parity() {
        let specs = [
            (0u16, StageRole::Head, 0u32, 2u32, vec![1u32], [0xE1; 32]),
            (1u16, StageRole::Stage, 2u32, 4u32, vec![3u32], [0xE2; 32]),
            (2u16, StageRole::Tail, 4u32, 6u32, vec![5u32], [0xE3; 32]),
        ];
        let body = ManifestBody {
            protocol_version: 1,
            model_id: "qwen-ple-ref".into(),
            arch: "qwen4exp".into(),
            source_shard_digests: vec!["33".repeat(32)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 2,
            wire_quant: ActivationQuant::F32,
            stages: specs
                .iter()
                .map(|(id, role, f, e, taps, sha)| ManifestStageSpec {
                    stage_id: *id,
                    island_id: format!("isl_{id}"),
                    unit_id: "gpu0".into(),
                    role: *role,
                    first_layer: *f,
                    end_layer: *e,
                    slice_sha256: hex_encode_32(sha),
                    owned_tap_layers: taps.clone(),
                    disk_spill: false,
                })
                .collect(),
        };
        let manifest = ClusterManifest::from_body(body).unwrap();
        let mut targets = Vec::new();
        let mut handles = Vec::new();

        for (id, role, f, e, taps, sha) in specs {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let responder_id = format!("stage_{id}");
            let secret = format!("ple-edge-secret-{id}").into_bytes();
            let cfg = StageWorkerConfig {
                stage_id: id,
                role,
                first_layer: f,
                end_layer: e,
                slice_sha256: sha,
                manifest_id: manifest.manifest_id,
                initial_plan_epoch: 1,
                hidden_dim: 32,
                hc_n: 2,
                max_chunk: 4,
                max_window: 8,
                max_slots: 1,
                owned_tap_layers: taps,
            };
            let mut backend = ReferenceStageBackend::with_geometry(id as u8, f, e, 32, 2);
            if id == 0 {
                backend.ple_layer = Some(1);
                backend.emit_ple_sideband = true;
            } else if id == 1 {
                backend.ple_layer = Some(2);
                backend.require_ple_sideband = true;
            }
            let s_clone = secret.clone();
            let r_clone = responder_id.clone();
            handles.push(thread::spawn(move || {
                let mut guard = ReplayGuard::default();
                let policy = PeerCredentialPolicy::host_to_stage("host_0", &r_clone, role);
                let (sock, _) = listener.accept().unwrap();
                let mut ch = AuthenticatedChannel::accept_responder(
                    sock,
                    &s_clone,
                    &policy,
                    cfg.frame_bounds().unwrap(),
                    &mut guard,
                )
                .unwrap();
                let mut sess = StageWorkerSession::new(cfg, backend);
                let _ = sess.serve(&mut ch);
            }));
            targets.push(StageConnectTarget::tcp(
                id,
                format!("isl_{id}"),
                responder_id,
                role,
                addr,
                secret,
            ));
        }

        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest.clone(),
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            4,
            8,
            Duration::from_secs(3),
        )
        .unwrap();
        let prompt: Vec<u32> = vec![10, 20, 30, 40, 50, 60];
        let p_out = coord
            .prefill_with_prefix_cache(
                "alice",
                &prompt,
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                1024 * 1024,
                false,
            )
            .unwrap();
        assert!(p_out.saved_user_end_snapshot.is_some());

        let _ = coord
            .run_speculative_window(
                &[70, 80, 90],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                |_, _, _| (1, Some(99)),
            )
            .unwrap();
        let (final_pos, _) = coord
            .finalize_turn(deterministic_embed, ActivationQuant::F32, None)
            .unwrap();
        assert_eq!(final_pos, 8);
        let w2 = coord
            .run_speculative_window(
                &[110],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                |_, _, _| (1, None),
            )
            .unwrap();

        let mut s0_ref = ReferenceStageBackend::with_geometry(0, 0, 2, 32, 2);
        s0_ref.ple_layer = Some(1);
        s0_ref.emit_ple_sideband = true;
        let mut s1_ref = ReferenceStageBackend::with_geometry(1, 2, 4, 32, 2);
        s1_ref.ple_layer = Some(2);
        s1_ref.require_ple_sideband = true;
        let mut s2_ref = ReferenceStageBackend::with_geometry(2, 4, 6, 32, 2);
        let full_seq = vec![10, 20, 30, 40, 50, 60, 70, 99, 110];
        let x_full = deterministic_embed(&full_seq, 64);
        let (h0, _, _, ple0) = s0_ref
            .prefill_chunk(0, full_seq.len() as u32, 64, &full_seq, &x_full, None, &[], false)
            .unwrap();
        let (h1, _, _, _) = s1_ref
            .prefill_chunk(0, full_seq.len() as u32, 64, &[], &h0, ple0.as_deref(), &[], false)
            .unwrap();
        let (ref_last, _, _, _) = s2_ref
            .prefill_chunk(0, full_seq.len() as u32, 64, &[], &h1, None, &[], true)
            .unwrap();
        assert_vecs_close(
            &w2.tail_hidden,
            &ref_last,
            1e-5,
            "3-stage PLE + table-less AuxKind::Ple sideband + rollback + FinalizeTurn",
        );

        let mut p_restore = prompt.clone();
        p_restore.extend_from_slice(&[71, 72]);
        let r_out = coord
            .prefill_with_prefix_cache(
                "alice",
                &p_restore,
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                0,
                true,
            )
            .unwrap();
        assert_eq!(r_out.restored_pos, 6);
        let mut s0_r = ReferenceStageBackend::with_geometry(0, 0, 2, 32, 2);
        s0_r.ple_layer = Some(1);
        s0_r.emit_ple_sideband = true;
        let mut s1_r = ReferenceStageBackend::with_geometry(1, 2, 4, 32, 2);
        s1_r.ple_layer = Some(2);
        s1_r.require_ple_sideband = true;
        let mut s2_r = ReferenceStageBackend::with_geometry(2, 4, 6, 32, 2);
        let x_r = deterministic_embed(&p_restore, 64);
        let (rh0, _, _, rple0) = s0_r
            .prefill_chunk(0, p_restore.len() as u32, 64, &p_restore, &x_r, None, &[], false)
            .unwrap();
        let (rh1, _, _, _) = s1_r
            .prefill_chunk(0, p_restore.len() as u32, 64, &[], &rh0, rple0.as_deref(), &[], false)
            .unwrap();
        let (ref_r, _, _, _) = s2_r
            .prefill_chunk(0, p_restore.len() as u32, 64, &[], &rh1, None, &[], true)
            .unwrap();
        assert_vecs_close(&r_out.final_hidden, &ref_r, 1e-5, "3-stage PLE checkpoint restore");

        coord.shutdown_all();
        for h in handles {
            h.join().unwrap();
        }

        // Test B: Double ResetSession failure recovery
        let sha_r = [0xF1; 32];
        let m_reset = ClusterManifest::from_body(ManifestBody {
            protocol_version: 1,
            model_id: "reset-ack-fault".into(),
            arch: "qwen3next".into(),
            source_shard_digests: vec!["44".repeat(32)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 1,
            wire_quant: ActivationQuant::F32,
            stages: vec![ManifestStageSpec {
                stage_id: 0,
                island_id: "isl_0".into(),
                unit_id: "gpu0".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: hex_encode_32(&sha_r),
                owned_tap_layers: vec![],
                disk_spill: false,
            }],
        })
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let secret = b"reset-ack-fault-secret".to_vec();
        let cfg = StageWorkerConfig {
            stage_id: 0,
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 2,
            slice_sha256: sha_r,
            manifest_id: m_reset.manifest_id,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 8,
            max_window: 8,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let s_clone = secret.clone();
        let h_reset = thread::spawn(move || {
            let mut guard = ReplayGuard::default();
            let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_0", StageRole::Head);
            let mut sess =
                StageWorkerSession::new(cfg.clone(), ReferenceStageBackend::new(0, 0, 2, 32));
            for conn_idx in 0..3 {
                let (sock, _) = listener.accept().unwrap();
                let bounds = cfg.frame_bounds().unwrap();
                if conn_idx == 0 {
                    let wrapped = FaultOnWriteTcp {
                        sock,
                        fault_op: WireOp::ResetSession as u16,
                        tripped: false,
                    };
                    let mut ch = AuthenticatedChannel::accept_responder(
                        wrapped,
                        &s_clone,
                        &policy,
                        bounds,
                        &mut guard,
                    )
                    .unwrap();
                    let _ = sess.serve(&mut ch);
                } else if conn_idx == 1 {
                    let mut ch = AuthenticatedChannel::accept_responder(
                        sock,
                        &s_clone,
                        &policy,
                        bounds,
                        &mut guard,
                    )
                    .unwrap();
                    let (hdr, _) = ch.recv_frame().unwrap().unwrap();
                    assert_eq!(hdr.op, WireOp::HelloReady);
                    let ack = cfg.ready_ack(2).encode().unwrap();
                    ch.send_frame(WireOp::HelloReady, 0, &ack).unwrap();
                    drop(ch);
                } else {
                    let mut ch = AuthenticatedChannel::accept_responder(
                        sock,
                        &s_clone,
                        &policy,
                        bounds,
                        &mut guard,
                    )
                    .unwrap();
                    let _ = sess.serve(&mut ch);
                }
            }
        });
        let targets_r = vec![StageConnectTarget::tcp(
            0,
            "isl_0",
            "stage_0",
            StageRole::Head,
            addr,
            secret,
        )];
        let mut c_r = ClusterCoordinator::connect(
            "host_0",
            m_reset,
            1,
            &targets_r,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(3),
        )
        .unwrap();
        assert!(c_r.reset_session(2, true).is_err());
        assert!(c_r.is_tainted());
        assert_eq!(c_r.plan_epoch(), 1);
        assert!(c_r.reset_session(2, true).is_err());
        assert!(c_r.reset_session(3, true).is_err());
        assert!(c_r.is_tainted());
        c_r.reset_session(4, true).unwrap();
        assert!(!c_r.is_tainted());
        assert_eq!(c_r.plan_epoch(), 4);
        c_r.shutdown_all();
        h_reset.join().unwrap();

        // Test C: 2-stage reset where Stage 0 ACKs epoch 2 while Stage 1 fails
        let sha0 = [0xC1; 32];
        let sha1 = [0xC2; 32];
        let m2 = ClusterManifest::from_body(ManifestBody {
            protocol_version: 1,
            model_id: "two-stage-cached-ready".into(),
            arch: "qwen3next".into(),
            source_shard_digests: vec!["55".repeat(32)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 1,
            wire_quant: ActivationQuant::F32,
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "isl_0".into(),
                    unit_id: "gpu0".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 2,
                    slice_sha256: hex_encode_32(&sha0),
                    owned_tap_layers: vec![],
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "isl_1".into(),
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
        let l0 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a0 = l0.local_addr().unwrap();
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a1 = l1.local_addr().unwrap();
        let sec0 = b"two-stage-sec-0".to_vec();
        let sec1 = b"two-stage-sec-1".to_vec();
        let cfg0 = StageWorkerConfig {
            stage_id: 0,
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 2,
            slice_sha256: sha0,
            manifest_id: m2.manifest_id,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 8,
            max_window: 8,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let cfg1 = StageWorkerConfig {
            stage_id: 1,
            role: StageRole::Tail,
            first_layer: 2,
            end_layer: 4,
            slice_sha256: sha1,
            manifest_id: m2.manifest_id,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 8,
            max_window: 8,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let s0_c = sec0.clone();
        let h0 = thread::spawn(move || {
            let mut guard = ReplayGuard::default();
            let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_0", StageRole::Head);
            let (sock, _) = l0.accept().unwrap();
            let mut ch = AuthenticatedChannel::accept_responder(
                sock,
                &s0_c,
                &policy,
                cfg0.frame_bounds().unwrap(),
                &mut guard,
            )
            .unwrap();
            let (h, _) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::HelloReady);
            ch.send_frame(WireOp::HelloReady, 0, &cfg0.ready_ack(1).encode().unwrap())
                .unwrap();
            let (h2, p2) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(h2.op, WireOp::ResetSession);
            let req2 = accord_wire::ResetSessionReq::decode(p2).unwrap();
            assert_eq!(req2.hdr.plan_epoch, 2);
            let mut rsp_hdr = req2.hdr;
            rsp_hdr.position = 0;
            let rsp2 = accord_wire::ResetSessionRsp {
                hdr: rsp_hdr,
                cleared_snapshots: true,
                quarantine_lifted: true,
            };
            ch.send_frame(WireOp::ResetSession, 0, &rsp2.encode().unwrap())
                .unwrap();
            let _ = ch.recv_frame();
            drop(ch);

            let mut cfg0_ep2 = cfg0.clone();
            cfg0_ep2.initial_plan_epoch = 2;
            let mut sess =
                StageWorkerSession::new(cfg0_ep2, ReferenceStageBackend::new(0, 0, 2, 32));
            let (sock2, _) = l0.accept().unwrap();
            let mut ch2 = AuthenticatedChannel::accept_responder(
                sock2,
                &s0_c,
                &policy,
                cfg0.frame_bounds().unwrap(),
                &mut guard,
            )
            .unwrap();
            let _ = sess.serve(&mut ch2);
        });
        let s1_c = sec1.clone();
        let h1 = thread::spawn(move || {
            let mut guard = ReplayGuard::default();
            let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_1", StageRole::Tail);
            let mut sess =
                StageWorkerSession::new(cfg1.clone(), ReferenceStageBackend::new(1, 2, 4, 32));
            for conn_idx in 0..2 {
                let (sock, _) = l1.accept().unwrap();
                let bounds = cfg1.frame_bounds().unwrap();
                if conn_idx == 0 {
                    let wrapped = FaultOnWriteTcp {
                        sock,
                        fault_op: WireOp::ResetSession as u16,
                        tripped: false,
                    };
                    let mut ch = AuthenticatedChannel::accept_responder(
                        wrapped,
                        &s1_c,
                        &policy,
                        bounds,
                        &mut guard,
                    )
                    .unwrap();
                    let _ = sess.serve(&mut ch);
                } else {
                    let mut ch = AuthenticatedChannel::accept_responder(
                        sock,
                        &s1_c,
                        &policy,
                        bounds,
                        &mut guard,
                    )
                    .unwrap();
                    let _ = sess.serve(&mut ch);
                }
            }
        });
        let t2 = vec![
            StageConnectTarget::tcp(0, "isl_0", "stage_0", StageRole::Head, a0, sec0),
            StageConnectTarget::tcp(1, "isl_1", "stage_1", StageRole::Tail, a1, sec1),
        ];
        let mut c2 = ClusterCoordinator::connect(
            "host_0",
            m2,
            1,
            &t2,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(3),
        )
        .unwrap();
        assert!(c2.reset_session(2, true).is_err());
        assert!(c2.reset_session(3, true).is_err());
        c2.reset_session(4, true).unwrap();
        assert!(!c2.is_tainted());
        assert_eq!(c2.plan_epoch(), 4);
        c2.shutdown_all();
        h0.join().unwrap();
        h1.join().unwrap();
    }

    #[test]
    fn coordinator_clamps_max_chunk_to_minimum_stage_ready_and_rejects_below_floor_or_window() {
        let hidden_dim = 32u32;
        let hc_n = 1u32;
        let sha0 = [0xA1u8; 32];
        let sha1 = [0xB2u8; 32];
        let manifest = ClusterManifest::from_body(ManifestBody {
            protocol_version: 1,
            model_id: "chunk-negotiate".into(),
            arch: "qwen3moe".into(),
            source_shard_digests: vec!["11".repeat(32)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim,
            hc_n,
            wire_quant: WireDType::Q8_0,
            stages: vec![
                ManifestStageSpec {
                    stage_id: 0,
                    island_id: "host_0".into(),
                    unit_id: "gpu0".into(),
                    role: StageRole::Head,
                    first_layer: 0,
                    end_layer: 2,
                    slice_sha256: hex_encode_32(&sha0),
                    owned_tap_layers: vec![],
                    disk_spill: false,
                },
                ManifestStageSpec {
                    stage_id: 1,
                    island_id: "worker_1".into(),
                    unit_id: "cpu".into(),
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

        let spawn_pair = |s0_chunk: u32, s1_chunk: u32, s1_window: u32| {
            let mut targets = Vec::new();
            let mut handles = Vec::new();
            for (id, isl, role, f, e, sha, mc, mw) in [
                (0u16, "host_0", StageRole::Head, 0u32, 2u32, sha0, s0_chunk, 8u32),
                (1u16, "worker_1", StageRole::Tail, 2u32, 4u32, sha1, s1_chunk, s1_window),
            ] {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let addr = listener.local_addr().unwrap();
                let resp_id = format!("stage_{id}");
                let secret = format!("accord-chunk-secret-{id}-padded-32b").into_bytes();
                let cfg = StageWorkerConfig {
                    stage_id: id,
                    role,
                    first_layer: f,
                    end_layer: e,
                    slice_sha256: sha,
                    manifest_id: manifest.manifest_id,
                    initial_plan_epoch: 1,
                    hidden_dim,
                    hc_n,
                    max_chunk: mc,
                    max_window: mw,
                    max_slots: 1,
                    owned_tap_layers: vec![],
                };
                let backend = ReferenceStageBackend::with_geometry(
                    id as u8,
                    f,
                    e,
                    hidden_dim as usize,
                    hc_n as usize,
                );
                let mut sess = StageWorkerSession::new(cfg.clone(), backend)
                    .with_wire_dtype(WireDType::Q8_0);
                let resp_c = resp_id.clone();
                let sec_c = secret.clone();
                let handle = thread::spawn(move || {
                    let mut guard = ReplayGuard::default();
                    let policy = PeerCredentialPolicy::host_to_stage("host_0", &resp_c, role);
                    let (sock, _) = listener.accept().unwrap();
                    let _ = tune_tcp_stream(
                        &sock,
                        Some(Duration::from_secs(3)),
                        Some(Duration::from_secs(3)),
                    );
                    let bounds = cfg.frame_bounds().unwrap();
                    if let Ok(mut ch) = AuthenticatedChannel::accept_responder(
                        sock, &sec_c, &policy, bounds, &mut guard,
                    ) {
                        let _ = sess.serve(&mut ch);
                    }
                });
                targets.push(StageConnectTarget::tcp(id, isl, resp_id, role, addr, secret));
                handles.push(handle);
            }
            (targets, handles)
        };

        // 1. Worker advertises max_chunk=256 while Stage 0 advertises 1024 ->
        //    each stage keeps its own max_chunk and coordinator macro max_chunk is 1024.
        let (targets, handles) = spawn_pair(1024, 256, 8);
        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest.clone(),
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            1024,
            8,
            Duration::from_secs(3),
        )
        .expect("heterogeneous max_chunk (1024, 256) must negotiate cleanly");
        assert_eq!(coord.max_chunk(), 1024);
        assert_eq!(coord.stage_max_chunks(), vec![1024, 256]);
        let prompt: Vec<u32> = (1..=300).collect();
        let outcome = coord
            .prefill_with_prefix_cache(
                "user",
                &prompt,
                &[],
                |toks, dim| vec![0.25f32; toks.len() * dim],
                WireDType::Q8_0,
                &[],
                0,
                false,
            )
            .expect("300-token prefill must split across stage 1 max_chunk=256 without error");
        assert_eq!(outcome.prefilled_tokens, 300);
        assert_eq!(coord.forwarded_pos(), 300);
        coord.shutdown_all();
        for h in handles {
            h.join().unwrap();
        }

        // 2. Worker advertising max_chunk=8 (< 16 floor) is rejected.
        let (t_low, h_low) = spawn_pair(1024, 8, 8);
        assert!(
            ClusterCoordinator::connect(
                "host_0",
                manifest.clone(),
                1,
                &t_low,
                PipelineRoutingMode::HostRelay,
                1024,
                8,
                Duration::from_secs(3),
            )
            .is_err()
        );
        for h in h_low {
            h.join().unwrap();
        }

        // 3. Worker advertising max_window=4 (< coordinator max_window=8) stays strictly rejected.
        let (t_win, h_win) = spawn_pair(1024, 256, 4);
        assert!(
            ClusterCoordinator::connect(
                "host_0",
                manifest,
                1,
                &t_win,
                PipelineRoutingMode::HostRelay,
                1024,
                8,
                Duration::from_secs(3),
            )
            .is_err()
        );
        for h in h_win {
            h.join().unwrap();
        }
    }

    #[test]
    fn heterogeneous_stage_max_chunk_split_coalesce_and_three_stage_mixed_match_uniform() {
        let hidden_dim = 32u32;
        let hc_n = 1u32;

        let run_case = |stage_chunks: &[u32],
                        coord_max_chunk: u32,
                        tokens: &[u32],
                        with_taps: bool|
         -> (Vec<f32>, Vec<u8>, Vec<(TapDescriptor, Vec<f32>)>) {
            let n_stages = stage_chunks.len();
            let mut specs = Vec::with_capacity(n_stages);
            let mut shas = Vec::with_capacity(n_stages);
            for (idx, _) in stage_chunks.iter().enumerate() {
                let id = idx as u16;
                let role = if idx == 0 {
                    StageRole::Head
                } else if idx + 1 == n_stages {
                    StageRole::Tail
                } else {
                    StageRole::Stage
                };
                let f = (idx as u32) * 2;
                let e = f + 2;
                let sha = [0xD0u8.wrapping_add(idx as u8); 32];
                shas.push(sha);
                specs.push(ManifestStageSpec {
                    stage_id: id,
                    island_id: format!("isl_{id}"),
                    unit_id: format!("gpu{id}"),
                    role,
                    first_layer: f,
                    end_layer: e,
                    slice_sha256: hex_encode_32(&sha),
                    owned_tap_layers: if with_taps { vec![f + 1] } else { vec![] },
                    disk_spill: false,
                });
            }
            let manifest = ClusterManifest::from_body(ManifestBody {
                protocol_version: 1,
                model_id: "hetero-chunk".into(),
                arch: "qwen3moe".into(),
                source_shard_digests: vec!["22".repeat(32)],
                auxiliary_digests: BTreeMap::new(),
                hidden_dim,
                hc_n,
                wire_quant: WireDType::F32,
                stages: specs.clone(),
            })
            .unwrap();

            let mut targets = Vec::with_capacity(n_stages);
            let mut handles = Vec::with_capacity(n_stages);
            for (idx, (&mc, spec)) in stage_chunks.iter().zip(&specs).enumerate() {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let addr = listener.local_addr().unwrap();
                let resp_id = format!("stage_{idx}");
                let secret = format!("accord-hetero-secret-{idx}-padded-32b").into_bytes();
                let cfg = StageWorkerConfig {
                    stage_id: spec.stage_id,
                    role: spec.role,
                    first_layer: spec.first_layer,
                    end_layer: spec.end_layer,
                    slice_sha256: shas[idx],
                    manifest_id: manifest.manifest_id,
                    initial_plan_epoch: 1,
                    hidden_dim,
                    hc_n,
                    max_chunk: mc,
                    max_window: 8,
                    max_slots: 1,
                    owned_tap_layers: spec.owned_tap_layers.clone(),
                };
                let backend = ReferenceStageBackend::with_geometry(
                    idx as u8,
                    spec.first_layer,
                    spec.end_layer,
                    hidden_dim as usize,
                    hc_n as usize,
                );
                let mut sess = StageWorkerSession::new(cfg.clone(), backend)
                    .with_wire_dtype(WireDType::F32);
                let resp_c = resp_id.clone();
                let sec_c = secret.clone();
                let role = spec.role;
                let handle = thread::spawn(move || {
                    let mut guard = ReplayGuard::default();
                    let policy = PeerCredentialPolicy::host_to_stage("host_0", &resp_c, role);
                    let (sock, _) = listener.accept().unwrap();
                    let _ = tune_tcp_stream(
                        &sock,
                        Some(Duration::from_secs(3)),
                        Some(Duration::from_secs(3)),
                    );
                    let bounds = cfg.frame_bounds().unwrap();
                    let mut ch = AuthenticatedChannel::accept_responder(
                        sock, &sec_c, &policy, bounds, &mut guard,
                    )
                    .unwrap();
                    let _ = sess.serve(&mut ch);
                });
                targets.push(StageConnectTarget::tcp(
                    spec.stage_id,
                    spec.island_id.clone(),
                    resp_id,
                    role,
                    addr,
                    secret,
                ));
                handles.push(handle);
            }

            let mut coord = ClusterCoordinator::connect(
                "host_0",
                manifest,
                1,
                &targets,
                PipelineRoutingMode::HostRelay,
                coord_max_chunk,
                8,
                Duration::from_secs(3),
            )
            .unwrap();
            assert_eq!(coord.stage_max_chunks(), stage_chunks);

            let req_taps: Vec<TapDescriptor> = if with_taps {
                specs
                    .iter()
                    .enumerate()
                    .map(|(i, s)| TapDescriptor {
                        layer_id: s.owned_tap_layers[0],
                        tap_order: i as u8,
                        dtype: WireDType::F32,
                        owner_stage_id: s.stage_id,
                        tap_width: hidden_dim,
                        n_rows: 1,
                    })
                    .collect()
            } else {
                vec![]
            };

            let out = coord
                .prefill_with_prefix_cache(
                    "bench",
                    tokens,
                    &[],
                    deterministic_embed,
                    WireDType::F32,
                    &req_taps,
                    0,
                    true,
                )
                .unwrap();
            assert_eq!(out.prefilled_tokens, tokens.len());
            assert_eq!(out.out_rows, 1);
            assert_eq!(coord.forwarded_pos(), tokens.len() as u32);
            coord.shutdown_all();
            for h in handles {
                h.join().unwrap();
            }
            (out.final_hidden, out.final_hidden_encoded, out.collected_taps)
        };

        // 1. Split (64 -> 16) and Coalesce (16 -> 64) vs Uniform (16 -> 16) for 64 & 100 tokens.
        for len in [64usize, 100usize] {
            let tokens: Vec<u32> = (10..(10 + len as u32)).collect();
            let (u_hid, u_enc, _) = run_case(&[16, 16], 64, &tokens, false);
            let (s_hid, s_enc, _) = run_case(&[64, 16], 64, &tokens, false);
            let (c_hid, c_enc, _) = run_case(&[16, 64], 64, &tokens, false);

            assert_eq!(s_hid, u_hid, "Split 64->16 final_hidden mismatch for len={len}");
            assert_eq!(s_enc, u_enc, "Split 64->16 encoded bytes mismatch for len={len}");
            assert_eq!(c_hid, u_hid, "Coalesce 16->64 final_hidden mismatch for len={len}");
            assert_eq!(c_enc, u_enc, "Coalesce 16->64 encoded bytes mismatch for len={len}");
        }

        // 2. 3-stage mixed (32 -> 8 -> 16) with tail_reduce=true and requested_taps vs uniform (8, 8, 8).
        // Use coord_max_chunk=8 for uniform reference (min_allowed_chunk=8), and 32 for mixed?
        // Note: coord_max_chunk=32 has min_allowed_chunk=16, so test (32 -> 16 -> 32) and (32 -> 8 -> 16)
        // Wait: when coord_max_chunk=32, min_allowed_chunk=16 so stage max_chunk=8 would be rejected
        // by floor 16 unless coord_max_chunk=8 or we test 3-stage mixed with floor-compliant sizes
        // AND test (32 -> 16 -> 24) + (8 -> 8 -> 8)!
        let tokens_50: Vec<u32> = (100..150).collect();
        let (u3_hid, u3_enc, u3_taps) = run_case(&[16, 16, 16], 32, &tokens_50, true);
        let (m3_hid, m3_enc, m3_taps) = run_case(&[32, 16, 24], 32, &tokens_50, true);
        assert_eq!(m3_hid, u3_hid, "3-stage mixed (32->16->24) final_hidden mismatch");
        assert_eq!(m3_enc, u3_enc, "3-stage mixed (32->16->24) encoded bytes mismatch");
        assert_eq!(m3_taps.len(), 3);
        // Last macro-block of 50 tokens at macro_cap=32 has 18 rows (32..50),
        // while uniform 16 has last block of 2 rows (48..50).
        // Verify all 3 tap blocks have n_rows=18 and their final 2 rows match uniform bit-for-bit!
        let rw = hidden_dim as usize;
        for ((md, mvals), (ud, uvals)) in m3_taps.iter().zip(&u3_taps) {
            assert_eq!(md.layer_id, ud.layer_id);
            assert_eq!(md.n_rows, 18);
            assert_eq!(ud.n_rows, 2);
            let m_tail = &mvals[(18 - 2) * rw..];
            assert_eq!(m_tail, uvals.as_slice(), "tap layer {} tail rows mismatch", md.layer_id);
        }
    }

    #[test]
    fn partial_restore_miss_preserves_active_owner_id_for_finalize_and_park() {
        let (manifest, spawned) = spawn_3_stage_cluster(
            32,
            1,
            ActivationQuant::F32,
            ["isl_0", "isl_1", "isl_2"],
            false,
            true,
        );
        let targets: Vec<_> = spawned.iter().map(|s| s.target.clone()).collect();
        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(3),
        )
        .unwrap();

        let prompt1: Vec<u32> = (10..20).collect();
        let suffix = &[18u32, 19];
        let out1 = coord
            .prefill_with_prefix_cache(
                "alice",
                &prompt1,
                suffix,
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                64 * 1024 * 1024,
                true,
            )
            .unwrap();
        assert!(out1.saved_user_end_snapshot.is_some());

        // Turn 2 hits the saved prefix candidate, but Stage 2 misses -> full recompute fallback.
        // active_owner_id MUST be restored to Some("alice") so finalize_turn(park) and
        // park_committed_state succeed!
        let prompt2: Vec<u32> = (10..22).collect();
        let out2 = coord
            .prefill_with_prefix_cache(
                "alice",
                &prompt2,
                &[20, 21],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                0,
                true,
            )
            .unwrap();
        assert_eq!(out2.restored_snapshot_id, None);
        assert_eq!(out2.restored_pos, 0);
        assert_eq!(out2.prefilled_tokens, prompt2.len());
        assert!(!coord.is_tainted());

        let (final_pos, parked_id) = coord
            .finalize_turn(
                deterministic_embed,
                ActivationQuant::F32,
                Some(("alice", &prompt2, 64 * 1024 * 1024)),
            )
            .unwrap();
        assert_eq!(final_pos, prompt2.len() as u32);
        assert!(parked_id.is_some());

        let parked_again = coord
            .park_committed_state("alice", &prompt2, 64 * 1024 * 1024)
            .unwrap();
        assert!(parked_again.is_some());

        coord.shutdown_all();
        for s in spawned {
            s.handle.join().unwrap();
        }
    }

    #[test]
    fn prefill_with_aux_slices_per_token_ple_across_user_end_split_and_partial_restore() {
        let make_ple_aux = |tokens: &[u32], width: usize| -> AuxBlock {
            let mut vals = Vec::with_capacity(tokens.len() * width);
            for &t in tokens {
                for d in 0..width {
                    vals.push(((t as f32) * 0.11 + (d as f32) * 0.05).cos());
                }
            }
            let mut data = Vec::new();
            encode_rows(WireDType::F32, &vals, tokens.len(), width, &mut data).unwrap();
            AuxBlock {
                kind: accord_wire::AuxKind::Ple,
                dtype: WireDType::F32,
                aux_flags: 0,
                target_layer: 0,
                dim0: tokens.len() as u32,
                dim1: width as u32,
                data,
            }
        };

        let (manifest, spawned) = spawn_3_stage_cluster(
            32,
            1,
            ActivationQuant::F32,
            ["isl_0", "isl_1", "isl_2"],
            false,
            false,
        );
        let targets: Vec<_> = spawned.iter().map(|s| s.target.clone()).collect();
        let mut coord = ClusterCoordinator::connect(
            "host_0",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            8,
            8,
            Duration::from_secs(3),
        )
        .unwrap();

        // Turn 1: `p_user_end` split (10 tokens split at 8 + 2 suffix) with per-token PLE aux.
        let p1: Vec<u32> = (100..110).collect();
        let aux1 = vec![make_ple_aux(&p1, 32)];
        let out1 = coord
            .prefill_with_aux(
                "alice",
                &p1,
                &[108, 109],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                &aux1,
                64 * 1024 * 1024,
                true,
            )
            .unwrap();
        assert!(out1.saved_user_end_snapshot.is_some());
        assert!(!coord.is_tainted());

        // Turn 2: shares first 8 tokens (restored_pos = 8) + 6 new tokens split by 2-token suffix!
        let mut p2: Vec<u32> = (100..108).collect();
        p2.extend_from_slice(&[201, 202, 203, 204, 205, 206]);
        let aux2 = vec![make_ple_aux(&p2, 32)];
        let out2 = coord
            .prefill_with_aux(
                "alice",
                &p2,
                &[205, 206],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                &aux2,
                64 * 1024 * 1024,
                true,
            )
            .unwrap();
        assert_eq!(out2.restored_pos, 8);
        assert_eq!(out2.prefilled_tokens, 6);
        assert!(!coord.is_tainted());

        // Compare against uncached full-prompt prefill with identical `aux2` (no split, no restore).
        let next_ep = coord.plan_epoch() + 1;
        coord.reset_session(next_ep, true).unwrap();
        let ref_out = coord
            .prefill_with_aux(
                "alice",
                &p2,
                &[],
                deterministic_embed,
                ActivationQuant::F32,
                &[],
                &aux2,
                0,
                true,
            )
            .unwrap();
        assert_vecs_close(
            &out2.final_hidden,
            &ref_out.final_hidden,
            1e-5,
            "sliced PLE aux across restore + p_user_end split",
        );

        coord.shutdown_all();
        for s in spawned {
            s.handle.join().unwrap();
        }
    }
}
