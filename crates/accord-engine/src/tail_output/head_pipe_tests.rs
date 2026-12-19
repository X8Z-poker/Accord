//! Loopback tests for overlapped multi-stage `HeadOutput` prefill with `CAP_NATIVE_DRAFT`.
//!
//! Covers 2-stage and 3-stage `HeadOutput` prefill for both remote-tap (`DFlash2`) and
//! full-hidden (`MTP`) drafters, verifying true `PrefillChunk` overlap, strict FIFO
//! `StageOutputStep` ordering (`c0 -> c1 -> ...`), bounded Stage 0 FIFO depth (`<= n_stages`),
//! strictly monotonic `op_seq` on every stage, bit-exact parity vs sequential prefill,
//! auto-splitting at `>= 1024` tokens, single-chunk sequential fallback, and deadlock-free
//! mid-pipeline error and cancellation aborts.

use super::*;
use crate::coordinator::{PipelineRoutingMode, StageConnectTarget};
use crate::prefill::{OpSeqAllocator, TailOutputFinalStep, run_sequential_head_output_prefill};
use crate::ref_backend::ReferenceStageBackend;
use crate::stage_client::CancellationToken;
use crate::vault_cache::{ClusterManifest, ManifestBody, ManifestStageSpec};
use crate::worker::{SnapshotSaveOutcome, StageBackend, StageWorkerConfig, StageWorkerSession};
use accord_wire::{
    AuthenticatedChannel, CAP_NATIVE_DRAFT, CAP_NO_HIDDEN_OUT, OP_FLAG_NO_HIDDEN_OUT,
    OP_FLAG_PREFILL_FINAL, OP_FLAG_TAIL_REDUCE, PeerCredentialPolicy, ReplayGuard, SHA256_BYTES,
    StageOutputStepReq, StageOutputStepRsp, StageRole, TapDescriptor, WireDType, hex_encode_32,
};
use anyhow::bail;
use std::collections::{BTreeMap, VecDeque};
use std::net::TcpListener;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedStep {
    pos: u32,
    n_tokens: u32,
    op_flags: u8,
    op_seq: u64,
    dtype: WireDType,
    hidden_encoded: Vec<u8>,
    tap_layers: Vec<u32>,
    tap_bytes: Vec<Vec<u8>>,
}

#[derive(Debug, Clone, Default)]
struct StageAudit {
    prefill_chunks: Vec<(u32, u32, bool)>,
    steps: Vec<RecordedStep>,
    fifo_pending: VecDeque<(u32, u32)>,
    max_fifo_depth: usize,
}

#[derive(Default)]
struct OverlapState {
    s1_in_c0: bool,
    s0_in_c1: bool,
    overlap_observed: bool,
}

struct OverlapProbe {
    mu: Mutex<OverlapState>,
    cv: Condvar,
}

impl OverlapProbe {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            mu: Mutex::new(OverlapState::default()),
            cv: Condvar::new(),
        })
    }

    fn on_stage0_prefill(&self, pos: u32) {
        if pos == 0 {
            return;
        }
        let mut st = self.mu.lock().unwrap();
        st.s0_in_c1 = true;
        if st.s1_in_c0 {
            st.overlap_observed = true;
        }
        self.cv.notify_all();
    }

    fn on_stage1_prefill(&self, pos: u32) {
        if pos != 0 {
            return;
        }
        let mut st = self.mu.lock().unwrap();
        st.s1_in_c0 = true;
        let (mut st, _) = self
            .cv
            .wait_timeout_while(st, Duration::from_secs(2), |s| !s.s0_in_c1)
            .unwrap();
        if st.s0_in_c1 {
            st.overlap_observed = true;
        }
    }

    fn observed(&self) -> bool {
        self.mu.lock().unwrap().overlap_observed
    }
}

struct FaultHook {
    fail_on_chunk_idx: Option<usize>,
    cancel_on_chunk_idx: Option<(usize, CancellationToken)>,
}

struct InstrumentedStageBackend {
    stage_id: u16,
    inner: ReferenceStageBackend,
    extra_caps: u64,
    audit: Arc<Mutex<StageAudit>>,
    overlap: Option<Arc<OverlapProbe>>,
    fault: Option<FaultHook>,
    prefill_call_idx: usize,
}

impl InstrumentedStageBackend {
    fn new(
        stage_id: u16,
        first_layer: u32,
        end_layer: u32,
        hidden_dim: usize,
        head_output: bool,
        extra_caps: u64,
        audit: Arc<Mutex<StageAudit>>,
        overlap: Option<Arc<OverlapProbe>>,
        fault: Option<FaultHook>,
    ) -> Self {
        let mut inner = ReferenceStageBackend::new(stage_id as u8, first_layer, end_layer, hidden_dim);
        inner.head_output = head_output;
        Self {
            stage_id,
            inner,
            extra_caps,
            audit,
            overlap,
            fault,
            prefill_call_idx: 0,
        }
    }
}

impl StageBackend for InstrumentedStageBackend {
    fn select_slot(&mut self, slot_id: u16) -> anyhow::Result<()> {
        self.inner.select_slot(slot_id)
    }

    fn prefill_chunk(
        &mut self,
        pos: u32,
        n_tokens: u32,
        row_width: usize,
        token_ids: &[u32],
        x_in: &[f32],
        ple_in: Option<&[f32]>,
        requested_taps: &[TapDescriptor],
        tail_reduce: bool,
    ) -> anyhow::Result<(Vec<f32>, u32, Vec<(TapDescriptor, Vec<f32>)>, Option<Vec<f32>>)> {
        let call_idx = self.prefill_call_idx;
        self.prefill_call_idx += 1;

        if let Some(ref probe) = self.overlap {
            if self.stage_id == 0 {
                probe.on_stage0_prefill(pos);
            } else if self.stage_id == 1 {
                probe.on_stage1_prefill(pos);
            }
        }
        if let Some(ref fault) = self.fault {
            if let Some((target, ref tok)) = fault.cancel_on_chunk_idx
                && call_idx == target
            {
                tok.cancel();
            }
            if fault.fail_on_chunk_idx == Some(call_idx) {
                bail!("injected mid-pipeline error on stage {} chunk {call_idx}", self.stage_id);
            }
        }

        {
            let mut a = self.audit.lock().unwrap();
            a.prefill_chunks.push((pos, n_tokens, tail_reduce));
            if self.stage_id == 0 {
                a.fifo_pending.push_back((pos, n_tokens));
                a.max_fifo_depth = a.max_fifo_depth.max(a.fifo_pending.len());
            }
        }
        self.inner.prefill_chunk(
            pos,
            n_tokens,
            row_width,
            token_ids,
            x_in,
            ple_in,
            requested_taps,
            tail_reduce,
        )
    }

    fn forward_window(
        &mut self,
        pos: u32,
        rollback_tokens: u32,
        n_tokens: u32,
        row_width: usize,
        token_ids: &[u32],
        x_in: &[f32],
        ple_in: Option<&[f32]>,
        requested_taps: &[TapDescriptor],
    ) -> anyhow::Result<(Vec<f32>, Vec<(TapDescriptor, Vec<f32>)>, Option<Vec<f32>>)> {
        self.inner.forward_window(
            pos,
            rollback_tokens,
            n_tokens,
            row_width,
            token_ids,
            x_in,
            ple_in,
            requested_taps,
        )
    }

    fn finalize_turn(
        &mut self,
        target_pos: u32,
        pending_row: Option<(u32, &[f32])>,
        row_width: usize,
    ) -> anyhow::Result<(u32, Option<Vec<f32>>)> {
        self.inner.finalize_turn(target_pos, pending_row, row_width)
    }

    fn save_snapshot(
        &mut self,
        snapshot_id: u64,
        forwarded_pos: u32,
        prefix_hash: [u8; SHA256_BYTES],
        ram_budget_bytes: u64,
    ) -> anyhow::Result<SnapshotSaveOutcome> {
        self.inner
            .save_snapshot(snapshot_id, forwarded_pos, prefix_hash, ram_budget_bytes)
    }

    fn restore_snapshot(
        &mut self,
        snapshot_id: u64,
        expected_prefix_hash: [u8; SHA256_BYTES],
    ) -> anyhow::Result<Option<(u32, [u8; SHA256_BYTES])>> {
        self.inner
            .restore_snapshot(snapshot_id, expected_prefix_hash)
    }

    fn park_snapshot(
        &mut self,
        snapshot_id: u64,
        forwarded_pos: u32,
        prefix_hash: [u8; SHA256_BYTES],
        ram_budget_bytes: u64,
    ) -> anyhow::Result<SnapshotSaveOutcome> {
        self.inner
            .park_snapshot(snapshot_id, forwarded_pos, prefix_hash, ram_budget_bytes)
    }

    fn unpark_snapshot(
        &mut self,
        snapshot_id: u64,
        expected_prefix_hash: [u8; SHA256_BYTES],
    ) -> anyhow::Result<Option<(u32, [u8; SHA256_BYTES])>> {
        self.inner
            .unpark_snapshot(snapshot_id, expected_prefix_hash)
    }

    fn discard_snapshot(&mut self, snapshot_id: u64) -> anyhow::Result<u64> {
        self.inner.discard_snapshot(snapshot_id)
    }

    fn reset_session(&mut self, clear_snapshots: bool) -> anyhow::Result<()> {
        self.inner.reset_session(clear_snapshots)
    }

    fn extra_capabilities(&self, role: StageRole) -> u64 {
        self.inner.extra_capabilities(role) | self.extra_caps
    }

    fn stage_output_step(
        &mut self,
        req: &StageOutputStepReq,
        row_width: usize,
        hidden_dim: usize,
        x_in: &[f32],
    ) -> anyhow::Result<StageOutputStepRsp> {
        {
            let mut a = self.audit.lock().unwrap();
            if self.stage_id == 0
                && (req.hdr.no_hidden_out() || req.hdr.prefill_final())
            {
                let front = a
                    .fifo_pending
                    .pop_front()
                    .expect("Stage 0 FIFO must have matching entry for StageOutputStep");
                assert_eq!(
                    front,
                    (req.hdr.position, req.n_tokens),
                    "StageOutputStep must pop Stage 0 FIFO in strict chunk order"
                );
            }
            a.steps.push(RecordedStep {
                pos: req.hdr.position,
                n_tokens: req.n_tokens,
                op_flags: req.hdr.op_flags,
                op_seq: req.hdr.op_seq,
                dtype: req.hdr.dtype,
                hidden_encoded: req.hidden_encoded.clone(),
                tap_layers: req.remote_taps.iter().map(|t| t.desc.layer_id).collect(),
                tap_bytes: req.remote_taps.iter().map(|t| t.data.clone()).collect(),
            });
        }
        self.inner.stage_output_step(req, row_width, hidden_dim, x_in)
    }
}

struct StageSpecInit {
    first_layer: u32,
    end_layer: u32,
    owned_taps: Vec<u32>,
    fault: Option<FaultHook>,
}

struct ClusterRun {
    coord: ClusterCoordinator,
    handles: Vec<std::thread::JoinHandle<anyhow::Result<()>>>,
    audits: Vec<Arc<Mutex<StageAudit>>>,
}

fn spawn_head_output_cluster(
    model_id: &str,
    hidden_dim: u32,
    max_chunk: u32,
    stage_specs: Vec<StageSpecInit>,
    overlap: Option<Arc<OverlapProbe>>,
) -> ClusterRun {
    let per_stage_chunks = vec![max_chunk; stage_specs.len()];
    spawn_head_output_cluster_hetero(model_id, hidden_dim, max_chunk, &per_stage_chunks, stage_specs, overlap)
}

fn spawn_head_output_cluster_hetero(
    model_id: &str,
    hidden_dim: u32,
    coord_max_chunk: u32,
    stage_max_chunks: &[u32],
    stage_specs: Vec<StageSpecInit>,
    overlap: Option<Arc<OverlapProbe>>,
) -> ClusterRun {
    let mut manifest_stages = Vec::with_capacity(stage_specs.len());
    let mut shas = Vec::with_capacity(stage_specs.len());
    let mut secrets = Vec::with_capacity(stage_specs.len());
    for (idx, sp) in stage_specs.iter().enumerate() {
        let sha = [0xA0u8.wrapping_add(idx as u8); 32];
        let sec = [0x40u8.wrapping_add(idx as u8); 32];
        shas.push(sha);
        secrets.push(sec);
        manifest_stages.push(ManifestStageSpec {
            stage_id: idx as u16,
            island_id: if idx == 0 {
                "host".into()
            } else {
                format!("remote_{idx}")
            },
            unit_id: format!("dev{idx}"),
            role: if idx == 0 {
                StageRole::Head
            } else {
                StageRole::Stage
            },
            first_layer: sp.first_layer,
            end_layer: sp.end_layer,
            slice_sha256: hex_encode_32(&sha),
            owned_tap_layers: sp.owned_taps.clone(),
            disk_spill: false,
        });
    }
    let manifest = ClusterManifest::from_body(ManifestBody {
        protocol_version: accord_wire::ACRD_VERSION,
        model_id: model_id.into(),
        arch: "qwen35moe".into(),
        hidden_dim,
        hc_n: 1,
        wire_quant: WireDType::Q8_0,
        source_shard_digests: vec![hex_encode_32(&[0x77u8; 32])],
        auxiliary_digests: BTreeMap::new(),
        stages: manifest_stages,
    })
    .unwrap();
    let mid = manifest.manifest_id;

    let mut targets = Vec::with_capacity(stage_specs.len());
    let mut handles = Vec::with_capacity(stage_specs.len());
    let mut audits = Vec::with_capacity(stage_specs.len());

    for (idx, sp) in stage_specs.into_iter().enumerate() {
        let role = if idx == 0 {
            StageRole::Head
        } else {
            StageRole::Stage
        };
        let peer_id = format!("peer.stage_{idx}");
        let island_id = if idx == 0 {
            "host".to_string()
        } else {
            format!("remote_{idx}")
        };
        let audit = Arc::new(Mutex::new(StageAudit::default()));
        audits.push(Arc::clone(&audit));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let sha = shas[idx];
        let sec = secrets[idx];
        let peer_id_srv = peer_id.clone();
        let overlap_cl = overlap.clone();

        let stage_mc = stage_max_chunks[idx];
        let handle = std::thread::spawn(move || -> anyhow::Result<()> {
            let (sock, _) = listener.accept()?;
            let cfg = StageWorkerConfig {
                stage_id: idx as u16,
                role,
                first_layer: sp.first_layer,
                end_layer: sp.end_layer,
                slice_sha256: sha,
                manifest_id: mid,
                initial_plan_epoch: 1,
                hidden_dim,
                hc_n: 1,
                max_chunk: stage_mc,
                max_window: 8,
                max_slots: 1,
                owned_tap_layers: sp.owned_taps,
            };
            let bounds = cfg.frame_bounds()?;
            let policy = PeerCredentialPolicy::host_to_stage("host_0", &peer_id_srv, role);
            let mut replay = ReplayGuard::new(64);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock,
                &sec,
                &policy,
                bounds,
                &mut replay,
            )?;
            let extra_caps = if idx == 0 {
                CAP_NATIVE_DRAFT
            } else {
                CAP_NO_HIDDEN_OUT
            };
            let backend = InstrumentedStageBackend::new(
                idx as u16,
                sp.first_layer,
                sp.end_layer,
                hidden_dim as usize,
                idx == 0,
                extra_caps,
                audit,
                overlap_cl,
                sp.fault,
            );
            let mut sess = StageWorkerSession::new(cfg, backend).with_wire_dtype(WireDType::Q8_0);
            sess.serve(&mut ch)
        });
        handles.push(handle);
        targets.push(StageConnectTarget::tcp(
            idx as u16,
            island_id,
            peer_id,
            role,
            addr,
            sec.to_vec(),
        ));
    }

    let coord = ClusterCoordinator::connect(
        "host_0",
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        coord_max_chunk,
        8,
        Duration::from_secs(10),
    )
    .unwrap();

    ClusterRun {
        coord,
        handles,
        audits,
    }
}

fn assert_step_op_seqs_strictly_monotonic(steps: &[RecordedStep]) {
    for win in steps.windows(2) {
        assert!(
            win[0].op_seq < win[1].op_seq,
            "StageOutputStep op_seq must be strictly monotonic: {} !< {}",
            win[0].op_seq,
            win[1].op_seq
        );
    }
}

fn run_parity_pair(
    model_id: &str,
    stage_layers_taps: &[(u32, u32, Vec<u32>)],
    taps: &[TapDescriptor],
    prompt: &[u32],
    max_chunk: u32,
) -> (StageAudit, StageAudit, StageOutputStepRsp, StageOutputStepRsp) {
    let n_stages = stage_layers_taps.len();
    let params = LeaderSampleParams::default();

    // 1. Overlapped pipeline via ClusterCoordinator::prefill_tail_output.
    let probe = OverlapProbe::new();
    let specs_pipe: Vec<StageSpecInit> = stage_layers_taps
        .iter()
        .map(|(f, e, t)| StageSpecInit {
            first_layer: *f,
            end_layer: *e,
            owned_taps: t.clone(),
            fault: None,
        })
        .collect();
    let mut pipe = spawn_head_output_cluster(model_id, 64, max_chunk, specs_pipe, Some(Arc::clone(&probe)));
    assert_eq!(pipe.coord.output_topology(), OutputTopology::HeadOutput);
    assert!(pipe.coord.tail_supports_native_draft());
    let pipe_pf = pipe
        .coord
        .prefill_tail_output(prompt, WireDType::Q8_0, taps, &params, 3, &[])
        .unwrap();
    let pipe_dec = pipe
        .coord
        .step_tail_output(&pipe_pf.next_window_tokens, WireDType::Q8_0, taps, &params, 3, &[])
        .unwrap();
    pipe.coord.shutdown_all();
    for h in pipe.handles {
        h.join().unwrap().unwrap();
    }
    assert!(
        probe.observed(),
        "expected true PrefillChunk overlap between Stage 0 and Stage 1 for {model_id}"
    );
    let pipe_s0 = pipe.audits[0].lock().unwrap().clone();
    assert!(
        pipe_s0.max_fifo_depth >= 2 && pipe_s0.max_fifo_depth <= n_stages,
        "Stage 0 FIFO depth {} must be in 2..={n_stages}",
        pipe_s0.max_fifo_depth
    );
    assert!(pipe_s0.fifo_pending.is_empty(), "Stage 0 FIFO must be empty after prefill");
    assert_step_op_seqs_strictly_monotonic(&pipe_s0.steps);

    // 2. Sequential baseline using identical chunk schedule.
    let specs_seq: Vec<StageSpecInit> = stage_layers_taps
        .iter()
        .map(|(f, e, t)| StageSpecInit {
            first_layer: *f,
            end_layer: *e,
            owned_taps: t.clone(),
            fault: None,
        })
        .collect();
    let mut seq = spawn_head_output_cluster(model_id, 64, max_chunk, specs_seq, None);
    let chunk_sizes: Vec<usize> = pipe_s0
        .prefill_chunks
        .iter()
        .map(|&(_, n, _)| n as usize)
        .collect();
    assert!(chunk_sizes.len() >= 3, "expected >= 3 chunks, got {chunk_sizes:?}");
    let chunks = crate::prefill::slice_tokens_by_sizes(prompt, &chunk_sizes);
    seq.coord.req_id = 1;
    let mut op_seq = 0u64;
    let mut alloc = OpSeqAllocator::new(1, seq.coord.req_id, &mut op_seq, 0, vec![max_chunk as usize; n_stages]);
    let (seq_res, mutated) = run_sequential_head_output_prefill(
        &mut seq.coord.stages,
        &mut alloc,
        &seq.coord.cancel_token,
        prompt,
        &chunks,
        0,
        64,
        64,
        8,
        WireDType::Q8_0,
        taps,
        &[],
        false,
        Some(TailOutputFinalStep {
            params: &params,
            max_draft_tokens: 3,
        }),
    );
    assert!(mutated);
    let seq_pf = seq_res.unwrap().final_rsp.unwrap();
    seq.coord.op_seq = op_seq;
    seq.coord.slot_mut().forwarded_pos = seq_pf.hdr.position;
    seq.coord.slot_mut().committed_tokens.extend_from_slice(prompt);
    let seq_dec = seq
        .coord
        .step_tail_output(&seq_pf.next_window_tokens, WireDType::Q8_0, taps, &params, 3, &[])
        .unwrap();
    seq.coord.shutdown_all();
    for h in seq.handles {
        h.join().unwrap().unwrap();
    }
    let seq_s0 = seq.audits[0].lock().unwrap().clone();
    assert_eq!(seq_s0.max_fifo_depth, 1);

    // Bit-exact response parity (prefill + post-prefill decode).
    assert_eq!(pipe_pf.hdr.position, seq_pf.hdr.position);
    assert_eq!(pipe_pf.emitted, seq_pf.emitted);
    assert_eq!(pipe_pf.next_window_tokens, seq_pf.next_window_tokens);
    assert_eq!(pipe_dec.hdr.position, seq_dec.hdr.position);
    assert_eq!(pipe_dec.emitted, seq_dec.emitted);
    assert_eq!(pipe_dec.next_window_tokens, seq_dec.next_window_tokens);

    // Bit-exact per-chunk StageOutputStep payload parity (hidden + remote_taps + order).
    assert_eq!(pipe_s0.steps.len(), seq_s0.steps.len());
    for (p, s) in pipe_s0.steps.iter().zip(seq_s0.steps.iter()) {
        assert_eq!(p.pos, s.pos);
        assert_eq!(p.n_tokens, s.n_tokens);
        assert_eq!(p.op_flags, s.op_flags);
        assert_eq!(p.dtype, s.dtype);
        assert_eq!(p.hidden_encoded, s.hidden_encoded);
        assert_eq!(p.tap_layers, s.tap_layers);
        assert_eq!(p.tap_bytes, s.tap_bytes);
    }

    (pipe_s0, seq_s0, pipe_pf, pipe_dec)
}

#[test]
fn two_stage_head_output_native_draft_dflash2_overlap_and_seq_parity() {
    let prompt: Vec<u32> = (1..=28).collect(); // max_chunk=8 -> [8, 8, 8, 4] (4 chunks)
    let taps = vec![TapDescriptor {
        layer_id: 6,
        tap_order: 0,
        dtype: WireDType::Q8_0,
        owner_stage_id: 1,
        tap_width: 64,
        n_rows: 1,
    }];
    let (pipe_s0, _, _, _) = run_parity_pair(
        "head-pipe-2s-dflash2",
        &[(0, 4, vec![]), (4, 8, vec![6])],
        &taps,
        &prompt,
        8,
    );
    // 4 prefill StageOutputStep calls (c0..c2 NO_HIDDEN_OUT without hidden, c3 PREFILL_FINAL|TAIL_REDUCE) + 1 decode.
    assert_eq!(pipe_s0.steps.len(), 5);
    let expected_chunks = [(0, 8), (8, 8), (16, 8), (24, 4)];
    for (i, &(pos, nt)) in expected_chunks.iter().enumerate() {
        assert_eq!((pipe_s0.steps[i].pos, pipe_s0.steps[i].n_tokens), (pos, nt));
        assert_eq!(pipe_s0.steps[i].tap_layers, vec![6]);
        if i < 3 {
            assert_eq!(pipe_s0.steps[i].op_flags, OP_FLAG_NO_HIDDEN_OUT);
            assert_eq!(pipe_s0.steps[i].dtype, WireDType::None);
            assert!(pipe_s0.steps[i].hidden_encoded.is_empty());
        } else {
            assert_eq!(pipe_s0.steps[i].op_flags, OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE);
            assert_eq!(pipe_s0.steps[i].dtype, WireDType::Q8_0);
            assert!(!pipe_s0.steps[i].hidden_encoded.is_empty());
        }
    }
}

#[test]
fn two_stage_head_output_native_draft_mtp_overlap_and_seq_parity() {
    let prompt: Vec<u32> = (1..=28).collect(); // max_chunk=8 -> [8, 8, 8, 4] (4 chunks)
    let (pipe_s0, _, _, _) = run_parity_pair(
        "head-pipe-2s-mtp",
        &[(0, 4, vec![]), (4, 8, vec![])],
        &[],
        &prompt,
        8,
    );
    assert_eq!(pipe_s0.steps.len(), 5);
    let expected_chunks = [(0, 8), (8, 8), (16, 8), (24, 4)];
    for (i, &(pos, nt)) in expected_chunks.iter().enumerate() {
        assert_eq!((pipe_s0.steps[i].pos, pipe_s0.steps[i].n_tokens), (pos, nt));
        assert!(pipe_s0.steps[i].tap_layers.is_empty());
        assert_eq!(pipe_s0.steps[i].dtype, WireDType::Q8_0);
        assert!(!pipe_s0.steps[i].hidden_encoded.is_empty());
        if i < 3 {
            assert_eq!(pipe_s0.steps[i].op_flags, OP_FLAG_NO_HIDDEN_OUT);
        } else {
            assert_eq!(pipe_s0.steps[i].op_flags, OP_FLAG_PREFILL_FINAL);
        }
    }
}

#[test]
fn three_stage_head_output_native_draft_dflash2_and_mtp_overlap_and_parity() {
    let prompt: Vec<u32> = (10..=37).collect(); // 28 tokens, max_chunk=8 -> 4 chunks

    // 3-stage DFlash2 with remote taps across Stage 1 (layer 5) and Stage 2 (layer 11),
    // passed unsorted in `requested_taps` to verify sorted `(tap_order, layer_id)` accumulation.
    let taps = vec![
        TapDescriptor {
            layer_id: 11,
            tap_order: 1,
            dtype: WireDType::Q8_0,
            owner_stage_id: 2,
            tap_width: 64,
            n_rows: 1,
        },
        TapDescriptor {
            layer_id: 5,
            tap_order: 0,
            dtype: WireDType::Q8_0,
            owner_stage_id: 1,
            tap_width: 64,
            n_rows: 1,
        },
    ];
    let (dflash_s0, _, _, _) = run_parity_pair(
        "head-pipe-3s-dflash2",
        &[(0, 4, vec![]), (4, 8, vec![5]), (8, 12, vec![11])],
        &taps,
        &prompt,
        8,
    );
    for s in &dflash_s0.steps {
        assert_eq!(s.tap_layers, vec![5, 11]);
    }

    // 3-stage MTP (full hidden_N, no remote taps).
    let (mtp_s0, _, _, _) = run_parity_pair(
        "head-pipe-3s-mtp",
        &[(0, 4, vec![]), (4, 8, vec![]), (8, 12, vec![])],
        &[],
        &prompt,
        8,
    );
    assert_eq!(mtp_s0.steps.len(), 5);
    assert_eq!(mtp_s0.steps[3].op_flags, OP_FLAG_PREFILL_FINAL);
}

#[test]
fn head_output_native_draft_autosplits_1024_tokens_and_single_chunk_stays_sequential() {
    // Part A: 1024 tokens with max_chunk=2048 MUST auto-split into >= 3 chunks and overlap!
    let prompt_1024: Vec<u32> = (0..1024u32).map(|i| 1 + (i % 97)).collect();
    let taps = vec![TapDescriptor {
        layer_id: 6,
        tap_order: 0,
        dtype: WireDType::Q8_0,
        owner_stage_id: 1,
        tap_width: 64,
        n_rows: 1,
    }];
    let probe = OverlapProbe::new();
    let mut cluster = spawn_head_output_cluster(
        "head-pipe-autosplit-1024",
        64,
        2048,
        vec![
            StageSpecInit { first_layer: 0, end_layer: 4, owned_taps: vec![], fault: None },
            StageSpecInit { first_layer: 4, end_layer: 8, owned_taps: vec![6], fault: None },
        ],
        Some(Arc::clone(&probe)),
    );
    let params = LeaderSampleParams::default();
    let pf = cluster
        .coord
        .prefill_tail_output(&prompt_1024, WireDType::Q8_0, &taps, &params, 3, &[])
        .unwrap();
    assert_eq!(pf.hdr.position, 1024);
    cluster.coord.shutdown_all();
    for h in cluster.handles {
        h.join().unwrap().unwrap();
    }
    assert!(probe.observed(), "1024-token HeadOutput+CAP_NATIVE_DRAFT prompt must overlap");
    let s0 = cluster.audits[0].lock().unwrap().clone();
    assert_eq!(s0.prefill_chunks.len(), 3, "expected [342, 342, 340] macro-chunks");
    assert_eq!(
        s0.prefill_chunks.iter().map(|c| c.1).collect::<Vec<_>>(),
        vec![342, 342, 340]
    );
    assert!(s0.max_fifo_depth <= 2);
    assert!(s0.fifo_pending.is_empty());

    // Part B: single-chunk prompt (6 tokens, max_chunk=8) stays on clean sequential path.
    for with_taps in [true, false] {
        let owned = if with_taps { vec![6] } else { vec![] };
        let req_taps: &[TapDescriptor] = if with_taps { &taps } else { &[] };
        let mut single = spawn_head_output_cluster(
            "head-pipe-single-chunk",
            64,
            8,
            vec![
                StageSpecInit { first_layer: 0, end_layer: 4, owned_taps: vec![], fault: None },
                StageSpecInit { first_layer: 4, end_layer: 8, owned_taps: owned, fault: None },
            ],
            None,
        );
        let pf1 = single
            .coord
            .prefill_tail_output(&[1, 2, 3, 4, 5, 6], WireDType::Q8_0, req_taps, &params, 3, &[])
            .unwrap();
        assert_eq!(pf1.hdr.position, 6);
        single.coord.shutdown_all();
        for h in single.handles {
            h.join().unwrap().unwrap();
        }
        let a0 = single.audits[0].lock().unwrap().clone();
        assert_eq!(a0.prefill_chunks.len(), 1);
        assert_eq!(a0.steps.len(), 1);
        assert_eq!(a0.max_fifo_depth, 1);
        assert!(a0.fifo_pending.is_empty());
    }
}

#[test]
fn head_output_native_draft_pipeline_mid_error_and_cancel_abort_without_deadlock() {
    let prompt: Vec<u32> = (1..=32).collect(); // max_chunk=8 -> 4 chunks
    let params = LeaderSampleParams::default();
    let taps = vec![
        TapDescriptor {
            layer_id: 5,
            tap_order: 0,
            dtype: WireDType::Q8_0,
            owner_stage_id: 1,
            tap_width: 64,
            n_rows: 1,
        },
        TapDescriptor {
            layer_id: 11,
            tap_order: 1,
            dtype: WireDType::Q8_0,
            owner_stage_id: 2,
            tap_width: 64,
            n_rows: 1,
        },
    ];

    // Case 1 & 2: 3-stage DFlash2 error injected on Stage 1 (middle) and Stage 2 (last) at chunk 1.
    for fail_stage in [1usize, 2usize] {
        let mut c = spawn_head_output_cluster(
            "head-pipe-mid-error",
            64,
            8,
            vec![
                StageSpecInit { first_layer: 0, end_layer: 4, owned_taps: vec![], fault: None },
                StageSpecInit {
                    first_layer: 4,
                    end_layer: 8,
                    owned_taps: vec![5],
                    fault: (fail_stage == 1).then_some(FaultHook {
                        fail_on_chunk_idx: Some(1),
                        cancel_on_chunk_idx: None,
                    }),
                },
                StageSpecInit {
                    first_layer: 8,
                    end_layer: 12,
                    owned_taps: vec![11],
                    fault: (fail_stage == 2).then_some(FaultHook {
                        fail_on_chunk_idx: Some(1),
                        cancel_on_chunk_idx: None,
                    }),
                },
            ],
            None,
        );
        let t0 = Instant::now();
        let err = c
            .coord
            .prefill_tail_output(&prompt, WireDType::Q8_0, &taps, &params, 3, &[])
            .unwrap_err();
        assert!(
            t0.elapsed() < Duration::from_secs(5),
            "mid-pipeline error on stage {fail_stage} must abort promptly without deadlock: {err:#}"
        );
        c.coord.shutdown_all();
        for h in c.handles {
            let _ = h.join().unwrap();
        }
    }

    // Case 3: Cancellation triggered mid-flight inside Stage 1 on chunk 1 (2-stage MTP).
    let cancel_tok = CancellationToken::new();
    let mut c = spawn_head_output_cluster(
        "head-pipe-cancel",
        64,
        8,
        vec![
            StageSpecInit { first_layer: 0, end_layer: 4, owned_taps: vec![], fault: None },
            StageSpecInit {
                first_layer: 4,
                end_layer: 8,
                owned_taps: vec![],
                fault: Some(FaultHook {
                    fail_on_chunk_idx: None,
                    cancel_on_chunk_idx: Some((1, cancel_tok.clone())),
                }),
            },
        ],
        None,
    );
    c.coord.set_cancellation_token(cancel_tok);
    let t0 = Instant::now();
    let err = c
        .coord
        .prefill_tail_output(&prompt, WireDType::Q8_0, &[], &params, 3, &[])
        .unwrap_err();
    let msg = format!("{err:#}");
    assert!(
        msg.contains("cancelled"),
        "expected cancellation error, got: {msg}"
    );
    assert!(
        t0.elapsed() < Duration::from_secs(5),
        "cancellation must abort promptly without deadlock"
    );
    c.coord.shutdown_all();
    for h in c.handles {
        let _ = h.join().unwrap();
    }
}

#[test]
fn head_output_native_draft_heterogeneous_chunks_and_user_end_checkpoint() {
    let params = LeaderSampleParams::default();
    let taps = vec![TapDescriptor {
        layer_id: 6,
        tap_order: 0,
        dtype: WireDType::Q8_0,
        owner_stage_id: 1,
        tap_width: 64,
        n_rows: 1,
    }];

    // Part A: Stage 0 max_chunk=16 < Stage 1 max_chunk=32 -> macro-chunk capped to Stage 0 (16),
    // so every macro-chunk is strictly 1 PrefillChunk on Stage 0!
    let prompt: Vec<u32> = (1..=40).collect(); // -> [16, 16, 8]
    let mut c1 = spawn_head_output_cluster_hetero(
        "head-pipe-hetero-s0-small",
        64,
        32,
        &[16, 32],
        vec![
            StageSpecInit { first_layer: 0, end_layer: 4, owned_taps: vec![], fault: None },
            StageSpecInit { first_layer: 4, end_layer: 8, owned_taps: vec![6], fault: None },
        ],
        None,
    );
    let pf1 = c1
        .coord
        .prefill_tail_output(&prompt, WireDType::Q8_0, &taps, &params, 3, &[])
        .unwrap();
    assert_eq!(pf1.hdr.position, 40);
    c1.coord.shutdown_all();
    for h in c1.handles {
        h.join().unwrap().unwrap();
    }
    let a0 = c1.audits[0].lock().unwrap().clone();
    assert_eq!(a0.prefill_chunks.iter().map(|x| x.1).collect::<Vec<_>>(), vec![16, 16, 8]);
    assert!(a0.fifo_pending.is_empty());

    // Part B: Stage 0 max_chunk=256 > Stage 1 max_chunk=128 -> Stage 1 sub-chunks each macro-chunk,
    // coalescing taps across sub-chunks, AND Phase-1 user-end checkpoint (`final_step = None`,
    // >= LONG_PROMPT_CHECKPOINT_MIN_TOKENS = 512) feeds all Phase-1 chunks including its last chunk
    // via `StageOutputStep(OP_FLAG_NO_HIDDEN_OUT)`.
    let prompt_full: Vec<u32> = (1..=520).collect();
    let suffix = &prompt_full[512..]; // Phase 1 = 512 tokens [256, 256], Phase 2 = 8 tokens [8]
    let mut c2 = spawn_head_output_cluster_hetero(
        "head-pipe-hetero-s1-subchunk",
        64,
        256,
        &[256, 128],
        vec![
            StageSpecInit { first_layer: 0, end_layer: 4, owned_taps: vec![], fault: None },
            StageSpecInit { first_layer: 4, end_layer: 8, owned_taps: vec![6], fault: None },
        ],
        None,
    );
    let pf2 = c2
        .coord
        .prefill_tail_output_with_prefix_cache_inner(
            "owner-a",
            &prompt_full,
            suffix,
            WireDType::Q8_0,
            &taps,
            &params,
            3,
            &[],
            16 * 1024 * 1024,
            true,
        )
        .unwrap();
    assert_eq!(pf2.hdr.position, 520);
    c2.coord.shutdown_all();
    for h in c2.handles {
        h.join().unwrap().unwrap();
    }
    let a0_2 = c2.audits[0].lock().unwrap().clone();
    let a1_2 = c2.audits[1].lock().unwrap().clone();
    assert_eq!(a0_2.steps.len(), 3);
    assert_eq!(a0_2.steps[0].op_flags, OP_FLAG_NO_HIDDEN_OUT);
    assert_eq!(a0_2.steps[1].op_flags, OP_FLAG_NO_HIDDEN_OUT);
    assert_eq!(a0_2.steps[2].op_flags, OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE);
    assert!(a0_2.fifo_pending.is_empty());
    assert!(a1_2.prefill_chunks.len() > a0_2.prefill_chunks.len(), "Stage 1 must sub-chunk");
    assert_step_op_seqs_strictly_monotonic(&a0_2.steps);
}
