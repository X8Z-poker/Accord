//! Subprocess/IPC `ACRD v1` stage worker configuration, `StageBackend` trait contract,
//! multi-slot session re-exports, and low-latency TCP helpers.
//!
//! Inputs: `StageWorkerConfig` metadata and backend implementations of `StageBackend`.
//! Outputs: `ReadyAck` capability announcements, `FrameBounds`, and `StageWorkerSession`.
//! Invariants: all public exports stay flat under `accord_engine::worker::*`.

mod session;

pub use crate::tcp_tune::{DelayedAckTuning, rearm_linux_quickack, tune_tcp_stream};
pub use session::StageWorkerSession;

use accord_wire::{
    CAP_IN_PLACE_HEAD_EMBED, CAP_MULTI_SLOT, FrameBounds, ReadyAck, SHA256_BYTES, StageRole,
    TapDescriptor, compute_row_width,
};
use anyhow::ensure;

/// Static configuration for one stage worker bound to a `ClusterManifest`.
#[derive(Clone, Debug)]
pub struct StageWorkerConfig {
    pub stage_id: u16,
    pub role: StageRole,
    pub first_layer: u32,
    pub end_layer: u32,
    pub slice_sha256: [u8; SHA256_BYTES],
    pub manifest_id: [u8; SHA256_BYTES],
    pub initial_plan_epoch: u64,
    pub hidden_dim: u32,
    pub hc_n: u32,
    pub max_chunk: u32,
    pub max_window: u32,
    pub max_slots: u16,
    pub owned_tap_layers: Vec<u32>,
}

impl StageWorkerConfig {
    pub fn ready_ack(&self, plan_epoch: u64) -> ReadyAck {
        let mut capabilities = 0u64;
        if self.role == StageRole::Head {
            capabilities |= CAP_IN_PLACE_HEAD_EMBED;
        }
        if self.max_slots.max(1) > 1 {
            capabilities |= CAP_MULTI_SLOT;
        }
        ReadyAck {
            stage_id: self.stage_id,
            role: self.role,
            max_slots: self.max_slots.max(1),
            first_layer: self.first_layer,
            end_layer: self.end_layer,
            slice_sha256: self.slice_sha256,
            manifest_id: self.manifest_id,
            plan_epoch,
            capabilities,
            hidden_dim: self.hidden_dim,
            hc_n: self.hc_n,
            max_chunk: self.max_chunk,
            max_window: self.max_window,
            owned_tap_layers: self.owned_tap_layers.clone(),
        }
    }

    pub fn frame_bounds(&self) -> anyhow::Result<FrameBounds> {
        ensure!(self.max_slots >= 1, "StageWorkerConfig max_slots must be >= 1");
        let bound_taps = if matches!(self.role, StageRole::Tail | StageRole::Head) {
            self.owned_tap_layers.len().max(accord_wire::MAX_OWNED_TAPS)
        } else {
            self.owned_tap_layers.len()
        };
        FrameBounds::new(
            self.hidden_dim,
            self.hc_n,
            self.max_chunk,
            self.max_window,
            bound_taps,
        )
    }

    pub fn row_width(&self) -> anyhow::Result<usize> {
        compute_row_width(self.hidden_dim, self.hc_n)
    }
}

/// Outcome of a `SaveState` (`op = 8`, including `OP_FLAG_PARK`) operation on a stage worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotSaveOutcome {
    Saved { used_ram_bytes: u64 },
    BudgetMiss { used_ram_bytes: u64 },
}

/// Execution contract implemented by subprocess stage backends and reference test stages.
pub trait StageBackend: Send {
    fn select_slot(&mut self, _slot_id: u16) -> anyhow::Result<()> {
        Ok(())
    }

    fn reset_all_slots(&mut self, clear_snapshots: bool) -> anyhow::Result<()> {
        self.reset_session(clear_snapshots)
    }

    #[allow(clippy::too_many_arguments)]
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
    ) -> anyhow::Result<(Vec<f32>, u32, Vec<(TapDescriptor, Vec<f32>)>, Option<Vec<f32>>)>;

    #[allow(clippy::too_many_arguments)]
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
    ) -> anyhow::Result<(Vec<f32>, Vec<(TapDescriptor, Vec<f32>)>, Option<Vec<f32>>)>;

    fn finalize_turn(
        &mut self,
        target_pos: u32,
        pending_row: Option<(u32, &[f32])>,
        row_width: usize,
    ) -> anyhow::Result<(u32, Option<Vec<f32>>)>;

    fn save_snapshot(
        &mut self,
        snapshot_id: u64,
        forwarded_pos: u32,
        prefix_hash: [u8; SHA256_BYTES],
        ram_budget_bytes: u64,
    ) -> anyhow::Result<SnapshotSaveOutcome>;

    fn restore_snapshot(
        &mut self,
        snapshot_id: u64,
        expected_prefix_hash: [u8; SHA256_BYTES],
    ) -> anyhow::Result<Option<(u32, [u8; SHA256_BYTES])>>;

    fn park_snapshot(
        &mut self,
        snapshot_id: u64,
        forwarded_pos: u32,
        prefix_hash: [u8; SHA256_BYTES],
        ram_budget_bytes: u64,
    ) -> anyhow::Result<SnapshotSaveOutcome>;

    fn unpark_snapshot(
        &mut self,
        snapshot_id: u64,
        expected_prefix_hash: [u8; SHA256_BYTES],
    ) -> anyhow::Result<Option<(u32, [u8; SHA256_BYTES])>>;

    /// Evict an unpublished partial snapshot and return updated RAM usage.
    fn discard_snapshot(&mut self, snapshot_id: u64) -> anyhow::Result<u64>;

    fn reset_session(&mut self, clear_snapshots: bool) -> anyhow::Result<()>;

    fn extra_capabilities(&self, _role: StageRole) -> u64 {
        0
    }

    fn leader_prepare_chat(
        &mut self,
        req: &accord_wire::LeaderChatPrepareReq,
    ) -> anyhow::Result<accord_wire::LeaderChatPrepareRsp> {
        Ok(crate::worker_leader::default_prepare_chat(req))
    }

    fn leader_embed(&mut self, token_ids: &[u32], row_width: usize) -> anyhow::Result<Vec<f32>> {
        Ok(crate::worker_leader::default_embed(token_ids, row_width))
    }

    fn stage_output_step(
        &mut self,
        _req: &accord_wire::StageOutputStepReq,
        _row_width: usize,
        _hidden_dim: usize,
        _x_in: &[f32],
    ) -> anyhow::Result<accord_wire::StageOutputStepRsp> {
        anyhow::bail!("StageOutputStep (op = 23) is not supported by this StageBackend")
    }
}
