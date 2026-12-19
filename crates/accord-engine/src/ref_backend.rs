//! Deterministic stateful multi-layer reference `StageBackend` with multi-slot isolation
//! (`BTreeMap<u16, RefSlotState>`), O(1)-memory checkpoint restore, rollback, and PLE hooks.

use crate::worker::{SnapshotSaveOutcome, StageBackend};
use crate::worker_leader::run_reference_stage_output_step;
use accord_wire::{
    CAP_OUTPUT_HEAD, CAP_STAGE_OUTPUT_STEP, CAP_TOKENIZER, SHA256_BYTES, StageOutputStepReq,
    StageOutputStepRsp, StageRole, TapDescriptor,
};
use anyhow::{Context, bail, ensure};
use std::collections::BTreeMap;

#[derive(Clone)]
struct RefSnapshot {
    forwarded_pos: u32,
    prefix_hash: [u8; SHA256_BYTES],
    layer_states: Vec<Vec<f32>>,
    ple_prev_tok: Option<u32>,
    byte_cost: u64,
}

#[derive(Clone)]
struct RefSlotState {
    base_pos: u32,
    layer_states: Vec<Vec<f32>>,
    ple_prev_tok: Option<u32>,
    /// Rolling history starting at `base_pos`: `history[k]` is `(layer_states, ple_prev_tok)` at `base_pos + k`.
    history: Vec<(Vec<Vec<f32>>, Option<u32>)>,
}

impl RefSlotState {
    fn fresh(n_layers: usize, row_width: usize) -> Self {
        let zero = vec![vec![0.0f32; row_width]; n_layers];
        Self {
            base_pos: 0,
            layer_states: zero.clone(),
            ple_prev_tok: None,
            history: vec![(zero, None)],
        }
    }
}

/// Deterministic stateful multi-layer reference backend covering `[first_layer..end_layer)`
/// with independent per-slot KV/recurrent state (`BTreeMap<u16, RefSlotState>`).
pub struct ReferenceStageBackend {
    stage_id: u8,
    first_layer: u32,
    end_layer: u32,
    hidden_dim: usize,
    hc_n: usize,
    row_width: usize,
    active_slot: u16,
    slots: BTreeMap<u16, RefSlotState>,
    snapshots: BTreeMap<u64, RefSnapshot>,
    parked: BTreeMap<u64, RefSnapshot>,
    used_ram_bytes: u64,
    /// Optional test hook: simulate explicit missing snapshot on restore/unpark.
    pub drop_snapshot_on_restore: bool,
    /// Optional test hook: layer id that applies 2-gram PLE injection from `token_ids` or `ple_in`.
    pub ple_layer: Option<u32>,
    /// Optional test hook: emit `[out_rows, hidden_dim]` PLE sideband (`AuxKind::Ple`) in `ActivationRsp`.
    pub emit_ple_sideband: bool,
    /// Optional test hook: model a table-less PLE stage that strictly requires incoming `ple_in`
    /// (`AuxKind::Ple`) rather than computing PLE locally from `token_ids`.
    pub require_ple_sideband: bool,
    /// Optional test hook: advertise `CAP_STAGE_OUTPUT_STEP | CAP_OUTPUT_HEAD | CAP_TOKENIZER`
    /// when serving as `StageRole::Head` (`HeadOutput` topology).
    pub head_output: bool,
}

impl ReferenceStageBackend {
    pub fn new(stage_id: u8, first_layer: u32, end_layer: u32, row_width: usize) -> Self {
        Self::with_geometry(stage_id, first_layer, end_layer, row_width, 1)
    }

    pub fn with_geometry(
        stage_id: u8,
        first_layer: u32,
        end_layer: u32,
        hidden_dim: usize,
        hc_n: usize,
    ) -> Self {
        let hc_n = hc_n.max(1);
        let row_width = hidden_dim * hc_n;
        let n_layers = (end_layer - first_layer) as usize;
        let mut slots = BTreeMap::new();
        slots.insert(0, RefSlotState::fresh(n_layers, row_width));
        Self {
            stage_id,
            first_layer,
            end_layer,
            hidden_dim,
            hc_n,
            row_width,
            active_slot: 0,
            slots,
            snapshots: BTreeMap::new(),
            parked: BTreeMap::new(),
            used_ram_bytes: 0,
            drop_snapshot_on_restore: false,
            ple_layer: None,
            emit_ple_sideband: false,
            require_ple_sideband: false,
            head_output: false,
        }
    }

    pub fn used_ram_bytes(&self) -> u64 {
        self.used_ram_bytes
    }

    pub fn history_len(&self) -> usize {
        self.slots
            .get(&self.active_slot)
            .map(|s| s.history.len())
            .unwrap_or(1)
    }

    fn n_layers(&self) -> usize {
        (self.end_layer - self.first_layer) as usize
    }

    fn slot_mut(&mut self) -> &mut RefSlotState {
        let n_layers = self.n_layers();
        let row_width = self.row_width;
        let slot_id = self.active_slot;
        self.slots
            .entry(slot_id)
            .or_insert_with(|| RefSlotState::fresh(n_layers, row_width))
    }

    fn snapshot_byte_cost(&self) -> u64 {
        (self.n_layers() * self.row_width * 4) as u64
    }

    fn extract_tap(
        &self,
        full_cur: &[f32],
        n_tokens: usize,
        req_tap: &TapDescriptor,
    ) -> anyhow::Result<Vec<f32>> {
        let tw = req_tap.tap_width as usize;
        if tw == self.row_width {
            return Ok(full_cur.to_vec());
        }
        if tw == self.hidden_dim && self.hc_n > 1 {
            let mut collapsed = vec![0.0f32; n_tokens * self.hidden_dim];
            let hc_f = self.hc_n as f32;
            for tok in 0..n_tokens {
                let src_row = tok * self.row_width;
                let dst_row = tok * self.hidden_dim;
                for d in 0..self.hidden_dim {
                    let mut sum = 0.0f32;
                    for s in 0..self.hc_n {
                        sum += full_cur[src_row + s * self.hidden_dim + d];
                    }
                    collapsed[dst_row + d] = sum / hc_f;
                }
            }
            return Ok(collapsed);
        }
        bail!(
            "unsupported tap_width {tw} (expected hidden_dim={} or row_width={})",
            self.hidden_dim,
            self.row_width
        );
    }

    fn compute_ple_rows(
        hidden_dim: usize,
        initial_prev_tok: Option<u32>,
        token_ids: &[u32],
    ) -> (Vec<f32>, Vec<Option<u32>>) {
        let mut out = Vec::with_capacity(token_ids.len() * hidden_dim);
        let mut prev_hist = Vec::with_capacity(token_ids.len());
        let mut prev = initial_prev_tok;
        for &tok in token_ids {
            let p_val = prev.unwrap_or(0) as f32;
            let t_val = tok as f32;
            for d in 0..hidden_dim {
                out.push(((t_val * 0.11 + p_val * 0.03 + (d as f32) * 0.07).cos()) * 0.5);
            }
            prev = Some(tok);
            prev_hist.push(prev);
        }
        (out, prev_hist)
    }

    fn run_tokens(
        &mut self,
        start_pos: u32,
        n_tokens: u32,
        row_width: usize,
        token_ids: &[u32],
        x_in: &[f32],
        ple_in: Option<&[f32]>,
        requested_taps: &[TapDescriptor],
    ) -> anyhow::Result<(Vec<f32>, Vec<(TapDescriptor, Vec<f32>)>, Option<Vec<f32>>)> {
        ensure!(row_width == self.row_width, "row_width mismatch");
        let _ = self.slot_mut();
        let initial_prev_tok = self.slots[&self.active_slot].ple_prev_tok;
        let mut next_states = self.slots[&self.active_slot].layer_states.clone();

        let t = n_tokens as usize;
        let mut cur = x_in.to_vec();
        let mut tap_out = Vec::new();
        let mut per_token_states = vec![vec![Vec::new(); next_states.len()]; t];

        let (computed_ple, prev_hist) = if !token_ids.is_empty() {
            ensure!(token_ids.len() == t, "token_ids len mismatch");
            let (rows, hist) = Self::compute_ple_rows(self.hidden_dim, initial_prev_tok, token_ids);
            (Some(rows), hist)
        } else {
            (None, vec![initial_prev_tok; t])
        };
        let active_ple: Option<&[f32]> = if self.require_ple_sideband {
            ple_in
        } else {
            ple_in.or(computed_ple.as_deref())
        };

        for (local_idx, layer_id) in (self.first_layer..self.end_layer).enumerate() {
            let decay = 0.85f32 - ((layer_id % 7) as f32) * 0.02;
            let gain = 0.15f32 + ((layer_id % 5) as f32) * 0.01;
            let state = &mut next_states[local_idx];
            let apply_ple = self.ple_layer == Some(layer_id);
            for tok in 0..t {
                let row_off = tok * row_width;
                let pos_bias = ((start_pos as usize + tok + 1) as f32) * 0.001;
                for d in 0..row_width {
                    let ple_term = if apply_ple {
                        let p = active_ple.context("PLE-owning layer requires token_ids or ple_in")?;
                        p[tok * self.hidden_dim + (d % self.hidden_dim)] * 0.25
                    } else {
                        0.0
                    };
                    let x = cur[row_off + d] + ple_term;
                    let s = decay * state[d] + gain * x + pos_bias;
                    state[d] = s;
                    cur[row_off + d] = x * 0.9 + s * 0.1;
                }
                per_token_states[tok][local_idx] = state.clone();
            }
            for req_tap in requested_taps {
                if req_tap.layer_id == layer_id {
                    let mut desc = *req_tap;
                    desc.owner_stage_id = u16::from(self.stage_id);
                    desc.n_rows = n_tokens;
                    let data = self.extract_tap(&cur, t, &desc)?;
                    tap_out.push((desc, data));
                }
            }
        }

        let slot = self.slot_mut();
        slot.layer_states = next_states;
        if let Some(&last_prev) = prev_hist.last() {
            slot.ple_prev_tok = last_prev;
        }
        for (tok_state, prev_tok) in per_token_states.into_iter().zip(prev_hist) {
            slot.history.push((tok_state, prev_tok));
        }
        let ple_out = if self.emit_ple_sideband {
            active_ple.map(|p| p.to_vec())
        } else {
            None
        };
        Ok((cur, tap_out, ple_out))
    }

    fn save_to_store(
        &mut self,
        parked: bool,
        snapshot_id: u64,
        forwarded_pos: u32,
        prefix_hash: [u8; SHA256_BYTES],
        ram_budget_bytes: u64,
    ) -> SnapshotSaveOutcome {
        let cost = self.snapshot_byte_cost();
        if ram_budget_bytes == 0 || self.used_ram_bytes.saturating_add(cost) > ram_budget_bytes {
            return SnapshotSaveOutcome::BudgetMiss {
                used_ram_bytes: self.used_ram_bytes,
            };
        }
        let (layer_states, ple_prev_tok) = {
            let slot = self.slot_mut();
            (slot.layer_states.clone(), slot.ple_prev_tok)
        };
        self.used_ram_bytes += cost;
        let snap = RefSnapshot { forwarded_pos, prefix_hash, layer_states, ple_prev_tok, byte_cost: cost };
        if parked { self.parked.insert(snapshot_id, snap); } else { self.snapshots.insert(snapshot_id, snap); }
        SnapshotSaveOutcome::Saved { used_ram_bytes: self.used_ram_bytes }
    }

    fn restore_from_store(
        &mut self,
        parked: bool,
        snapshot_id: u64,
        expected_prefix_hash: [u8; SHA256_BYTES],
    ) -> Option<(u32, [u8; SHA256_BYTES])> {
        if self.drop_snapshot_on_restore {
            return None;
        }
        let store = if parked { &self.parked } else { &self.snapshots };
        let snap = store.get(&snapshot_id).cloned()?;
        if snap.prefix_hash != expected_prefix_hash {
            return None;
        }
        let slot = self.slot_mut();
        slot.base_pos = snap.forwarded_pos;
        slot.layer_states = snap.layer_states.clone();
        slot.ple_prev_tok = snap.ple_prev_tok;
        slot.history = vec![(snap.layer_states, snap.ple_prev_tok)];
        Some((snap.forwarded_pos, snap.prefix_hash))
    }

    fn clear_snapshots_if(&mut self, clear: bool) {
        if clear {
            self.snapshots.clear();
            self.parked.clear();
            self.used_ram_bytes = 0;
        }
    }
}

impl StageBackend for ReferenceStageBackend {
    fn select_slot(&mut self, slot_id: u16) -> anyhow::Result<()> {
        self.active_slot = slot_id;
        let _ = self.slot_mut();
        Ok(())
    }

    fn reset_all_slots(&mut self, clear_snapshots: bool) -> anyhow::Result<()> {
        let (n_layers, row_width) = (self.n_layers(), self.row_width);
        self.slots.clear();
        self.slots.insert(0, RefSlotState::fresh(n_layers, row_width));
        self.active_slot = 0;
        self.clear_snapshots_if(clear_snapshots);
        Ok(())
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
        let (full, taps, ple_out) =
            self.run_tokens(pos, n_tokens, row_width, token_ids, x_in, ple_in, requested_taps)?;
        if tail_reduce && n_tokens > 1 {
            let last_start = (n_tokens as usize - 1) * row_width;
            let ple_tail = ple_out.map(|p| p[(n_tokens as usize - 1) * self.hidden_dim..].to_vec());
            Ok((full[last_start..].to_vec(), 1, taps, ple_tail))
        } else {
            Ok((full, n_tokens, taps, ple_out))
        }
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
        {
            let slot = self.slot_mut();
            ensure!(
                pos >= slot.base_pos,
                "cannot rollback below restored base_pos {} (requested pos {pos})",
                slot.base_pos
            );
            let keep = slot
                .history
                .len()
                .checked_sub(rollback_tokens as usize)
                .context("rollback underflow")?;
            ensure!(keep >= 1, "cannot rollback past base_pos {}", slot.base_pos);
            slot.history.truncate(keep);
            let (st, prev) = slot.history.last().unwrap().clone();
            slot.layer_states = st;
            slot.ple_prev_tok = prev;
        }
        self.run_tokens(pos, n_tokens, row_width, token_ids, x_in, ple_in, requested_taps)
    }

    fn finalize_turn(
        &mut self,
        target_pos: u32,
        pending_row: Option<(u32, &[f32])>,
        row_width: usize,
    ) -> anyhow::Result<(u32, Option<Vec<f32>>)> {
        {
            let slot = self.slot_mut();
            ensure!(
                target_pos >= slot.base_pos,
                "finalize_turn target_pos {target_pos} < base_pos {}",
                slot.base_pos
            );
            let rel = (target_pos - slot.base_pos) as usize;
            let keep_len = rel + 1;
            ensure!(
                keep_len <= slot.history.len(),
                "finalize_turn target_pos {target_pos} exceeds history end {}",
                slot.base_pos as usize + slot.history.len() - 1
            );
            slot.history.truncate(keep_len);
            let (st, prev) = slot.history.last().unwrap().clone();
            slot.layer_states = st;
            slot.ple_prev_tok = prev;
        }
        if let Some((tok, row)) = pending_row {
            let (out_row, _, _) =
                self.run_tokens(target_pos, 1, row_width, &[tok], row, None, &[])?;
            Ok((target_pos.checked_add(1).context("pos overflow")?, Some(out_row)))
        } else {
            Ok((target_pos, None))
        }
    }

    fn save_snapshot(&mut self, id: u64, pos: u32, hash: [u8; SHA256_BYTES], budget: u64) -> anyhow::Result<SnapshotSaveOutcome> {
        Ok(self.save_to_store(false, id, pos, hash, budget))
    }

    fn restore_snapshot(&mut self, id: u64, hash: [u8; SHA256_BYTES]) -> anyhow::Result<Option<(u32, [u8; SHA256_BYTES])>> {
        Ok(self.restore_from_store(false, id, hash))
    }

    fn park_snapshot(&mut self, id: u64, pos: u32, hash: [u8; SHA256_BYTES], budget: u64) -> anyhow::Result<SnapshotSaveOutcome> {
        Ok(self.save_to_store(true, id, pos, hash, budget))
    }

    fn unpark_snapshot(&mut self, id: u64, hash: [u8; SHA256_BYTES]) -> anyhow::Result<Option<(u32, [u8; SHA256_BYTES])>> {
        Ok(self.restore_from_store(true, id, hash))
    }

    fn discard_snapshot(&mut self, snapshot_id: u64) -> anyhow::Result<u64> {
        for removed in [self.snapshots.remove(&snapshot_id), self.parked.remove(&snapshot_id)].into_iter().flatten() {
            self.used_ram_bytes = self.used_ram_bytes.saturating_sub(removed.byte_cost);
        }
        Ok(self.used_ram_bytes)
    }

    fn reset_session(&mut self, clear_snapshots: bool) -> anyhow::Result<()> {
        let fresh = RefSlotState::fresh(self.n_layers(), self.row_width);
        self.slots.insert(self.active_slot, fresh);
        self.clear_snapshots_if(clear_snapshots);
        Ok(())
    }

    fn extra_capabilities(&self, role: StageRole) -> u64 {
        if role == StageRole::Tail || (role == StageRole::Head && self.head_output) {
            CAP_TOKENIZER | CAP_OUTPUT_HEAD | CAP_STAGE_OUTPUT_STEP
        } else {
            0
        }
    }

    fn stage_output_step(
        &mut self,
        req: &StageOutputStepReq,
        row_width: usize,
        _hidden_dim: usize,
        x_in: &[f32],
    ) -> anyhow::Result<StageOutputStepRsp> {
        let (hd, fl, el) = (self.hidden_dim, self.first_layer, self.end_layer);
        run_reference_stage_output_step(self, req, row_width, hd, fl, el, x_in)
    }
}
