//! Multi-slot (`slot_id: u16`) coordinator state isolation, `OpHeader` sequencing,
//! and row-aligned encoded slice extraction helpers.

use crate::coordinator::ClusterCoordinator;
use accord_wire::{OpHeader, TapDescriptor, WireDType, decode_rows};
use anyhow::{Context, ensure};
use std::sync::OnceLock;

/// Independent per-slot state tracked by `ClusterCoordinator` across `0..max_slots`.
#[derive(Clone, Debug, Default)]
pub(crate) struct CoordinatorSlotState {
    pub forwarded_pos: u32,
    pub pending_token: Option<u32>,
    pub uncommitted_spec_tail: u32,
    /// True when the last `StageOutputStep` in `TailOutput` mode already trimmed the final stage
    /// back to `forwarded_pos`, so only upstream stages `0..N-1` still owe `uncommitted_spec_tail`.
    pub tail_stage_rolled_back: bool,
    pub active_owner_id: Option<String>,
    pub committed_tokens: Vec<u32>,
    pub last_tail_hidden: Option<(Vec<f32>, u32)>,
    pub last_tail_hidden_encoded: Option<(Vec<u8>, WireDType)>,
    /// Lazily decoded `[row_width]` `f32` cache for `last_tail_hidden_encoded` so hot-path
    /// fused speculative commits avoid per-step `Vec<f32>` allocation and `decode_rows`.
    pub last_tail_hidden_lazy: OnceLock<Vec<f32>>,
    pub saw_ple_sideband: bool,
    /// Last `requested_taps` set supplied on this slot's output-step prefill/decode calls, so
    /// pending-token turn flush ships only taps actively consumed by the drafter.
    pub active_requested_taps: Vec<TapDescriptor>,
}

impl CoordinatorSlotState {
    pub(crate) fn set_tail_hidden_encoded(&mut self, enc: Vec<u8>, quant: WireDType) {
        self.last_tail_hidden = None;
        self.last_tail_hidden_encoded = Some((enc, quant));
        self.last_tail_hidden_lazy = OnceLock::new();
    }
    pub(crate) fn resolve_last_tail_hidden(&self, row_width: usize) -> Option<&[f32]> {
        if let Some((h, _)) = self.last_tail_hidden.as_ref() {
            return Some(h.as_slice());
        }
        let (enc, quant) = self.last_tail_hidden_encoded.as_ref()?;
        let decoded = self.last_tail_hidden_lazy.get_or_init(|| {
            let mut row = vec![0.0f32; row_width];
            if decode_rows(*quant, enc, 1, row_width, &mut row).is_ok() {
                row
            } else {
                Vec::new()
            }
        });
        (!decoded.is_empty()).then_some(decoded.as_slice())
    }
}

impl ClusterCoordinator {
    /// Return the currently selected slot (`0..self.max_slots()`).
    pub fn active_slot(&self) -> u16 {
        self.active_slot
    }

    /// Return the minimum negotiated `max_slots` (`>= 1`) across all connected stages.
    pub fn max_slots(&self) -> u16 {
        self.max_slots
    }

    #[inline]
    pub(crate) fn slot(&self) -> &CoordinatorSlotState {
        &self.slots[self.active_slot as usize]
    }

    #[inline]
    pub(crate) fn slot_mut(&mut self) -> &mut CoordinatorSlotState {
        &mut self.slots[self.active_slot as usize]
    }

    pub(crate) fn reset_active_slot_state(&mut self) {
        self.slots[self.active_slot as usize] = CoordinatorSlotState::default();
    }

    pub(crate) fn reset_all_slots_state(&mut self) {
        for slot in &mut self.slots {
            *slot = CoordinatorSlotState::default();
        }
    }

    pub(crate) fn next_op_seq(&mut self) -> anyhow::Result<u64> {
        self.op_seq = self
            .op_seq
            .checked_add(1)
            .context("op_seq counter exhausted")?;
        Ok(self.op_seq)
    }

    pub(crate) fn next_op_header_at(
        &mut self,
        position: u32,
        dtype: WireDType,
        op_flags: u8,
    ) -> anyhow::Result<OpHeader> {
        let seq = self.next_op_seq()?;
        Ok(OpHeader::new(
            self.plan_epoch,
            self.req_id,
            seq,
            position,
            self.active_slot,
            dtype,
            op_flags,
        ))
    }
}

/// Extract row `row_idx` (`[1, row_width]`) from a row-major encoded `[n_rows, row_width]` buffer
/// without decoding or re-quantizing.
pub(crate) fn slice_encoded_row(
    encoded: &[u8],
    n_rows: usize,
    row_idx: usize,
    row_width: usize,
    dtype: WireDType,
) -> anyhow::Result<Vec<u8>> {
    ensure!(
        n_rows >= 1 && row_idx < n_rows,
        "row_idx {row_idx} out of range 0..{n_rows}"
    );
    let row_bytes = dtype.encoded_matrix_bytes(1, row_width)?;
    let expected_total = row_bytes
        .checked_mul(n_rows)
        .context("encoded matrix total byte overflow")?;
    ensure!(
        encoded.len() == expected_total,
        "encoded matrix byte len {} != expected {expected_total}",
        encoded.len()
    );
    let start = row_idx * row_bytes;
    Ok(encoded[start..start + row_bytes].to_vec())
}
