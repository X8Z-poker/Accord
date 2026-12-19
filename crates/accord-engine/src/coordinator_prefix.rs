//! Shared prefix-cache preparation, prompt split, per-token aux slicing, common prefill
//! validation, and post-mutation taint quarantine helpers for `ClusterCoordinator`.
//!
//! Inputs: owner IDs, prompt token slices, generation suffixes, `PrefixReusePolicy`, aux blocks,
//! quantization modes, tap descriptors, and fallible mutation outcomes.
//! Outputs: `PrefixPrepareOutcome`, split indices, sliced `AuxBlock` vectors, validated row widths,
//! and taint-guarded results.
//! Invariants: preserves exact prefix-lookup, live-prefix tie, slot-clear, and reset semantics
//! across core prefill and `TailOutput` prefill paths.

use crate::coordinator::ClusterCoordinator;
use crate::prefill::{is_sliceable_per_token_aux, slice_per_token_aux};
use accord_wire::{AuxBlock, NO_PENDING_TOKEN, TapDescriptor, WireDType, compute_row_width};
use anyhow::{Context, ensure};
use std::sync::OnceLock;

/// Minimum user-prefix length before `generation_suffix` required to emit an intermediate
/// `p_user_end` checkpoint on long-prompt `TailOutput` prefills.
pub(crate) const LONG_PROMPT_CHECKPOINT_MIN_TOKENS: usize = 512;

/// Exact prefix-checkpoint and live-prefix reuse policy for each coordinator prefill path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefixReusePolicy {
    /// Core prefill: exact checkpoint lookup only (allowing full-length `== N` hit when
    /// `allow_full_match` is true); always resets active slot state on miss.
    StrictPrefixAllowEqual { allow_full_match: bool },
    /// `TailOutput` prefill: strict `< N` checkpoint lookup (checking full `tokens` first so
    /// `N - 1` checkpoints without `terminal_hidden` still match), preferring live active prefix
    /// on tie (`live >= ckpt`), clearing tail-hidden caches on restore, and resetting only when
    /// the active slot is dirty.
    PreferLiveOnTieStrictPrefix,
}

/// Outcome of prefix-checkpoint / live-prefix preparation before running uncached prefill ranges.
pub(crate) struct PrefixPrepareOutcome {
    pub restored_snapshot_id: Option<u64>,
    pub restored_pos: u32,
    pub restored_terminal: Option<(Vec<f32>, u32)>,
}

/// Compute the `p_user_end` checkpoint split index for long-prompt prefill when saving is enabled,
/// `generation_suffix` matches the prompt tail, and the prefix meets
/// [`LONG_PROMPT_CHECKPOINT_MIN_TOKENS`] while advancing past `delta_start`.
pub(crate) fn compute_user_end_split(
    tokens: &[u32],
    generation_suffix: &[u32],
    delta_start: usize,
    save_ram_budget_per_stage: u64,
) -> Option<usize> {
    if save_ram_budget_per_stage > 0
        && !generation_suffix.is_empty()
        && tokens.ends_with(generation_suffix)
    {
        let user_end = tokens.len() - generation_suffix.len();
        if user_end >= LONG_PROMPT_CHECKPOINT_MIN_TOKENS && user_end > delta_start {
            return Some(user_end);
        }
    }
    None
}

/// Slice per-token `AuxBlock`s (e.g. `AuxKind::Ple`) for subrange `sub_start..sub_end` within a
/// prompt of length `total_len`.
///
/// When `aux_in` matches `total_len`, returns `Some(sliced)` whenever `sub_start..sub_end` is a
/// proper subrange of `0..total_len`. When `delta_start` is `Some(ds)` and `aux_in` instead
/// matches the uncached delta length `total_len - ds`, slices relative to `ds` whenever
/// `sub_start..sub_end` is a proper subrange of `ds..total_len`. Returns `None` when no slicing
/// is needed or `aux_in` is not per-token sliceable.
pub(crate) fn slice_aux_for_subrange(
    aux_in: &[AuxBlock],
    total_len: usize,
    delta_start: Option<usize>,
    sub_start: usize,
    sub_end: usize,
) -> anyhow::Result<Option<Vec<AuxBlock>>> {
    if aux_in.is_empty() {
        return Ok(None);
    }
    let sub_len = sub_end.saturating_sub(sub_start);
    if is_sliceable_per_token_aux(aux_in, total_len) {
        if sub_start > 0 || sub_end < total_len {
            return Ok(Some(slice_per_token_aux(aux_in, sub_start, sub_len, total_len)?));
        }
        return Ok(None);
    }
    if let Some(ds) = delta_start {
        let delta_len = total_len.saturating_sub(ds);
        if is_sliceable_per_token_aux(aux_in, delta_len)
            && sub_start >= ds
            && (sub_start > ds || sub_end < total_len)
        {
            return Ok(Some(slice_per_token_aux(
                aux_in,
                sub_start - ds,
                sub_len,
                delta_len,
            )?));
        }
    }
    Ok(None)
}

impl ClusterCoordinator {
    /// Run shared prefill input validation across core and `TailOutput` paths
    /// and return `(row_width, row_width_u32)`.
    pub(crate) fn validate_prefill_common(
        &self,
        owner_id: &str,
        require_non_empty_owner: bool,
        tokens: &[u32],
        quant: WireDType,
        requested_taps: &[TapDescriptor],
    ) -> anyhow::Result<(usize, u32)> {
        self.ensure_healthy()?;
        self.check_quant(quant)?;
        self.validate_requested_taps_against_manifest(requested_taps)?;
        if require_non_empty_owner {
            ensure!(!owner_id.is_empty(), "owner_id must not be empty");
        }
        ensure!(!tokens.is_empty(), "prompt tokens must not be empty");
        ensure!(
            tokens.iter().all(|&t| t != NO_PENDING_TOKEN),
            "reserved NO_PENDING_TOKEN (u32::MAX) forbidden in token sequence"
        );
        let _ = u32::try_from(tokens.len()).context("prompt length exceeds u32::MAX")?;
        let row_width = compute_row_width(self.manifest.body.hidden_dim, self.manifest.body.hc_n)?;
        let row_width_u32 = u32::try_from(row_width).context("row_width exceeds u32::MAX")?;
        Ok((row_width, row_width_u32))
    }

    /// Apply the post-mutation taint quarantine boundary to a fallible operation result.
    pub(crate) fn finish_mutated<T>(
        &mut self,
        res: anyhow::Result<T>,
        mutated: bool,
    ) -> anyhow::Result<T> {
        if res.is_err() && mutated {
            self.tainted = true;
        }
        res
    }

    fn live_eligible_prefix_len(&self, owner_id: &str, tokens: &[u32], max_len: usize) -> usize {
        let slot = self.slot();
        let committed_len = slot.committed_tokens.len();
        if slot.active_owner_id.as_deref() == Some(owner_id)
            && committed_len > 0
            && committed_len <= max_len
            && (slot.forwarded_pos as usize) == committed_len
            && slot.uncommitted_spec_tail == 0
            && slot.pending_token.is_none()
            && tokens.len() > committed_len
            && tokens.starts_with(&slot.committed_tokens)
        {
            committed_len
        } else {
            0
        }
    }

    fn is_active_slot_dirty(&self) -> bool {
        let slot = self.slot();
        slot.forwarded_pos > 0
            || !slot.committed_tokens.is_empty()
            || slot.uncommitted_spec_tail > 0
            || slot.pending_token.is_some()
    }

    fn apply_restored_slot(
        &mut self,
        owner_id: &str,
        restored_pos: u32,
        saved_ids: Vec<u32>,
        clear_tail_hidden: bool,
    ) {
        let slot = self.slot_mut();
        slot.forwarded_pos = restored_pos;
        slot.pending_token = None;
        slot.uncommitted_spec_tail = 0;
        slot.tail_stage_rolled_back = false;
        slot.committed_tokens = saved_ids;
        slot.active_owner_id = Some(owner_id.to_string());
        if clear_tail_hidden {
            slot.last_tail_hidden = None;
            slot.last_tail_hidden_encoded = None;
            slot.last_tail_hidden_lazy = OnceLock::new();
        }
    }

    /// Advance `req_id`, reset `op_seq`, select live or checkpoint prefix reuse according to
    /// `policy`, restore or reset stage state as required, and update active slot metadata.
    pub(crate) fn prepare_prefill_prefix(
        &mut self,
        owner_id: &str,
        tokens: &[u32],
        policy: PrefixReusePolicy,
    ) -> anyhow::Result<PrefixPrepareOutcome> {
        let live_prefix_len = match policy {
            PrefixReusePolicy::StrictPrefixAllowEqual { .. } => 0,
            PrefixReusePolicy::PreferLiveOnTieStrictPrefix => {
                self.live_eligible_prefix_len(owner_id, tokens, usize::MAX)
            }
        };

        let candidate = match policy {
            PrefixReusePolicy::StrictPrefixAllowEqual { allow_full_match } => {
                let match_slice = if allow_full_match {
                    tokens
                } else {
                    &tokens[..tokens.len().saturating_sub(1)]
                };
                self.checkpoints
                    .find_longest_exact_prefix(
                        owner_id,
                        &self.manifest.manifest_id,
                        self.plan_epoch,
                        match_slice,
                    )
                    .cloned()
            }
            PrefixReusePolicy::PreferLiveOnTieStrictPrefix => {
                let strict_match_slice = &tokens[..tokens.len().saturating_sub(1)];
                if strict_match_slice.is_empty() {
                    None
                } else {
                    // Query full `tokens` first so strict prefixes of exact length `N - 1`
                    // without `terminal_hidden` still match, rejecting full-length `== N` hits
                    // because `StageOutputStep` requires `>= 1` uncached token.
                    self.checkpoints
                        .find_longest_exact_prefix(
                            owner_id,
                            &self.manifest.manifest_id,
                            self.plan_epoch,
                            tokens,
                        )
                        .filter(|rec| rec.saved_ids.len() < tokens.len())
                        .or_else(|| {
                            self.checkpoints.find_longest_exact_prefix(
                                owner_id,
                                &self.manifest.manifest_id,
                                self.plan_epoch,
                                strict_match_slice,
                            )
                        })
                        .cloned()
                }
            }
        };

        self.req_id = self
            .req_id
            .checked_add(1)
            .context("req_id counter exhausted")?;
        self.op_seq = 0;

        let mut restored_snapshot_id = None;
        let mut restored_pos = 0u32;
        let mut restored_terminal = None;

        match policy {
            PrefixReusePolicy::StrictPrefixAllowEqual { .. } => {
                self.slot_mut().active_owner_id = Some(owner_id.to_string());
                if let Some(rec) = candidate {
                    if self.try_restore_all_stages(&rec)? {
                        restored_snapshot_id = Some(rec.snapshot_id);
                        restored_pos = rec.forwarded_pos;
                        if let Some(th) = rec.terminal_hidden {
                            restored_terminal = Some((th, rec.terminal_out_rows));
                        }
                        self.apply_restored_slot(owner_id, restored_pos, rec.saved_ids, false);
                    } else {
                        self.slot_mut().active_owner_id = Some(owner_id.to_string());
                    }
                } else {
                    self.reset_active_state_all_stages()?;
                    self.slot_mut().active_owner_id = Some(owner_id.to_string());
                }
            }
            PrefixReusePolicy::PreferLiveOnTieStrictPrefix => {
                let ckpt_len = candidate.as_ref().map_or(0, |r| r.saved_ids.len());
                if live_prefix_len > 0 && live_prefix_len >= ckpt_len {
                    restored_pos = live_prefix_len as u32;
                } else if let Some(rec) = candidate.filter(|_| ckpt_len > live_prefix_len) {
                    if self.try_restore_all_stages(&rec)? {
                        let rpos = rec.forwarded_pos;
                        ensure!(
                            (rpos as usize) == rec.saved_ids.len()
                                && (rpos as usize) < tokens.len(),
                            "restored checkpoint pos {} out of bounds for prompt len {}",
                            rpos,
                            tokens.len()
                        );
                        restored_snapshot_id = Some(rec.snapshot_id);
                        restored_pos = rpos;
                        self.apply_restored_slot(owner_id, rpos, rec.saved_ids, true);
                    }
                } else if self.is_active_slot_dirty() {
                    self.reset_active_state_all_stages()?;
                }
                self.slot_mut().active_owner_id = Some(owner_id.to_string());
            }
        }

        Ok(PrefixPrepareOutcome {
            restored_snapshot_id,
            restored_pos,
            restored_terminal,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_wire::AuxKind;

    #[test]
    fn compute_user_end_split_enforces_budget_suffix_threshold_and_delta_progress() {
        let suffix = [900u32, 901, 902];
        let mut long_prompt: Vec<u32> = (0..520).collect();
        long_prompt.extend_from_slice(&suffix);

        // Budget disabled -> None.
        assert_eq!(compute_user_end_split(&long_prompt, &suffix, 0, 0), None);
        // Empty suffix or non-matching suffix -> None.
        assert_eq!(compute_user_end_split(&long_prompt, &[], 0, 1024), None);
        assert_eq!(compute_user_end_split(&long_prompt, &[1, 2, 3], 0, 1024), None);
        // Valid split at 520 when delta_start < 520.
        assert_eq!(compute_user_end_split(&long_prompt, &suffix, 0, 1024), Some(520));
        assert_eq!(compute_user_end_split(&long_prompt, &suffix, 519, 1024), Some(520));
        // Already at or past user_end -> None.
        assert_eq!(compute_user_end_split(&long_prompt, &suffix, 520, 1024), None);
        // Below LONG_PROMPT_CHECKPOINT_MIN_TOKENS (512) -> None.
        let mut short_prompt: Vec<u32> = (0..511).collect();
        short_prompt.extend_from_slice(&suffix);
        assert_eq!(compute_user_end_split(&short_prompt, &suffix, 0, 1024), None);
    }

    #[test]
    fn slice_aux_for_subrange_handles_full_delta_and_noop_ranges() {
        // 6 tokens x 1 f32 (4 bytes/token) = 24 bytes PLE payload.
        let full_ple = vec![AuxBlock {
            kind: AuxKind::Ple,
            dtype: WireDType::F32,
            aux_flags: 0,
            target_layer: 0,
            dim0: 6,
            dim1: 1,
            data: (0u8..24).collect(),
        }];
        // Full range -> None (no slicing needed).
        assert!(slice_aux_for_subrange(&full_ple, 6, Some(0), 0, 6).unwrap().is_none());
        // Subrange 2..5 of 6 -> bytes 8..20.
        let sliced = slice_aux_for_subrange(&full_ple, 6, None, 2, 5)
            .unwrap()
            .expect("expected sliced aux");
        assert_eq!(sliced[0].dim0, 3);
        assert_eq!(sliced[0].data, (8u8..20).collect::<Vec<u8>>());

        // Delta-matched aux: total_len=6, delta_start=2 -> delta_len=4 (16 bytes).
        let delta_ple = vec![AuxBlock {
            kind: AuxKind::Ple,
            dtype: WireDType::F32,
            aux_flags: 0,
            target_layer: 0,
            dim0: 4,
            dim1: 1,
            data: (100u8..116).collect(),
        }];
        // Whole delta range 2..6 -> None (pass through as-is).
        assert!(slice_aux_for_subrange(&delta_ple, 6, Some(2), 2, 6).unwrap().is_none());
        // Phase 1 (2..4) -> relative 0..2 -> bytes 100..108.
        let p1 = slice_aux_for_subrange(&delta_ple, 6, Some(2), 2, 4)
            .unwrap()
            .expect("expected phase1 delta slice");
        assert_eq!(p1[0].dim0, 2);
        assert_eq!(p1[0].data, (100u8..108).collect::<Vec<u8>>());
        // Phase 2 (4..6) -> relative 2..4 -> bytes 108..116.
        let p2 = slice_aux_for_subrange(&delta_ple, 6, Some(2), 4, 6)
            .unwrap()
            .expect("expected phase2 delta slice");
        assert_eq!(p2[0].dim0, 2);
        assert_eq!(p2[0].data, (108u8..116).collect::<Vec<u8>>());
    }
}
