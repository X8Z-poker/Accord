//! Prefix-cached chunked prefill entry points for `ClusterCoordinator`.
//!
//! Inputs: owner ID, prompt token IDs, generation suffix, `Stage0Input`, quant, taps, and aux.
//! Outputs: `PrefillOutcome` with restored/saved checkpoint metadata and final hidden states.
//! Invariants: preserves `p_user_end` checkpointing, full-length hit shortcut, and slot state updates.

use crate::coordinator::{ClusterCoordinator, PrefillOutcome, Stage0Input};
use crate::coordinator_prefix::{PrefixReusePolicy, slice_aux_for_subrange};
use crate::prefill::last_row_slice;
use crate::prefix_index::find_user_end_split_index;
use crate::slot_state::slice_encoded_row;
use accord_wire::{ActivationQuant, AuxBlock, TapDescriptor, WireDType, encode_rows};
use anyhow::Context;

impl ClusterCoordinator {
    /// Start a new request (`req_id += 1`) and run prefix-cached chunked prefill across all stages.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_with_prefix_cache<F>(
        &mut self,
        owner_id: &str,
        new_ids: &[u32],
        generation_suffix: &[u32],
        mut embed_fn: F,
        quant: ActivationQuant,
        requested_taps: &[TapDescriptor],
        save_ram_budget_per_stage: u64,
        tail_reduce_final_chunk: bool,
    ) -> anyhow::Result<PrefillOutcome>
    where
        F: FnMut(&[u32], usize) -> Vec<f32>,
    {
        self.prefill_with_aux(
            owner_id,
            new_ids,
            generation_suffix,
            &mut embed_fn,
            quant,
            requested_taps,
            &[],
            save_ram_budget_per_stage,
            tail_reduce_final_chunk,
        )
    }

    /// Same as [`Self::prefill_with_prefix_cache`], attaching optional `AuxBlock` sidebands
    /// (e.g. `AuxKind::PositionNd` / `VisualDeepstack` / `Ple`) to every prefill chunk.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_with_aux<F>(
        &mut self,
        owner_id: &str,
        new_ids: &[u32],
        generation_suffix: &[u32],
        mut embed_fn: F,
        quant: ActivationQuant,
        requested_taps: &[TapDescriptor],
        aux_in: &[AuxBlock],
        save_ram_budget_per_stage: u64,
        tail_reduce_final_chunk: bool,
    ) -> anyhow::Result<PrefillOutcome>
    where
        F: FnMut(&[u32], usize) -> Vec<f32>,
    {
        self.prefill_inner(
            owner_id,
            new_ids,
            generation_suffix,
            Stage0Input::HostEmbed(&mut embed_fn),
            quant,
            requested_taps,
            aux_in,
            save_ram_budget_per_stage,
            tail_reduce_final_chunk,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_inner<F>(
        &mut self,
        owner_id: &str,
        new_ids: &[u32],
        generation_suffix: &[u32],
        mut stage0_in: Stage0Input<'_, F>,
        quant: WireDType,
        requested_taps: &[TapDescriptor],
        aux_in: &[AuxBlock],
        save_ram_budget_per_stage: u64,
        tail_reduce_final_chunk: bool,
    ) -> anyhow::Result<PrefillOutcome>
    where
        F: FnMut(&[u32], usize) -> Vec<f32>,
    {
        let (row_width, _row_width_u32) =
            self.validate_prefill_common(owner_id, true, new_ids, quant, requested_taps)?;
        let prefix = self.prepare_prefill_prefix(
            owner_id,
            new_ids,
            PrefixReusePolicy::StrictPrefixAllowEqual {
                allow_full_match: requested_taps.is_empty() && aux_in.is_empty(),
            },
        )?;
        let restored_snapshot_id = prefix.restored_snapshot_id;
        let restored_pos = prefix.restored_pos;
        let restored_terminal = prefix.restored_terminal;

        if (restored_pos as usize) == new_ids.len() {
            let (hid, rows) =
                restored_terminal.context("full-length checkpoint hit missing terminal_hidden")?;
            let mut hid_enc = Vec::new();
            encode_rows(quant, &hid, rows as usize, row_width, &mut hid_enc)?;
            let last_enc = slice_encoded_row(
                &hid_enc,
                rows as usize,
                (rows as usize).saturating_sub(1),
                row_width,
                quant,
            )?;
            let slot = self.slot_mut();
            slot.last_tail_hidden = Some((last_row_slice(&hid, rows, row_width), 1));
            slot.last_tail_hidden_encoded = Some((last_enc, quant));
            return Ok(PrefillOutcome {
                restored_snapshot_id,
                restored_pos,
                prefilled_tokens: 0,
                saved_user_end_snapshot: None,
                final_hidden: hid,
                final_hidden_encoded: hid_enc,
                final_hidden_dtype: quant,
                out_rows: rows,
                collected_taps: Vec::new(),
                collected_tap_blocks: Vec::new(),
                aux_out: Vec::new(),
            });
        }

        let p_user_end = find_user_end_split_index(new_ids, generation_suffix);
        let mut cur_pos = restored_pos as usize;
        let mut prefilled_tokens = 0usize;
        let mut final_hidden = Vec::new();
        let mut final_hidden_encoded = Vec::new();
        let mut final_out_rows = 0u32;
        let mut collected_taps = Vec::new();
        let mut collected_tap_blocks = Vec::new();
        let mut aux_out = Vec::new();
        let mut saved_user_end_snapshot = None;

        if cur_pos < p_user_end {
            let range_aux =
                slice_aux_for_subrange(aux_in, new_ids.len(), None, cur_pos, p_user_end)?;
            let range_aux_ref = range_aux.as_deref().unwrap_or(aux_in);
            let s0_reborrow = match &mut stage0_in {
                Stage0Input::HostEmbed(f) => Stage0Input::HostEmbed(*f),
                Stage0Input::HeadInPlace => Stage0Input::HeadInPlace,
            };
            let (h, h_enc, rows, taps, tap_blocks, aux) = self.prefill_range_inner(
                &new_ids[cur_pos..p_user_end],
                cur_pos as u32,
                row_width,
                s0_reborrow,
                quant,
                requested_taps,
                range_aux_ref,
                tail_reduce_final_chunk && p_user_end == new_ids.len(),
            )?;
            prefilled_tokens += p_user_end - cur_pos;
            cur_pos = p_user_end;
            final_hidden = h;
            final_hidden_encoded = h_enc;
            final_out_rows = rows;
            collected_taps = taps;
            collected_tap_blocks = tap_blocks;
            aux_out = aux;

            if save_ram_budget_per_stage > 0 && p_user_end > 0 {
                let term_row = last_row_slice(&final_hidden, final_out_rows, row_width);
                saved_user_end_snapshot = self.try_save_all_stages(
                    owner_id,
                    &new_ids[..p_user_end],
                    p_user_end as u32,
                    save_ram_budget_per_stage,
                    false,
                    Some((term_row, 1)),
                )?;
            }
        }

        if cur_pos < new_ids.len() {
            let range_aux =
                slice_aux_for_subrange(aux_in, new_ids.len(), None, cur_pos, new_ids.len())?;
            let range_aux_ref = range_aux.as_deref().unwrap_or(aux_in);
            let (h, h_enc, rows, taps, tap_blocks, aux) = self.prefill_range_inner(
                &new_ids[cur_pos..],
                cur_pos as u32,
                row_width,
                stage0_in,
                quant,
                requested_taps,
                range_aux_ref,
                tail_reduce_final_chunk,
            )?;
            prefilled_tokens += new_ids.len() - cur_pos;
            final_hidden = h;
            final_hidden_encoded = h_enc;
            final_out_rows = rows;
            collected_taps = taps;
            collected_tap_blocks = tap_blocks;
            aux_out = aux;
        }

        let term_row = last_row_slice(&final_hidden, final_out_rows, row_width);
        let term_enc = slice_encoded_row(
            &final_hidden_encoded,
            final_out_rows as usize,
            (final_out_rows as usize).saturating_sub(1),
            row_width,
            quant,
        )?;
        let slot = self.slot_mut();
        slot.last_tail_hidden = Some((term_row, 1));
        slot.last_tail_hidden_encoded = Some((term_enc, quant));
        Ok(PrefillOutcome {
            restored_snapshot_id,
            restored_pos,
            prefilled_tokens,
            saved_user_end_snapshot,
            final_hidden,
            final_hidden_encoded,
            final_hidden_dtype: quant,
            out_rows: final_out_rows,
            collected_taps,
            collected_tap_blocks,
            aux_out,
        })
    }
}
