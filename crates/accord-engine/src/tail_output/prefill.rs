//! Prefix-cached chunked prefill execution in `ACRD 0.6.0` `TailOutput` mode.
//!
//! Inputs: owner ID, prompt tokens, generation suffix, quant, taps, sampling params, and aux.
//! Outputs: initial `StageOutputStepRsp` after reusing live/checkpoint prefix and running prefill.
//! Invariants: prefers live prefix on tie, requires `>= 1` uncached token, and taints on fault.

use crate::coordinator::ClusterCoordinator;
use crate::coordinator_prefix::{
    PrefixReusePolicy, compute_user_end_split, slice_aux_for_subrange,
};
use crate::leader_client::LeaderSampleParams;
use crate::prefill::{
    OpSeqAllocator, TailOutputFinalStep, is_sliceable_per_token_aux,
    plan_multistage_prefill_chunk_sizes, prefill_pipeline_enabled,
    resolve_prefill_allow_subsplit, run_multistage_head_output_prefill_pipeline,
    run_multistage_tail_output_prefill_pipeline, run_sequential_head_output_prefill,
    run_sequential_tail_output_prefill, slice_tokens_by_sizes, tail_output_max_chunk_for_taps,
};
use crate::tail_output::OutputTopology;
use accord_wire::{
    AuxBlock, CAP_IN_PLACE_HEAD_EMBED, StageOutputStepRsp, TapDescriptor, WireDType,
};
use anyhow::{Context, ensure};
use std::sync::OnceLock;

pub(crate) fn parse_prefill_user_end_save_flag(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        None => false,
    }
}

/// Whether pre-generation `p_user_end` checkpointing before `generation_suffix` is enabled
/// during `TailOutput` prefill. Disabled by default so prefill goes straight to `StageOutputStep`
/// without a synchronous `SaveState` + Phase-2 pipeline flush before TTFT; set
/// `ACCORD_PREFILL_USER_END_SAVE=1` to opt in.
pub(crate) fn prefill_user_end_save_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_prefill_user_end_save_flag(
            std::env::var("ACCORD_PREFILL_USER_END_SAVE").ok().as_deref(),
        )
    })
}

impl ClusterCoordinator {
    /// Run prefix-cached chunked prefill in `TailOutput` mode for `owner_id`, reusing either the
    /// live active KV prefix or the longest exact `SaveState` / `Park` checkpoint (preferring
    /// live on tie to skip restore H2D), optionally saving a `p_user_end` checkpoint before
    /// `generation_suffix` when `ACCORD_PREFILL_USER_END_SAVE=1`, and sampling the initial token +
    /// draft window on the final stage (`StageOutputStep` + `OP_FLAG_PREFILL_FINAL`).
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_tail_output_with_prefix_cache(
        &mut self,
        owner_id: &str,
        prompt_tokens: &[u32],
        generation_suffix: &[u32],
        quant: WireDType,
        requested_taps: &[TapDescriptor],
        params: &LeaderSampleParams,
        max_draft_tokens: u32,
        aux_in: &[AuxBlock],
        save_ram_budget_per_stage: u64,
    ) -> anyhow::Result<StageOutputStepRsp> {
        self.prefill_tail_output_with_prefix_cache_inner(
            owner_id,
            prompt_tokens,
            generation_suffix,
            quant,
            requested_taps,
            params,
            max_draft_tokens,
            aux_in,
            save_ram_budget_per_stage,
            prefill_user_end_save_enabled(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_tail_output_with_prefix_cache_inner(
        &mut self,
        owner_id: &str,
        prompt_tokens: &[u32],
        generation_suffix: &[u32],
        quant: WireDType,
        requested_taps: &[TapDescriptor],
        params: &LeaderSampleParams,
        max_draft_tokens: u32,
        aux_in: &[AuxBlock],
        save_ram_budget_per_stage: u64,
        save_user_end_checkpoint: bool,
    ) -> anyhow::Result<StageOutputStepRsp> {
        let (_row_width, row_width_u32) =
            self.validate_prefill_common(owner_id, false, prompt_tokens, quant, requested_taps)?;
        let topology = self.detect_output_topology()?;
        ensure!(
            (self.stages[0].ready.capabilities & CAP_IN_PLACE_HEAD_EMBED) != 0,
            "Stage 0 must advertise CAP_IN_PLACE_HEAD_EMBED for {topology:?} prefill"
        );

        let prefix = self.prepare_prefill_prefix(
            owner_id,
            prompt_tokens,
            PrefixReusePolicy::PreferLiveOnTieStrictPrefix,
        )?;
        let delta_start = prefix.restored_pos as usize;

        let eff_max_draft = max_draft_tokens.min(self.max_window.saturating_sub(1));
        let final_step = TailOutputFinalStep {
            params,
            max_draft_tokens: eff_max_draft,
        };

        let user_end_split = if save_user_end_checkpoint {
            compute_user_end_split(
                prompt_tokens,
                generation_suffix,
                delta_start,
                save_ram_budget_per_stage,
            )
        } else {
            None
        };

        let (rsp, final_range) = if let Some(user_end) = user_end_split {
            let phase1_aux = slice_aux_for_subrange(
                aux_in,
                prompt_tokens.len(),
                Some(delta_start),
                delta_start,
                user_end,
            )?;
            let phase1_tokens = &prompt_tokens[delta_start..user_end];
            let _ = self.prefill_tail_output_range(
                phase1_tokens,
                delta_start as u32,
                row_width_u32,
                quant,
                requested_taps,
                phase1_aux.as_deref().unwrap_or(&[]),
                None,
            )?;
            let slot = self.slot_mut();
            slot.forwarded_pos = user_end as u32;
            slot.committed_tokens.extend_from_slice(phase1_tokens);
            let _ = self.try_save_all_stages(
                owner_id,
                &prompt_tokens[..user_end],
                user_end as u32,
                save_ram_budget_per_stage,
                false,
                None,
            )?;

            let phase2_aux = slice_aux_for_subrange(
                aux_in,
                prompt_tokens.len(),
                Some(delta_start),
                user_end,
                prompt_tokens.len(),
            )?;
            let phase2_tokens = &prompt_tokens[user_end..];
            let rsp = self
                .prefill_tail_output_range(
                    phase2_tokens,
                    user_end as u32,
                    row_width_u32,
                    quant,
                    requested_taps,
                    phase2_aux.as_deref().unwrap_or(aux_in),
                    Some(final_step),
                )?
                .context("missing final StageOutputStepRsp after prefill")?;
            (rsp, phase2_tokens)
        } else {
            let range_aux = slice_aux_for_subrange(
                aux_in,
                prompt_tokens.len(),
                Some(delta_start),
                delta_start,
                prompt_tokens.len(),
            )?;
            let delta_tokens = &prompt_tokens[delta_start..];
            let rsp = self
                .prefill_tail_output_range(
                    delta_tokens,
                    delta_start as u32,
                    row_width_u32,
                    quant,
                    requested_taps,
                    range_aux.as_deref().unwrap_or(aux_in),
                    Some(final_step),
                )?
                .context("missing final StageOutputStepRsp after prefill")?;
            (rsp, delta_tokens)
        };

        let slot = self.slot_mut();
        slot.forwarded_pos = rsp.hdr.position;
        slot.uncommitted_spec_tail = rsp.upstream_rollback_tokens;
        slot.tail_stage_rolled_back = topology == OutputTopology::TailOutput;
        slot.committed_tokens.extend_from_slice(final_range);
        slot.active_requested_taps = requested_taps.to_vec();
        slot.pending_token = rsp
            .emitted
            .last()
            .filter(|t| !t.is_eos && !t.is_stop)
            .map(|t| t.token_id);
        Ok(rsp)
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_tail_output_range(
        &mut self,
        tokens: &[u32],
        start_pos: u32,
        row_width_u32: u32,
        quant: WireDType,
        requested_taps: &[TapDescriptor],
        aux_in: &[AuxBlock],
        final_step: Option<TailOutputFinalStep<'_>>,
    ) -> anyhow::Result<Option<StageOutputStepRsp>> {
        let topology = self.detect_output_topology()?;
        let hidden_dim = self.manifest.body.hidden_dim;
        let max_window = self.max_window;
        let n_stages = self.stages.len();
        let aux_sliceable = is_sliceable_per_token_aux(aux_in, tokens.len());
        let min_stage_chunk = self
            .stages
            .iter()
            .map(|s| s.ready.max_chunk.min(self.max_chunk))
            .min()
            .unwrap_or(self.max_chunk)
            .max(1) as usize;
        let max_stage_chunk = self
            .stages
            .iter()
            .map(|s| s.ready.max_chunk)
            .max()
            .unwrap_or(self.max_chunk)
            .min(self.max_chunk)
            .max(1) as usize;
        let base_cap = if aux_in.is_empty() || aux_sliceable {
            max_stage_chunk
        } else {
            min_stage_chunk
        };
        let eff_chunk = match topology {
            OutputTopology::HeadOutput => {
                let s0_cap = (self.stages[0].ready.max_chunk.min(self.max_chunk) as usize).max(1);
                base_cap.min(s0_cap).max(1)
            }
            OutputTopology::TailOutput => tail_output_max_chunk_for_taps(
                &self.stages,
                requested_taps,
                aux_in,
                aux_sliceable,
                base_cap,
            )?,
        };
        let pipeline_on = prefill_pipeline_enabled();
        let any_stage_disk_spill = self.manifest.body.stages.iter().any(|s| s.disk_spill);
        let allow_subsplit = resolve_prefill_allow_subsplit(any_stage_disk_spill);
        let sizes = plan_multistage_prefill_chunk_sizes(
            tokens.len(),
            eff_chunk,
            n_stages,
            pipeline_on,
            allow_subsplit,
        );
        let chunks = slice_tokens_by_sizes(tokens, &sizes);
        let mut alloc = OpSeqAllocator::from_parts(
            self.plan_epoch,
            self.req_id,
            &mut self.op_seq,
            self.active_slot,
            &self.stages,
            self.max_chunk,
        );
        let (run_res, mutated) = match topology {
            OutputTopology::HeadOutput => {
                if n_stages >= 2 && pipeline_on && chunks.len() >= 2 {
                    run_multistage_head_output_prefill_pipeline(
                        &mut self.stages,
                        &mut alloc,
                        &self.cancel_token,
                        tokens,
                        &chunks,
                        start_pos,
                        row_width_u32,
                        hidden_dim,
                        max_window,
                        quant,
                        requested_taps,
                        aux_in,
                        aux_sliceable,
                        final_step,
                    )
                } else {
                    run_sequential_head_output_prefill(
                        &mut self.stages,
                        &mut alloc,
                        &self.cancel_token,
                        tokens,
                        &chunks,
                        start_pos,
                        row_width_u32,
                        hidden_dim,
                        max_window,
                        quant,
                        requested_taps,
                        aux_in,
                        aux_sliceable,
                        final_step,
                    )
                }
            }
            OutputTopology::TailOutput => {
                if n_stages >= 2 && pipeline_on && chunks.len() >= 2 {
                    run_multistage_tail_output_prefill_pipeline(
                        &mut self.stages,
                        &mut alloc,
                        &self.cancel_token,
                        tokens,
                        &chunks,
                        start_pos,
                        row_width_u32,
                        hidden_dim,
                        max_window,
                        quant,
                        requested_taps,
                        aux_in,
                        aux_sliceable,
                        final_step,
                    )
                } else {
                    run_sequential_tail_output_prefill(
                        &mut self.stages,
                        &mut alloc,
                        &self.cancel_token,
                        tokens,
                        &chunks,
                        start_pos,
                        row_width_u32,
                        hidden_dim,
                        max_window,
                        quant,
                        requested_taps,
                        aux_in,
                        aux_sliceable,
                        final_step,
                    )
                }
            }
        };
        let out = self.finish_mutated(run_res, mutated)?;
        if out.saw_any_ple {
            self.slot_mut().saw_ple_sideband = true;
        }
        let _ = out.final_pos;
        Ok(out.final_rsp)
    }

    /// Run full chunked prefill in `TailOutput` mode for `owner_id` (reusing exact live prefix
    /// or cached checkpoints and resetting the active slot automatically when switching turns or
    /// owners) and sample the initial token + draft window on the final stage.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_tail_output_for_owner(
        &mut self,
        owner_id: &str,
        prompt_tokens: &[u32],
        quant: WireDType,
        requested_taps: &[TapDescriptor],
        params: &LeaderSampleParams,
        max_draft_tokens: u32,
        aux_in: &[AuxBlock],
    ) -> anyhow::Result<StageOutputStepRsp> {
        self.prefill_tail_output_with_prefix_cache(
            owner_id,
            prompt_tokens,
            &[],
            quant,
            requested_taps,
            params,
            max_draft_tokens,
            aux_in,
            0,
        )
    }

    /// Convenience wrapper around `prefill_tail_output_for_owner` using the default anonymous owner.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_tail_output(
        &mut self,
        prompt_tokens: &[u32],
        quant: WireDType,
        requested_taps: &[TapDescriptor],
        params: &LeaderSampleParams,
        max_draft_tokens: u32,
        aux_in: &[AuxBlock],
    ) -> anyhow::Result<StageOutputStepRsp> {
        self.prefill_tail_output_for_owner(
            "",
            prompt_tokens,
            quant,
            requested_taps,
            params,
            max_draft_tokens,
            aux_in,
        )
    }
}
