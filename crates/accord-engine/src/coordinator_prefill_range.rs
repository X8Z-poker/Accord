//! `ClusterCoordinator` range-level prefill dispatch and per-stage sub-chunk header allocation.
//!
//! Inputs: contiguous prompt token ranges, `Stage0Input`, quant, taps, and aux sidebands.
//! Outputs: decoded final hidden rows, raw encoded rows, taps, and aux blocks across all stages.
//! Invariants: selects pipelined vs sequential execution identically and taints on post-mutation errors.

use crate::coordinator::{ClusterCoordinator, Stage0Input};
use crate::prefill::{OpSeqAllocator, PrefillOutMode};
use crate::stage_client::decode_taps;
use accord_wire::{
    AuxBlock, CAP_NO_HIDDEN_OUT, OpHeader, TapBlock, TapDescriptor, WireDType, decode_rows,
    encode_rows,
};
use anyhow::{Context, ensure};

impl ClusterCoordinator {
    pub(crate) fn allocate_stage_prefill_headers(
        &mut self,
        stage_idx: usize,
        pos: u32,
        block_len: usize,
        req_dtype: WireDType,
        out_mode: PrefillOutMode,
    ) -> anyhow::Result<Vec<(OpHeader, bool)>> {
        let mut alloc = OpSeqAllocator::from_parts(
            self.plan_epoch,
            self.req_id,
            &mut self.op_seq,
            self.active_slot,
            &self.stages,
            self.max_chunk,
        );
        alloc.allocate_stage_prefill_headers(stage_idx, pos, block_len, req_dtype, out_mode)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn prefill_range_inner<F>(
        &mut self,
        tokens: &[u32],
        mut pos: u32,
        row_width: usize,
        mut stage0_in: Stage0Input<'_, F>,
        quant: WireDType,
        requested_taps: &[TapDescriptor],
        aux_in: &[AuxBlock],
        tail_reduce_last_chunk: bool,
    ) -> anyhow::Result<(
        Vec<f32>,
        Vec<u8>,
        u32,
        Vec<(TapDescriptor, Vec<f32>)>,
        Vec<TapBlock>,
        Vec<AuxBlock>,
    )>
    where
        F: FnMut(&[u32], usize) -> Vec<f32>,
    {
        let row_width_u32 = u32::try_from(row_width).context("row_width exceeds u32::MAX")?;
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
        let aux_sliceable =
            crate::prefill::is_sliceable_per_token_aux(aux_in, tokens.len());
        let base_cap = if aux_in.is_empty() || aux_sliceable {
            max_stage_chunk
        } else {
            min_stage_chunk
        };
        let hidden_dim = self.manifest.body.hidden_dim;
        let pipeline_on = crate::prefill::prefill_pipeline_enabled();
        let any_stage_disk_spill = self.manifest.body.stages.iter().any(|s| s.disk_spill);
        let allow_subsplit = crate::prefill::resolve_prefill_allow_subsplit(any_stage_disk_spill);
        let chunks: Vec<&[u32]> = if aux_in.is_empty() || aux_sliceable {
            let sizes = crate::prefill::plan_multistage_prefill_chunk_sizes(
                tokens.len(),
                base_cap,
                self.stages.len(),
                pipeline_on,
                allow_subsplit,
            );
            crate::prefill::slice_tokens_by_sizes(tokens, &sizes)
        } else {
            tokens.chunks(base_cap).collect()
        };

        let (last_hidden_encoded, last_rows, last_tap_blocks, last_aux) =
            if self.stages.len() >= 2 && pipeline_on && chunks.len() >= 2 {
                let mut alloc = OpSeqAllocator::from_parts(
                    self.plan_epoch,
                    self.req_id,
                    &mut self.op_seq,
                    self.active_slot,
                    &self.stages,
                    self.max_chunk,
                );
                let (pipe_res, mutated) = crate::prefill::run_multistage_prefill_pipeline(
                    &mut self.stages,
                    &mut alloc,
                    &self.cancel_token,
                    tokens,
                    &chunks,
                    pos,
                    row_width,
                    row_width_u32,
                    hidden_dim,
                    stage0_in,
                    quant,
                    requested_taps,
                    aux_in,
                    aux_sliceable,
                    tail_reduce_last_chunk,
                );
                let pipe_out = self.finish_mutated(pipe_res, mutated)?;
                let slot = self.slot_mut();
                if pipe_out.saw_any_ple {
                    slot.saw_ple_sideband = true;
                }
                slot.forwarded_pos = pipe_out.final_pos;
                slot.committed_tokens.extend_from_slice(tokens);
                (
                    pipe_out.last_hidden_encoded,
                    pipe_out.last_rows,
                    pipe_out.last_tap_blocks,
                    pipe_out.last_aux,
                )
            } else {
                let mut last_hidden_encoded = Vec::new();
                let mut last_rows = 0u32;
                let mut last_tap_blocks = Vec::new();
                let mut last_aux = Vec::new();
                let mut macro_off = 0usize;

                for (chunk_idx, chunk) in chunks.iter().enumerate() {
                    let is_last_chunk = chunk_idx + 1 == chunks.len();
                    let n_tokens = u32::try_from(chunk.len()).context("chunk len overflow")?;
                    let next_pos = pos.checked_add(n_tokens).context("prefill pos overflow")?;
                    let mut cur_hidden_enc = Vec::new();
                    let mut cur_aux = Vec::new();
                    let mut cur_rows = n_tokens;
                    let mut chunk_tap_blocks = Vec::new();
                    let mut mutated = false;

                    let stage_res = (|| -> anyhow::Result<()> {
                        ensure!(!self.cancel_token.is_cancelled(), "prefill cancelled mid-chunk");
                        let stage0_hidden = match &mut stage0_in {
                            Stage0Input::HostEmbed(embed_fn) => {
                                let h = embed_fn(chunk, row_width);
                                let mut enc = Vec::new();
                                encode_rows(quant, &h, n_tokens as usize, row_width, &mut enc)?;
                                Some(enc)
                            }
                            Stage0Input::HeadInPlace => None,
                        };
                        let stage0_aux = if !aux_in.is_empty() && aux_sliceable {
                            crate::prefill::slice_per_token_aux(
                                aux_in,
                                macro_off,
                                chunk.len(),
                                tokens.len(),
                            )?
                        } else {
                            aux_in.to_vec()
                        };
                        let final_no_hidden = self
                            .stages
                            .last()
                            .is_some_and(|st| (st.ready.capabilities & CAP_NO_HIDDEN_OUT) != 0);
                        let head_mode = if self.stages.len() == 1 {
                            PrefillOutMode::for_final_stage(
                                is_last_chunk,
                                tail_reduce_last_chunk,
                                final_no_hidden,
                            )
                        } else {
                            PrefillOutMode::Full
                        };
                        let req_dtype = if stage0_hidden.is_none() {
                            WireDType::None
                        } else {
                            quant
                        };
                        let head_headers = self.allocate_stage_prefill_headers(
                            0,
                            pos,
                            chunk.len(),
                            req_dtype,
                            head_mode,
                        )?;
                        let cancel = &self.cancel_token;
                        mutated = true;
                        let (h0, aux0, rows0, taps0, saw_ple) =
                            crate::prefill::run_one_prefill_stage_subchunked(
                                &mut self.stages[0],
                                &head_headers,
                                cancel,
                                pos,
                                chunk,
                                stage0_hidden,
                                stage0_aux,
                                row_width_u32,
                                hidden_dim,
                                quant,
                                requested_taps,
                            )?;
                        if saw_ple {
                            self.slot_mut().saw_ple_sideband = true;
                        }
                        chunk_tap_blocks.extend(taps0);

                        if self.stages.len() == 1 {
                            cur_hidden_enc = h0;
                            cur_aux = aux0;
                            cur_rows = rows0;
                        } else {
                            let n_tail = self.stages.len() - 1;
                            let tail_headers = {
                                let mut alloc = OpSeqAllocator::from_parts(
                                    self.plan_epoch,
                                    self.req_id,
                                    &mut self.op_seq,
                                    self.active_slot,
                                    &self.stages,
                                    self.max_chunk,
                                );
                                alloc.allocate_tail_prefill_headers(
                                    n_tail,
                                    pos,
                                    chunk.len(),
                                    quant,
                                    is_last_chunk,
                                    tail_reduce_last_chunk,
                                    final_no_hidden,
                                )?
                            };
                            let cancel = &self.cancel_token;
                            let (th, taux, trows, ttaps, tsaw) =
                                crate::prefill::run_tail_prefill_stages_subchunked(
                                    &mut self.stages[1..],
                                    &tail_headers,
                                    cancel,
                                    pos,
                                    chunk,
                                    h0,
                                    aux0,
                                    row_width_u32,
                                    hidden_dim,
                                    quant,
                                    requested_taps,
                                )?;
                            if tsaw {
                                self.slot_mut().saw_ple_sideband = true;
                            }
                            cur_hidden_enc = th;
                            cur_aux = taux;
                            cur_rows = trows;
                            chunk_tap_blocks.extend(ttaps);
                        }
                        Ok(())
                    })();

                    self.finish_mutated(stage_res, mutated)?;

                    pos = next_pos;
                    macro_off += chunk.len();
                    let slot = self.slot_mut();
                    slot.forwarded_pos = pos;
                    slot.committed_tokens.extend_from_slice(chunk);
                    last_hidden_encoded = cur_hidden_enc;
                    last_rows = cur_rows;
                    last_tap_blocks = chunk_tap_blocks;
                    last_aux = cur_aux;
                }
                (last_hidden_encoded, last_rows, last_tap_blocks, last_aux)
            };

        let mut last_hidden = vec![0.0f32; (last_rows as usize) * row_width];
        decode_rows(
            quant,
            &last_hidden_encoded,
            last_rows as usize,
            row_width,
            &mut last_hidden,
        )?;
        let mut last_taps = Vec::with_capacity(last_tap_blocks.len());
        decode_taps(&last_tap_blocks, &mut last_taps)?;
        Ok((
            last_hidden,
            last_hidden_encoded,
            last_rows,
            last_taps,
            last_tap_blocks,
            last_aux,
        ))
    }
}
