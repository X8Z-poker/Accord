//! Multi-stage prefill chunk planning, `OpHeader` sequence allocation, and pipeline entry points.
//!
//! Inputs: token prompt slices, per-stage `max_chunk` caps, `PrefillOutMode`, and stage handles.
//! Outputs: macro-chunk token schedules, strictly monotonic `OpHeader` sequences, and re-exports
//! for core and TailOutput prefill pipelines.
//! Invariants: zero wire or scheduling behavior changes; `op_seq` increases monotonically per stage.

mod chunk_plan;
mod head_output;
mod head_output_pipeline;
mod head_pipeline;
pub(crate) mod sideband;
pub(crate) mod stage_exec;
mod tail_pipeline;
mod tail_subchunk;
mod tail_wire;

pub use chunk_plan::describe_prefill_subsplit;
pub(crate) use chunk_plan::{
    plan_multistage_prefill_chunk_sizes, prefill_pipeline_enabled, resolve_prefill_allow_subsplit,
    slice_tokens_by_sizes,
};
#[cfg(test)]
pub(crate) use chunk_plan::{
    PrefillSubsplitPolicy, parse_prefill_ramp_flag, parse_prefill_subsplit_policy,
    pipeline_chunk_cap, plan_multistage_prefill_chunk_sizes_inner,
    resolve_prefill_allow_subsplit_with,
};

pub(crate) use head_output::run_sequential_head_output_prefill;
pub(crate) use head_output_pipeline::run_multistage_head_output_prefill_pipeline;
pub(crate) use head_pipeline::run_multistage_prefill_pipeline;
pub(crate) use sideband::{is_sliceable_per_token_aux, slice_per_token_aux};
pub(crate) use stage_exec::{
    last_row_slice, run_one_prefill_stage_subchunked, run_tail_prefill_stages_subchunked,
};
pub(crate) use tail_pipeline::run_multistage_tail_output_prefill_pipeline;
pub(crate) use tail_wire::{
    TailOutputFinalStep, pack_remote_taps_into_aux, run_sequential_tail_output_prefill,
    tail_output_max_chunk_for_taps,
};

use crate::stage_client::ConnectedStage;
use accord_wire::{
    OP_FLAG_NO_HIDDEN_OUT, OP_FLAG_PREFILL_FINAL, OP_FLAG_TAIL_REDUCE, OpHeader, WireDType,
};
use anyhow::Context;

/// Hidden-state output reduction policy for a stage's prefill macro-chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillOutMode {
    /// Return all `n_tokens` rows (upstream stage, or final chunk when `tail_reduce == false`).
    Full,
    /// Return only the final row (`OP_FLAG_TAIL_REDUCE`) on the final sub-chunk; intermediate
    /// sub-chunks discard hidden output (`OP_FLAG_NO_HIDDEN_OUT` when supported, else `OP_FLAG_TAIL_REDUCE`).
    TailReduce { no_hidden_cap: bool },
    /// Discard hidden output for every sub-chunk (`OP_FLAG_NO_HIDDEN_OUT` when supported, else
    /// `OP_FLAG_TAIL_REDUCE`), avoiding wasted D2H, encoding, and LAN transfer on intermediate chunks.
    Discard { no_hidden_cap: bool },
}

impl PrefillOutMode {
    /// Compute the per-sub-chunk `(op_flags, sub_tail_reduce)` pair for `allocate_stage_prefill_headers`.
    #[inline]
    pub(crate) fn subchunk_flags(self, is_last_sub: bool) -> (u8, bool) {
        match self {
            Self::Full => (0, false),
            Self::TailReduce { no_hidden_cap } => {
                if is_last_sub {
                    (OP_FLAG_TAIL_REDUCE, true)
                } else if no_hidden_cap {
                    (OP_FLAG_NO_HIDDEN_OUT, false)
                } else {
                    (OP_FLAG_TAIL_REDUCE, true)
                }
            }
            Self::Discard { no_hidden_cap } => {
                if no_hidden_cap {
                    (OP_FLAG_NO_HIDDEN_OUT, false)
                } else {
                    (OP_FLAG_TAIL_REDUCE, true)
                }
            }
        }
    }

    /// Select output mode for the final stage of a prefill range.
    #[inline]
    pub(crate) fn for_final_stage(
        is_last_chunk: bool,
        tail_reduce_last_chunk: bool,
        no_hidden_cap: bool,
    ) -> Self {
        if !is_last_chunk {
            Self::Discard { no_hidden_cap }
        } else if tail_reduce_last_chunk {
            Self::TailReduce { no_hidden_cap }
        } else {
            Self::Full
        }
    }
}

/// Pre-allocated header and macro-chunk token sub-range for one per-stage sub-chunk RPC.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SubChunkPlan {
    pub(crate) hdr: OpHeader,
    pub(crate) off: usize,
    pub(crate) len: usize,
}

/// Detached `OpHeader` allocator borrowing only `op_seq` + immutable coordinator geometry so
/// `Stage 0` can allocate strictly monotonic `op_seq` headers while `stages[1..]` are borrowed
/// by scoped pipeline worker threads.
pub(crate) struct OpSeqAllocator<'a> {
    pub(super) plan_epoch: u64,
    pub(super) req_id: u64,
    op_seq: &'a mut u64,
    pub(super) active_slot: u16,
    pub(super) stage_max_chunks: Vec<usize>,
}

impl<'a> OpSeqAllocator<'a> {
    pub(crate) fn new(
        plan_epoch: u64,
        req_id: u64,
        op_seq: &'a mut u64,
        active_slot: u16,
        stage_max_chunks: Vec<usize>,
    ) -> Self {
        Self {
            plan_epoch,
            req_id,
            op_seq,
            active_slot,
            stage_max_chunks,
        }
    }

    pub(crate) fn from_parts(
        plan_epoch: u64,
        req_id: u64,
        op_seq: &'a mut u64,
        active_slot: u16,
        stages: &[ConnectedStage],
        max_chunk: u32,
    ) -> Self {
        let stage_max_chunks = stages
            .iter()
            .map(|s| (s.ready.max_chunk.min(max_chunk) as usize).max(1))
            .collect();
        Self::new(plan_epoch, req_id, op_seq, active_slot, stage_max_chunks)
    }

    pub(crate) fn next_op_header_at(
        &mut self,
        position: u32,
        dtype: WireDType,
        op_flags: u8,
    ) -> anyhow::Result<OpHeader> {
        *self.op_seq = self
            .op_seq
            .checked_add(1)
            .context("op_seq counter exhausted")?;
        Ok(OpHeader::new(
            self.plan_epoch,
            self.req_id,
            *self.op_seq,
            position,
            self.active_slot,
            dtype,
            op_flags,
        ))
    }

    pub(crate) fn allocate_stage_prefill_headers(
        &mut self,
        stage_idx: usize,
        pos: u32,
        block_len: usize,
        req_dtype: WireDType,
        out_mode: PrefillOutMode,
    ) -> anyhow::Result<Vec<(OpHeader, bool)>> {
        let c_s = self.stage_max_chunks[stage_idx].max(1);
        let n_subs = block_len.div_ceil(c_s).max(1);
        let mut headers = Vec::with_capacity(n_subs);
        for sub_idx in 0..n_subs {
            let off = sub_idx * c_s;
            let is_last_sub = sub_idx + 1 == n_subs;
            let (op_flags, sub_tail_reduce) = out_mode.subchunk_flags(is_last_sub);
            let sub_pos = pos
                .checked_add(u32::try_from(off).context("sub-chunk offset overflow")?)
                .context("sub-chunk pos overflow")?;
            let hdr = self.next_op_header_at(sub_pos, req_dtype, op_flags)?;
            headers.push((hdr, sub_tail_reduce));
        }
        Ok(headers)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn allocate_tail_prefill_headers(
        &mut self,
        n_tail: usize,
        pos: u32,
        block_len: usize,
        quant: WireDType,
        is_last_chunk: bool,
        tail_reduce_last_chunk: bool,
        tail_no_hidden: bool,
    ) -> anyhow::Result<Vec<Vec<(OpHeader, bool)>>> {
        let mut out = Vec::with_capacity(n_tail);
        for s in 0..n_tail {
            let mode = if s + 1 == n_tail {
                PrefillOutMode::for_final_stage(is_last_chunk, tail_reduce_last_chunk, tail_no_hidden)
            } else {
                PrefillOutMode::Full
            };
            out.push(self.allocate_stage_prefill_headers(s + 1, pos, block_len, quant, mode)?);
        }
        Ok(out)
    }

    pub(crate) fn allocate_tail_output_upstream_headers(
        &mut self,
        stage_idx: usize,
        pos: u32,
        block_len: usize,
        req_dtype: WireDType,
    ) -> anyhow::Result<Vec<SubChunkPlan>> {
        let c_s = self.stage_max_chunks[stage_idx].max(1);
        let n_subs = block_len.div_ceil(c_s).max(1);
        let mut out = Vec::with_capacity(n_subs);
        for sub_idx in 0..n_subs {
            let off = sub_idx * c_s;
            let len = (block_len - off).min(c_s);
            let sub_pos = pos
                .checked_add(u32::try_from(off).context("sub-chunk offset overflow")?)
                .context("sub-chunk pos overflow")?;
            let hdr = self.next_op_header_at(sub_pos, req_dtype, 0)?;
            out.push(SubChunkPlan { hdr, off, len });
        }
        Ok(out)
    }

    pub(crate) fn allocate_tail_output_final_headers(
        &mut self,
        stage_idx: usize,
        pos: u32,
        block_len: usize,
        req_dtype: WireDType,
        is_final_output_step: bool,
        tail_no_hidden: bool,
    ) -> anyhow::Result<Vec<SubChunkPlan>> {
        let c_s = self.stage_max_chunks[stage_idx].max(1);
        let n_subs = block_len.div_ceil(c_s).max(1);
        let mut out = Vec::with_capacity(n_subs);
        let discard_flag = if tail_no_hidden {
            OP_FLAG_NO_HIDDEN_OUT
        } else {
            OP_FLAG_TAIL_REDUCE
        };
        for sub_idx in 0..n_subs {
            let off = sub_idx * c_s;
            let len = (block_len - off).min(c_s);
            let is_last_sub = sub_idx + 1 == n_subs;
            let flags = if is_final_output_step && is_last_sub {
                OP_FLAG_PREFILL_FINAL
            } else {
                discard_flag
            };
            let sub_pos = pos
                .checked_add(u32::try_from(off).context("sub-chunk offset overflow")?)
                .context("sub-chunk pos overflow")?;
            let hdr = self.next_op_header_at(sub_pos, req_dtype, flags)?;
            out.push(SubChunkPlan { hdr, off, len });
        }
        Ok(out)
    }
}

pub(crate) fn compute_chunks_final_pos(start_pos: u32, chunks: &[&[u32]]) -> anyhow::Result<u32> {
    let mut pos = start_pos;
    for chunk in chunks {
        let n = u32::try_from(chunk.len()).context("prefill pos overflow")?;
        pos = pos.checked_add(n).context("prefill pos overflow")?;
    }
    Ok(pos)
}

pub(crate) fn join_worker_handles<'scope>(
    handles: Vec<std::thread::ScopedJoinHandle<'scope, anyhow::Result<()>>>,
    mut first_err: Option<anyhow::Error>,
) -> Option<anyhow::Error> {
    for h in handles {
        match h.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) if first_err.is_none() => first_err = Some(e),
            Err(_) if first_err.is_none() => {
                first_err = Some(anyhow::anyhow!("tail prefill worker thread panicked"));
            }
            _ => {}
        }
    }
    first_err
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordinator::Stage0Input;
    use crate::stage_client::ConnectedStage;
    use accord_wire::{AuxBlock, TapDescriptor, encode_rows};

    #[test]
    fn pipeline_chunk_cap_keeps_short_prompts_unsplit_and_splits_mid_length_multistage() {
        // Short prompts (< 1024 tokens, including pp512 ~551t) MUST NOT sub-split (avoids 2x H2D).
        assert_eq!(pipeline_chunk_cap(256, 1024, 2, true), 1024);
        assert_eq!(pipeline_chunk_cap(512, 1024, 2, true), 1024);
        assert_eq!(pipeline_chunk_cap(551, 2048, 2, true), 2048);
        assert_eq!(pipeline_chunk_cap(768, 1024, 2, true), 1024);
        assert_eq!(pipeline_chunk_cap(1023, 2048, 2, true), 2048);
        // >= n_stages * 512 ensures >= n_stages + 1 chunks for full stage overlap.
        assert_eq!(pipeline_chunk_cap(1024, 1024, 2, true), 342);
        assert_eq!(pipeline_chunk_cap(1024, 2048, 2, true), 342);
        assert_eq!(pipeline_chunk_cap(1866, 2048, 2, true), 622);
        assert_eq!(pipeline_chunk_cap(2048, 2048, 3, true), 512);
        assert_eq!(pipeline_chunk_cap(1536, 2048, 3, true), 384);
        assert_eq!(pipeline_chunk_cap(3000, 2048, 3, true), 750);
        // 3 stages with 1024 <= total < 1536 splits into 2 chunks (>= 512 each).
        assert_eq!(pipeline_chunk_cap(1200, 2048, 3, true), 600);
        // Already >= n_stages + 1 chunks at base_cap keeps base_cap.
        assert_eq!(pipeline_chunk_cap(7260, 2048, 2, true), 2048);
        // Single stage or pipeline disabled keep base_cap.
        assert_eq!(pipeline_chunk_cap(1024, 1024, 1, true), 1024);
        assert_eq!(pipeline_chunk_cap(1024, 1024, 2, false), 1024);
    }

    #[test]
    fn plan_multistage_prefill_chunk_sizes_handles_short_mid_and_ramped_long_prompts() {
        // Empty input.
        assert!(
            plan_multistage_prefill_chunk_sizes_inner(0, 2048, 2, true, true, true).is_empty()
        );

        // Short prompt (< 1024, e.g. pp512 = 551t): single chunk, no 2x H2D split.
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(551, 2048, 2, true, true, true),
            vec![551]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(1023, 2048, 2, true, true, true),
            vec![1023]
        );

        // Mid-length prompt (1024..2048): >= n_stages + 1 chunks when >= n_stages * 512.
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(1866, 2048, 2, true, true, true),
            vec![622, 622, 622]
        );

        // Ramp-up activates at >= 2048 even when total_tokens <= base_cap (pp2048/pp4096/pp8192).
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(2048, 2048, 2, true, true, true),
            vec![512, 768, 768]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(2048, 4096, 2, true, true, true),
            vec![512, 768, 768]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(4096, 4096, 2, true, true, true),
            vec![1024, 1536, 1536]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(8192, 8192, 2, true, true, true),
            vec![1024, 3584, 3584]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(8192, 8192, 3, true, true, true),
            vec![1024, 2390, 2390, 2388]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(3000, 2048, 2, true, true, true),
            vec![512, 1024, 1464]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(4096, 2048, 2, true, true, true),
            vec![512, 1024, 2048, 512]
        );

        // pp8192-scale prompt (7260 tokens, base_cap=2048): 512 -> 1024 -> 2048 -> 2048 -> 1628.
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(7260, 2048, 2, true, true, true),
            vec![512, 1024, 2048, 2048, 1628]
        );

        // Larger base_cap=4096 / 3072 / 8192.
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(7536, 4096, 2, true, true, true),
            vec![1024, 2048, 4096, 368]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(7536, 3072, 2, true, true, true),
            vec![768, 1536, 3072, 2160]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(5000, 4096, 2, true, true, true),
            vec![1024, 1988, 1988]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(12000, 4096, 2, true, true, true),
            vec![1024, 2048, 4096, 4096, 736]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(20000, 8192, 2, true, true, true),
            vec![1024, 4096, 8192, 6688]
        );

        // Ramp disabled (ACCORD_PREFILL_RAMP=0), single stage, pipeline off, or small base_cap (< 1024).
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(7260, 2048, 2, true, false, true),
            vec![2048, 2048, 2048, 1116]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(7260, 2048, 1, true, true, true),
            vec![2048, 2048, 2048, 1116]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(7260, 2048, 2, false, true, true),
            vec![2048, 2048, 2048, 1116]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(2048, 512, 2, true, true, true),
            vec![512, 512, 512, 512]
        );

        // Exhaustive invariant sweep: sum == total_tokens, every chunk in 1..=base_cap,
        // and >= n_stages + 1 chunks whenever allow_subsplit && pipeline_on && n_stages >= 2 && total >= n_stages * 512.
        for base_cap in [1usize, 16, 512, 1024, 2048, 4096, 8192] {
            for total in [
                1usize, 7, 511, 512, 551, 1023, 1024, 1500, 1536, 2048, 4096, 5635, 7260, 8192,
                16384,
            ] {
                for n_stages in [1usize, 2, 3, 4] {
                    for pipeline_on in [false, true] {
                        for ramp_on in [false, true] {
                            let sizes = plan_multistage_prefill_chunk_sizes_inner(
                                total,
                                base_cap,
                                n_stages,
                                pipeline_on,
                                ramp_on,
                                true,
                            );
                            let sum: usize = sizes.iter().sum();
                            assert_eq!(sum, total);
                            assert!(sizes.iter().all(|&s| s >= 1 && s <= base_cap));
                            if pipeline_on && n_stages >= 2 && total >= n_stages * 512 {
                                assert!(
                                    sizes.len() >= n_stages + 1,
                                    "expected >= {} chunks for total={total} cap={base_cap} n={n_stages} ramp={ramp_on}, got {:?}",
                                    n_stages + 1,
                                    sizes
                                );
                            }
                            if ramp_on
                                && pipeline_on
                                && n_stages >= 2
                                && base_cap >= 1024
                                && total >= 2048
                            {
                                assert!(
                                    sizes[0] <= 1024 && sizes[0] < total / 2,
                                    "expected ramp-up first chunk for total={total} cap={base_cap} n={n_stages}, got {:?}",
                                    sizes
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn disk_spill_disables_forced_subsplit_while_preserving_natural_multichunk_pipeline() {
        // Policy env parsing: auto (default/unknown), on, off.
        assert_eq!(parse_prefill_subsplit_policy(None), PrefillSubsplitPolicy::Auto);
        assert_eq!(parse_prefill_subsplit_policy(Some("auto")), PrefillSubsplitPolicy::Auto);
        assert_eq!(parse_prefill_subsplit_policy(Some(" AUTO ")), PrefillSubsplitPolicy::Auto);
        assert_eq!(parse_prefill_subsplit_policy(Some("bogus")), PrefillSubsplitPolicy::Auto);
        for v in ["1", "true", "ON", " yes "] {
            assert_eq!(parse_prefill_subsplit_policy(Some(v)), PrefillSubsplitPolicy::On);
        }
        for v in ["0", "false", "OFF", " no "] {
            assert_eq!(parse_prefill_subsplit_policy(Some(v)), PrefillSubsplitPolicy::Off);
        }

        // Precedence of Auto/On/Off against any_stage_disk_spill.
        assert!(resolve_prefill_allow_subsplit_with(PrefillSubsplitPolicy::Auto, false));
        assert!(!resolve_prefill_allow_subsplit_with(PrefillSubsplitPolicy::Auto, true));
        assert!(resolve_prefill_allow_subsplit_with(PrefillSubsplitPolicy::On, false));
        assert!(resolve_prefill_allow_subsplit_with(PrefillSubsplitPolicy::On, true));
        assert!(!resolve_prefill_allow_subsplit_with(PrefillSubsplitPolicy::Off, false));
        assert!(!resolve_prefill_allow_subsplit_with(PrefillSubsplitPolicy::Off, true));

        // allow_subsplit = false keeps prompts <= base_cap (8192) as a single chunk (1 cold scan).
        for total in [1494usize, 2956, 5888, 8192] {
            for n_stages in [2usize, 3] {
                assert_eq!(
                    plan_multistage_prefill_chunk_sizes_inner(total, 8192, n_stages, true, true, false),
                    vec![total]
                );
            }
        }

        // Prompts > base_cap split cleanly at base_cap (chunks.len() >= 2 -> still pipelined!).
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(10897, 8192, 2, true, true, false),
            vec![8192, 2705]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(10897, 8192, 3, true, true, false),
            vec![8192, 2705]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(20000, 8192, 2, true, true, false),
            vec![8192, 8192, 3616]
        );

        // allow_subsplit = true retains exact ramp-up + n_stages + 1 sub-splitting.
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(8192, 8192, 2, true, true, true),
            vec![1024, 3584, 3584]
        );
        assert_eq!(
            plan_multistage_prefill_chunk_sizes_inner(1494, 8192, 2, true, true, true),
            vec![498, 498, 498]
        );
    }

    #[test]
    fn ramped_standard_multistage_prefill_preserves_pos_and_bit_exact_parity() {
        use crate::coordinator::{ClusterCoordinator, PipelineRoutingMode, StageConnectTarget};
        use crate::ref_backend::ReferenceStageBackend;
        use crate::vault_cache::{ClusterManifest, ManifestBody, ManifestStageSpec};
        use crate::worker::{StageWorkerConfig, StageWorkerSession};
        use accord_wire::{
            ACRD_VERSION, ActivationQuant, AuthenticatedChannel, PeerCredentialPolicy, ReplayGuard,
            StageRole, hex_encode_32, sha256,
        };
        use std::collections::BTreeMap;
        use std::net::TcpListener;
        use std::thread;
        use std::time::Duration;

        assert!(parse_prefill_ramp_flag(None));
        assert!(parse_prefill_ramp_flag(Some("1")));
        assert!(parse_prefill_ramp_flag(Some("true")));
        assert!(!parse_prefill_ramp_flag(Some("0")));
        assert!(!parse_prefill_ramp_flag(Some("false")));
        assert!(!parse_prefill_ramp_flag(Some("OFF")));
        assert!(!parse_prefill_ramp_flag(Some(" no ")));

        let run_std_pipe = |ramp_on: bool| {
            let sha0 = sha256(b"ramp-std-0");
            let sha1 = sha256(b"ramp-std-1");
            let manifest = ClusterManifest::from_body(ManifestBody {
                protocol_version: ACRD_VERSION,
                model_id: "ramp-std-test".into(),
                arch: "qwen4exp".into(),
                source_shard_digests: vec![hex_encode_32(&sha0)],
                auxiliary_digests: BTreeMap::new(),
                hidden_dim: 32,
                hc_n: 1,
                wire_quant: ActivationQuant::Q8_0,
                stages: vec![
                    ManifestStageSpec {
                        stage_id: 0,
                        island_id: "host".into(),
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
                        island_id: "w1".into(),
                        unit_id: "cpu0".into(),
                        role: StageRole::Tail,
                        first_layer: 2,
                        end_layer: 4,
                        slice_sha256: hex_encode_32(&sha1),
                        owned_tap_layers: vec![3],
                        disk_spill: false,
                    },
                ],
            })
            .unwrap();
            let mid = manifest.manifest_id;
            let s0 = b"ramp-std-sec-0-head-padding-32by".to_vec();
            let s1 = b"ramp-std-sec-1-tail-padding-32by".to_vec();

            let spawn = |stage_id: u16,
                         responder_id: &'static str,
                         role: StageRole,
                         first: u32,
                         end: u32,
                         slice_sha: [u8; 32],
                         taps: Vec<u32>,
                         secret: Vec<u8>| {
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let addr = listener.local_addr().unwrap();
                let handle = thread::spawn(move || -> anyhow::Result<()> {
                    let (stream, _) = listener.accept()?;
                    let cfg = StageWorkerConfig {
                        stage_id,
                        role,
                        first_layer: first,
                        end_layer: end,
                        slice_sha256: slice_sha,
                        manifest_id: mid,
                        initial_plan_epoch: 1,
                        hidden_dim: 32,
                        hc_n: 1,
                        max_chunk: 2048,
                        max_window: 4,
                        max_slots: 1,
                        owned_tap_layers: taps,
                    };
                    let bounds = cfg.frame_bounds()?;
                    let policy = PeerCredentialPolicy::host_to_stage("host", responder_id, role);
                    let mut replay = ReplayGuard::new(64);
                    let mut ch = AuthenticatedChannel::accept_responder(
                        stream,
                        &secret,
                        &policy,
                        bounds,
                        &mut replay,
                    )?;
                    let mut session = StageWorkerSession::new(
                        cfg,
                        ReferenceStageBackend::new(stage_id as u8, first, end, 32),
                    );
                    session.serve(&mut ch)
                });
                (addr, handle)
            };

            let (a0, h0) = spawn(0, "host.s0", StageRole::Head, 0, 2, sha0, vec![], s0.clone());
            let (a1, h1) = spawn(1, "w1.s1", StageRole::Tail, 2, 4, sha1, vec![3], s1.clone());
            let targets = vec![
                StageConnectTarget::tcp(0, "host", "host.s0", StageRole::Head, a0, s0),
                StageConnectTarget::tcp(1, "w1", "w1.s1", StageRole::Tail, a1, s1),
            ];
            let mut coord = ClusterCoordinator::connect(
                "host",
                manifest,
                1,
                &targets,
                PipelineRoutingMode::HostRelay,
                2048,
                4,
                Duration::from_secs(5),
            )
            .unwrap();
            let taps = vec![TapDescriptor {
                layer_id: 3,
                tap_order: 0,
                dtype: ActivationQuant::Q8_0,
                owner_stage_id: 1,
                tap_width: 32,
                n_rows: 1,
            }];
            let prompt: Vec<u32> = (0..7260u32).map(|i| 100 + (i % 97)).collect();
            let sizes =
                plan_multistage_prefill_chunk_sizes_inner(7260, 2048, 2, true, ramp_on, true);
            let chunks = slice_tokens_by_sizes(&prompt, &sizes);
            let ple_rows: Vec<f32> = (0..(7260 * 32)).map(|i| ((i % 29) as f32) * 0.05).collect();
            let mut ple_enc = Vec::new();
            encode_rows(WireDType::F32, &ple_rows, 7260, 32, &mut ple_enc).unwrap();
            let aux = vec![AuxBlock {
                kind: accord_wire::AuxKind::Ple,
                dtype: WireDType::F32,
                aux_flags: 0,
                target_layer: 0,
                dim0: 7260,
                dim1: 32,
                data: ple_enc,
            }];
            let mut op_seq = 0u64;
            let mut alloc = OpSeqAllocator::new(1, 2, &mut op_seq, 0, vec![2048, 2048]);
            let (res, mutated) = run_multistage_prefill_pipeline::<fn(&[u32], usize) -> Vec<f32>>(
                &mut coord.stages,
                &mut alloc,
                &coord.cancel_token,
                &prompt,
                &chunks,
                0,
                32,
                32,
                32,
                Stage0Input::HeadInPlace,
                WireDType::Q8_0,
                &taps,
                &aux,
                true,
                true,
            );
            assert!(mutated);
            let out = res.unwrap();
            assert_eq!(out.final_pos, 7260);
            assert_eq!(out.last_rows, 1);
            coord.shutdown_all();
            h0.join().unwrap().unwrap();
            h1.join().unwrap().unwrap();
            out.last_hidden_encoded
        };
        assert_eq!(run_std_pipe(true), run_std_pipe(false));
    }

    #[test]
    fn tail_output_max_chunk_for_taps_clamps_to_aux_limit() {
        use crate::coordinator::StageConnectTarget;
        use crate::vault_cache::ManifestStageSpec;
        use accord_wire::{MAX_AUX_TOTAL_BYTES, ReadyAck, StageRole};
        use std::net::{IpAddr, Ipv4Addr, SocketAddr};

        let make_stage = |stage_id: u16, role: StageRole, taps: Vec<u32>| ConnectedStage {
            target: StageConnectTarget::tcp(
                stage_id,
                "isl",
                format!("s{stage_id}"),
                role,
                SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 9000 + stage_id),
                vec![0u8; 32],
            ),
            spec: ManifestStageSpec {
                stage_id,
                island_id: "isl".into(),
                unit_id: "gpu0".into(),
                role,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: "00".repeat(32),
                owned_tap_layers: taps.clone(),
                disk_spill: false,
            },
            ready: ReadyAck {
                stage_id,
                role,
                max_slots: 1,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: [0u8; 32],
                manifest_id: [0u8; 32],
                plan_epoch: 1,
                capabilities: 0,
                hidden_dim: 4096,
                hc_n: 1,
                max_chunk: 2048,
                max_window: 8,
                owned_tap_layers: taps,
            },
            channel: None,
            resident_ram_bytes: 0,
            last_verified_epoch: 1,
            highest_dispatched_reset_epoch: None,
        };

        let stages = vec![
            make_stage(0, StageRole::Head, vec![1, 2, 3]),
            make_stage(1, StageRole::Stage, vec![4, 5]),
            make_stage(2, StageRole::Tail, vec![]),
        ];
        // 5 F32 taps x 4096 width = 81,920 B/tok -> 16 MiB / 81,920 = 204 tokens/chunk.
        let taps: Vec<TapDescriptor> = (1..=5u32)
            .enumerate()
            .map(|(i, layer_id)| TapDescriptor {
                layer_id,
                tap_order: i as u8,
                dtype: WireDType::F32,
                owner_stage_id: if layer_id <= 3 { 0 } else { 1 },
                tap_width: 4096,
                n_rows: 1,
            })
            .collect();
        let cap = tail_output_max_chunk_for_taps(&stages, &taps, &[], false, 2048).unwrap();
        assert_eq!(cap, MAX_AUX_TOTAL_BYTES / (5 * 4096 * 4));
        assert_eq!(cap, 204);
        assert_eq!(
            tail_output_max_chunk_for_taps(&stages, &[], &[], false, 2048).unwrap(),
            2048
        );
    }
}
