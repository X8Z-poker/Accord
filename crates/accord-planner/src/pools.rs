//! Four-pool per-slice accounting, checked `u128` prefix sums, loop-range atomicity checks,
//! dynamic VRAM scratch estimation, and distributive service-time evaluation.

use crate::gguf_size::{estimate_slice_bytes_from_summary, estimate_slice_gguf_bytes};
use crate::hardware::ResolvedStageSpec;
use crate::types::{ComputeBacking, DetailedPlanOptions, FourPoolUsage};
use accord_gguf::{ModelSummary, ParsedShard, SliceRole, SliceSizeIndex};
use anyhow::{Context, ensure};

/// Time scale in attoseconds per second (`10^18` = 1 s, `10^15` = 1 ms, `10^9` = 1 ns).
/// Multiplying `bytes * (TIME_SCALE_AT / bw_bps)` satisfies integer distributivity so
/// equal-bandwidth stages have zero rounding drift across split points.
pub(crate) const TIME_SCALE_AT: u128 = 1_000_000_000_000_000_000;

/// Per-layer device pre-window snapshot & recurrent/SSM/QSA scratch estimate in bytes.
pub fn estimate_snapshot_bytes_per_layer(model: &ModelSummary) -> u64 {
    const MIB: u64 = 1024 * 1024;
    let hidden = (model.hidden_dim as u64).max(1024);
    let hc_n = (model.hc_n as u64).max(1);
    hidden.saturating_mul(hc_n).saturating_mul(256).max(2 * MIB)
}

/// Fixed per-stage device VRAM scratch (activation micro-batch + FlashAttention-aware linear
/// workspace), excluding per-layer snapshot buffers which scale with each stage's `(b - a)` count.
pub fn estimate_device_base_scratch_bytes(
    model: &ModelSummary,
    ctx_len: usize,
    max_chunk: u32,
) -> u64 {
    const MIB: u64 = 1024 * 1024;
    let row_elems = (model.hidden_dim as u64).max(1024).saturating_mul((model.hc_n as u64).max(1));
    let chunk = (max_chunk as u64).max(1);
    let ctx = (ctx_len as u64).max(64);
    // Active micro-batch (<= 1024 tokens) takes ~64 B/elem; excess tokens hold ~16 B/elem staging.
    let active = chunk.min(1024);
    let staged = chunk.saturating_sub(active);
    let batch_scratch = active.saturating_mul(row_elems).saturating_mul(64)
        .saturating_add(staged.saturating_mul(row_elems).saturating_mul(16));
    // FlashAttention workspace scales linearly as O(chunk + ctx), avoiding quadratic O(chunk * ctx).
    let ctx_scratch = ctx.div_ceil(4096).saturating_mul(8 * MIB)
        .saturating_add(chunk.saturating_mul(4096));
    let total = (128 * MIB).saturating_add(batch_scratch).saturating_add(ctx_scratch);
    total.div_ceil(16 * MIB).saturating_mul(16 * MIB)
}

/// Dynamically estimate full-model device VRAM scratch & pre-window snapshot bytes from
/// `ModelSummary` (`hidden_dim`, `hc_n`, `n_layers`), context length, and prefill chunk size.
pub fn estimate_device_scratch_and_snapshot_bytes(
    model: &ModelSummary,
    ctx_len: usize,
    max_chunk: u32,
) -> u64 {
    const MIB: u64 = 1024 * 1024;
    let layers = (model.n_layers as u64).max(1);
    let total = estimate_device_base_scratch_bytes(model, ctx_len, max_chunk)
        .saturating_add(layers.saturating_mul(estimate_snapshot_bytes_per_layer(model)));
    let gran = 16 * MIB;
    total.div_ceil(gran).saturating_mul(gran)
}

/// Checked `u128` prefix sums over `0..=n_layers` so no prefix can ever saturate and erase
/// later layers' weights, KV state, or compute work.
pub(crate) struct ModelPrefixSums {
    pub dense: Vec<u128>,
    pub experts: Vec<u128>,
    pub kv: Vec<u128>,
    pub work: Vec<u128>,
    pub loop_range: Option<(usize, usize)>,
    pub loop_visits: u32,
    pub min_leader_end_layer: usize,
    pub total_work: u128,
    pub slice_sizes: Option<SliceSizeIndex>,
}

/// Evaluation result for assigning contiguous layers `[a..b)` to one compute stage.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StageEval {
    pub pools: FourPoolUsage,
    pub vram_used: u64,
    /// RAM drawn from bound `sys_ram` units (MoE overflow + dictionary overflow + UMA/CPU resident).
    pub bound_ram_used: u64,
    /// Host-side staging/snapshot bytes charged directly to the island's physical RAM pool.
    pub host_staging_used: u64,
    /// Total bytes charged against the parent Island's physical RAM pool.
    pub physical_pool_charge: u64,
    pub cache_disk_used: u64,
    pub compute_work: u128,
    /// Avoidable slow-pool (Host DDR4) spill bytes for Criterion 2.
    pub slow_spill_bytes: u128,
    /// Estimated compute/memory service time in attoseconds (`TIME_SCALE_AT` = 1s) for Criterion 3.
    pub service_time_at: u128,
}

pub(crate) fn build_prefix_sums(
    model: &ModelSummary,
    shards: Option<&[ParsedShard]>,
    loop_range: Option<(usize, usize)>,
    loop_visits: u32,
    opts: &DetailedPlanOptions,
) -> anyhow::Result<ModelPrefixSums> {
    ensure!(model.n_layers > 0, "model has 0 layers");
    ensure!(
        model.layers.len() == model.n_layers,
        "model.layers length ({}) != model.n_layers ({})",
        model.layers.len(),
        model.n_layers
    );
    ensure!(
        model.is_complete_model(),
        "model appears incomplete or is a partial stage slice (requires head_and_embed_bytes > 0 and dense_bytes > 0 on all {} layers); pass a complete model to the planner",
        model.n_layers
    );
    if opts.external_drafter_required {
        ensure!(
            opts.external_drafter_bytes > 0,
            "external drafter is required, but external_drafter_bytes is 0 (unavailable)"
        );
    }

    let eff_visits = if let Some((ls, le)) = loop_range {
        ensure!(
            ls < le && le <= model.n_layers,
            "invalid loop_range ({ls}..{le}) for n_layers = {}",
            model.n_layers
        );
        ensure!(
            loop_visits >= 1,
            "loop_visits must be >= 1 when loop_range is present (got {loop_visits})"
        );
        loop_visits
    } else {
        ensure!(
            loop_visits == 1,
            "loop_visits must be 1 when loop_range is None (got {loop_visits})"
        );
        1
    };

    if let Some(max_ple) = model.max_ple_layer {
        ensure!(
            max_ple < model.n_layers,
            "invalid max_ple_layer ({max_ple}) for n_layers = {}",
            model.n_layers
        );
    }
    let min_leader_end_layer = if model.dictionary_table_bytes > 0 {
        model
            .max_ple_layer
            .and_then(|m| m.checked_add(1))
            .unwrap_or(1)
            .max(1)
    } else {
        1
    };

    let n = model.n_layers;
    let mut dense = vec![0u128; n + 1];
    let mut experts = vec![0u128; n + 1];
    let mut kv = vec![0u128; n + 1];
    let mut work = vec![0u128; n + 1];

    for (idx, layer) in model.layers.iter().enumerate() {
        let visits = match loop_range {
            Some((ls, le)) if idx >= ls && idx < le => eff_visits as u128,
            _ => 1u128,
        };
        let layer_dense = layer.dense_bytes as u128;
        let layer_experts = layer.routed_expert_bytes as u128;
        let layer_total = layer_dense
            .checked_add(layer_experts)
            .context("layer byte total overflow")?;
        let layer_kv = (opts.per_visit_kv_bytes as u128)
            .checked_mul(visits)
            .context("per-visit KV state multiplication overflow")?;
        let base_work = layer_total
            .checked_add(opts.per_visit_kv_bytes as u128)
            .context("layer compute work overflow")?
            .max(1);
        let layer_work = base_work
            .checked_mul(visits)
            .context("loop compute work multiplication overflow")?;

        dense[idx + 1] = dense[idx]
            .checked_add(layer_dense)
            .context("dense prefix sum overflow")?;
        experts[idx + 1] = experts[idx]
            .checked_add(layer_experts)
            .context("expert prefix sum overflow")?;
        kv[idx + 1] = kv[idx]
            .checked_add(layer_kv)
            .context("KV prefix sum overflow")?;
        work[idx + 1] = work[idx]
            .checked_add(layer_work)
            .context("work prefix sum overflow")?;
    }

    let total_work = (model.effective_embed_bytes() as u128)
        .checked_add(model.effective_output_head_bytes() as u128)
        .and_then(|v| v.checked_add(opts.external_drafter_bytes as u128))
        .and_then(|v| v.checked_add(work[n]))
        .context("total compute work overflow")?
        .max(1);

    let slice_sizes = match shards {
        Some(sh) => Some(SliceSizeIndex::build(sh, model.n_layers)?),
        None => None,
    };

    Ok(ModelPrefixSums {
        dense,
        experts,
        kv,
        work,
        loop_range,
        loop_visits: eff_visits,
        min_leader_end_layer,
        total_work,
        slice_sizes,
    })
}

/// Returns `true` iff layer boundary `k` does NOT split inside an atomic `[loop_start..loop_end)` range.
#[inline]
pub(crate) fn is_valid_boundary(k: usize, loop_range: Option<(usize, usize)>) -> bool {
    match loop_range {
        Some((ls, le)) => !(ls < k && k < le),
        None => true,
    }
}

/// Evaluate exact 4-pool placement, slow-pool spill, and distributive service time for `[a..b)`.
pub(crate) fn evaluate_stage_slice(
    stage: &ResolvedStageSpec,
    a: usize,
    b: usize,
    model: &ModelSummary,
    shards: Option<&[ParsedShard]>,
    prefix: &ModelPrefixSums,
    opts: &DetailedPlanOptions,
) -> Option<StageEval> {
    if a > b || !is_valid_boundary(a, prefix.loop_range) || !is_valid_boundary(b, prefix.loop_range)
    {
        return None;
    }

    if stage.is_leader && (a != 0 || b < prefix.min_leader_end_layer) {
        return None;
    }

    if a == b {
        return Some(StageEval {
            pools: FourPoolUsage::default(),
            vram_used: 0,
            bound_ram_used: 0,
            host_staging_used: 0,
            physical_pool_charge: 0,
            cache_disk_used: 0,
            compute_work: 0,
            slow_spill_bytes: 0,
            service_time_at: 0,
        });
    }

    let is_head = a == 0;
    let is_tail = b == model.n_layers;
    let owns_output = if opts.output_at_head { is_head } else { is_tail };

    let embed_bytes = if is_head {
        model.effective_embed_bytes()
    } else {
        0
    };
    let output_head_bytes = if owns_output {
        model.effective_tail_output_bytes(is_head)
    } else {
        0
    };
    let head_or_tail_bytes = embed_bytes.checked_add(output_head_bytes)?;
    let ext_drafter = if owns_output {
        opts.external_drafter_bytes
    } else {
        0
    };
    let dict_bytes = if is_head {
        model.dictionary_table_bytes
    } else {
        0
    };

    let dense_bytes = u64::try_from(prefix.dense[b] - prefix.dense[a]).ok()?;
    let expert_bytes = u64::try_from(prefix.experts[b] - prefix.experts[a]).ok()?;
    let kv_bytes = u64::try_from(prefix.kv[b] - prefix.kv[a]).ok()?;

    let stage_layers = (b - a) as u64;
    let base_scratch = if stage.backing == ComputeBacking::CpuRam {
        opts.device_scratch_and_snapshot_bytes.div_ceil(4)
    } else {
        opts.device_scratch_and_snapshot_bytes
    };
    let stage_device_scratch =
        base_scratch.checked_add(opts.per_layer_snapshot_bytes.checked_mul(stage_layers)?)?;

    let resident_mandatory = head_or_tail_bytes
        .checked_add(ext_drafter)?
        .checked_add(dense_bytes)?
        .checked_add(kv_bytes)?
        .checked_add(stage_device_scratch)?;

    let host_staging = opts.host_staging_and_snapshot_bytes;

    let slice_role = if is_head {
        if opts.output_at_head || is_tail {
            SliceRole::Head
        } else {
            SliceRole::HeadEmbed
        }
    } else if is_tail && !opts.output_at_head {
        SliceRole::Tail
    } else {
        SliceRole::Stage
    };
    let disk_global_bytes = match slice_role {
        SliceRole::Head => model.head_and_embed_bytes,
        SliceRole::HeadEmbed => model.effective_embed_bytes(),
        SliceRole::Tail => model.effective_tail_output_bytes(false),
        SliceRole::Stage => 0,
    };
    let raw_payload = disk_global_bytes
        .checked_add(dict_bytes)?
        .checked_add(dense_bytes)?
        .checked_add(expert_bytes)?;
    let persistent_cache_bytes = if let Some(ref idx) = prefix.slice_sizes {
        idx.estimate(a, b, slice_role).ok()?
    } else if let Some(sh) = shards {
        estimate_slice_gguf_bytes(sh, a, b, slice_role, model.n_layers).ok()?
    } else {
        estimate_slice_bytes_from_summary(model, a, b, slice_role, raw_payload).ok()?
    };

    if let Some(cache_cap) = stage.cache_cap_bytes
        && persistent_cache_bytes > cache_cap
    {
        return None;
    }
    if let Some(max_mmap) = stage.max_mmap_file_bytes
        && persistent_cache_bytes > max_mmap
    {
        return None;
    }

    let (
        vram_used,
        bound_ram_used,
        moe_vram,
        moe_ram,
        dict_vram,
        dict_ram,
        dict_disk,
        physical_pool_charge,
    ) = match (stage.backing, stage.has_vram_unit) {
        (ComputeBacking::DiscreteVram, _) | (ComputeBacking::UmaUnified, true) => {
            if resident_mandatory > stage.vram_cap_bytes {
                return None;
            }
            let vram_rem_1 = stage.vram_cap_bytes - resident_mandatory;
            let moe_vram = expert_bytes.min(vram_rem_1);
            let moe_ram = expert_bytes - moe_vram;
            let vram_rem_2 = vram_rem_1 - moe_vram;
            let dict_vram = dict_bytes.min(vram_rem_2);
            let dict_overflow = dict_bytes - dict_vram;
            let dict_ram = dict_overflow.saturating_sub(stage.cache_spill_cap_bytes);
            let dict_disk = dict_overflow.saturating_sub(dict_ram);

            let ram_needed = moe_ram.checked_add(dict_ram)?;
            if ram_needed > stage.bound_ram_cap_bytes {
                return None;
            }
            let vram_total = resident_mandatory
                .checked_add(moe_vram)?
                .checked_add(dict_vram)?;
            let pool_charge = if stage.backing == ComputeBacking::DiscreteVram {
                ram_needed.checked_add(host_staging)?
            } else if stage.file_backed_vram {
                // Read-only mmap weights stay off Jetsam `phys_footprint`, while anonymous
                // Metal KV cache and compute scratch buffers still consume Jetsam headroom.
                ram_needed
                    .checked_add(host_staging)?
                    .checked_add(kv_bytes)?
                    .checked_add(stage_device_scratch)?
            } else {
                vram_total
                    .checked_add(ram_needed)?
                    .checked_add(host_staging)?
            };
            (
                vram_total,
                ram_needed,
                moe_vram,
                moe_ram,
                dict_vram,
                dict_ram,
                dict_disk,
                pool_charge,
            )
        }
        (ComputeBacking::UmaUnified, false) | (ComputeBacking::CpuRam, _) => {
            let dict_ram = dict_bytes.saturating_sub(stage.cache_spill_cap_bytes);
            let dict_disk = dict_bytes.saturating_sub(dict_ram);
            let total_mem = resident_mandatory
                .checked_add(expert_bytes)?
                .checked_add(dict_ram)?;
            if total_mem > stage.bound_ram_cap_bytes {
                return None;
            }
            let pool_charge = total_mem.checked_add(host_staging)?;
            (0, total_mem, 0, expert_bytes, 0, dict_ram, dict_disk, pool_charge)
        }
    };

    let compute_work = (head_or_tail_bytes as u128)
        .checked_add(ext_drafter as u128)?
        .checked_add(prefix.work[b] - prefix.work[a])?;

    // Only genuine cross-tier overflow (discrete VRAM -> host RAM) counts as slow-pool spill;
    // UMA and CPU-RAM stages already execute natively at `stage.est_bw_bps` in system RAM.
    let slow_spill_bytes = if stage.backing == ComputeBacking::DiscreteVram {
        bound_ram_used as u128
    } else {
        0
    };

    let service_time_at = compute_service_time_at(
        compute_work,
        vram_used as u128,
        bound_ram_used as u128,
        slow_spill_bytes,
        stage.est_bw_bps,
        stage.ram_bw_bps,
    );

    Some(StageEval {
        pools: FourPoolUsage {
            resident_mandatory_bytes: resident_mandatory,
            external_drafter_bytes: ext_drafter,
            host_staging_bytes: host_staging,
            moe_experts_vram_bytes: moe_vram,
            moe_experts_ram_bytes: moe_ram,
            dictionary_vram_bytes: dict_vram,
            dictionary_ram_bytes: dict_ram,
            persistent_cache_bytes,
            disk_spill_bytes: dict_disk,
        },
        vram_used,
        bound_ram_used,
        host_staging_used: host_staging,
        physical_pool_charge,
        cache_disk_used: if stage.cache_unit_idx.is_some() {
            persistent_cache_bytes
        } else {
            0
        },
        compute_work,
        slow_spill_bytes,
        service_time_at,
    })
}

/// Distributive service-time estimator in attoseconds (`TIME_SCALE_AT` = 1s).
/// Uses `work * (TIME_SCALE_AT / bw_bps)` so equal-bandwidth partitions sum bit-identically.
fn compute_service_time_at(
    compute_work: u128,
    vram_used: u128,
    bound_ram_used: u128,
    slow_spill_bytes: u128,
    fast_bw_bps: u64,
    slow_bw_bps: u64,
) -> u128 {
    let fast_unit_at = TIME_SCALE_AT / (fast_bw_bps.max(1) as u128);
    if slow_spill_bytes == 0 {
        return compute_work.saturating_mul(fast_unit_at);
    }
    let slow_unit_at = TIME_SCALE_AT / (slow_bw_bps.max(1) as u128);
    let total_mem = vram_used.saturating_add(bound_ram_used);
    if total_mem == 0 || vram_used == 0 {
        return compute_work.saturating_mul(slow_unit_at);
    }
    let slow_work = compute_work
        .saturating_mul(slow_spill_bytes)
        .checked_div(total_mem)
        .unwrap_or(0)
        .min(compute_work);
    let fast_work = compute_work - slow_work;
    fast_work
        .saturating_mul(fast_unit_at)
        .saturating_add(slow_work.saturating_mul(slow_unit_at))
}
