//! Outer order-independent Bitmask DP across eligible Islands under the aligned `PlanCost`
//! objective, consistent `Auto` + `Factor` `WeightSpec` normalization, and prefix-monotone
//! tie-breaking (zero forced bypass penalties on unused islands!).

use crate::dp_island::{
    IslandSpanSolution, PlanCost, TARGET_SCALE, TieKey, solve_island_span, stage_has_usable_memory,
};
use crate::hardware::ResolvedIslandSpec;
use crate::pools::{ModelPrefixSums, is_valid_boundary};
use crate::types::{
    ComputeBacking, DetailedPlanOptions, IslandPoolSummary, StageAssignment, StagePlan, StageRole,
};
use accord_config::WeightSpec;
use accord_gguf::{ModelSummary, ParsedShard};
use anyhow::ensure;
use std::collections::{BTreeMap, BTreeSet};

const MAX_BITMASK_WORKERS: usize = 12;

/// Normalize `WeightSpec::Auto` and `WeightSpec::Factor(f)` consistently across all eligible
/// islands in the active tier, then distribute each island's share across its usable stages
/// proportionally to `est_bw_bps`.
///
/// Normalization rules (dimensionless and bandwidth-unit-invariant):
/// - All `Auto`: island share = `island_bw / sum(island_bw)`.
/// - All `Factor(f)`: island share = `f / sum(f)`.
/// - Mixed `Auto` + `Factor(f)`:
///   - When `sum(f) < 1.0`: explicit `Factor(f)` islands receive exact share `f`, and `Auto`
///     islands share the remaining `(1.0 - sum(f))` proportionally to their `island_bw`.
///   - When `sum(f) >= 1.0`: each `Auto` island receives dimensionless baseline factor
///     `island_bw / mean_eligible_bw`, and all islands are normalized together to sum to `1.0`.
pub(crate) fn compute_normalized_target_shares(
    active_islands: &[&ResolvedIslandSpec],
) -> Option<Vec<Vec<u128>>> {
    let mut island_bws = vec![0.0_f64; active_islands.len()];
    let mut eligible = vec![false; active_islands.len()];

    for (g, isl) in active_islands.iter().enumerate() {
        let is_elig = isl.is_leader_island
            || (isl.can_activate && isl.stages.iter().any(stage_has_usable_memory));
        eligible[g] = is_elig;
        if is_elig {
            island_bws[g] = isl
                .stages
                .iter()
                .filter(|s| s.is_leader || stage_has_usable_memory(s))
                .map(|s| s.est_bw_bps as f64)
                .sum();
        }
    }

    let eligible_count = eligible.iter().filter(|&&e| e).count();
    if eligible_count == 0 {
        return None;
    }

    let mut auto_bw_sum = 0.0_f64;
    let mut factor_sum = 0.0_f64;
    let mut total_bw_sum = 0.0_f64;
    let mut n_auto = 0usize;
    let mut n_factor = 0usize;

    for (g, isl) in active_islands.iter().enumerate() {
        if !eligible[g] {
            continue;
        }
        total_bw_sum += island_bws[g];
        match isl.weight_spec {
            WeightSpec::Auto => {
                n_auto += 1;
                auto_bw_sum += island_bws[g];
            }
            WeightSpec::Factor(f) => {
                n_factor += 1;
                factor_sum += f;
            }
        }
    }

    if !total_bw_sum.is_finite() || total_bw_sum <= 0.0 {
        return None;
    }

    let mean_bw = total_bw_sum / (eligible_count as f64);
    let mut island_shares = vec![0.0_f64; active_islands.len()];

    if n_factor == 0 {
        for g in 0..active_islands.len() {
            if eligible[g] {
                island_shares[g] = island_bws[g] / auto_bw_sum;
            }
        }
    } else if n_auto == 0 {
        if !factor_sum.is_finite() || factor_sum <= 0.0 {
            return None;
        }
        for (g, isl) in active_islands.iter().enumerate() {
            if eligible[g]
                && let WeightSpec::Factor(f) = isl.weight_spec
            {
                island_shares[g] = f / factor_sum;
            }
        }
    } else if factor_sum < 1.0 {
        let remaining = (1.0 - factor_sum).max(0.0);
        for (g, isl) in active_islands.iter().enumerate() {
            if !eligible[g] {
                continue;
            }
            island_shares[g] = match isl.weight_spec {
                WeightSpec::Factor(f) => f,
                WeightSpec::Auto => {
                    if auto_bw_sum > 0.0 {
                        remaining * (island_bws[g] / auto_bw_sum)
                    } else {
                        remaining / (n_auto as f64)
                    }
                }
            };
        }
    } else {
        let mut raw_factors = vec![0.0_f64; active_islands.len()];
        let mut raw_sum = 0.0_f64;
        for (g, isl) in active_islands.iter().enumerate() {
            if !eligible[g] {
                continue;
            }
            let rf = match isl.weight_spec {
                WeightSpec::Factor(f) => f,
                WeightSpec::Auto => (island_bws[g] / mean_bw).max(1e-9),
            };
            raw_factors[g] = rf;
            raw_sum += rf;
        }
        if !raw_sum.is_finite() || raw_sum <= 0.0 {
            return None;
        }
        for g in 0..active_islands.len() {
            if eligible[g] {
                island_shares[g] = raw_factors[g] / raw_sum;
            }
        }
    }

    let mut target_shares = Vec::with_capacity(active_islands.len());
    for (g, isl) in active_islands.iter().enumerate() {
        let isl_share = island_shares[g];
        let bw_denom = island_bws[g];
        let mut per_stage = Vec::with_capacity(isl.stages.len());
        for s in &isl.stages {
            let s_usable = s.is_leader || stage_has_usable_memory(s);
            let frac = if s_usable && bw_denom > 0.0 {
                (isl_share * ((s.est_bw_bps as f64) / bw_denom)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            per_stage.push((frac * (TARGET_SCALE as f64)).round() as u128);
        }
        target_shares.push(per_stage);
    }
    Some(target_shares)
}

/// Attempt to solve an optimal feasible contiguous split using only islands with `tier <= max_tier`.
pub(crate) fn solve_tier_prefix(
    all_islands: &[ResolvedIslandSpec],
    max_tier: u32,
    model: &ModelSummary,
    shards: Option<&[ParsedShard]>,
    prefix: &ModelPrefixSums,
    opts: &DetailedPlanOptions,
) -> anyhow::Result<Option<StagePlan>> {
    let active_islands: Vec<&ResolvedIslandSpec> = all_islands
        .iter()
        .filter(|isl| isl.is_leader_island || isl.tier <= max_tier)
        .collect();
    if active_islands.is_empty() || !active_islands[0].is_leader_island {
        return Ok(None);
    }

    let Some(target_shares) = compute_normalized_target_shares(&active_islands) else {
        return Ok(None);
    };

    let eligible_workers: Vec<usize> = (1..active_islands.len())
        .filter(|&g| {
            let isl = active_islands[g];
            isl.can_activate && isl.stages.iter().any(stage_has_usable_memory)
        })
        .collect();
    ensure!(
        eligible_workers.len() <= MAX_BITMASK_WORKERS,
        "tier {max_tier} has {} usable worker islands, exceeding exact order-independent DP limit ({MAX_BITMASK_WORKERS}); partition islands into tiers via [groups]",
        eligible_workers.len()
    );

    let n = model.n_layers;
    let valid_bounds: Vec<usize> = (0..=n)
        .filter(|&k| is_valid_boundary(k, prefix.loop_range))
        .collect();

    let Some(chosen_sequence) = solve_outer_bitmask(
        &active_islands,
        &eligible_workers,
        &target_shares,
        &valid_bounds,
        model,
        shards,
        prefix,
        opts,
    )?
    else {
        return Ok(None);
    };

    let mut stages_out = Vec::new();
    let mut island_pools = BTreeMap::new();
    let mut active_island_indices = vec![false; active_islands.len()];
    let mut active_stage_ids = BTreeSet::new();

    for (g, sol) in chosen_sequence {
        active_island_indices[g] = true;
        let isl = active_islands[g];
        for (s_idx, first_layer, end_layer, ev) in sol.active_splits {
            let spec = &isl.stages[s_idx];
            active_stage_ids.insert(spec.stage_id.clone());
            stages_out.push(StageAssignment {
                stage_id: spec.stage_id.clone(),
                island_id: spec.island_id.clone(),
                compute_id: spec.compute_id.clone(),
                address: spec.address.clone(),
                role: if spec.is_leader {
                    StageRole::Leader
                } else {
                    StageRole::Worker
                },
                backing: spec.backing,
                tier: spec.tier,
                is_uma: spec.backing == ComputeBacking::UmaUnified,
                device_id: spec.device_id.clone(),
                adapter_id: spec.adapter_id.clone(),
                backend: spec.backend.clone(),
                device_index: spec.device_index,
                est_bw_bps: spec.est_bw_bps,
                first_layer,
                end_layer,
                pools: ev.pools,
                vram_used_bytes: ev.vram_used,
                ram_used_bytes: ev.bound_ram_used.saturating_add(ev.host_staging_used),
                vram_cap_bytes: spec.vram_cap_bytes,
                ram_cap_bytes: spec.bound_ram_cap_bytes,
                cache_cap_bytes: spec.cache_cap_bytes,
                compute_work: u64::try_from(ev.compute_work).unwrap_or(u64::MAX),
            });
        }
        island_pools.insert(
            isl.island_id.clone(),
            IslandPoolSummary {
                island_id: isl.island_id.clone(),
                is_uma: isl.any_uma_stage,
                physical_ram_peak_bytes: sol.physical_ram_peak,
                physical_ram_cap_bytes: isl.physical_ram_cap_bytes,
                session_cache_reserved_bytes: sol.session_cache_reserved,
                ram_unit_caps_bytes: isl
                    .ram_units
                    .iter()
                    .map(|r| (r.unit_id.clone(), r.cap_bytes))
                    .collect(),
            },
        );
    }

    let mut bypassed_stages = Vec::new();
    let mut bypassed_islands = Vec::new();
    for (g, isl) in active_islands.iter().enumerate() {
        if !active_island_indices[g] {
            bypassed_islands.push(isl.island_id.clone());
        }
        for s in &isl.stages {
            if !active_stage_ids.contains(&s.stage_id) {
                bypassed_stages.push(s.stage_id.clone());
            }
        }
    }
    for isl in all_islands {
        if !isl.is_leader_island && isl.tier > max_tier {
            bypassed_islands.push(isl.island_id.clone());
            for s in &isl.stages {
                bypassed_stages.push(s.stage_id.clone());
            }
        }
    }

    let output_at_head = opts.output_at_head && stages_out.len() >= 2;
    Ok(Some(StagePlan {
        arch: model.arch.clone(),
        total_layers: model.n_layers,
        loop_range: prefix.loop_range,
        loop_visits: prefix.loop_visits,
        active_max_tier: max_tier,
        stages: stages_out,
        island_pools,
        bypassed_stages,
        bypassed_islands,
        output_at_head,
    }))
}

/// Exact order-independent outer Bitmask DP over eligible worker islands (`<= 12`).
/// Zero forced bypass penalties on unused islands — slower/unneeded islands stay bypassed!
#[allow(clippy::too_many_arguments)]
fn solve_outer_bitmask(
    active_islands: &[&ResolvedIslandSpec],
    eligible_workers: &[usize],
    target_shares: &[Vec<u128>],
    valid_bounds: &[usize],
    model: &ModelSummary,
    shards: Option<&[ParsedShard]>,
    prefix: &ModelPrefixSums,
    opts: &DetailedPlanOptions,
) -> anyhow::Result<Option<Vec<(usize, IslandSpanSolution)>>> {
    let n = model.n_layers;
    let w_count = eligible_workers.len();
    let mask_count = 1usize << w_count;

    let mut span_cache: Vec<BTreeMap<(usize, usize), IslandSpanSolution>> =
        vec![BTreeMap::new(); active_islands.len()];
    for &b in valid_bounds {
        if b == 0 {
            continue;
        }
        if let Some(sol) = solve_island_span(
            active_islands[0],
            &target_shares[0],
            0,
            b,
            model,
            shards,
            prefix,
            opts,
            valid_bounds,
        )? {
            span_cache[0].insert((0, b), sol);
        }
    }
    for &g in eligible_workers {
        for (ai, &a) in valid_bounds.iter().enumerate() {
            if a == 0 {
                continue;
            }
            for &b in &valid_bounds[ai + 1..] {
                if let Some(sol) = solve_island_span(
                    active_islands[g],
                    &target_shares[g],
                    a,
                    b,
                    model,
                    shards,
                    prefix,
                    opts,
                    valid_bounds,
                )? {
                    span_cache[g].insert((a, b), sol);
                }
            }
        }
    }

    #[derive(Clone)]
    struct MaskCell {
        cost: PlanCost,
        tie_key: TieKey,
        prev_mask: usize,
        prev_pos: usize,
        island_idx: usize,
    }

    let mut dp: Vec<Vec<Option<MaskCell>>> = vec![vec![None; n + 1]; mask_count];
    for (&(_, b), sol) in &span_cache[0] {
        dp[0][b] = Some(MaskCell {
            cost: sol.cost,
            tie_key: sol.tie_key.clone(),
            prev_mask: 0,
            prev_pos: 0,
            island_idx: 0,
        });
    }

    for mask in 0..mask_count {
        for &a in valid_bounds {
            let Some(cur) = dp[mask][a].as_ref() else {
                continue;
            };
            if a == n {
                continue;
            }
            let cur_cost = cur.cost;
            let cur_key = cur.tie_key.clone();

            for (wi, &g) in eligible_workers.iter().enumerate() {
                if (mask & (1 << wi)) != 0 {
                    continue;
                }
                let next_mask = mask | (1 << wi);
                for &b in valid_bounds {
                    if b <= a {
                        continue;
                    }
                    let Some(sol) = span_cache[g].get(&(a, b)) else {
                        continue;
                    };
                    let cand_cost = cur_cost.saturating_add(sol.cost);
                    let mut cand_key = cur_key.clone();
                    cand_key.extend(&sol.tie_key);

                    let better = match dp[next_mask][b].as_ref() {
                        None => true,
                        Some(existing) => {
                            cand_cost < existing.cost
                                || (cand_cost == existing.cost && cand_key < existing.tie_key)
                        }
                    };
                    if better {
                        dp[next_mask][b] = Some(MaskCell {
                            cost: cand_cost,
                            tie_key: cand_key,
                            prev_mask: mask,
                            prev_pos: a,
                            island_idx: g,
                        });
                    }
                }
            }
        }
    }

    let mut best_final: Option<(PlanCost, TieKey, usize)> = None;
    for mask in 0..mask_count {
        let Some(cell) = dp[mask][n].as_ref() else {
            continue;
        };
        let better = match best_final.as_ref() {
            None => true,
            Some((bc, bk, _)) => cell.cost < *bc || (cell.cost == *bc && cell.tie_key < *bk),
        };
        if better {
            best_final = Some((cell.cost, cell.tie_key.clone(), mask));
        }
    }

    let Some((_, _, mut cur_mask)) = best_final else {
        return Ok(None);
    };
    let mut cur_pos = n;
    let mut out = Vec::new();
    loop {
        let Some(cell) = dp[cur_mask][cur_pos].as_ref() else {
            return Ok(None);
        };
        let g = cell.island_idx;
        let Some(sol) = span_cache[g].get(&(cell.prev_pos, cur_pos)).cloned() else {
            return Ok(None);
        };
        out.push((g, sol));
        if g == 0 {
            break;
        }
        cur_pos = cell.prev_pos;
        cur_mask = cell.prev_mask;
    }
    out.reverse();
    Ok(Some(out))
}
