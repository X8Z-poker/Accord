//! Aligned multi-criteria `PlanCost`, exact `U256` weight deviation, prefix-monotone `TieKey`,
//! and inner-island multi-stage exact Bitmask + Pareto DP solver with `max_active_stages`.

use crate::hardware::{ResolvedIslandSpec, ResolvedStageSpec};
use crate::pools::{ModelPrefixSums, StageEval, TIME_SCALE_AT, evaluate_stage_slice};
use crate::types::{ComputeBacking, DetailedPlanOptions};
use accord_gguf::{ModelSummary, ParsedShard};
use anyhow::ensure;
use std::collections::BTreeMap;

pub(crate) const TARGET_SCALE: u128 = 1_u128 << 53;
pub(crate) const MAX_BITMASK_ISLAND_STAGES: usize = 8;

/// Additive per-stage `HostRelay` hop latency constants (in attoseconds, `10^18` = 1s).
const LOCAL_HOP_BASE_AT: u128 = 250_000_000_000_000; // 0.25 ms local IPC/loopback hop
const LOCAL_LINK_BPS: u128 = 16_000_000_000; // 16 GB/s PCIe/loopback staging baseline
const REMOTE_HOP_BASE_AT: u128 = 1_000_000_000_000_000; // 1.00 ms HostRelay LAN RTT
const REMOTE_LINK_BPS: u128 = 125_000_000; // 1 Gbps Ethernet wire baseline (125 MB/s)

/// Exact unsigned 256-bit integer for overflow-free, truncation-free squared weight deviations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct U256 {
    hi: u128,
    lo: u128,
}

impl U256 {
    pub const ZERO: Self = Self { hi: 0, lo: 0 };

    pub fn mul_u128(a: u128, b: u128) -> Self {
        let a_lo = a as u64 as u128;
        let a_hi = a >> 64;
        let b_lo = b as u64 as u128;
        let b_hi = b >> 64;

        let p0 = a_lo * b_lo;
        let p1 = a_lo * b_hi;
        let p2 = a_hi * b_lo;
        let p3 = a_hi * b_hi;

        let mid_lo = (p0 >> 64) + (p1 as u64 as u128) + (p2 as u64 as u128);
        let lo = (p0 as u64 as u128) | ((mid_lo as u64 as u128) << 64);
        let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid_lo >> 64);
        Self { hi, lo }
    }

    pub fn saturating_add(self, rhs: Self) -> Self {
        let (lo, carry) = self.lo.overflowing_add(rhs.lo);
        let hi = self.hi.saturating_add(rhs.hi).saturating_add(u128::from(carry));
        Self { hi, lo }
    }
}

/// Strictly additive multi-criteria cost aligned across BOTH inner `dp_island.rs` & outer `dp.rs`:
/// 1. (Outer loop) Feasibility & smallest feasible `max_tier`
/// 2. `est_time_at`: Minimize estimated service + additive `HostRelay` hop time (attoseconds)
/// 3. `slow_spill_bytes`: Break latency ties by minimizing genuine cross-tier VRAM->RAM spill
/// 4. `weight_penalty`: Normalized `WeightSpec` preference across active stages (no bypass penalty!)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct PlanCost {
    pub est_time_at: u128,
    pub slow_spill_bytes: u128,
    pub weight_penalty: U256,
}

impl PlanCost {
    pub const ZERO: Self = Self {
        slow_spill_bytes: 0,
        est_time_at: 0,
        weight_penalty: U256::ZERO,
    };

    pub fn saturating_add(self, rhs: Self) -> Self {
        Self {
            slow_spill_bytes: self.slow_spill_bytes.saturating_add(rhs.slow_spill_bytes),
            est_time_at: self.est_time_at.saturating_add(rhs.est_time_at),
            weight_penalty: self.weight_penalty.saturating_add(rhs.weight_penalty),
        }
    }
}

/// Additive per-stage `HostRelay` hop overhead in attoseconds (`TIME_SCALE_AT` = 1s).
pub(crate) fn stage_hop_time_at(
    stage: &ResolvedStageSpec,
    is_leader_island: bool,
    model: &ModelSummary,
) -> u128 {
    if stage.is_leader {
        return 0;
    }
    let activation_bytes = (model.hidden_dim as u128).max(1) * (model.hc_n as u128).max(1);
    if is_leader_island {
        let xfer = activation_bytes.saturating_mul(TIME_SCALE_AT / LOCAL_LINK_BPS);
        LOCAL_HOP_BASE_AT.saturating_add(xfer)
    } else {
        // Under HostRelay each remote stage crosses Host -> Worker -> Host (2 wire hops).
        let xfer = activation_bytes
            .saturating_mul(2)
            .saturating_mul(TIME_SCALE_AT / REMOTE_LINK_BPS);
        REMOTE_HOP_BASE_AT.saturating_add(xfer)
    }
}

/// Build the additive `PlanCost` contribution of one active stage assignment.
pub(crate) fn stage_plan_cost(
    stage: &ResolvedStageSpec,
    is_leader_island: bool,
    ev: &StageEval,
    model: &ModelSummary,
    total_work: u128,
    target_share_scaled: u128,
) -> PlanCost {
    let hop_at = stage_hop_time_at(stage, is_leader_island, model);
    PlanCost {
        slow_spill_bytes: ev.slow_spill_bytes,
        est_time_at: ev.service_time_at.saturating_add(hop_at),
        weight_penalty: stage_penalty(ev.compute_work, total_work, target_share_scaled),
    }
}

/// Prefix-monotone canonical tie-break key: `layer_owners[i]` is the `stage_id` owning layer `i`
/// across `[start..end)`. Because every partition of `[a..b)` has identical length `b - a`,
/// lexicographic ordering is strictly preserved under suffix concatenation!
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct TieKey {
    pub layer_owners: Vec<String>,
}

impl TieKey {
    pub fn push_span(&mut self, stage_id: &str, count: usize) {
        self.layer_owners.extend(std::iter::repeat_n(stage_id.to_string(), count));
    }

    pub fn extend(&mut self, other: &Self) {
        self.layer_owners.extend(other.layer_owners.iter().cloned());
    }
}

/// Best feasible partition of span `[a..b)` across stages on a single Island.
#[derive(Clone, Debug)]
pub(crate) struct IslandSpanSolution {
    pub cost: PlanCost,
    pub physical_ram_peak: u64,
    pub session_cache_reserved: u64,
    pub active_splits: Vec<(usize, usize, usize, StageEval)>,
    pub tie_key: TieKey,
}

#[derive(Clone)]
struct InnerState {
    pos: usize,
    ram_unit_used: Vec<u64>,
    total_phys_ram_used: u64,
    cache_unit_used: Vec<u64>,
    cache_vol_used: Vec<u64>,
    any_active: bool,
    cost: PlanCost,
    active_splits: Vec<(usize, usize, usize, StageEval)>,
    tie_key: TieKey,
}

impl InnerState {
    fn dominates(&self, other: &Self) -> bool {
        self.total_phys_ram_used <= other.total_phys_ram_used
            && (self.any_active as u8) <= (other.any_active as u8)
            && self.active_splits.len() <= other.active_splits.len()
            && self
                .ram_unit_used
                .iter()
                .zip(other.ram_unit_used.iter())
                .all(|(a, b)| a <= b)
            && self
                .cache_unit_used
                .iter()
                .zip(other.cache_unit_used.iter())
                .all(|(a, b)| a <= b)
            && self
                .cache_vol_used
                .iter()
                .zip(other.cache_vol_used.iter())
                .all(|(a, b)| a <= b)
            && (self.cost < other.cost || (self.cost == other.cost && self.tie_key <= other.tie_key))
    }
}

pub(crate) fn stage_has_usable_memory(stage: &ResolvedStageSpec) -> bool {
    match stage.backing {
        ComputeBacking::DiscreteVram => stage.vram_cap_bytes > 0,
        ComputeBacking::UmaUnified if stage.has_vram_unit => stage.vram_cap_bytes > 0,
        ComputeBacking::UmaUnified | ComputeBacking::CpuRam => stage.bound_ram_cap_bytes > 0,
    }
}

/// Exact inner-island solver enforcing per-stage caps, `max_active_stages`, per-RAM-unit budgets,
/// island physical RAM ceiling + `session_cache_ram`, per-cache-unit `max`, and deduplicated
/// cache-volume `live_free` under the unified `PlanCost` objective (zero forced bypass penalties).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_island_span(
    island: &ResolvedIslandSpec,
    target_shares: &[u128],
    a: usize,
    b: usize,
    model: &ModelSummary,
    shards: Option<&[ParsedShard]>,
    prefix: &ModelPrefixSums,
    opts: &DetailedPlanOptions,
    valid_bounds: &[usize],
) -> anyhow::Result<Option<IslandSpanSolution>> {
    if a >= b || !island.can_activate {
        return Ok(None);
    }

    let usable_indices: Vec<usize> = island
        .stages
        .iter()
        .enumerate()
        .filter(|(_, s)| s.is_leader || stage_has_usable_memory(s))
        .map(|(i, _)| i)
        .collect();
    if usable_indices.is_empty() {
        return Ok(None);
    }

    let u_len = usable_indices.len();
    let stage_limit = island
        .max_active_stages
        .map(|m| m as usize)
        .unwrap_or(u_len)
        .min(u_len);
    if stage_limit == 0 {
        return Ok(None);
    }

    // Fast path: 1 usable stage OR strict single-stage island cap (`max_active_stages == 1`).
    if u_len == 1 || stage_limit == 1 {
        let mut best: Option<IslandSpanSolution> = None;
        let candidates: &[usize] = if island.is_leader_island {
            &usable_indices[..1]
        } else {
            &usable_indices
        };
        for &s_idx in candidates {
            let stage = &island.stages[s_idx];
            let Some(ev) = evaluate_stage_slice(stage, a, b, model, shards, prefix, opts) else {
                continue;
            };
            let mut ram_unit_used = vec![0u64; island.ram_units.len()];
            if allocate_ram_units(island, stage, ev.bound_ram_used, &mut ram_unit_used).is_none() {
                continue;
            }
            let Some(peak_ram) = ev
                .physical_pool_charge
                .checked_add(island.session_cache_reserved_bytes)
            else {
                continue;
            };
            if peak_ram > island.physical_ram_cap_bytes {
                continue;
            }
            let cost = stage_plan_cost(
                stage,
                island.is_leader_island,
                &ev,
                model,
                prefix.total_work,
                target_shares[s_idx],
            );
            let mut tie_key = TieKey::default();
            tie_key.push_span(&stage.stage_id, b - a);
            let sol = IslandSpanSolution {
                cost,
                physical_ram_peak: peak_ram,
                session_cache_reserved: island.session_cache_reserved_bytes,
                active_splits: vec![(s_idx, a, b, ev)],
                tie_key,
            };
            let better = match best.as_ref() {
                None => true,
                Some(cur) => {
                    sol.cost < cur.cost || (sol.cost == cur.cost && sol.tie_key < cur.tie_key)
                }
            };
            if better {
                best = Some(sol);
            }
        }
        return Ok(best);
    }

    ensure!(
        u_len <= MAX_BITMASK_ISLAND_STAGES,
        "island {:?} has {u_len} usable compute stages, exceeding exact order-independent solver limit ({MAX_BITMASK_ISLAND_STAGES})",
        island.island_id
    );

    let span_bounds: Vec<usize> = valid_bounds
        .iter()
        .copied()
        .filter(|&x| x >= a && x <= b)
        .collect();
    let mask_limit = 1usize << u_len;

    let mut frontier: BTreeMap<(usize, usize), Vec<InnerState>> = BTreeMap::new();
    frontier.insert(
        (0, a),
        vec![InnerState {
            pos: a,
            ram_unit_used: vec![0; island.ram_units.len()],
            total_phys_ram_used: 0,
            cache_unit_used: vec![0; island.cache_units.len()],
            cache_vol_used: vec![0; island.cache_volumes.len()],
            any_active: false,
            cost: PlanCost::ZERO,
            active_splits: Vec::new(),
            tie_key: TieKey::default(),
        }],
    );

    let mut best_complete: Option<IslandSpanSolution> = None;

    for step in 0..stage_limit {
        let mut next_frontier: BTreeMap<(usize, usize), Vec<InnerState>> = BTreeMap::new();
        for (&(mask, pos), states) in &frontier {
            if pos == b {
                continue;
            }
            for st in states {
                let candidate_u: Vec<usize> = if step == 0 && island.is_leader_island {
                    vec![0]
                } else {
                    (0..u_len)
                        .filter(|&ui| (mask & (1 << ui)) == 0 && !(island.is_leader_island && ui == 0))
                        .collect()
                };

                for ui in candidate_u {
                    let s_idx = usable_indices[ui];
                    let stage = &island.stages[s_idx];
                    let next_mask = mask | (1 << ui);
                    let start = st.pos;

                    for &end in &span_bounds {
                        if end <= start {
                            continue;
                        }
                        if step + 1 == stage_limit && end != b {
                            continue;
                        }
                        let Some(ev) =
                            evaluate_stage_slice(stage, start, end, model, shards, prefix, opts)
                        else {
                            continue;
                        };
                        let mut new_ram_units = st.ram_unit_used.clone();
                        if allocate_ram_units(island, stage, ev.bound_ram_used, &mut new_ram_units)
                            .is_none()
                        {
                            continue;
                        }
                        let Some(new_phys) =
                            st.total_phys_ram_used.checked_add(ev.physical_pool_charge)
                        else {
                            continue;
                        };
                        let Some(peak_with_session) =
                            new_phys.checked_add(island.session_cache_reserved_bytes)
                        else {
                            continue;
                        };
                        if peak_with_session > island.physical_ram_cap_bytes {
                            continue;
                        }

                        let mut new_cache_units = st.cache_unit_used.clone();
                        let mut new_cache_vols = st.cache_vol_used.clone();
                        if let Some(c_idx) = stage.cache_unit_idx {
                            let cu = &island.cache_units[c_idx];
                            let Some(c_sum) = new_cache_units[c_idx].checked_add(ev.cache_disk_used)
                            else {
                                continue;
                            };
                            if c_sum > cu.max_cap_bytes {
                                continue;
                            }
                            let Some(v_sum) =
                                new_cache_vols[cu.volume_idx].checked_add(ev.cache_disk_used)
                            else {
                                continue;
                            };
                            if v_sum > island.cache_volumes[cu.volume_idx].live_free_bytes {
                                continue;
                            }
                            new_cache_units[c_idx] = c_sum;
                            new_cache_vols[cu.volume_idx] = v_sum;
                        }

                        let sc = stage_plan_cost(
                            stage,
                            island.is_leader_island,
                            &ev,
                            model,
                            prefix.total_work,
                            target_shares[s_idx],
                        );
                        let next_cost = st.cost.saturating_add(sc);
                        let mut active_splits = st.active_splits.clone();
                        active_splits.push((s_idx, start, end, ev));
                        let mut tie_key = st.tie_key.clone();
                        tie_key.push_span(&stage.stage_id, end - start);

                        let cand = InnerState {
                            pos: end,
                            ram_unit_used: new_ram_units,
                            total_phys_ram_used: new_phys,
                            cache_unit_used: new_cache_units,
                            cache_vol_used: new_cache_vols,
                            any_active: true,
                            cost: next_cost,
                            active_splits,
                            tie_key,
                        };

                        if end == b {
                            // ZERO forced bypass penalty on unused devices!
                            let cand_sol = IslandSpanSolution {
                                cost: cand.cost,
                                physical_ram_peak: peak_with_session,
                                session_cache_reserved: island.session_cache_reserved_bytes,
                                active_splits: cand.active_splits.clone(),
                                tie_key: cand.tie_key.clone(),
                            };
                            let better = match best_complete.as_ref() {
                                None => true,
                                Some(cur) => {
                                    cand_sol.cost < cur.cost
                                        || (cand_sol.cost == cur.cost
                                            && cand_sol.tie_key < cur.tie_key)
                                }
                            };
                            if better {
                                best_complete = Some(cand_sol);
                            }
                        } else if next_mask < mask_limit && step + 1 < stage_limit {
                            insert_pareto(next_frontier.entry((next_mask, end)).or_default(), cand);
                        }
                    }
                }
            }
        }
        frontier = next_frontier;
        if frontier.is_empty() {
            break;
        }
    }

    Ok(best_complete)
}

fn allocate_ram_units(
    island: &ResolvedIslandSpec,
    stage: &ResolvedStageSpec,
    needed_ram: u64,
    ram_unit_used: &mut [u64],
) -> Option<()> {
    let mut rem = needed_ram;
    for &u_idx in &stage.eligible_ram_units {
        if rem == 0 {
            break;
        }
        let avail = island.ram_units[u_idx]
            .cap_bytes
            .saturating_sub(ram_unit_used[u_idx]);
        let take = rem.min(avail);
        ram_unit_used[u_idx] += take;
        rem -= take;
    }
    if rem == 0 { Some(()) } else { None }
}

fn insert_pareto(bucket: &mut Vec<InnerState>, cand: InnerState) {
    if bucket.iter().any(|existing| existing.dominates(&cand)) {
        return;
    }
    bucket.retain(|existing| !cand.dominates(existing));
    bucket.push(cand);
}

/// Exact overflow-free squared work deviation in `U256`:
/// `(|actual_work * 2^53 - target_share * total_work|)^2`.
pub(crate) fn stage_penalty(actual_work: u128, total_work: u128, target_share_scaled: u128) -> U256 {
    let shift = (128 - total_work.leading_zeros()).saturating_sub(64);
    let aw = actual_work >> shift;
    let tw = (total_work >> shift).max(1);

    let lhs = aw * TARGET_SCALE;
    let rhs = target_share_scaled * tw;
    let diff = lhs.abs_diff(rhs);
    U256::mul_u128(diff, diff)
}
