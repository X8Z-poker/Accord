//! Multi-stage prefill macro-chunk scheduling and sub-split policy resolution.
//!
//! Inputs: prompt length, effective `base_cap`, stage count, pipeline/ramp toggles, and disk-spill
//! presence across active stages.
//! Outputs: deterministic macro-chunk length schedules (`sum == total_tokens`) and token slices.
//! Invariants: every chunk length lies in `1..=base_cap.max(1)`; `allow_subsplit == false` never
//! force-splits prompts `<= base_cap` while still splitting `> base_cap` cleanly at `base_cap`.

use std::sync::OnceLock;

const PIPELINE_MIN_SPLIT_TOKENS: usize = 1024;
const PIPELINE_MIN_BLOCK_TOKENS: usize = 512;
const PREFILL_RAMP_MIN_BASE_CAP: usize = 1024;
const PREFILL_RAMP_MIN_TOTAL_TOKENS: usize = 2048;

fn parse_env_bool_default_true(raw: Option<&str>) -> bool {
    match raw {
        Some(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        None => true,
    }
}

/// Whether fixed-chunk multi-stage prefill pipelining (`Stage 0 chunk k+1` overlapped with
/// `Stage 1..N chunk k`) is enabled. Enabled by default; set `ACCORD_PREFILL_PIPELINE=0`
/// (or `false`/`off`) to force strict sequential prefill for A/B benchmarking.
pub(crate) fn prefill_pipeline_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_env_bool_default_true(std::env::var("ACCORD_PREFILL_PIPELINE").ok().as_deref())
    })
}

pub(crate) fn parse_prefill_ramp_flag(raw: Option<&str>) -> bool {
    parse_env_bool_default_true(raw)
}

/// Whether front-loaded ramp-up chunking for long multi-stage prefills is enabled.
/// Enabled by default; set `ACCORD_PREFILL_RAMP=0` (or `false`/`off`/`no`) to disable for A/B.
pub(crate) fn prefill_ramp_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        parse_prefill_ramp_flag(std::env::var("ACCORD_PREFILL_RAMP").ok().as_deref())
    })
}

/// Policy controlling whether multi-stage prefill force-splits prompts `<= base_cap` into
/// `n_stages + 1` sub-chunks (with front-loaded ramp-up) to maximize cross-stage pipeline overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillSubsplitPolicy {
    /// Sub-split when all stages fit in RAM/VRAM; avoid forced sub-splitting when any stage uses
    /// a disk/NVMe spill tier so prompts `<= base_cap` do not multiply full-model cold scans.
    Auto,
    /// Always allow forced sub-splitting and ramp-up regardless of `disk_spill`.
    On,
    /// Never force sub-splitting or ramp-up; prompts `<= base_cap` run as a single chunk while
    /// prompts `> base_cap` still split cleanly at `base_cap` and run pipelined.
    Off,
}

pub(crate) fn parse_prefill_subsplit_policy(raw: Option<&str>) -> PrefillSubsplitPolicy {
    match raw {
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "on" | "yes" => PrefillSubsplitPolicy::On,
            "0" | "false" | "off" | "no" => PrefillSubsplitPolicy::Off,
            _ => PrefillSubsplitPolicy::Auto,
        },
        None => PrefillSubsplitPolicy::Auto,
    }
}

/// Read `ACCORD_PREFILL_SUBSPLIT` once (`auto` [default], `1`/`true`/`on`/`yes`,
/// `0`/`false`/`off`/`no`; unknown values fall back safely to `Auto`).
pub(crate) fn prefill_subsplit_policy() -> PrefillSubsplitPolicy {
    static POLICY: OnceLock<PrefillSubsplitPolicy> = OnceLock::new();
    *POLICY.get_or_init(|| {
        parse_prefill_subsplit_policy(std::env::var("ACCORD_PREFILL_SUBSPLIT").ok().as_deref())
    })
}

/// Pure resolver combining `PrefillSubsplitPolicy` with whether any active stage spills to disk.
#[inline]
pub(crate) fn resolve_prefill_allow_subsplit_with(
    policy: PrefillSubsplitPolicy,
    any_stage_disk_spill: bool,
) -> bool {
    match policy {
        PrefillSubsplitPolicy::On => true,
        PrefillSubsplitPolicy::Off => false,
        PrefillSubsplitPolicy::Auto => !any_stage_disk_spill,
    }
}

/// Resolve whether multi-stage prefill may sub-split prompts `<= base_cap` under the process's
/// `ACCORD_PREFILL_SUBSPLIT` policy and whether any active stage uses disk/NVMe spill.
pub(crate) fn resolve_prefill_allow_subsplit(any_stage_disk_spill: bool) -> bool {
    resolve_prefill_allow_subsplit_with(prefill_subsplit_policy(), any_stage_disk_spill)
}

/// Return the active `ACCORD_PREFILL_SUBSPLIT` policy label (`"auto"`, `"on"`, or `"off"`) and
/// the effective `allow_subsplit` boolean for the given `any_stage_disk_spill` state.
pub fn describe_prefill_subsplit(any_stage_disk_spill: bool) -> (&'static str, bool) {
    let policy = prefill_subsplit_policy();
    let label = match policy {
        PrefillSubsplitPolicy::Auto => "auto",
        PrefillSubsplitPolicy::On => "on",
        PrefillSubsplitPolicy::Off => "off",
    };
    (label, resolve_prefill_allow_subsplit_with(policy, any_stage_disk_spill))
}

fn cap_for_min_chunks(tokens: usize, min_chunks: usize) -> usize {
    if min_chunks <= 1 || tokens <= 1 {
        return tokens.max(1);
    }
    let mut c = tokens.div_ceil(min_chunks).max(1);
    if tokens.div_ceil(c) < min_chunks {
        c = (tokens / min_chunks).max(1);
    }
    c
}

/// Compute effective macro-chunk size for multi-stage prefill pipelining.
/// Short prompts (`< 1024` tokens) stay unsplit to avoid 2x cold-weight H2D; when
/// `pipeline_on && n_stages >= 2 && total_tokens >= n_stages * 512`, guarantees at least
/// `n_stages + 1` chunks so all stages (including Stage 2+ on 3+ stages) overlap with Stage 0.
pub(crate) fn pipeline_chunk_cap(
    total_tokens: usize,
    base_cap: usize,
    n_stages: usize,
    pipeline_on: bool,
) -> usize {
    let cap = base_cap.max(1);
    if !pipeline_on || n_stages < 2 || total_tokens < PIPELINE_MIN_SPLIT_TOKENS {
        return base_cap;
    }
    if total_tokens >= n_stages.saturating_mul(PIPELINE_MIN_BLOCK_TOKENS) {
        let min_chunks = n_stages + 1;
        if total_tokens.div_ceil(cap) < min_chunks {
            return cap.min(cap_for_min_chunks(total_tokens, min_chunks));
        }
        return base_cap;
    }
    if total_tokens <= cap {
        let split_two = total_tokens.div_ceil(2).max(PIPELINE_MIN_BLOCK_TOKENS);
        if total_tokens > split_two {
            return split_two;
        }
    }
    base_cap
}

/// Plan macro-chunk token lengths for prefill (`sum == total_tokens`, every element in
/// `1..=base_cap.max(1)`). When `allow_subsplit == true`, applies front-loaded ramp-up for
/// multi-stage prompts (`>= 2048` tokens) and at least `n_stages + 1` chunks whenever
/// `total_tokens >= n_stages * 512`. When `allow_subsplit == false`, keeps `total_tokens <= cap`
/// as a single chunk and splits longer prompts cleanly at `base_cap`.
pub(crate) fn plan_multistage_prefill_chunk_sizes(
    total_tokens: usize,
    base_cap: usize,
    n_stages: usize,
    pipeline_on: bool,
    allow_subsplit: bool,
) -> Vec<usize> {
    plan_multistage_prefill_chunk_sizes_inner(
        total_tokens,
        base_cap,
        n_stages,
        pipeline_on,
        prefill_ramp_enabled(),
        allow_subsplit,
    )
}

pub(crate) fn plan_multistage_prefill_chunk_sizes_inner(
    total_tokens: usize,
    base_cap: usize,
    n_stages: usize,
    pipeline_on: bool,
    ramp_on: bool,
    allow_subsplit: bool,
) -> Vec<usize> {
    if total_tokens == 0 {
        return Vec::new();
    }
    let cap = base_cap.max(1);
    if !allow_subsplit {
        let mut sizes = Vec::with_capacity(total_tokens.div_ceil(cap));
        let mut rem = total_tokens;
        while rem > 0 {
            let take = rem.min(cap);
            sizes.push(take);
            rem -= take;
        }
        return sizes;
    }
    let min_chunks = if pipeline_on
        && n_stages >= 2
        && total_tokens >= n_stages.saturating_mul(PIPELINE_MIN_BLOCK_TOKENS)
    {
        n_stages + 1
    } else {
        1
    };
    if ramp_on
        && pipeline_on
        && n_stages >= 2
        && cap >= PREFILL_RAMP_MIN_BASE_CAP
        && total_tokens >= PREFILL_RAMP_MIN_TOTAL_TOKENS
    {
        let mut sizes = Vec::new();
        let mut rem = total_tokens;
        let ramp_ref = cap.min(total_tokens);
        let max_first = cap_for_min_chunks(total_tokens, min_chunks.max(2));
        let first = (ramp_ref / 4)
            .clamp(PIPELINE_MIN_BLOCK_TOKENS, 1024)
            .min(cap)
            .min(max_first)
            .min(rem)
            .max(1);
        sizes.push(first);
        rem -= first;

        let rem_min_chunks = min_chunks.saturating_sub(1).max(1);
        let steady_cap = if rem > 0 && rem.div_ceil(cap) < rem_min_chunks {
            cap.min(cap_for_min_chunks(rem, rem_min_chunks))
        } else {
            cap
        }
        .max(1);

        let second = (ramp_ref / 2)
            .clamp(1024, cap)
            .min(steady_cap)
            .min(rem);
        let rem_after_second = rem.saturating_sub(second);
        let min_tail_after_second = min_chunks
            .saturating_sub(2)
            .max(1)
            .saturating_mul(PIPELINE_MIN_BLOCK_TOKENS);
        if second < steady_cap && rem_after_second >= min_tail_after_second {
            sizes.push(second);
            rem -= second;
        }

        let final_min_chunks = min_chunks.saturating_sub(sizes.len()).max(1);
        let final_cap = if rem > 0 && rem.div_ceil(steady_cap) < final_min_chunks {
            steady_cap.min(cap_for_min_chunks(rem, final_min_chunks))
        } else {
            steady_cap
        }
        .max(1);
        while rem > 0 {
            let take = rem.min(final_cap);
            sizes.push(take);
            rem -= take;
        }
        return sizes;
    }
    let macro_cap = pipeline_chunk_cap(total_tokens, cap, n_stages, pipeline_on).max(1);
    let mut sizes = Vec::with_capacity(total_tokens.div_ceil(macro_cap));
    let mut rem = total_tokens;
    while rem > 0 {
        let take = rem.min(macro_cap);
        sizes.push(take);
        rem -= take;
    }
    sizes
}

/// Slice `tokens` into contiguous chunks matching `sizes` (whose sum equals `tokens.len()`).
pub(crate) fn slice_tokens_by_sizes<'a>(tokens: &'a [u32], sizes: &[usize]) -> Vec<&'a [u32]> {
    let mut out = Vec::with_capacity(sizes.len());
    let mut off = 0usize;
    for &sz in sizes {
        out.push(&tokens[off..off + sz]);
        off += sz;
    }
    debug_assert_eq!(off, tokens.len());
    out
}
