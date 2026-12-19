//! Per-turn `LiveClusterSession` implementing `CompletionSession` over `ClusterCoordinator`
//! using `ACRD 0.6` `TailOutput` / `HeadOutput` (`WireOp::StageOutputStep`, `op = 23`),
//! incremental UTF-8 assembly, synchronous `FinalizeTurn`, and generation-guarded deferred KV parking.

use crate::gateway::{CompletionSession, TurnStep};
use crate::live_chat::{
    DeferredParkJob, DeferredParkState, Utf8Assembler, lock_or_recover, recover_if_tainted,
};
use accord_engine::{ClusterCoordinator, LeaderSampleParams};
use accord_wire::{
    ActivationQuant, LeaderDraftTokenOut, MAX_LEADER_RECENT_TOKENS, TapDescriptor,
};
use anyhow::{Result, bail};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

pub(crate) struct LiveClusterSession {
    pub(crate) coord: Arc<Mutex<ClusterCoordinator>>,
    pub(crate) quant: ActivationQuant,
    pub(crate) owner_id: String,
    pub(crate) park_ram_budget_per_stage: u64,
    pub(crate) turn_gen_id: u64,
    pub(crate) turn_gen: Arc<AtomicU64>,
    pub(crate) park_state: Arc<(Mutex<DeferredParkState>, Condvar)>,
    pub(crate) max_output_tokens: usize,
    pub(crate) max_context_tokens: usize,
    pub(crate) generated_tokens: usize,
    pub(crate) forwarded_pos: usize,
    pub(crate) effective_max_draft: Option<u32>,
    pub(crate) remote_tap_descs: Vec<TapDescriptor>,
    pub(crate) pending_emits: VecDeque<LeaderDraftTokenOut>,
    pub(crate) finish_after_drain: Option<String>,
    pub(crate) recent_tokens: Vec<u32>,
    pub(crate) eos_ids: Vec<u32>,
    pub(crate) sample_base: LeaderSampleParams,
    pub(crate) base_seed: u64,
    pub(crate) utf8: Utf8Assembler,
    pub(crate) deferred_finish: Option<String>,
    pub(crate) next_window_tokens: Vec<u32>,
    pub(crate) open_reasoning_close_tag: Option<String>,
    pub(crate) trace_window: bool,
}

/// Clamp `(window_len, max_draft)` against remaining output budget (`max_output_tokens -
/// generated_tokens`) and remaining context (`max_context_tokens - forwarded_pos`, `0` =
/// unlimited). Guarantees `forwarded_pos + window_len <= max_context_tokens` (accounting for the
/// leading `pending_token` slot) and limits `max_draft` to `remaining.saturating_sub(2)`.
pub(crate) fn clamp_speculative_window_and_draft(
    requested_window_len: usize,
    configured_max_draft: u32,
    max_output_tokens: usize,
    generated_tokens: usize,
    max_context_tokens: usize,
    forwarded_pos: usize,
) -> (usize, u32) {
    let rem_out = max_output_tokens.saturating_sub(generated_tokens);
    let rem_ctx = if max_context_tokens > 0 {
        max_context_tokens.saturating_sub(forwarded_pos)
    } else {
        usize::MAX
    };
    let rem = rem_out.min(rem_ctx);
    let clamped_win = requested_window_len.min(rem);
    if clamped_win == 0 {
        return (0, 0);
    }
    let draft_cap = rem.saturating_sub(2).min(u32::MAX as usize) as u32;
    (clamped_win, configured_max_draft.min(draft_cap))
}

impl LiveClusterSession {
    fn finish_with_flush(&mut self, reason: String) -> TurnStep {
        let rem = self.utf8.flush_lossy();
        if !rem.is_empty() {
            self.deferred_finish = Some(reason);
            return TurnStep::Token(rem);
        }
        TurnStep::Finished {
            finish_reason: reason,
        }
    }

    fn next_step_tail_output(&mut self, cancel: &AtomicBool) -> Result<TurnStep> {
        loop {
            if cancel.load(Ordering::Relaxed) {
                bail!("turn cancelled by client disconnect or timeout");
            }
            while let Some(item) = self.pending_emits.pop_front() {
                let mut emitted = self.utf8.push_and_drain(&item.piece_bytes);
                if !emitted.is_empty() {
                    if self.generated_tokens >= self.max_output_tokens
                        && self.pending_emits.is_empty()
                    {
                        emitted.push_str(&self.utf8.flush_lossy());
                    }
                    return Ok(TurnStep::Token(emitted));
                }
            }
            if let Some(reason) = self.finish_after_drain.take() {
                return Ok(self.finish_with_flush(reason));
            }
            if self.generated_tokens >= self.max_output_tokens
                || (self.max_context_tokens > 0 && self.forwarded_pos >= self.max_context_tokens)
            {
                if self.max_context_tokens > 0 && self.forwarded_pos >= self.max_context_tokens {
                    let mut coord = lock_or_recover(&self.coord);
                    let _ = coord.set_pending_token(None);
                }
                return Ok(self.finish_with_flush("length".to_string()));
            }

            let mut window_tokens = std::mem::take(&mut self.next_window_tokens);
            if window_tokens.is_empty() {
                return Ok(self.finish_with_flush("stop".to_string()));
            }
            let (clamped_len, max_draft) = clamp_speculative_window_and_draft(
                window_tokens.len(),
                self.effective_max_draft.unwrap_or(0),
                self.max_output_tokens,
                self.generated_tokens,
                self.max_context_tokens,
                self.forwarded_pos,
            );
            if clamped_len == 0 {
                if self.max_context_tokens > 0 && self.forwarded_pos >= self.max_context_tokens {
                    let mut coord = lock_or_recover(&self.coord);
                    let _ = coord.set_pending_token(None);
                }
                return Ok(self.finish_with_flush("length".to_string()));
            }
            window_tokens.truncate(clamped_len);

            let tail_slice_start = self
                .recent_tokens
                .len()
                .saturating_sub(MAX_LEADER_RECENT_TOKENS);
            self.sample_base.seed = self.base_seed.wrapping_add(self.generated_tokens as u64);
            self.sample_base.recent_tokens.clear();
            self.sample_base
                .recent_tokens
                .extend_from_slice(&self.recent_tokens[tail_slice_start..]);

            let trace_win = self.trace_window;
            let t0 = trace_win.then(std::time::Instant::now);
            let mut coord = lock_or_recover(&self.coord);
            let rsp = coord.step_tail_output(
                &window_tokens,
                self.quant,
                &self.remote_tap_descs,
                &self.sample_base,
                max_draft,
                &[],
            )?;
            self.forwarded_pos = rsp.hdr.position as usize;
            if let Some(start) = t0 {
                let tot_ms = start.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "[accord-tail-win] nt={} acc={}/{} rb={} tot={tot_ms:.1}ms",
                    window_tokens.len(),
                    rsp.accepted_count,
                    window_tokens.len().saturating_sub(1),
                    rsp.upstream_rollback_tokens,
                );
            }

            for item in rsp.emitted {
                if item.is_eos || item.is_stop || self.eos_ids.contains(&item.token_id) {
                    coord.set_pending_token(None)?;
                    self.finish_after_drain = Some("stop".to_string());
                    self.next_window_tokens.clear();
                    break;
                }
                self.generated_tokens += 1;
                self.recent_tokens.push(item.token_id);
                self.pending_emits.push_back(item);
                if self.generated_tokens >= self.max_output_tokens
                    || (self.max_context_tokens > 0 && self.forwarded_pos >= self.max_context_tokens)
                {
                    if self.max_context_tokens > 0 && self.forwarded_pos >= self.max_context_tokens {
                        coord.set_pending_token(None)?;
                    }
                    self.finish_after_drain = Some("length".to_string());
                    self.next_window_tokens.clear();
                    break;
                }
            }
            if self.finish_after_drain.is_none() {
                self.next_window_tokens = rsp.next_window_tokens;
            }
        }
    }
}

impl CompletionSession for LiveClusterSession {
    fn next_step(&mut self, cancel: &AtomicBool) -> Result<TurnStep> {
        if let Some(reason) = self.deferred_finish.take() {
            return Ok(TurnStep::Finished {
                finish_reason: reason,
            });
        }
        self.next_step_tail_output(cancel)
    }

    fn generated_tokens(&self) -> Option<usize> {
        Some(self.generated_tokens.saturating_sub(self.pending_emits.len()))
    }

    fn initial_reasoning_close_tag(&self) -> Option<&str> {
        self.open_reasoning_close_tag.as_deref()
    }

    fn finalize_turn(&mut self) -> Result<()> {
        let mut coord = lock_or_recover(&self.coord);
        // Synchronously complete `FinalizeTurn` (flushing any pending token + trimming uncommitted
        // speculative tail across all stages) BEFORE Gateway emits SSE `[DONE]`.
        let _ = coord.finalize_turn_with_leader_embed(self.quant, None)?;
        let park_ids = coord.committed_tokens().to_vec();
        drop(coord);

        // Defer ONLY `Park` snapshot retention until after `[DONE]` under the `turn_gen` guard.
        if self.park_ram_budget_per_stage > 0
            && !park_ids.is_empty()
            && self.turn_gen.load(Ordering::Acquire) == self.turn_gen_id
        {
            let (lock, cvar) = &*self.park_state;
            let mut st = lock_or_recover(lock);
            if !st.stop && self.turn_gen.load(Ordering::Acquire) == self.turn_gen_id {
                st.pending = Some(DeferredParkJob {
                    expected_gen: self.turn_gen_id,
                    owner_id: self.owner_id.clone(),
                    park_ids,
                    ram_budget_per_stage: self.park_ram_budget_per_stage,
                });
                #[cfg(test)]
                {
                    st.stats.scheduled += 1;
                }
                cvar.notify_one();
            }
        }
        Ok(())
    }

    fn abort_turn(&mut self) {
        self.turn_gen.fetch_add(1, Ordering::AcqRel);
        let mut coord = lock_or_recover(&self.coord);
        if coord.is_tainted() {
            let _ = recover_if_tainted(&mut coord);
            return;
        }
        let _ = coord.set_pending_token(None);
        if coord
            .finalize_turn_with_leader_embed(self.quant, None)
            .is_err()
        {
            let _ = recover_if_tainted(&mut coord);
        }
    }
}

/// Resolve window tracing once at session creation so decode windows never lock the process
/// environment table on every step.
pub(crate) fn resolve_trace_window_from_env(explicit_trace: bool) -> bool {
    if explicit_trace {
        return true;
    }
    resolve_trace_window(
        false,
        std::env::var("ACCORD_TRACE_WINDOW").ok().as_deref(),
    )
}

fn resolve_trace_window(explicit_trace: bool, env_override: Option<&str>) -> bool {
    explicit_trace || parse_env_truthy(env_override)
}

fn parse_env_truthy(raw: Option<&str>) -> bool {
    raw.is_some_and(|s| {
        !matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "false" | "off" | "no"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::{clamp_speculative_window_and_draft, parse_env_truthy, resolve_trace_window};

    #[test]
    fn speculative_window_and_draft_clamp_boundary_zero_one_two_four() {
        // Context-limited boundary checks (max_output_tokens = 100, generated = 1).
        assert_eq!(clamp_speculative_window_and_draft(4, 3, 100, 1, 100, 100), (0, 0));
        assert_eq!(clamp_speculative_window_and_draft(4, 3, 100, 1, 100, 99), (1, 0));
        assert_eq!(clamp_speculative_window_and_draft(4, 3, 100, 1, 100, 98), (2, 0));
        assert_eq!(clamp_speculative_window_and_draft(4, 3, 100, 1, 100, 96), (4, 2));

        // Output-limited boundary checks with unlimited context (max_context_tokens = 0).
        assert_eq!(clamp_speculative_window_and_draft(4, 3, 10, 10, 0, 50), (0, 0));
        assert_eq!(clamp_speculative_window_and_draft(4, 3, 10, 9, 0, 50), (1, 0));
        assert_eq!(clamp_speculative_window_and_draft(4, 3, 10, 8, 0, 50), (2, 0));
        assert_eq!(clamp_speculative_window_and_draft(4, 3, 10, 6, 0, 50), (4, 2));

        // Ample budget preserves full requested window and configured max_draft.
        assert_eq!(clamp_speculative_window_and_draft(4, 3, 100, 1, 100, 20), (4, 3));
        assert_eq!(clamp_speculative_window_and_draft(4, 3, 100, 1, 0, 500), (4, 3));
    }

    #[test]
    fn env_truthy_treats_zero_false_off_empty_as_disabled() {
        assert!(!parse_env_truthy(None));
        assert!(!parse_env_truthy(Some("")));
        assert!(!parse_env_truthy(Some("  ")));
        assert!(!parse_env_truthy(Some("0")));
        assert!(!parse_env_truthy(Some("false")));
        assert!(!parse_env_truthy(Some("FALSE")));
        assert!(!parse_env_truthy(Some("off")));
        assert!(!parse_env_truthy(Some("no")));
        assert!(parse_env_truthy(Some("1")));
        assert!(parse_env_truthy(Some("true")));
    }

    #[test]
    fn trace_window_combines_explicit_flag_with_env_fallback() {
        assert!(!resolve_trace_window(false, None));
        assert!(!resolve_trace_window(false, Some("0")));
        assert!(resolve_trace_window(false, Some("1")));
        assert!(resolve_trace_window(true, None));
        assert!(resolve_trace_window(true, Some("0")));
        assert!(resolve_trace_window(true, Some("1")));
    }
}
