//! Live `CompletionBackend` adapter over `accord-engine::ClusterCoordinator` using
//! `ACRD 0.6` `TailOutput` / `HeadOutput` (`WireOp::StageOutputStep`, `op = 23`), native chat
//! template preparation (`WireOp::LeaderChatPrepare`, `op = 16`), deferred KV-park snapshots,
//! and multi-byte UTF-8 token piece assembly.

mod park_utf8;
#[cfg(test)]
mod tests;

pub use park_utf8::Utf8Assembler;
#[cfg(test)]
pub(crate) use park_utf8::DeferredParkStats;
pub(crate) use park_utf8::{
    DeferredParkJob, DeferredParkState, lock_or_recover, recover_if_tainted,
};

use crate::gateway::{ChatCompletionRequest, CompletionBackend, CompletionSession};
use crate::live_session::LiveClusterSession;
use accord_engine::{ClusterCoordinator, LeaderSampleParams};
use accord_wire::{
    ActivationQuant, CAP_NATIVE_DRAFT, CAP_STAGE_OUTPUT_STEP, LeaderChatMessage,
    LeaderChatPrepareReq, LeaderChatPrepareRsp, LeaderDraftTokenOut, MAX_LEADER_RECENT_TOKENS,
    ReadyAck, TapDescriptor,
};
use anyhow::{Result, bail, ensure};
use park_utf8::{random_seed_u64, spawn_deferred_park_worker, to_leader_messages};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

#[derive(Clone)]
struct CachedPreparation {
    messages: Vec<LeaderChatMessage>,
    enable_thinking: Option<bool>,
    prepared: LeaderChatPrepareRsp,
}

/// Production `CompletionBackend` backed by an authenticated `ClusterCoordinator`.
pub struct LiveClusterBackend {
    coord: Arc<Mutex<ClusterCoordinator>>,
    quant: ActivationQuant,
    save_ram_budget_per_stage: u64,
    park_ram_budget_per_stage: u64,
    remote_tap_descs: Vec<TapDescriptor>,
    speculative_max_draft: Option<u32>,
    max_context_tokens: usize,
    prepared: Mutex<Option<CachedPreparation>>,
    turn_gen: Arc<AtomicU64>,
    park_state: Arc<(Mutex<DeferredParkState>, Condvar)>,
    park_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
    hb_stop: Arc<AtomicBool>,
    hb_handle: Mutex<Option<std::thread::JoinHandle<()>>>,
    trace_window: bool,
}

impl Drop for LiveClusterBackend {
    fn drop(&mut self) {
        self.turn_gen.fetch_add(1, Ordering::AcqRel);
        self.hb_stop.store(true, Ordering::Relaxed);
        {
            let (lock, cvar) = &*self.park_state;
            let mut st = lock_or_recover(lock);
            st.stop = true;
            st.pending = None;
            cvar.notify_all();
        }
        if let Some(h) = lock_or_recover(&self.park_handle).take() {
            let _ = h.join();
        }
        if let Some(h) = lock_or_recover(&self.hb_handle).take() {
            let _ = h.join();
        }
    }
}

/// True when connected stage ready ACKs represent `HeadOutput` (`N >= 2`, `Stage 0` advertises
/// `CAP_STAGE_OUTPUT_STEP`, and `Stage N-1` does not).
fn is_head_output_acks(acks: &[&ReadyAck]) -> bool {
    acks.len() >= 2
        && (acks[0].capabilities & CAP_STAGE_OUTPUT_STEP) != 0
        && (acks[acks.len() - 1].capabilities & CAP_STAGE_OUTPUT_STEP) == 0
}

/// Resolve the `CAP_STAGE_OUTPUT_STEP` owner stage index (`0` for `HeadOutput`, `N-1` for
/// `TailOutput`), failing closed when neither `Stage 0` nor `Stage N-1` advertises
/// `CAP_STAGE_OUTPUT_STEP`.
fn resolve_output_owner_ack_idx(acks: &[&ReadyAck]) -> Result<usize> {
    ensure!(!acks.is_empty(), "ClusterCoordinator has no connected stages");
    let last = acks.len() - 1;
    let head_has = (acks[0].capabilities & CAP_STAGE_OUTPUT_STEP) != 0;
    let tail_has = (acks[last].capabilities & CAP_STAGE_OUTPUT_STEP) != 0;
    if is_head_output_acks(acks) {
        return Ok(0);
    }
    if tail_has {
        return Ok(last);
    }
    if acks.len() == 1 && head_has {
        return Ok(0);
    }
    bail!(
        "neither Stage 0 nor final Stage {last} advertises CAP_STAGE_OUTPUT_STEP; ACRD 0.6 StageOutputStep (op = 23) is required"
    );
}

/// Build remote `TapDescriptor`s consumed by the output/draft owner stage:
/// - In `HeadOutput` (`N >= 2` and `Stage 0` advertises `CAP_STAGE_OUTPUT_STEP`), collect remote
///   taps from all non-Head stages `&acks[1..]` (Stage 0 captures its own taps in local VRAM).
/// - In `TailOutput`, collect remote taps from upstream stages `&acks[..N-1]`.
///
/// Every engine emits `TapOrder::PostLayer = 0` for each tapped layer, and downstream sideband
/// collection sorts by `(tap_order, layer_id)`, so remote descriptors keep `tap_order: 0`.
fn build_remote_tap_descs(acks: &[&ReadyAck], quant: ActivationQuant) -> Vec<TapDescriptor> {
    let Some(head) = acks.first() else {
        return Vec::new();
    };
    let remote_acks = if is_head_output_acks(acks) {
        &acks[1..]
    } else {
        &acks[..acks.len().saturating_sub(1)]
    };
    let mut taps = Vec::new();
    for ack in remote_acks {
        for &layer_id in &ack.owned_tap_layers {
            taps.push(TapDescriptor {
                layer_id,
                tap_order: 0,
                dtype: quant,
                owner_stage_id: ack.stage_id,
                tap_width: head.hidden_dim,
                n_rows: 1,
            });
        }
    }
    taps
}

impl LiveClusterBackend {
    pub fn new(
        coord: ClusterCoordinator,
        quant: ActivationQuant,
        save_ram_budget_per_stage: u64,
        park_ram_budget_per_stage: u64,
    ) -> Result<Self> {
        let (min_stage_window, remote_tap_descs, output_supports_native_draft) = {
            let acks = coord.stage_ready_acks();
            let output_idx = resolve_output_owner_ack_idx(&acks)?;
            let min_win = acks.iter().map(|a| a.max_window).min().unwrap_or(1);
            let taps = build_remote_tap_descs(&acks, quant);
            let native_draft = (acks[output_idx].capabilities & CAP_NATIVE_DRAFT) != 0;
            (min_win, taps, native_draft)
        };

        let d = if output_supports_native_draft {
            let stage_cap = min_stage_window.saturating_sub(1);
            let coord_cap = coord.tail_default_max_draft();
            if coord_cap > 0 {
                coord_cap.min(stage_cap)
            } else {
                stage_cap
            }
        } else {
            0
        };
        let speculative_max_draft = (d > 0).then_some(d);

        let coord = Arc::new(Mutex::new(coord));
        let turn_gen = Arc::new(AtomicU64::new(0));
        let park_state = Arc::new((Mutex::new(DeferredParkState::default()), Condvar::new()));
        let park_thread = spawn_deferred_park_worker(
            Arc::clone(&coord),
            Arc::clone(&turn_gen),
            Arc::clone(&park_state),
        )?;

        let hb_stop = Arc::new(AtomicBool::new(false));
        let hb_stop_bg = Arc::clone(&hb_stop);
        let coord_bg = Arc::clone(&coord);
        let hb_thread = std::thread::spawn(move || {
            let mut ticks = 0u32;
            while !hb_stop_bg.load(Ordering::Relaxed) {
                std::thread::sleep(std::time::Duration::from_millis(500));
                ticks = ticks.wrapping_add(1);
                if ticks.is_multiple_of(40)
                    && let Ok(mut guard) = coord_bg.try_lock()
                {
                    let _ = guard.ping_all_stages();
                }
            }
        });

        Ok(Self {
            coord,
            quant,
            save_ram_budget_per_stage,
            park_ram_budget_per_stage,
            remote_tap_descs,
            speculative_max_draft,
            max_context_tokens: 0,
            prepared: Mutex::new(None),
            turn_gen,
            park_state,
            park_handle: Mutex::new(Some(park_thread)),
            hb_stop,
            hb_handle: Mutex::new(Some(hb_thread)),
            trace_window: false,
        })
    }

    /// Enable or disable per-window stderr tracing for sessions created by this backend
    /// (OR-combined with `ACCORD_TRACE_WINDOW` environment override).
    pub fn with_trace_window(mut self, trace_window: bool) -> Self {
        self.trace_window = trace_window;
        self
    }

    /// Set the worker context window cap (`0` = unlimited) for speculative window clamping.
    #[allow(dead_code)]
    pub fn with_max_context_tokens(mut self, max_context_tokens: usize) -> Self {
        self.max_context_tokens = max_context_tokens;
        self
    }

    /// Return the negotiated maximum draft tokens per decode window (`None` when speculative
    /// drafting is disabled or unavailable on the connected stages).
    pub(crate) fn speculative_max_draft(&self) -> Option<u32> {
        self.speculative_max_draft
    }

    #[allow(dead_code)]
    pub fn coordinator_handle(&self) -> Arc<Mutex<ClusterCoordinator>> {
        Arc::clone(&self.coord)
    }

    #[cfg(test)]
    pub(crate) fn set_hold_before_park(&self, hold: bool) {
        let (lock, cvar) = &*self.park_state;
        lock_or_recover(lock).hold_before_park = hold;
        cvar.notify_all();
    }

    #[cfg(test)]
    pub(crate) fn wait_for_park_settlement(&self, min_processed: usize) -> DeferredParkStats {
        let (lock, cvar) = &*self.park_state;
        let mut st = lock_or_recover(lock);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while st.stats.completed + st.stats.cancelled < min_processed {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            if rem.is_zero() {
                break;
            }
            st = cvar.wait_timeout(st, rem).unwrap_or_else(|e| e.into_inner()).0;
        }
        st.stats.clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn make_session(
        &self,
        owner_id: &str,
        turn_gen_id: u64,
        max_output_tokens: usize,
        generated_tokens: usize,
        forwarded_pos: usize,
        effective_max_draft: Option<u32>,
        remote_tap_descs: Vec<TapDescriptor>,
        pending_emits: VecDeque<LeaderDraftTokenOut>,
        finish_after_drain: Option<String>,
        recent_tokens: Vec<u32>,
        eos_ids: Vec<u32>,
        sample_base: LeaderSampleParams,
        next_window_tokens: Vec<u32>,
        open_reasoning_close_tag: Option<String>,
    ) -> LiveClusterSession {
        let base_seed = sample_base.seed;
        LiveClusterSession {
            coord: Arc::clone(&self.coord),
            quant: self.quant,
            owner_id: owner_id.to_string(),
            park_ram_budget_per_stage: self.park_ram_budget_per_stage,
            turn_gen_id,
            turn_gen: Arc::clone(&self.turn_gen),
            park_state: Arc::clone(&self.park_state),
            max_output_tokens,
            max_context_tokens: self.max_context_tokens,
            generated_tokens,
            forwarded_pos,
            effective_max_draft,
            remote_tap_descs,
            pending_emits,
            finish_after_drain,
            recent_tokens,
            eos_ids,
            sample_base,
            base_seed,
            utf8: Utf8Assembler::default(),
            deferred_finish: None,
            next_window_tokens,
            open_reasoning_close_tag,
            trace_window: crate::live_session::resolve_trace_window_from_env(self.trace_window),
        }
    }
}

impl CompletionBackend for LiveClusterBackend {
    fn count_prompt_tokens(&self, req: &ChatCompletionRequest) -> Result<usize> {
        // Cancel any pending deferred `Park` from a prior turn immediately before acquiring `coord`.
        self.turn_gen.fetch_add(1, Ordering::AcqRel);
        let messages = to_leader_messages(req);
        let enable_thinking = req.effective_enable_thinking();
        let prep_req = LeaderChatPrepareReq {
            messages: messages.clone(),
            enable_thinking,
        };
        let mut coord = lock_or_recover(&self.coord);
        recover_if_tainted(&mut coord)?;
        let prepared = coord.leader_prepare_chat(&prep_req)?;
        let count = prepared.prompt_ids.len();
        *lock_or_recover(&self.prepared) = Some(CachedPreparation {
            messages,
            enable_thinking,
            prepared,
        });
        Ok(count)
    }

    fn start_turn(
        &self,
        req: &ChatCompletionRequest,
        owner_id: &str,
        max_output_tokens: usize,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn CompletionSession>> {
        ensure!(!cancel.load(Ordering::Relaxed), "request cancelled before stage prefill");
        // Bump generation BEFORE locking `coord` so any pending deferred `Park` is cancelled!
        let my_turn_gen = self.turn_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let messages = to_leader_messages(req);
        let enable_thinking = req.effective_enable_thinking();
        let cached = lock_or_recover(&self.prepared)
            .take()
            .filter(|c| c.messages == messages && c.enable_thinking == enable_thinking);

        let temperature = req.temperature.unwrap_or(0.6);
        let greedy = temperature == 0.0;
        let sample_base = LeaderSampleParams {
            temperature,
            top_p: req.top_p.unwrap_or(if greedy { 1.0 } else { 0.95 }),
            min_p: req.min_p.unwrap_or(if greedy { 0.0 } else { 0.05 }),
            top_k: req.top_k.unwrap_or(if greedy { 1 } else { 40 }),
            repeat_penalty: req
                .effective_repeat_penalty()
                .unwrap_or(if greedy { 1.0 } else { 1.05 }),
            seed: req.seed.unwrap_or_else(random_seed_u64),
            top_logprobs: 0,
            recent_tokens: Vec::new(),
        };

        let mut coord = lock_or_recover(&self.coord);
        recover_if_tainted(&mut coord)?;

        let prep = match cached {
            Some(c) => c.prepared,
            None => coord.leader_prepare_chat(&LeaderChatPrepareReq {
                messages,
                enable_thinking,
            })?,
        };

        let recent_start = prep.prompt_ids.len().saturating_sub(MAX_LEADER_RECENT_TOKENS);
        let params_0 = LeaderSampleParams {
            recent_tokens: prep.prompt_ids[recent_start..].to_vec(),
            ..sample_base.clone()
        };
        let rem_out_after_prefill = max_output_tokens.saturating_sub(1);
        let rem_ctx_after_prefill = if self.max_context_tokens > 0 {
            self.max_context_tokens.saturating_sub(prep.prompt_ids.len())
        } else {
            usize::MAX
        };
        let prefill_draft_cap = rem_out_after_prefill
            .min(rem_ctx_after_prefill)
            .saturating_sub(1)
            .min(u32::MAX as usize) as u32;
        let max_draft = self.speculative_max_draft.unwrap_or(0).min(prefill_draft_cap);
        // Synchronous prefill with no progress callback; the HTTP gateway flushes `200 OK` SSE
        // headers and an initial `: keep-alive` comment before calling `start_turn` so long
        // prefills do not trigger proxy/client idle header timeouts.
        let rsp = coord.prefill_tail_output_with_prefix_cache(
            owner_id,
            &prep.prompt_ids,
            &prep.generation_suffix_ids,
            self.quant,
            &self.remote_tap_descs,
            &params_0,
            max_draft,
            &[],
            self.save_ram_budget_per_stage,
        )?;

        let forwarded_pos = coord.forwarded_pos() as usize;
        let open_reasoning_close_tag = prep.open_reasoning_close_tag;
        let mut recent_tokens = prep.prompt_ids;
        let mut pending_emits = VecDeque::new();
        let mut generated_tokens = 0usize;
        let mut finish_after_drain = None;
        for item in rsp.emitted {
            if item.is_eos || item.is_stop || prep.eos_ids.contains(&item.token_id) {
                coord.set_pending_token(None)?;
                finish_after_drain = Some("stop".to_string());
                break;
            }
            generated_tokens += 1;
            recent_tokens.push(item.token_id);
            pending_emits.push_back(item);
            if generated_tokens >= max_output_tokens
                || (self.max_context_tokens > 0 && forwarded_pos >= self.max_context_tokens)
            {
                if self.max_context_tokens > 0 && forwarded_pos >= self.max_context_tokens {
                    coord.set_pending_token(None)?;
                }
                finish_after_drain = Some("length".to_string());
                break;
            }
        }
        if finish_after_drain.is_none()
            && self.max_context_tokens > 0
            && forwarded_pos >= self.max_context_tokens
        {
            coord.set_pending_token(None)?;
            finish_after_drain = Some("length".to_string());
        }
        let next_window_tokens = if finish_after_drain.is_some() {
            Vec::new()
        } else {
            rsp.next_window_tokens
        };
        drop(coord);

        Ok(Box::new(self.make_session(
            owner_id,
            my_turn_gen,
            max_output_tokens,
            generated_tokens,
            forwarded_pos,
            self.speculative_max_draft,
            self.remote_tap_descs.clone(),
            pending_emits,
            finish_after_drain,
            recent_tokens,
            prep.eos_ids,
            sample_base,
            next_window_tokens,
            open_reasoning_close_tag,
        )))
    }
}
