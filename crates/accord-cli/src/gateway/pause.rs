//! Gateway pause/resume lifecycle state, idle-activity tracking, and pause-aware backend wrapper.
//!
//! Inputs:
//! - `GatewayScheduler` snapshots and optional `PauseController` hooks for worker unload/reload.
//! - Manual pause/resume control verbs via `ControlHooks` and automatic `idle_unload` triggers.
//!
//! Outputs & invariants:
//! - Closes the admission window before invoking `on_pause` teardown and rolls back on failure.
//! - Rejects completion requests while paused and updates idle timestamps across every turn lifecycle.

use super::scheduler::GatewayScheduler;
use super::{ChatCompletionRequest, CompletionBackend, CompletionSession, TurnStep};
use anyhow::{Result, bail};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Optional lifecycle hook invoked when the gateway pauses (manually or after `idle_unload`)
/// or resumes, allowing `accord up` to release or reload local and remote workers.
pub trait PauseController: Send + Sync {
    fn on_pause(&self, reason: &str) -> Result<()>;
    fn on_resume(&self) -> Result<()>;
}

pub(super) struct GatewayPauseState {
    paused: AtomicBool,
    origin: Instant,
    last_activity_ms: AtomicU64,
    sched: Arc<GatewayScheduler>,
    controller: Option<Arc<dyn PauseController>>,
    op_lock: Mutex<()>,
}

impl GatewayPauseState {
    pub(super) fn new(
        sched: Arc<GatewayScheduler>,
        controller: Option<Arc<dyn PauseController>>,
    ) -> Arc<Self> {
        Arc::new(Self {
            paused: AtomicBool::new(false),
            origin: Instant::now(),
            last_activity_ms: AtomicU64::new(0),
            sched,
            controller,
            op_lock: Mutex::new(()),
        })
    }

    fn elapsed_ms(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn record_activity(&self) {
        self.last_activity_ms
            .store(self.elapsed_ms(), Ordering::Release);
    }

    pub(super) fn idle_duration(&self) -> Duration {
        let now = self.elapsed_ms();
        let last = self.last_activity_ms.load(Ordering::Acquire);
        Duration::from_millis(now.saturating_sub(last))
    }

    pub(super) fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }

    pub(super) fn pause(&self, reason: &str) -> Result<()> {
        let _guard = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.paused.load(Ordering::SeqCst) {
            return Ok(());
        }
        let (active, queued, _) = self.sched.snapshot();
        if active || queued > 0 {
            bail!(
                "cannot pause while {} turn(s) are active or queued",
                usize::from(active) + queued
            );
        }
        // Close the admission window BEFORE invoking `on_pause` (worker teardown), then re-check
        // scheduler state so a turn admitted just before `paused = true` aborts the pause instead
        // of racing against worker unload.
        self.paused.store(true, Ordering::SeqCst);
        let (active_after, queued_after, _) = self.sched.snapshot();
        if active_after || queued_after > 0 {
            self.paused.store(false, Ordering::SeqCst);
            bail!(
                "cannot pause while {} turn(s) are active or queued",
                usize::from(active_after) + queued_after
            );
        }
        if let Some(ref ctl) = self.controller
            && let Err(err) = ctl.on_pause(reason)
        {
            self.paused.store(false, Ordering::SeqCst);
            return Err(err);
        }
        Ok(())
    }

    fn resume(&self) -> Result<()> {
        let _guard = self.op_lock.lock().unwrap_or_else(|e| e.into_inner());
        if !self.paused.load(Ordering::SeqCst) {
            return Ok(());
        }
        if let Some(ref ctl) = self.controller {
            ctl.on_resume()?;
        }
        self.paused.store(false, Ordering::SeqCst);
        self.record_activity();
        Ok(())
    }
}

impl crate::run_state::ControlHooks for GatewayPauseState {
    fn on_pause(&self) -> Result<()> {
        self.pause("manual")
    }

    fn on_resume(&self) -> Result<()> {
        self.resume()
    }

    fn is_paused(&self) -> bool {
        self.is_paused()
    }

    fn idle_secs(&self) -> u64 {
        self.idle_duration().as_secs()
    }
}

struct ActivityTrackingSession {
    inner: Box<dyn CompletionSession>,
    pause: Arc<GatewayPauseState>,
}

impl CompletionSession for ActivityTrackingSession {
    fn next_step(&mut self, cancel: &AtomicBool) -> Result<TurnStep> {
        self.inner.next_step(cancel)
    }

    fn generated_tokens(&self) -> Option<usize> {
        self.inner.generated_tokens()
    }

    fn initial_reasoning_close_tag(&self) -> Option<&str> {
        self.inner.initial_reasoning_close_tag()
    }

    fn finalize_turn(&mut self) -> Result<()> {
        let res = self.inner.finalize_turn();
        self.pause.record_activity();
        res
    }

    fn abort_turn(&mut self) {
        self.inner.abort_turn();
        self.pause.record_activity();
    }
}

impl Drop for ActivityTrackingSession {
    fn drop(&mut self) {
        self.pause.record_activity();
    }
}

pub(super) struct PauseAwareBackend {
    pub(super) inner: Arc<dyn CompletionBackend>,
    pub(super) pause: Arc<GatewayPauseState>,
}

impl CompletionBackend for PauseAwareBackend {
    fn is_paused(&self) -> bool {
        self.pause.is_paused()
    }

    fn count_prompt_tokens(&self, req: &ChatCompletionRequest) -> Result<usize> {
        if self.pause.is_paused() {
            bail!(
                "gateway is paused (workers unloaded). Hint: run 'accord resume' to resume serving"
            );
        }
        self.pause.record_activity();
        self.inner.count_prompt_tokens(req)
    }

    fn start_turn(
        &self,
        req: &ChatCompletionRequest,
        owner_id: &str,
        max_output_tokens: usize,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn CompletionSession>> {
        if self.pause.is_paused() {
            bail!(
                "gateway is paused (workers unloaded). Hint: run 'accord resume' to resume serving"
            );
        }
        self.pause.record_activity();
        let sess = self
            .inner
            .start_turn(req, owner_id, max_output_tokens, cancel)?;
        Ok(Box::new(ActivityTrackingSession {
            inner: sess,
            pause: Arc::clone(&self.pause),
        }))
    }
}
