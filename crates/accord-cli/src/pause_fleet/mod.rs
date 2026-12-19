//! Deadlock-free live worker teardown and respawn runtime for `accord pause`, `accord resume`,
//! and `--idle-unload`.
//!
//! Role: bridges `GatewayServer`'s `PauseController` and `CompletionBackend` traits to real
//! `LiveClusterBackend` + `LiveWorkerFleet` lifecycle management without touching `live_chat.rs`.
//! Inputs: initial `ActiveFleetBundle` and a reusable `LiveClusterReconnector` (or test closure).
//! Outputs: swappable `CompletionBackend` / `PauseController` runtime and deterministic teardown.
//! Invariants: `backend` ALWAYS drops strictly before `fleet` so `ClusterCoordinator` disconnects
//! before workers terminate; `slot` is NEVER held while dropping bundles or running `respawn()`;
//! `lifecycle_op` serializes pause/resume/shutdown transitions; failed `on_resume` leaves `slot`
//! unloaded (`None`) so `GatewayPauseState` remains paused and can retry cleanly.

mod reconnect;

#[allow(unused_imports)]
pub(crate) use reconnect::ProbedRemoteAgent;
pub(crate) use reconnect::{
    LiveClusterReconnector, RemoteSliceSpec, authenticate_and_probe_remote_agent,
    build_cluster_respawn_fn, compute_session_ram_budgets,
};

use crate::gateway::{
    ChatCompletionRequest, CompletionBackend, CompletionSession, PauseController,
};
use anyhow::Result;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard};

pub(super) fn lock_or_recover<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Active inference backend paired with its backing worker fleet (`LiveWorkerFleet` or test mock).
///
/// Field declaration order guarantees `backend` drops strictly BEFORE `fleet` even on implicit
/// drop, so `ClusterCoordinator` disconnects before local/remote stage workers terminate.
pub struct ActiveFleetBundle {
    pub backend: Arc<dyn CompletionBackend>,
    pub fleet: Box<dyn Send>,
}

impl ActiveFleetBundle {
    pub fn new(backend: Arc<dyn CompletionBackend>, fleet: Box<dyn Send>) -> Self {
        Self { backend, fleet }
    }

    /// Explicitly tear down `backend` first and `fleet` second to release VRAM and remote RAM.
    pub fn teardown(self) {
        let Self { backend, fleet } = self;
        drop(backend);
        drop(fleet);
    }
}

/// Factory closure invoked by [`SwappablePauseRuntime::on_resume`] to reconnect and respawn workers.
pub type FleetRespawnFn = Box<dyn Fn() -> Result<ActiveFleetBundle> + Send + Sync>;

/// Deadlock-free swappable runtime implementing both [`CompletionBackend`] and [`PauseController`].
///
/// Lock discipline:
/// 1. `lifecycle_op` serializes `on_pause`, `on_resume`, and `shutdown`.
/// 2. `slot` is a leaf lock held ONLY for pointer swap / `Arc::clone` — never across `Drop`
///    (which may send TCP `StopWorker` RPCs) or `respawn()`.
/// 3. `CompletionBackend` methods never acquire `lifecycle_op`.
pub struct SwappablePauseRuntime {
    lifecycle_op: Mutex<()>,
    slot: Mutex<Option<ActiveFleetBundle>>,
    respawn: FleetRespawnFn,
}

impl SwappablePauseRuntime {
    pub fn new(
        initial: ActiveFleetBundle,
        respawn: impl Fn() -> Result<ActiveFleetBundle> + Send + Sync + 'static,
    ) -> Self {
        Self {
            lifecycle_op: Mutex::new(()),
            slot: Mutex::new(Some(initial)),
            respawn: Box::new(respawn),
        }
    }

    /// Return `true` when an active backend and worker fleet are currently loaded.
    #[cfg(test)]
    pub fn is_loaded(&self) -> bool {
        lock_or_recover(&self.slot).is_some()
    }

    /// Idempotently unload the active backend and worker fleet (`backend` first, then `fleet`).
    ///
    /// Safe to invoke on `Ctrl+C`, `accord down`, and `Drop` regardless of whether the runtime is
    /// currently running or already paused.
    pub fn shutdown(&self) {
        let _op = lock_or_recover(&self.lifecycle_op);
        let active = {
            let mut guard = lock_or_recover(&self.slot);
            guard.take()
        };
        if let Some(bundle) = active {
            bundle.teardown();
        }
    }

    fn active_backend(&self) -> Result<Arc<dyn CompletionBackend>> {
        let guard = lock_or_recover(&self.slot);
        guard
            .as_ref()
            .map(|bundle| Arc::clone(&bundle.backend))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "workers are currently unloaded; run 'accord resume' to reload the cluster"
                )
            })
    }
}

impl Drop for SwappablePauseRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl PauseController for SwappablePauseRuntime {
    fn on_pause(&self, reason: &str) -> Result<()> {
        let _op = lock_or_recover(&self.lifecycle_op);
        let active = {
            let mut guard = lock_or_recover(&self.slot);
            guard.take()
        };
        if let Some(bundle) = active {
            eprintln!("accord: pausing cluster ({reason}) — unloading workers...");
            bundle.teardown();
            eprintln!("accord: workers unloaded (VRAM and remote RAM freed).");
        }
        Ok(())
    }

    fn on_resume(&self) -> Result<()> {
        let _op = lock_or_recover(&self.lifecycle_op);
        {
            let guard = lock_or_recover(&self.slot);
            if guard.is_some() {
                return Ok(());
            }
        }
        eprintln!("accord: resuming cluster — reconnecting and respawning workers...");
        let new_bundle = (self.respawn)()?;
        {
            let mut guard = lock_or_recover(&self.slot);
            *guard = Some(new_bundle);
        }
        eprintln!("accord: cluster resumed and ready.");
        Ok(())
    }
}

impl CompletionBackend for SwappablePauseRuntime {
    fn count_prompt_tokens(&self, req: &ChatCompletionRequest) -> Result<usize> {
        let backend = self.active_backend()?;
        backend.count_prompt_tokens(req)
    }

    fn start_turn(
        &self,
        req: &ChatCompletionRequest,
        owner_id: &str,
        max_output_tokens: usize,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn CompletionSession>> {
        let backend = self.active_backend()?;
        backend.start_turn(req, owner_id, max_output_tokens, cancel)
    }
}

impl PauseController for Arc<SwappablePauseRuntime> {
    fn on_pause(&self, reason: &str) -> Result<()> {
        self.as_ref().on_pause(reason)
    }

    fn on_resume(&self) -> Result<()> {
        self.as_ref().on_resume()
    }
}

impl CompletionBackend for Arc<SwappablePauseRuntime> {
    fn count_prompt_tokens(&self, req: &ChatCompletionRequest) -> Result<usize> {
        self.as_ref().count_prompt_tokens(req)
    }

    fn start_turn(
        &self,
        req: &ChatCompletionRequest,
        owner_id: &str,
        max_output_tokens: usize,
        cancel: Arc<AtomicBool>,
    ) -> Result<Box<dyn CompletionSession>> {
        self.as_ref()
            .start_turn(req, owner_id, max_output_tokens, cancel)
    }
}

#[cfg(test)]
mod tests;
