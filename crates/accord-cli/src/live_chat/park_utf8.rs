//! Deferred KV-park worker state, mutex/taint recovery helpers, incremental UTF-8 token
//! piece assembler, and small chat-turn helpers for `live_chat`.
//!
//! Input: committed token IDs from finished turns, mutex handles, and raw token piece bytes.
//! Output: background deferred-park thread, recovered coordinator sessions, and valid UTF-8
//! text chunks without broken multi-byte codepoints.
//! Invariants: deferred park jobs cancel immediately on `turn_gen` bump; incomplete trailing
//! UTF-8 byte sequences buffer across tokens until completed or flushed on turn end.

use crate::gateway::ChatCompletionRequest;
use accord_engine::ClusterCoordinator;
use accord_wire::{LeaderChatMessage, generate_nonce_32};
use anyhow::{Context, Result};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

pub(crate) struct DeferredParkJob {
    pub(crate) expected_gen: u64,
    pub(crate) owner_id: String,
    pub(crate) park_ids: Vec<u32>,
    pub(crate) ram_budget_per_stage: u64,
}

#[derive(Default)]
pub(crate) struct DeferredParkState {
    pub(crate) pending: Option<DeferredParkJob>,
    pub(crate) stop: bool,
    #[cfg(test)]
    pub(crate) hold_before_park: bool,
    #[cfg(test)]
    pub(crate) stats: DeferredParkStats,
}

#[cfg(test)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct DeferredParkStats {
    pub scheduled: usize,
    pub completed: usize,
    pub cancelled: usize,
}

pub(crate) fn lock_or_recover<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn recover_if_tainted(coord: &mut ClusterCoordinator) -> Result<()> {
    if !coord.is_tainted() {
        return Ok(());
    }
    let next_epoch = coord.next_recovery_epoch()?;
    if coord.reset_session(next_epoch, false).is_err() {
        let retry_epoch = coord.next_recovery_epoch()?;
        coord.reset_session(retry_epoch, true)?;
    }
    Ok(())
}

pub(super) fn spawn_deferred_park_worker(
    coord_park: Arc<Mutex<ClusterCoordinator>>,
    turn_gen_bg: Arc<AtomicU64>,
    park_state_bg: Arc<(Mutex<DeferredParkState>, Condvar)>,
) -> Result<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("accord-deferred-park".into())
        .spawn(move || {
            let (lock, cvar) = &*park_state_bg;
            loop {
                let job = {
                    let mut st = lock_or_recover(lock);
                    loop {
                        if st.stop {
                            return;
                        }
                        if let Some(j) = st.pending.take() {
                            #[cfg(test)]
                            while st.hold_before_park && !st.stop {
                                st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                            }
                            if st.stop {
                                return;
                            }
                            break j;
                        }
                        st = cvar.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                };
                let mut parked = false;
                if turn_gen_bg.load(Ordering::Acquire) == job.expected_gen {
                    let mut guard = lock_or_recover(&coord_park);
                    if turn_gen_bg.load(Ordering::Acquire) == job.expected_gen {
                        let _ = guard.park_committed_state(
                            &job.owner_id,
                            &job.park_ids,
                            job.ram_budget_per_stage,
                        );
                        parked = true;
                    }
                }
                #[cfg(test)]
                {
                    let mut st = lock_or_recover(lock);
                    if parked {
                        st.stats.completed += 1;
                    } else {
                        st.stats.cancelled += 1;
                    }
                    cvar.notify_all();
                }
                let _ = parked;
            }
        })
        .context("failed to spawn deferred park worker thread")
}

/// Incremental UTF-8 decoder buffering incomplete trailing multi-byte sequences across tokens
/// so split UTF-8 codepoints (such as 3-byte Japanese characters or 4-byte emoji) never emit
/// replacement characters or empty SSE deltas.
#[derive(Default)]
pub struct Utf8Assembler {
    buf: Vec<u8>,
}

impl Utf8Assembler {
    pub fn push_and_drain(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.buf.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.buf.clear();
                    break;
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        let valid_prefix =
                            std::str::from_utf8(&self.buf[..valid_len]).unwrap_or_default();
                        out.push_str(valid_prefix);
                        self.buf.drain(..valid_len);
                    }
                    match err.error_len() {
                        None => {
                            // Incomplete trailing multi-byte UTF-8 sequence (1..=3 bytes): wait for next token!
                            break;
                        }
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.buf.drain(..bad_len);
                        }
                    }
                }
            }
        }
        out
    }

    pub fn flush_lossy(&mut self) -> String {
        if self.buf.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        s
    }
}

pub(super) fn to_leader_messages(req: &ChatCompletionRequest) -> Vec<LeaderChatMessage> {
    crate::gateway::render_leader_messages(req)
}

pub(super) fn random_seed_u64() -> u64 {
    generate_nonce_32()
        .map(|b| u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
        .unwrap_or(0xA5C0_5D01_u64)
}
