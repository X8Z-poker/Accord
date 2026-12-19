//! Coordinated USB bulk pipe recovery state machine shared across RX, TX, and TCP accept threads.
//!
//! Input: recoverable WinUSB bulk pipe faults from `usb-rx` or `usb-tx`, plus `ChannelTable` and
//! `UsbBulkTransport` handles.
//! Output: serialized, rate-limited (max 3 per 10s) pipe resets with epoch-tagged TX frame
//! draining, accept-loop pausing, and explicit per-stream `FLAG_CLOSE` notifications.
//! Invariants: concurrent RX/TX faults from the same burst coalesce into one pipe reset; stale
//! pre-reset frames are dropped by epoch mismatch and never corrupt newly accepted TCP streams.

use crate::channel_writer::ChannelTable;
use crate::protocol::{CH_AGENT, CH_CONTROL, CH_EP, CH_STAGE, FLAG_PING, TunnelFrame};
use crate::transport::UsbBulkTransport;
use anyhow::{Result, anyhow};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub(crate) const RECOVERY_MAX_ATTEMPTS: usize = 3;
pub(crate) const RECOVERY_WINDOW: Duration = Duration::from_secs(10);
pub(crate) const STREAM_BARRIER_TIMEOUT: Duration = Duration::from_millis(1_000);
const BARRIER_MAGIC: [u8; 8] = *b"AUBARR01";

#[inline]
fn channel_slot_index(channel: u8) -> Option<usize> {
    match channel {
        CH_AGENT => Some(0),
        CH_STAGE => Some(1),
        CH_EP => Some(2),
        _ => None,
    }
}

/// Build a 12-byte `CH_CONTROL / FLAG_PING` stream-drain barrier frame.
pub(crate) fn make_barrier_ping(token: u32) -> TunnelFrame {
    let mut payload = Vec::with_capacity(BARRIER_MAGIC.len() + 4);
    payload.extend_from_slice(&BARRIER_MAGIC);
    payload.extend_from_slice(&token.to_le_bytes());
    TunnelFrame {
        channel: CH_CONTROL,
        flags: FLAG_PING,
        payload,
    }
}

/// Parse a 12-byte `CH_CONTROL / FLAG_PONG` stream-drain barrier reply.
pub(crate) fn parse_barrier_pong(payload: &[u8]) -> Option<u32> {
    if payload.len() == BARRIER_MAGIC.len() + 4 && payload[..BARRIER_MAGIC.len()] == BARRIER_MAGIC {
        let off = BARRIER_MAGIC.len();
        Some(u32::from_le_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
        ]))
    } else {
        None
    }
}

/// Outbound tunnel frame tagged with its recovery epoch and (for `FLAG_DATA`) owning `stream_id`.
pub(crate) struct QueuedFrame {
    pub(crate) epoch: u64,
    pub(crate) stream_id: Option<u32>,
    pub(crate) frame: TunnelFrame,
}

impl QueuedFrame {
    pub(crate) fn control(epoch: u64, frame: TunnelFrame) -> Self {
        Self {
            epoch,
            stream_id: None,
            frame,
        }
    }

    pub(crate) fn data(epoch: u64, stream_id: u32, frame: TunnelFrame) -> Self {
        Self {
            epoch,
            stream_id: Some(stream_id),
            frame,
        }
    }
}

#[derive(Default)]
struct GateState {
    timestamps: VecDeque<Instant>,
    completed_epoch: u64,
}

struct RecoveringGuard<'a>(&'a AtomicBool);

impl Drop for RecoveringGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Coordinates bounded USB pipe reset recovery across `usb-rx`, `usb-tx`, and TCP accept loops.
#[derive(Default)]
pub(crate) struct RecoveryCoordinator {
    gate: Mutex<GateState>,
    pending_closes: Mutex<VecDeque<QueuedFrame>>,
    has_pending_closes: AtomicBool,
    recovering: AtomicBool,
    tx_epoch: AtomicU64,
    rx_reset_epoch: AtomicU64,
    barrier_state: Mutex<[Option<u32>; 3]>,
    barrier_cv: Condvar,
    next_barrier_token: AtomicU32,
}

impl RecoveryCoordinator {
    pub(crate) fn is_recovering(&self) -> bool {
        self.recovering.load(Ordering::Acquire)
    }

    pub(crate) fn tx_epoch(&self) -> u64 {
        self.tx_epoch.load(Ordering::Acquire)
    }

    pub(crate) fn rx_reset_epoch(&self) -> u64 {
        self.rx_reset_epoch.load(Ordering::Acquire)
    }

    /// Close any active stream on `channel` and wait for a `FLAG_CLOSE` -> `FLAG_PING`/`FLAG_PONG`
    /// round-trip barrier before opening a replacement stream, draining stale in-flight `FLAG_DATA`.
    pub(crate) fn drain_channel_before_open(
        &self,
        channel: u8,
        prev_stream_id: Option<u32>,
        stream_epoch: u64,
        table: &ChannelTable,
        tx: &SyncSender<QueuedFrame>,
        shutdown: &AtomicBool,
    ) -> bool {
        let active_old = table.close_stream_force(channel, None);
        let Some(close_id) = active_old.or(prev_stream_id) else {
            return true;
        };
        let Some(idx) = channel_slot_index(channel) else {
            return true;
        };
        if tx
            .send(QueuedFrame::control(
                stream_epoch,
                TunnelFrame::close(channel, Some(close_id)),
            ))
            .is_err()
        {
            return false;
        }
        let token = self.next_barrier_token.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        {
            let mut guard = self.barrier_state.lock().unwrap_or_else(|e| e.into_inner());
            guard[idx] = Some(token);
        }
        if tx
            .send(QueuedFrame::control(stream_epoch, make_barrier_ping(token)))
            .is_err()
        {
            self.clear_barrier_token(idx, token);
            return false;
        }
        let deadline = Instant::now() + STREAM_BARRIER_TIMEOUT;
        let mut guard = self.barrier_state.lock().unwrap_or_else(|e| e.into_inner());
        while guard[idx] == Some(token) {
            if shutdown.load(Ordering::Acquire) || self.tx_epoch() != stream_epoch {
                guard[idx] = None;
                return false;
            }
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                guard[idx] = None;
                return false;
            };
            let (next_guard, wait_res) = self
                .barrier_cv
                .wait_timeout(guard, remaining)
                .unwrap_or_else(|e| e.into_inner());
            guard = next_guard;
            if wait_res.timed_out() && guard[idx] == Some(token) {
                guard[idx] = None;
                return false;
            }
        }
        !shutdown.load(Ordering::Acquire) && self.tx_epoch() == stream_epoch
    }

    /// Complete a pending stream-drain barrier matching `token`.
    pub(crate) fn complete_barrier(&self, token: u32) {
        let mut guard = self.barrier_state.lock().unwrap_or_else(|e| e.into_inner());
        let mut matched = false;
        for slot in guard.iter_mut() {
            if *slot == Some(token) {
                *slot = None;
                matched = true;
            }
        }
        if matched {
            self.barrier_cv.notify_all();
        }
    }

    /// Wake and fail all pending stream-drain barriers (on shutdown or pipe reset recovery).
    pub(crate) fn cancel_all_barriers(&self) {
        let mut guard = self.barrier_state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.iter().any(Option::is_some) {
            *guard = [None, None, None];
            self.barrier_cv.notify_all();
        }
    }

    fn clear_barrier_token(&self, idx: usize, token: u32) {
        let mut guard = self.barrier_state.lock().unwrap_or_else(|e| e.into_inner());
        if guard[idx] == Some(token) {
            guard[idx] = None;
            self.barrier_cv.notify_all();
        }
    }

    /// Pop the next priority post-recovery `FLAG_CLOSE` frame ahead of the normal TX queue.
    /// Uses a lock-free `AtomicBool` fast path so normal TX frames avoid locking `pending_closes`.
    pub(crate) fn pop_pending_close(&self) -> Option<QueuedFrame> {
        if !self.has_pending_closes.load(Ordering::Acquire) {
            return None;
        }
        let mut guard = self.pending_closes.lock().unwrap_or_else(|e| e.into_inner());
        let item = guard.pop_front();
        if guard.is_empty() {
            self.has_pending_closes.store(false, Ordering::Release);
        }
        item
    }

    /// Execute serialized, rate-limited pipe reset recovery for an RX or TX pipe fault.
    ///
    /// Returns `Ok(())` when pipes were reset cleanly (or already reset for `observed_epoch` by
    /// the peer I/O thread). Returns `Err` when the 3-in-10s budget is exhausted or `recover_pipes`
    /// itself fails (e.g. device physically unplugged).
    pub(crate) fn try_recover(
        &self,
        transport: &Arc<dyn UsbBulkTransport>,
        table: &Arc<ChannelTable>,
        tx_sender: &SyncSender<QueuedFrame>,
        shutdown: &AtomicBool,
        side: &str,
        observed_epoch: u64,
        err: &anyhow::Error,
    ) -> Result<()> {
        let mut state = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if shutdown.load(Ordering::Acquire) {
            return Ok(());
        }
        // Coalesce concurrent RX + TX faults triggered by the same USB link hiccup.
        if state.completed_epoch > observed_epoch {
            return Ok(());
        }

        let now = Instant::now();
        while state
            .timestamps
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) > RECOVERY_WINDOW)
        {
            state.timestamps.pop_front();
        }
        if state.timestamps.len() >= RECOVERY_MAX_ATTEMPTS {
            return Err(anyhow!(
                "USB {side} error (recovery budget {RECOVERY_MAX_ATTEMPTS}/10s exceeded): {err}"
            ));
        }
        state.timestamps.push_back(now);
        let attempt = state.timestamps.len();

        // Pause new TCP accepts and invalidate queued pre-recovery TX frames immediately.
        self.recovering.store(true, Ordering::Release);
        let _recovering_guard = RecoveringGuard(&self.recovering);
        let new_epoch = self.tx_epoch.fetch_add(1, Ordering::AcqRel) + 1;
        self.rx_reset_epoch.fetch_add(1, Ordering::AcqRel);
        self.cancel_all_barriers();

        eprintln!(
            "accord-usb-bridge: transient USB {side} error ({err}); resetting pipes and closing \
             active TCP streams cleanly ({attempt}/{RECOVERY_MAX_ATTEMPTS} in 10s)"
        );

        let mut closed = table.shutdown_all();
        if let Err(rec_err) = transport.recover_pipes() {
            return Err(anyhow!(
                "USB {side} pipe recovery failed after '{err}': {rec_err}"
            ));
        }

        // Catch any socket accepted right before `recovering = true` became visible.
        closed.extend(table.shutdown_all());

        // Queue priority post-recovery FLAG_CLOSE frames in `pending_closes` so a saturated
        // normal TX channel can never drop them; send explicit `Some(old_id)` for closed streams
        // and fallback wildcard only for idle channels while `recovering == true`.
        {
            let mut pending = self.pending_closes.lock().unwrap_or_else(|e| e.into_inner());
            pending.clear();
            for &(ch, old_id) in &closed {
                pending.push_back(QueuedFrame::control(
                    new_epoch,
                    TunnelFrame::close(ch, Some(old_id)),
                ));
            }
            for ch in [CH_AGENT, CH_STAGE, CH_EP] {
                if !closed.iter().any(|&(closed_ch, _)| closed_ch == ch) {
                    pending.push_back(QueuedFrame::control(
                        new_epoch,
                        TunnelFrame::close(ch, None),
                    ));
                }
            }
            self.has_pending_closes
                .store(!pending.is_empty(), Ordering::Release);
        }
        // Best-effort wakeup sentinel (stale epoch 0) in case `usb-tx` is parked in recv_timeout.
        let _ = tx_sender.try_send(QueuedFrame::control(0, TunnelFrame::close(CH_CONTROL, None)));

        state.completed_epoch = new_epoch;
        Ok(())
    }
}
