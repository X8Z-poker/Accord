//! Single-active-turn admission scheduler and bounded wait queue for the HTTP gateway.
//!
//! Inputs:
//! - Declared `Content-Length` (or conservative `max_body_bytes` for `chunked`) passed to
//!   `GatewayScheduler::reserve_admission`.
//! - Client `TcpStream` and cancellation flag polled during `AdmissionReservation::promote_to_active`.
//!
//! Outputs & invariants:
//! - Enforces `active = 1` execution with bounded queued request count and total queued bytes.
//! - Reserves admission BEFORE request body allocation/read and releases slots automatically on drop.

use super::parser;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

struct SchedulerState {
    active: bool,
    queued: usize,
    queued_bytes: usize,
}

pub(crate) struct GatewayScheduler {
    state: Mutex<SchedulerState>,
    cvar: Condvar,
    max_queue_len: usize,
    max_queue_bytes: usize,
    wait_timeout: Duration,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AcquireError {
    QueueFull,
    WaitTimeout,
    Cancelled,
}

pub(crate) struct ActiveGuard {
    sched: Arc<GatewayScheduler>,
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        let mut st = self.sched.state.lock().unwrap_or_else(|e| e.into_inner());
        st.active = false;
        self.sched.cvar.notify_one();
    }
}

/// Pre-body admission reservation held across body read, JSON parse, queue wait, and promotion.
pub(crate) struct AdmissionReservation {
    sched: Arc<GatewayScheduler>,
    bytes: usize,
    is_active: bool,
    released: bool,
}

impl Drop for AdmissionReservation {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        let mut st = self.sched.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_active {
            st.active = false;
            self.sched.cvar.notify_one();
        } else {
            st.queued = st.queued.saturating_sub(1);
            st.queued_bytes = st.queued_bytes.saturating_sub(self.bytes);
        }
    }
}

impl AdmissionReservation {
    /// Shrink a queued reservation's byte accounting once a `Transfer-Encoding: chunked` body
    /// finishes reading, releasing unused conservative headroom back to `max_queue_bytes`.
    pub(crate) fn shrink_reserved_bytes(&mut self, actual_bytes: usize) {
        if self.released || self.is_active || actual_bytes >= self.bytes {
            return;
        }
        let delta = self.bytes - actual_bytes;
        let mut st = self.sched.state.lock().unwrap_or_else(|e| e.into_inner());
        st.queued_bytes = st.queued_bytes.saturating_sub(delta);
        self.bytes = actual_bytes;
    }

    /// Promote this reservation to the single `ActiveGuard`, polling for client disconnect/cancel.
    pub(crate) fn promote_to_active(
        mut self,
        stream: &TcpStream,
        cancel: &AtomicBool,
    ) -> std::result::Result<ActiveGuard, AcquireError> {
        if self.is_active {
            self.released = true;
            return Ok(ActiveGuard {
                sched: Arc::clone(&self.sched),
            });
        }
        let deadline = Instant::now() + self.sched.wait_timeout;
        let poll_slice = Duration::from_millis(25);
        let mut st = self.sched.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let broken = parser::is_peer_broken(stream).unwrap_or(true);
            if cancel.load(Ordering::Relaxed) || broken {
                cancel.store(true, Ordering::Relaxed);
                return Err(AcquireError::Cancelled);
            }
            if !st.active {
                st.queued = st.queued.saturating_sub(1);
                st.queued_bytes = st.queued_bytes.saturating_sub(self.bytes);
                st.active = true;
                self.released = true;
                return Ok(ActiveGuard {
                    sched: Arc::clone(&self.sched),
                });
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(AcquireError::WaitTimeout);
            }
            let wait_for = deadline.saturating_duration_since(now).min(poll_slice);
            let (guard, _) = self
                .sched
                .cvar
                .wait_timeout(st, wait_for)
                .unwrap_or_else(|e| e.into_inner());
            st = guard;
        }
    }
}

impl GatewayScheduler {
    pub(super) fn new(
        max_queue_len: usize,
        max_queue_bytes: usize,
        wait_timeout: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(SchedulerState {
                active: false,
                queued: 0,
                queued_bytes: 0,
            }),
            cvar: Condvar::new(),
            max_queue_len,
            max_queue_bytes,
            wait_timeout,
        })
    }

    pub(crate) fn snapshot(&self) -> (bool, usize, usize) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (st.active, st.queued, st.queued_bytes)
    }

    /// Reserve admission BEFORE allocating or reading the HTTP request body.
    pub(crate) fn reserve_admission(
        self: &Arc<Self>,
        declared_bytes: usize,
    ) -> std::result::Result<AdmissionReservation, AcquireError> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !st.active && st.queued == 0 {
            st.active = true;
            return Ok(AdmissionReservation {
                sched: Arc::clone(self),
                bytes: declared_bytes,
                is_active: true,
                released: false,
            });
        }
        if st.queued >= self.max_queue_len
            || st.queued_bytes.saturating_add(declared_bytes) > self.max_queue_bytes
        {
            return Err(AcquireError::QueueFull);
        }
        st.queued += 1;
        st.queued_bytes = st.queued_bytes.saturating_add(declared_bytes);
        Ok(AdmissionReservation {
            sched: Arc::clone(self),
            bytes: declared_bytes,
            is_active: false,
            released: false,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunked_conservative_reservation_enforces_max_queue_bytes_and_shrinks_after_read() {
        let max_body = 1024;
        let sched = GatewayScheduler::new(4, max_body * 2, Duration::from_secs(5));

        // Hold the active slot so subsequent requests enter the bounded wait queue.
        let active = sched.reserve_admission(128).unwrap();
        assert_eq!(sched.snapshot(), (true, 0, 0));

        // Two in-flight chunked requests conservatively reserve `max_body` each (total 2048).
        let mut q1 = sched.reserve_admission(max_body).unwrap();
        let q2 = sched.reserve_admission(max_body).unwrap();
        assert_eq!(sched.snapshot(), (true, 2, 2048));

        // A third chunked request exceeds `max_queue_bytes` (3072 > 2048) -> rejected immediately.
        assert!(matches!(
            sched.reserve_admission(max_body),
            Err(AcquireError::QueueFull)
        ));

        // Once `q1` finishes reading a 64-byte chunked body, shrinking frees 960 bytes,
        // allowing a new 512-byte request to fit within `max_queue_bytes`.
        q1.shrink_reserved_bytes(64);
        assert_eq!(sched.snapshot(), (true, 2, 1088));
        // Growing or no-op shrink must never increase reserved bytes.
        q1.shrink_reserved_bytes(9999);
        assert_eq!(sched.snapshot(), (true, 2, 1088));

        let q3 = sched.reserve_admission(512).unwrap();
        assert_eq!(sched.snapshot(), (true, 3, 1600));

        drop(q3);
        drop(q2);
        drop(q1);
        drop(active);
        assert_eq!(sched.snapshot(), (false, 0, 0));
    }
}
