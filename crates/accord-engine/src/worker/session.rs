//! Per-stage authenticated `ACRD v1` worker session state machine and frame dispatch loop.
//!
//! Inputs: `StageWorkerConfig`, a `StageBackend` implementation, and an `AuthenticatedChannel`.
//! Outputs: authenticated `ACRD v1` protocol responses and taint/epoch state transitions.
//! Invariants: enforces monotonic `(req_id, op_seq)`, per-slot `forwarded_pos` isolation,
//! taint quarantine on post-mutation faults, and zeroization of scratch frame payloads on exit.

use super::{StageBackend, StageWorkerConfig};
use crate::worker_snapshot::send_error;
use accord_wire::{
    AuthenticatedChannel, OP_FLAG_CLEAR_SNAPS, OpHeader, Q8_0_BLOCK, RESET_ALL_SLOTS,
    ResetSessionReq, ResetSessionRsp, ShutdownReq, ShutdownRsp, TapDescriptor, WireDType,
    WireErrorCode, WireOp,
};
use anyhow::ensure;
use std::io::{Read, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct WorkerSlotState {
    pub forwarded_pos: u32,
}

/// Per-stage authenticated `ACRD v1` session enforcing epoch quarantine, monotonic `(req_id, op_seq)`,
/// per-slot `forwarded_pos` isolation (`0..cfg.max_slots.max(1)`), and taint on any post-mutation fault.
pub struct StageWorkerSession<B: StageBackend> {
    pub(crate) cfg: StageWorkerConfig,
    pub(crate) backend: B,
    pub(crate) plan_epoch: u64,
    last_req_id: u64,
    last_op_seq: Option<u64>,
    pub(crate) slots: Vec<WorkerSlotState>,
    pub(crate) active_wire_dtype: WireDType,
    tainted: bool,
    tainted_flag: Arc<AtomicBool>,
}

impl<B: StageBackend> StageWorkerSession<B> {
    pub fn new(cfg: StageWorkerConfig, backend: B) -> Self {
        let plan_epoch = cfg.initial_plan_epoch;
        let n_slots = usize::from(cfg.max_slots.max(1));
        Self {
            cfg,
            backend,
            plan_epoch,
            last_req_id: 0,
            last_op_seq: None,
            slots: vec![WorkerSlotState::default(); n_slots],
            active_wire_dtype: WireDType::Q8_0,
            tainted: false,
            tainted_flag: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn with_wire_dtype(mut self, dtype: WireDType) -> Self {
        if dtype != WireDType::None {
            self.active_wire_dtype = dtype;
        }
        self
    }

    pub fn plan_epoch(&self) -> u64 {
        self.plan_epoch
    }

    pub fn is_tainted(&self) -> bool {
        self.tainted
    }

    pub fn tainted_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.tainted_flag)
    }

    pub fn mark_tainted(&mut self) {
        self.set_tainted(true);
    }

    pub(crate) fn set_tainted(&mut self, val: bool) {
        self.tainted = val;
        self.tainted_flag.store(val, Ordering::Release);
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub(crate) fn max_slots(&self) -> u16 {
        self.cfg.max_slots.max(1)
    }

    pub(crate) fn check_op_header(
        &self,
        hdr: &OpHeader,
    ) -> Result<usize, (WireErrorCode, String)> {
        if self.tainted {
            return Err((
                WireErrorCode::EpochTainted,
                format!("stage {} epoch {} is tainted", self.cfg.stage_id, self.plan_epoch),
            ));
        }
        if hdr.plan_epoch != self.plan_epoch {
            return Err((
                WireErrorCode::EpochMismatch,
                format!("OpHeader plan_epoch {} != active {}", hdr.plan_epoch, self.plan_epoch),
            ));
        }
        if hdr.slot_id >= self.max_slots() {
            return Err((
                WireErrorCode::BoundsExceeded,
                format!(
                    "OpHeader slot_id {} >= stage max_slots {}",
                    hdr.slot_id,
                    self.max_slots()
                ),
            ));
        }
        if hdr.req_id < self.last_req_id {
            return Err((
                WireErrorCode::ProtocolViolation,
                format!("stale req_id {} < active {}", hdr.req_id, self.last_req_id),
            ));
        }
        if hdr.req_id == self.last_req_id
            && let Some(prev) = self.last_op_seq
            && hdr.op_seq <= prev
        {
            return Err((
                WireErrorCode::ProtocolViolation,
                format!("non-monotonic op_seq {} <= {prev}", hdr.op_seq),
            ));
        }
        Ok(hdr.slot_id as usize)
    }

    pub(crate) fn commit_op_header(&mut self, hdr: &OpHeader, update_wire_dtype: bool) {
        self.last_req_id = hdr.req_id;
        self.last_op_seq = Some(hdr.op_seq);
        if update_wire_dtype && hdr.dtype != WireDType::None {
            self.active_wire_dtype = hdr.dtype;
        }
    }

    pub(crate) fn validate_op_header(
        &mut self,
        hdr: &OpHeader,
    ) -> Result<usize, (WireErrorCode, String)> {
        let slot_idx = self.check_op_header(hdr)?;
        self.commit_op_header(hdr, false);
        Ok(slot_idx)
    }

    pub(crate) fn validate_requested_taps(
        &self,
        taps: &[TapDescriptor],
        row_width: usize,
    ) -> Result<(), (WireErrorCode, String)> {
        let mut seen = std::collections::BTreeSet::new();
        for tap in taps {
            if !seen.insert(tap.layer_id) {
                return Err((
                    WireErrorCode::ProtocolViolation,
                    format!("duplicate requested tap layer {}", tap.layer_id),
                ));
            }
            if !self.cfg.owned_tap_layers.contains(&tap.layer_id) {
                return Err((
                    WireErrorCode::ProtocolViolation,
                    format!(
                        "stage {} does not own requested tap layer {}",
                        self.cfg.stage_id, tap.layer_id
                    ),
                ));
            }
            let tw = tap.tap_width as usize;
            if tw != self.cfg.hidden_dim as usize && tw != row_width {
                return Err((
                    WireErrorCode::BoundsExceeded,
                    format!(
                        "invalid tap_width {tw} (expected {} or {row_width})",
                        self.cfg.hidden_dim
                    ),
                ));
            }
            if tap.dtype == WireDType::Q8_0 && !tw.is_multiple_of(Q8_0_BLOCK) {
                return Err((
                    WireErrorCode::BoundsExceeded,
                    format!("Q8_0 tap_width {tw} must be a multiple of {Q8_0_BLOCK}"),
                ));
            }
        }
        Ok(())
    }

    /// Serve `ACRD v1` requests over an authenticated channel until `Shutdown` or clean EOF.
    /// Any backend, encode, or write fault after a mutating operation marks the session `tainted`.
    pub fn serve<S: Read + Write>(&mut self, ch: &mut AuthenticatedChannel<S>) -> anyhow::Result<()> {
        self.serve_with_recv_hook(ch, |_| {})
    }

    fn serve_with_recv_hook<S: Read + Write, F: FnMut(&S)>(
        &mut self,
        ch: &mut AuthenticatedChannel<S>,
        mut on_recv: F,
    ) -> anyhow::Result<()> {
        ch.update_bounds(self.cfg.frame_bounds()?);
        let row_width = self.cfg.row_width()?;
        let mut x_in = Vec::<f32>::new();
        let mut enc_buf = Vec::<u8>::new();
        let mut payload = Vec::<u8>::new();

        let run_res = (|| -> anyhow::Result<()> {
            loop {
                let hdr = match ch.recv_frame_into(&mut payload) {
                    Ok(Some(h)) => {
                        on_recv(ch.stream_mut());
                        h
                    }
                    Ok(None) => return Ok(()),
                    Err(e) => {
                        self.set_tainted(true);
                        return Err(e);
                    }
                };
                let clean_flags = hdr.flags;

                let step_res: anyhow::Result<bool> = match hdr.op {
                    WireOp::Ping => ch.send_frame(WireOp::Ping, 0, &payload).map(|_| false),
                    WireOp::HelloReady => {
                        ensure!(payload.is_empty(), "HelloReady request payload must be empty");
                        let mut ready = self.cfg.ready_ack(self.plan_epoch);
                        ready.capabilities |= self.backend.extra_capabilities(self.cfg.role);
                        let ack = ready.encode()?;
                        ch.send_frame(WireOp::HelloReady, 0, &ack).map(|_| false)
                    }
                    WireOp::Shutdown => self.handle_shutdown(ch, &payload).map(|_| true),
                    WireOp::ResetSession => self.handle_reset(ch, &payload).map(|_| false),
                    WireOp::PrefillChunk => self
                        .handle_prefill(ch, clean_flags, &payload, row_width, &mut x_in, &mut enc_buf)
                        .map(|_| false),
                    WireOp::ForwardWindow => self
                        .handle_window(ch, clean_flags, &payload, row_width, &mut x_in, &mut enc_buf)
                        .map(|_| false),
                    WireOp::FinalizeTurn => self
                        .handle_finalize(ch, clean_flags, &payload, row_width, &mut x_in, &mut enc_buf)
                        .map(|_| false),
                    WireOp::SaveState => self.handle_save_state(ch, &payload).map(|_| false),
                    WireOp::RestoreState => self.handle_restore_state(ch, &payload).map(|_| false),
                    WireOp::LeaderChatPrepare => self
                        .handle_leader_chat_prepare(ch, clean_flags, &payload)
                        .map(|_| false),
                    WireOp::StageOutputStep => self
                        .handle_stage_output_step(ch, clean_flags, &payload, row_width, &mut x_in)
                        .map(|_| false),
                    other => Err(anyhow::anyhow!("unexpected opcode {other:?} received by worker")),
                };

                match step_res {
                    Ok(true) => return Ok(()),
                    Ok(false) => {}
                    Err(e) => {
                        self.set_tainted(true);
                        return Err(e);
                    }
                }
            }
        })();
        accord_wire::zeroize_bytes(&mut payload);
        run_res
    }

    fn handle_shutdown<S: Read + Write>(
        &mut self,
        ch: &mut AuthenticatedChannel<S>,
        payload: &[u8],
    ) -> anyhow::Result<()> {
        let req = ShutdownReq::decode(payload)?;
        let rsp = ShutdownRsp {
            hdr: OpHeader::control(
                self.plan_epoch,
                req.hdr.req_id,
                req.hdr.op_seq,
                0,
                req.hdr.slot_id,
            ),
        };
        ch.send_frame(WireOp::Shutdown, 0, &rsp.encode()?)?;
        Ok(())
    }

    fn handle_reset<S: Read + Write>(
        &mut self,
        ch: &mut AuthenticatedChannel<S>,
        payload: &[u8],
    ) -> anyhow::Result<()> {
        let req = ResetSessionReq::decode(payload)?;
        let resets_all = req.resets_all_slots();
        if !resets_all && req.hdr.slot_id >= self.max_slots() {
            return send_error(
                ch,
                WireErrorCode::BoundsExceeded,
                &req.hdr,
                "ResetSession slot_id exceeds stage max_slots",
            );
        }

        if self.tainted || req.hdr.plan_epoch > self.plan_epoch {
            if !resets_all {
                return send_error(
                    ch,
                    WireErrorCode::ProtocolViolation,
                    &req.hdr,
                    "ResetSession advancing plan_epoch or lifting taint requires slot_id == RESET_ALL_SLOTS",
                );
            }
        }
        if self.tainted {
            if req.hdr.plan_epoch <= self.plan_epoch {
                return send_error(
                    ch,
                    WireErrorCode::EpochMismatch,
                    &req.hdr,
                    "tainted ResetSession requires strictly newer plan_epoch",
                );
            }
        } else if req.hdr.plan_epoch == self.plan_epoch {
            if req.hdr.req_id < self.last_req_id
                || (req.hdr.req_id == self.last_req_id
                    && self.last_op_seq.is_some_and(|p| req.hdr.op_seq <= p))
            {
                return send_error(
                    ch,
                    WireErrorCode::ProtocolViolation,
                    &req.hdr,
                    "ResetSession non-monotonic req_id/op_seq",
                );
            }
        } else if req.hdr.plan_epoch < self.plan_epoch {
            return send_error(ch, WireErrorCode::EpochMismatch, &req.hdr, "stale plan_epoch");
        }

        let clear_snaps = req.should_clear_snapshots();
        if resets_all {
            self.backend.reset_all_slots(clear_snaps)?;
            for sl in &mut self.slots {
                sl.forwarded_pos = 0;
            }
        } else {
            let slot_idx = req.hdr.slot_id as usize;
            self.backend.select_slot(req.hdr.slot_id)?;
            self.backend.reset_session(clear_snaps)?;
            self.slots[slot_idx].forwarded_pos = 0;
        }

        self.plan_epoch = req.hdr.plan_epoch;
        self.last_req_id = req.hdr.req_id;
        self.last_op_seq = Some(req.hdr.op_seq);
        self.set_tainted(false);
        let out_slot = if resets_all {
            RESET_ALL_SLOTS
        } else {
            req.hdr.slot_id
        };
        let rsp = ResetSessionRsp {
            hdr: OpHeader::new(
                self.plan_epoch,
                req.hdr.req_id,
                req.hdr.op_seq,
                0,
                out_slot,
                WireDType::None,
                if clear_snaps { OP_FLAG_CLEAR_SNAPS } else { 0 },
            ),
            cleared_snapshots: clear_snaps,
            quarantine_lifted: true,
        };
        ch.send_frame(WireOp::ResetSession, 0, &rsp.encode()?)?;
        Ok(())
    }
}
