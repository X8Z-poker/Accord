//! `StageWorkerSession` snapshot (`SaveState` + `OP_FLAG_PARK`, `RestoreState` + `OP_FLAG_PARK`)
//! handlers and structured `ACRD v1` wire error helper.

use crate::worker::{SnapshotSaveOutcome, StageBackend, StageWorkerSession};
use accord_wire::{
    AuthenticatedChannel, ErrorRspPayload, OP_FLAG_PARK, OpHeader, RestoreStateReq,
    RestoreStateRsp, SHA256_BYTES, SaveStateReq, SaveStateRsp, WireDType, WireErrorCode, WireOp,
};
use std::io::{Read, Write};

pub(crate) fn send_error<S: Read + Write>(
    ch: &mut AuthenticatedChannel<S>,
    code: WireErrorCode,
    hdr: &OpHeader,
    msg: &str,
) -> anyhow::Result<()> {
    let err = ErrorRspPayload {
        code,
        plan_epoch: hdr.plan_epoch,
        req_id: hdr.req_id,
        op_seq: hdr.op_seq,
        slot_id: hdr.slot_id,
        message: msg.to_string(),
    };
    ch.send_frame(WireOp::ErrorRsp, 0, &err.encode()?)?;
    Ok(())
}

impl<B: StageBackend> StageWorkerSession<B> {
    pub(crate) fn handle_save_state<S: Read + Write>(
        &mut self,
        ch: &mut AuthenticatedChannel<S>,
        payload: &[u8],
    ) -> anyhow::Result<()> {
        let req = SaveStateReq::decode(payload)?;
        let slot_idx = match self.validate_op_header(&req.hdr) {
            Ok(idx) => idx,
            Err((code, msg)) => return send_error(ch, code, &req.hdr, &msg),
        };
        self.backend.select_slot(req.hdr.slot_id)?;
        let slot_pos = self.slots[slot_idx].forwarded_pos;
        // `ram_budget_bytes == 0` serves both as budget-0 miss and explicit partial-save abort cleanup.
        let (saved, used_ram_bytes) = if req.ram_budget_bytes == 0 {
            let used = self.backend.discard_snapshot(req.snapshot_id)?;
            (false, used)
        } else {
            if req.hdr.position != slot_pos {
                return send_error(
                    ch,
                    WireErrorCode::ProtocolViolation,
                    &req.hdr,
                    "SaveState expected position mismatch",
                );
            }
            let outcome = if req.is_park() {
                self.backend.park_snapshot(
                    req.snapshot_id,
                    slot_pos,
                    req.prefix_hash,
                    req.ram_budget_bytes,
                )?
            } else {
                self.backend.save_snapshot(
                    req.snapshot_id,
                    slot_pos,
                    req.prefix_hash,
                    req.ram_budget_bytes,
                )?
            };
            match outcome {
                SnapshotSaveOutcome::Saved { used_ram_bytes } => (true, used_ram_bytes),
                SnapshotSaveOutcome::BudgetMiss { used_ram_bytes } => (false, used_ram_bytes),
            }
        };
        let rsp = SaveStateRsp {
            hdr: OpHeader::new(
                self.plan_epoch,
                req.hdr.req_id,
                req.hdr.op_seq,
                slot_pos,
                req.hdr.slot_id,
                WireDType::None,
                req.hdr.op_flags & OP_FLAG_PARK,
            ),
            snapshot_id: req.snapshot_id,
            prefix_hash: req.prefix_hash,
            saved,
            used_ram_bytes,
        };
        ch.send_frame(WireOp::SaveState, 0, &rsp.encode()?)?;
        Ok(())
    }

    pub(crate) fn handle_restore_state<S: Read + Write>(
        &mut self,
        ch: &mut AuthenticatedChannel<S>,
        payload: &[u8],
    ) -> anyhow::Result<()> {
        let req = RestoreStateReq::decode(payload)?;
        let slot_idx = match self.validate_op_header(&req.hdr) {
            Ok(idx) => idx,
            Err((code, msg)) => return send_error(ch, code, &req.hdr, &msg),
        };
        self.backend.select_slot(req.hdr.slot_id)?;
        let res = if req.is_park() {
            self.backend
                .unpark_snapshot(req.snapshot_id, req.expected_prefix_hash)?
        } else {
            self.backend
                .restore_snapshot(req.snapshot_id, req.expected_prefix_hash)?
        };
        let (restored, pos, hash) = match res {
            Some((p, h)) => {
                self.slots[slot_idx].forwarded_pos = p;
                (true, p, h)
            }
            None => (false, self.slots[slot_idx].forwarded_pos, [0u8; SHA256_BYTES]),
        };
        let rsp = RestoreStateRsp {
            hdr: OpHeader::new(
                self.plan_epoch,
                req.hdr.req_id,
                req.hdr.op_seq,
                pos,
                req.hdr.slot_id,
                WireDType::None,
                req.hdr.op_flags & OP_FLAG_PARK,
            ),
            snapshot_id: req.snapshot_id,
            restored,
            prefix_hash: hash,
        };
        ch.send_frame(WireOp::RestoreState, 0, &rsp.encode()?)?;
        Ok(())
    }
}
