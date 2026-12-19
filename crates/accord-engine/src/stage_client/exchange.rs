//! Zero-copy RPC exchange methods (`exchange_activation_with`, `exchange_stage_output_step_with`,
//! `send_and_recv_control`) and zero-allocation tap/header correlation for `ConnectedStage`.
//!
//! Input: `ConnectedStage`, wire frame encoders, expected response headers, and tap descriptors.
//! Output: validated `ActivationRsp`, `StageOutputStepRsp`, or `ControlReply`.
//! Invariants: encodes directly into `AuthenticatedChannel::send_frame_with`, validates borrowed
//! responses before owned conversion, and drops the stage channel on any error.

use super::{ConnectedStage, ControlReply};
use accord_wire::{
    ActivationRsp, ActivationRspRef, ErrorRspPayload, FLAG_HAS_AUX, MAX_OWNED_TAPS, OpHeader,
    StageOutputStepReq, StageOutputStepRsp, TapBlockRef, TapDescriptor, WireDType, WireErrorCode,
    WireOp,
};
use anyhow::{Context, bail, ensure};

impl ConnectedStage {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exchange_activation_with<F>(
        &mut self,
        op: WireOp,
        req_flags: u32,
        expected_rsp_flags: u32,
        req_hdr: &OpHeader,
        expected_out_rows: u32,
        expected_tap_rows: u32,
        expected_row_width: u32,
        hidden_dim: u32,
        expected_pos: u32,
        requested_taps: &[TapDescriptor],
        expected_out_dtype: WireDType,
        write_payload: F,
    ) -> anyhow::Result<ActivationRsp>
    where
        F: FnOnce(&mut Vec<u8>) -> anyhow::Result<()>,
    {
        let res = (|| -> anyhow::Result<ActivationRsp> {
            let no_hidden_out = req_hdr.no_hidden_out();
            let eff_expected_rsp_flags = if no_hidden_out {
                WireDType::None.flag_bits()
            } else {
                expected_rsp_flags
            };
            let eff_expected_out_dtype = if no_hidden_out {
                WireDType::None
            } else {
                expected_out_dtype
            };
            let eff_expected_out_rows = if no_hidden_out { 0 } else { expected_out_rows };
            let ch = self.channel.as_mut().context("stage channel disconnected")?;
            ch.send_frame_with(op, req_flags, write_payload)?;
            let (hdr, rsp_pay) = ch
                .recv_frame_on_recv(|s| s.rearm_quickack())?
                .context("stage closed connection mid-operation (missing ACK)")?;
            if hdr.op == WireOp::ErrorRsp {
                let err = ErrorRspPayload::decode(rsp_pay)?;
                bail!(
                    "stage {} error {:?}: {}",
                    self.spec.stage_id,
                    err.code,
                    err.message
                );
            }
            ensure!(hdr.op == op, "unexpected response op {:?} (expected {op:?})", hdr.op);
            ensure!(
                (hdr.flags & !FLAG_HAS_AUX) == eff_expected_rsp_flags,
                "unexpected response flags 0x{:08x} (expected 0x{:08x} [+ optional AUX])",
                hdr.flags,
                eff_expected_rsp_flags
            );
            let rsp_ref = ActivationRspRef::decode(rsp_pay, hdr.flags, hidden_dim)?;
            ensure!(
                rsp_ref.hdr.dtype == eff_expected_out_dtype,
                "stage {} ActivationRsp dtype {:?} != expected {:?}",
                self.spec.stage_id,
                rsp_ref.hdr.dtype,
                eff_expected_out_dtype
            );
            rsp_ref.validate_against_req(req_hdr, expected_tap_rows)?;
            correlate_op_header(&rsp_ref.hdr, req_hdr, expected_pos)?;
            ensure!(
                rsp_ref.out_rows == eff_expected_out_rows,
                "stage {} out_rows {} != expected {eff_expected_out_rows}",
                self.spec.stage_id,
                rsp_ref.out_rows
            );
            ensure!(
                rsp_ref.row_width == expected_row_width,
                "stage {} row_width {} != expected {expected_row_width}",
                self.spec.stage_id,
                rsp_ref.row_width
            );
            verify_returned_taps_ref(
                self.spec.stage_id,
                expected_tap_rows,
                requested_taps,
                &rsp_ref.taps,
            )?;
            Ok(rsp_ref.into_owned())
        })();
        if res.is_err() {
            self.channel = None;
        }
        res
    }

    /// Exchange a single `WireOp::StageOutputStep` (`op = 23`) RPC directly into the channel's
    /// outbound frame buffer without intermediate payload copies, dropping the channel on error.
    pub(crate) fn exchange_stage_output_step_with<F>(
        &mut self,
        req_hdr: &OpHeader,
        req_flags: u32,
        max_window: u32,
        write_payload: F,
    ) -> anyhow::Result<StageOutputStepRsp>
    where
        F: FnOnce(&mut Vec<u8>) -> anyhow::Result<()>,
    {
        let res = (|| -> anyhow::Result<StageOutputStepRsp> {
            let ch = self.channel.as_mut().context("stage channel disconnected")?;
            ch.send_frame_with(WireOp::StageOutputStep, req_flags, write_payload)?;
            let (hdr, rsp_pay) = ch
                .recv_frame_on_recv(|s| s.rearm_quickack())?
                .context("stage closed connection mid-operation (missing StageOutputStep ACK)")?;
            if hdr.op == WireOp::ErrorRsp {
                let err = ErrorRspPayload::decode(rsp_pay)?;
                bail!(
                    "stage {} StageOutputStep error {:?}: {}",
                    self.spec.stage_id,
                    err.code,
                    err.message
                );
            }
            ensure!(
                hdr.op == WireOp::StageOutputStep,
                "unexpected response op {:?} (expected StageOutputStep)",
                hdr.op
            );
            ensure!(
                (hdr.flags & !FLAG_HAS_AUX) == 0,
                "unexpected StageOutputStep response flags 0x{:08x}",
                hdr.flags
            );
            let rsp = StageOutputStepRsp::decode(rsp_pay, hdr.flags, max_window)?;
            ensure!(
                rsp.hdr.plan_epoch == req_hdr.plan_epoch
                    && rsp.hdr.req_id == req_hdr.req_id
                    && rsp.hdr.op_seq == req_hdr.op_seq
                    && rsp.hdr.slot_id == req_hdr.slot_id,
                "StageOutputStepRsp OpHeader mismatch"
            );
            ensure!(
                rsp.hdr.no_hidden_out() == req_hdr.no_hidden_out(),
                "StageOutputStepRsp OP_FLAG_NO_HIDDEN_OUT ({}) != request ({})",
                rsp.hdr.no_hidden_out(),
                req_hdr.no_hidden_out()
            );
            Ok(rsp)
        })();
        if res.is_err() {
            self.channel = None;
        }
        res
    }

    /// Exchange a single `WireOp::StageOutputStep` (`op = 23`) RPC from an owned request struct.
    pub(crate) fn exchange_stage_output_step(
        &mut self,
        req: &StageOutputStepReq,
        hidden_dim: u32,
        max_window: u32,
    ) -> anyhow::Result<StageOutputStepRsp> {
        self.exchange_stage_output_step_with(&req.hdr, req.wire_flags(), max_window, |buf| {
            req.encode_into(hidden_dim, buf)
        })
    }

    pub(crate) fn send_and_recv_control(
        &mut self,
        op: WireOp,
        req_flags: u32,
        expected_rsp_flags: u32,
        req_hdr: &OpHeader,
        payload: &[u8],
    ) -> anyhow::Result<ControlReply> {
        let ch = match self.channel.as_mut() {
            Some(c) => c,
            None => bail!("stage {} channel disconnected", self.spec.stage_id),
        };
        if let Err(e) = ch.send_frame(op, req_flags, payload) {
            self.channel = None;
            return Err(e);
        }
        let (hdr, rsp_pay) = match ch.recv_frame_on_recv(|s| s.rearm_quickack()) {
            Ok(Some((h, p))) => {
                let pay = p.to_vec();
                (h, pay)
            }
            Ok(None) => {
                self.channel = None;
                bail!("stage {} closed connection before control ACK", self.spec.stage_id);
            }
            Err(e) => {
                self.channel = None;
                return Err(e);
            }
        };
        if hdr.op == WireOp::ErrorRsp {
            let err = ErrorRspPayload::decode(&rsp_pay)?;
            if err.code == WireErrorCode::SnapshotMissing
                && err.plan_epoch == req_hdr.plan_epoch
                && err.req_id == req_hdr.req_id
                && err.op_seq == req_hdr.op_seq
                && err.slot_id == req_hdr.slot_id
            {
                return Ok(ControlReply::SnapshotMissing);
            }
            self.channel = None;
            bail!(
                "stage {} control error {:?}: {}",
                self.spec.stage_id,
                err.code,
                err.message
            );
        }
        if hdr.op != op || hdr.flags != expected_rsp_flags {
            self.channel = None;
            bail!(
                "stage {} control reply mismatch: op={:?}/flags=0x{:x} != expected {op:?}/0x{:x}",
                self.spec.stage_id,
                hdr.op,
                hdr.flags,
                expected_rsp_flags
            );
        }
        Ok(ControlReply::Ok(rsp_pay))
    }
}

pub(crate) fn correlate_op_header(
    rsp: &OpHeader,
    req: &OpHeader,
    expected_pos: u32,
) -> anyhow::Result<()> {
    ensure!(rsp.plan_epoch == req.plan_epoch, "reply plan_epoch mismatch");
    ensure!(rsp.req_id == req.req_id, "reply req_id mismatch");
    ensure!(rsp.op_seq == req.op_seq, "reply op_seq mismatch");
    ensure!(rsp.slot_id == req.slot_id, "reply slot_id mismatch");
    ensure!(
        rsp.position == expected_pos,
        "reply position {} != expected {expected_pos}",
        rsp.position
    );
    Ok(())
}

pub(crate) fn verify_returned_taps_ref(
    stage_id: u16,
    expected_rows: u32,
    requested: &[TapDescriptor],
    returned: &[TapBlockRef<'_>],
) -> anyhow::Result<()> {
    ensure!(
        returned.len() == requested.len(),
        "stage {stage_id} returned {} taps != requested {}",
        returned.len(),
        requested.len()
    );
    if requested.is_empty() {
        return Ok(());
    }
    ensure!(
        requested.len() <= MAX_OWNED_TAPS,
        "requested taps {} exceeds MAX_OWNED_TAPS ({MAX_OWNED_TAPS}) in stage {stage_id}",
        requested.len()
    );
    for (i, t) in requested.iter().enumerate() {
        ensure!(
            !requested[..i].iter().any(|prev| prev.layer_id == t.layer_id),
            "duplicate requested tap layer in stage {stage_id}"
        );
    }
    let mut matched_mask = 0u64;
    for tp in returned {
        let Some(idx) = requested.iter().position(|t| t.layer_id == tp.desc.layer_id) else {
            bail!(
                "unexpected or duplicate tap layer {} from stage {stage_id}",
                tp.desc.layer_id
            );
        };
        let bit = 1u64 << idx;
        if (matched_mask & bit) != 0 {
            bail!(
                "unexpected or duplicate tap layer {} from stage {stage_id}",
                tp.desc.layer_id
            );
        }
        matched_mask |= bit;
        let exp = requested[idx];
        ensure!(
            tp.desc.owner_stage_id == stage_id,
            "tap owner_stage_id {} != stage {stage_id}",
            tp.desc.owner_stage_id
        );
        ensure!(
            tp.desc.tap_order == exp.tap_order
                && tp.desc.dtype == exp.dtype
                && tp.desc.tap_width == exp.tap_width
                && tp.desc.n_rows == expected_rows,
            "tap layer {} descriptor mismatch: got {:?}, expected order={} dtype={:?} width={} rows={expected_rows}",
            tp.desc.layer_id,
            tp.desc,
            exp.tap_order,
            exp.dtype,
            exp.tap_width
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_returned_taps_ref_enforces_exact_matching_without_heap_maps() {
        let d0 = TapDescriptor {
            layer_id: 2,
            tap_order: 0,
            dtype: WireDType::Q8_0,
            owner_stage_id: 1,
            tap_width: 32,
            n_rows: 4,
        };
        let d1 = TapDescriptor {
            layer_id: 6,
            tap_order: 1,
            dtype: WireDType::Bf16,
            owner_stage_id: 1,
            tap_width: 32,
            n_rows: 4,
        };
        // Empty succeeds.
        verify_returned_taps_ref(1, 4, &[], &[]).unwrap();

        // Out-of-order match succeeds.
        let r0 = TapBlockRef { desc: d0, data: &[] };
        let r1 = TapBlockRef { desc: d1, data: &[] };
        verify_returned_taps_ref(1, 4, &[d0, d1], &[r1, r0]).unwrap();

        // Duplicate requested layer fails.
        assert!(verify_returned_taps_ref(1, 4, &[d0, d0], &[r0, r0]).is_err());
        // Duplicate returned layer fails.
        assert!(verify_returned_taps_ref(1, 4, &[d0, d1], &[r0, r0]).is_err());
        // Wrong owner_stage_id fails.
        let mut bad_owner = d0;
        bad_owner.owner_stage_id = 2;
        assert!(
            verify_returned_taps_ref(1, 4, &[d0], &[TapBlockRef { desc: bad_owner, data: &[] }])
                .is_err()
        );
        // Wrong n_rows fails.
        let mut bad_rows = d0;
        bad_rows.n_rows = 3;
        assert!(
            verify_returned_taps_ref(1, 4, &[d0], &[TapBlockRef { desc: bad_rows, data: &[] }])
                .is_err()
        );
    }
}
