//! Per-stage synchronous RPC helpers and scoped-thread join helper for `coordinator_state`.
//!
//! Inputs: mutable `ConnectedStage` references, pre-encoded control payloads, and timeouts.
//! Outputs: decoded control responses, ping/reset outcomes, and stage-ordered result vectors.
//! Invariants: drops `stage.channel` on transport/protocol faults and restores socket timeouts.

use super::send_and_recv_control_bounded;
use crate::prefix_index::CheckpointRecord;
use crate::stage_client::{ConnectedStage, ControlReply, correlate_op_header};
use accord_wire::{
    OpHeader, ResetSessionReq, ResetSessionRsp, RestoreStateRsp, SaveStateRsp, WireOp,
};
use anyhow::{bail, ensure};
use std::time::Duration;

pub(super) fn join_stage_results<T>(
    handles: Vec<std::thread::ScopedJoinHandle<'_, anyhow::Result<T>>>,
    label: &str,
) -> Vec<anyhow::Result<T>> {
    handles
        .into_iter()
        .map(|h| {
            h.join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("{label} stage worker panicked")))
        })
        .collect()
}

pub(super) fn ping_one_stage(stage: &mut ConnectedStage, timeout: Duration) -> anyhow::Result<()> {
    let Some(ch) = stage.channel.as_mut() else {
        return Ok(());
    };
    let prev_rt = ch.stream_mut().read_timeout().ok().flatten();
    let prev_wt = ch.stream_mut().write_timeout().ok().flatten();
    let eff_rt = match prev_rt {
        Some(prev) if prev < timeout => prev,
        _ => timeout,
    };
    let eff_wt = match prev_wt {
        Some(prev) if prev < timeout => prev,
        _ => timeout,
    };
    if let Err(e) = ch
        .stream_mut()
        .set_read_timeout(Some(eff_rt))
        .and_then(|()| ch.stream_mut().set_write_timeout(Some(eff_wt)))
    {
        stage.channel = None;
        return Err(e.into());
    }
    if let Err(e) = ch.send_frame(WireOp::Ping, 0, b"hb") {
        stage.channel = None;
        return Err(e);
    }
    match ch.recv_frame_on_recv(|s| s.rearm_quickack()) {
        Ok(Some((hdr, _))) if hdr.op == WireOp::Ping => {
            if let Err(e) = ch
                .stream_mut()
                .set_read_timeout(prev_rt)
                .and_then(|()| ch.stream_mut().set_write_timeout(prev_wt))
            {
                stage.channel = None;
                return Err(e.into());
            }
            Ok(())
        }
        Ok(Some((hdr, _))) => {
            stage.channel = None;
            bail!("unexpected Ping reply {:?}", hdr.op);
        }
        Ok(None) => {
            stage.channel = None;
            bail!("stage closed connection during Ping keepalive");
        }
        Err(e) => {
            stage.channel = None;
            Err(e)
        }
    }
}

pub(super) fn send_reset_one_stage(
    stage: &mut ConnectedStage,
    req: &ResetSessionReq,
    payload: &[u8],
    clear_snapshots: bool,
    new_epoch: Option<u64>,
) -> anyhow::Result<()> {
    let ControlReply::Ok(rsp_bytes) =
        stage.send_and_recv_control(WireOp::ResetSession, 0, 0, &req.hdr, payload)?
    else {
        bail!("unexpected SnapshotMissing on ResetSession");
    };
    let rsp = ResetSessionRsp::decode(&rsp_bytes)?;
    correlate_op_header(&rsp.hdr, &req.hdr, 0)?;
    ensure!(
        rsp.quarantine_lifted && rsp.cleared_snapshots == clear_snapshots,
        "stage {} reset ACK did not confirm quarantine lift & snapshot disposition",
        stage.spec.stage_id
    );
    if let Some(ep) = new_epoch {
        stage.last_verified_epoch = ep;
    }
    Ok(())
}

pub(super) fn save_one_stage(
    stage: &mut ConnectedStage,
    hdr: &OpHeader,
    payload: &[u8],
    forwarded_pos: u32,
    snapshot_id: u64,
    prefix_hash: [u8; 32],
    save_timeout: Duration,
) -> anyhow::Result<SaveStateRsp> {
    let ControlReply::Ok(rsp_bytes) =
        send_and_recv_control_bounded(stage, WireOp::SaveState, 0, 0, hdr, payload, save_timeout)?
    else {
        bail!("unexpected SnapshotMissing on SaveState");
    };
    let rsp = SaveStateRsp::decode(&rsp_bytes)?;
    correlate_op_header(&rsp.hdr, hdr, forwarded_pos)?;
    ensure!(
        rsp.snapshot_id == snapshot_id && rsp.prefix_hash == prefix_hash,
        "SaveState reply correlation mismatch"
    );
    Ok(rsp)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn abort_one_stage_save(
    stage: &mut ConnectedStage,
    hdr: &OpHeader,
    payload: &[u8],
    expected_pos: u32,
    max_expected_ram: u64,
    snapshot_id: u64,
    prefix_hash: [u8; 32],
    timeout: Duration,
) -> bool {
    match send_and_recv_control_bounded(stage, WireOp::SaveState, 0, 0, hdr, payload, timeout) {
        Ok(ControlReply::Ok(bytes)) => match SaveStateRsp::decode(&bytes) {
            Ok(rsp)
                if correlate_op_header(&rsp.hdr, hdr, expected_pos).is_ok()
                    && !rsp.saved
                    && rsp.snapshot_id == snapshot_id
                    && rsp.prefix_hash == prefix_hash
                    && rsp.used_ram_bytes <= max_expected_ram =>
            {
                stage.resident_ram_bytes = rsp.used_ram_bytes;
                true
            }
            _ => false,
        },
        _ => false,
    }
}

pub(super) fn restore_one_stage(
    stage: &mut ConnectedStage,
    hdr: &OpHeader,
    payload: &[u8],
    pre_restore_pos: u32,
    rec: &CheckpointRecord,
) -> anyhow::Result<(bool, u32)> {
    match stage.send_and_recv_control(WireOp::RestoreState, 0, 0, hdr, payload)? {
        ControlReply::SnapshotMissing => Ok((false, pre_restore_pos)),
        ControlReply::Ok(rsp_bytes) => {
            let rsp = RestoreStateRsp::decode(&rsp_bytes)?;
            ensure!(
                rsp.hdr.plan_epoch == hdr.plan_epoch
                    && rsp.hdr.req_id == hdr.req_id
                    && rsp.hdr.op_seq == hdr.op_seq
                    && rsp.hdr.slot_id == hdr.slot_id
                    && rsp.snapshot_id == rec.snapshot_id,
                "RestoreState reply correlation mismatch"
            );
            if !rsp.restored {
                Ok((false, rsp.hdr.position))
            } else {
                ensure!(
                    rsp.hdr.position == rec.forwarded_pos && rsp.prefix_hash == rec.prefix_hash,
                    "stage {} claimed restored=true with mismatched pos/hash",
                    stage.spec.stage_id
                );
                Ok((true, rec.forwarded_pos))
            }
        }
    }
}
