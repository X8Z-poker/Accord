//! `ClusterCoordinator` client methods for `LeaderChatPrepare` (`op = 16`), shared sampling
//! parameters (`LeaderSampleParams`), and in-place `Head` flush (`finalize_turn_with_leader_embed`).
//!
//! Inputs: `LeaderChatPrepareReq`, sampling hyperparameters, and quantization modes.
//! Outputs: tokenized chat prompt payloads and finalized turn positions.
//! Invariants: any decode or wire correlation fault taints the coordinator and drops the channel.

use crate::coordinator::{ClusterCoordinator, Stage0Input};
use accord_wire::{
    ErrorRspPayload, LeaderChatPrepareReq, LeaderChatPrepareRsp, WireDType, WireErrorCode, WireOp,
    compute_row_width,
};
use anyhow::{Context, bail, ensure};

/// Sampling hyperparameters forwarded to the final stage (`WireOp::StageOutputStep`, `op = 23`).
#[derive(Clone, Debug)]
pub struct LeaderSampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: u32,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub top_logprobs: u8,
    pub recent_tokens: Vec<u32>,
}

impl Default for LeaderSampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            min_p: 0.0,
            top_k: 0,
            repeat_penalty: 1.0,
            seed: 0,
            top_logprobs: 0,
            recent_tokens: Vec::new(),
        }
    }
}

impl ClusterCoordinator {
    /// Return the most recent `[1, row_width]` final hidden state row produced by `Tail`.
    pub fn last_tail_hidden_row(&self) -> Option<&[f32]> {
        let row_width = compute_row_width(self.manifest.body.hidden_dim, self.manifest.body.hc_n)
            .unwrap_or(0);
        self.slot().resolve_last_tail_hidden(row_width)
    }

    /// Mark the coordinator tainted and drop `stage_idx`'s channel so the caller's
    /// `recover_if_tainted()` / `reset_session()` path re-establishes a clean epoch.
    pub(crate) fn taint_stage_and_drop_channel(&mut self, stage_idx: usize) {
        if let Some(stage) = self.stages.get_mut(stage_idx) {
            stage.channel = None;
        }
        self.tainted = true;
    }

    pub(crate) fn exchange_stage_raw_masked(
        &mut self,
        stage_idx: usize,
        op: WireOp,
        req_flags: u32,
        expected_rsp_flags: u32,
        allowed_extra_rsp_flags: u32,
        payload: &[u8],
    ) -> anyhow::Result<Vec<u8>> {
        let stage = self
            .stages
            .get_mut(stage_idx)
            .with_context(|| format!("coordinator has no stage at index {stage_idx}"))?;
        let Some(ch) = stage.channel.as_mut() else {
            self.tainted = true;
            bail!("stage {stage_idx} channel is disconnected");
        };
        if let Err(e) = ch.send_frame(op, req_flags, payload) {
            stage.channel = None;
            self.tainted = true;
            return Err(e);
        }
        let (hdr, rsp_pay) = match ch.recv_frame_on_recv(|s| s.rearm_quickack()) {
            Ok(Some((h, p))) => (h, p.to_vec()),
            Ok(None) => {
                stage.channel = None;
                self.tainted = true;
                bail!("stage {stage_idx} closed connection during {op:?}");
            }
            Err(e) => {
                stage.channel = None;
                self.tainted = true;
                return Err(e);
            }
        };
        if hdr.op == WireOp::ErrorRsp {
            let err = match ErrorRspPayload::decode(&rsp_pay) {
                Ok(e) => e,
                Err(decode_err) => {
                    stage.channel = None;
                    self.tainted = true;
                    return Err(decode_err);
                }
            };
            if matches!(
                err.code,
                WireErrorCode::InternalError
                    | WireErrorCode::EpochTainted
                    | WireErrorCode::ProtocolViolation
                    | WireErrorCode::EpochMismatch
                    | WireErrorCode::ManifestMismatch
                    | WireErrorCode::AuthFailed
                    | WireErrorCode::NonFiniteData
            ) {
                self.tainted = true;
            }
            bail!("stage {stage_idx} {op:?} error {:?}: {}", err.code, err.message);
        }
        let clean_flags = hdr.flags & !allowed_extra_rsp_flags;
        if hdr.op != op || clean_flags != expected_rsp_flags {
            stage.channel = None;
            self.tainted = true;
            bail!(
                "stage {stage_idx} reply mismatch: got {:?}/0x{:x}, expected {op:?}/0x{:x}",
                hdr.op,
                clean_flags,
                expected_rsp_flags
            );
        }
        Ok(rsp_pay)
    }

    /// Render the model's native chat template & tokenize (`WireOp::LeaderChatPrepare`).
    /// Routes to the stage advertising `CAP_TOKENIZER` (preferring the final stage).
    pub fn leader_prepare_chat(
        &mut self,
        req: &LeaderChatPrepareReq,
    ) -> anyhow::Result<LeaderChatPrepareRsp> {
        self.ensure_healthy()?;
        let payload = req.encode()?;
        let tok_idx = self.tokenizer_stage_index();
        let rsp_bytes =
            self.exchange_stage_raw_masked(tok_idx, WireOp::LeaderChatPrepare, 0, 0, 0, &payload)?;
        let res = LeaderChatPrepareRsp::decode(&rsp_bytes);
        if res.is_err() {
            self.taint_stage_and_drop_channel(tok_idx);
        }
        res
    }

    /// In-place `Head` flush (`WireDType::None` + `flush_pending_token`) across `FinalizeTurn`
    /// with zero Host `F32` re-quantization across stages.
    pub fn finalize_turn_with_leader_embed(
        &mut self,
        quant: WireDType,
        park_spec: Option<(&str, &[u32], u64)>,
    ) -> anyhow::Result<(u32, Option<u64>)> {
        self.ensure_healthy()?;
        self.check_quant(quant)?;
        ensure!(
            self.stages.first().is_some_and(|s| {
                s.spec.role == accord_wire::StageRole::Head
                    || (s.ready.capabilities & accord_wire::CAP_IN_PLACE_HEAD_EMBED) != 0
            }),
            "finalize_turn_with_leader_embed requires Stage 0 to have StageRole::Head or CAP_IN_PLACE_HEAD_EMBED"
        );
        self.finalize_turn_inner(
            Stage0Input::<fn(&[u32], usize) -> Vec<f32>>::HeadInPlace,
            quant,
            park_spec,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coordinator::{PipelineRoutingMode, StageConnectTarget};
    use crate::vault_cache::{ClusterManifest, ManifestBody, ManifestStageSpec};
    use crate::worker::StageWorkerConfig;
    use accord_wire::{
        ACRD_VERSION, AuthenticatedChannel, LeaderChatMessage, PeerCredentialPolicy, ReplayGuard,
        StageRole, hex_encode_32, sha256,
    };
    use std::collections::BTreeMap;
    use std::net::TcpListener;
    use std::thread;
    use std::time::Duration;

    #[test]
    fn exchange_stage_raw_taints_and_drops_channel_on_op_mismatch_and_eof() {
        let sha0 = sha256(b"head-raw-taint-slice");
        let secret = b"head-raw-taint-secret-32-bytes!!".to_vec();
        let manifest = ClusterManifest::from_body(ManifestBody {
            protocol_version: ACRD_VERSION,
            model_id: "head-raw-test".into(),
            arch: "qwen3moe".into(),
            source_shard_digests: vec![hex_encode_32(&sha0)],
            auxiliary_digests: BTreeMap::new(),
            hidden_dim: 32,
            hc_n: 1,
            wire_quant: WireDType::Q8_0,
            stages: vec![ManifestStageSpec {
                stage_id: 0,
                island_id: "host".into(),
                unit_id: "gpu1".into(),
                role: StageRole::Head,
                first_layer: 0,
                end_layer: 2,
                slice_sha256: hex_encode_32(&sha0),
                owned_tap_layers: vec![],
                disk_spill: false,
            }],
        })
        .unwrap();
        let cfg = StageWorkerConfig {
            stage_id: 0,
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 2,
            slice_sha256: sha0,
            manifest_id: manifest.manifest_id,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 16,
            max_window: 4,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let sec_srv = secret.clone();
        let srv = thread::spawn(move || {
            let bounds = cfg.frame_bounds().unwrap();
            let policy = PeerCredentialPolicy::host_to_stage("host", "host.s0", StageRole::Head);
            let mut replay = ReplayGuard::new(32);

            let (s0, _) = listener.accept().unwrap();
            let mut ch0 = AuthenticatedChannel::accept_responder(
                s0, &sec_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            let (h, _) = ch0.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::HelloReady);
            ch0.send_frame(WireOp::HelloReady, 0, &cfg.ready_ack(1).encode().unwrap())
                .unwrap();
            let (h, _) = ch0.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::LeaderChatPrepare);
            ch0.send_frame(WireOp::Ping, 0, b"wrong").unwrap();
            drop(ch0);

            let (s1, _) = listener.accept().unwrap();
            let mut ch1 = AuthenticatedChannel::accept_responder(
                s1, &sec_srv, &policy, bounds, &mut replay,
            )
            .unwrap();
            let (h, _) = ch1.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::HelloReady);
            ch1.send_frame(WireOp::HelloReady, 0, &cfg.ready_ack(1).encode().unwrap())
                .unwrap();
            let (h, pay) = ch1.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::ResetSession);
            let req = accord_wire::ResetSessionReq::decode(pay).unwrap();
            let rsp = accord_wire::ResetSessionRsp {
                hdr: req.hdr,
                cleared_snapshots: req.clear_snapshots,
                quarantine_lifted: true,
            };
            ch1.send_frame(WireOp::ResetSession, 0, &rsp.encode().unwrap())
                .unwrap();
            let (h, _) = ch1.recv_frame().unwrap().unwrap();
            assert_eq!(h.op, WireOp::LeaderChatPrepare);
            drop(ch1);
        });

        let targets = vec![StageConnectTarget::tcp(
            0, "host", "host.s0", StageRole::Head, addr, secret,
        )];
        let mut coord = ClusterCoordinator::connect(
            "host",
            manifest,
            1,
            &targets,
            PipelineRoutingMode::HostRelay,
            16,
            4,
            Duration::from_secs(3),
        )
        .unwrap();

        let chat_req = LeaderChatPrepareReq {
            messages: vec![LeaderChatMessage {
                role: "user".into(),
                content: "hi".into(),
            }],
            enable_thinking: None,
        };
        assert!(coord.leader_prepare_chat(&chat_req).is_err());
        assert!(coord.is_tainted());
        assert!(coord.stages[0].channel.is_none());

        let next = coord.next_recovery_epoch().unwrap();
        coord.reset_session(next, false).unwrap();
        assert!(!coord.is_tainted());
        assert!(coord.stages[0].channel.is_some());

        assert!(coord.leader_prepare_chat(&chat_req).is_err());
        assert!(coord.is_tainted());
        assert!(coord.stages[0].channel.is_none());

        srv.join().unwrap();
    }
}
