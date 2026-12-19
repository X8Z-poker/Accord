//! Header context validation and role-based opcode authorization for `ACRD v1` frames.
//!
//! Input: decoded `FrameHeader`, `FrameBounds`, authentication/pairing context flags, and peer role.
//! Output: `Ok(())` when opcode, flags, role permissions, and payload bounds all satisfy policy.
//! Invariants: pre-auth channels allow only handshake frames (or pairing frames under `agent-rpc`),
//! reserved flag bits are rejected, and payload bounds are enforced before buffer allocation.

use super::FrameBounds;
use crate::codec::{
    ALLOWED_WIRE_FLAGS, DTYPE_FLAG_MASK, FLAG_HAS_AUX, FLAG_HAS_ROLLBACK, FLAG_HAS_TOKEN_IDS,
    WireDType,
};
use crate::frame::{FrameHeader, WireOp};
use crate::handshake::StageRole;
use anyhow::{bail, ensure};

impl FrameBounds {
    /// Validate opcode permissions, flags, and pre-allocation payload bounds on standard
    /// handshake (`authenticated == false`, `AuthInit`/`AuthReply` only — pre-auth failures MUST
    /// drop TCP rather than sending unkeyed `ErrorRsp`) or post-auth channels.
    pub fn validate_header(
        &self,
        hdr: &FrameHeader,
        is_request: bool,
        authenticated: bool,
        peer_role: Option<StageRole>,
    ) -> anyhow::Result<()> {
        self.validate_header_in_context(hdr, is_request, authenticated, false, peer_role)
    }

    /// Validate opcode permissions, flags, and pre-allocation payload bounds, distinguishing
    /// standard `AuthInit`/`AuthReply` handshake (`pairing_channel == false`, where pre-auth
    /// `ErrorRsp` is forbidden) from unauthenticated `PairInit`/`PairAccept`/`ErrorRsp` pairing
    /// channels (`pairing_channel == true`, enabled only with the `agent-rpc` feature).
    pub fn validate_header_in_context(
        &self,
        hdr: &FrameHeader,
        is_request: bool,
        authenticated: bool,
        pairing_channel: bool,
        peer_role: Option<StageRole>,
    ) -> anyhow::Result<()> {
        ensure!(
            (hdr.flags & !ALLOWED_WIRE_FLAGS) == 0,
            "unknown or reserved wire flag bits 0x{:08x} (bit 0x80 is reserved for future Secure Mode)",
            hdr.flags
        );

        if !authenticated {
            if pairing_channel {
                #[cfg(feature = "agent-rpc")]
                match (is_request, hdr.op) {
                    (true, WireOp::PairInit)
                    | (false, WireOp::PairAccept | WireOp::ErrorRsp) => {}
                    _ => bail!(
                        "opcode {:?} (is_request={is_request}) forbidden on unauthenticated pairing channel",
                        hdr.op
                    ),
                }
                #[cfg(not(feature = "agent-rpc"))]
                bail!(
                    "unauthenticated pairing channel requires the `agent-rpc` feature (got {:?})",
                    hdr.op
                );
            } else {
                match (is_request, hdr.op) {
                    (true, WireOp::AuthInit) | (false, WireOp::AuthReply) => {}
                    _ => bail!(
                        "opcode {:?} (is_request={is_request}) rejected before mutual authentication (handshake failures must close TCP without ErrorRsp)",
                        hdr.op
                    ),
                }
            }
        } else {
            let is_handshake_or_pair = match hdr.op {
                WireOp::AuthInit | WireOp::AuthReply => true,
                #[cfg(feature = "agent-rpc")]
                WireOp::PairInit | WireOp::PairAccept => true,
                _ => false,
            };
            ensure!(
                !is_handshake_or_pair,
                "handshake/pairing opcode {:?} forbidden after authentication",
                hdr.op
            );
            if is_request {
                ensure!(
                    hdr.op != WireOp::ErrorRsp,
                    "ErrorRsp is only valid as a response frame"
                );
                if let Some(role) = peer_role {
                    authorize_request_role(role, hdr.op)?;
                }
            }
        }

        let flags = hdr.flags;
        match (hdr.op, is_request) {
            (WireOp::ForwardWindow, true) => {
                let dt = WireDType::from_flags(flags)?;
                if dt == WireDType::None {
                    ensure!(
                        (flags & FLAG_HAS_TOKEN_IDS) != 0,
                        "ForwardWindowReq with WireDType::None requires FLAG_HAS_TOKEN_IDS"
                    );
                }
            }
            (WireOp::PrefillChunk, true) => {
                ensure!(
                    (flags & FLAG_HAS_ROLLBACK) == 0,
                    "FLAG_HAS_ROLLBACK is only permitted on ForwardWindow/StageOutputStep requests"
                );
                let dt = WireDType::from_flags(flags)?;
                if dt == WireDType::None {
                    ensure!(
                        (flags & FLAG_HAS_TOKEN_IDS) != 0,
                        "PrefillChunkReq with WireDType::None requires FLAG_HAS_TOKEN_IDS"
                    );
                }
            }
            (WireOp::PrefillChunk, false) => {
                ensure!(
                    (flags & (FLAG_HAS_ROLLBACK | FLAG_HAS_TOKEN_IDS)) == 0,
                    "FLAG_HAS_ROLLBACK/FLAG_HAS_TOKEN_IDS are forbidden on activation responses"
                );
                // `WireDType::None` is allowed on `PrefillChunk` responses when `OP_FLAG_NO_HIDDEN_OUT` is set.
                let _ = WireDType::from_flags(flags)?;
            }
            (WireOp::ForwardWindow, false) => {
                ensure!(
                    (flags & (FLAG_HAS_ROLLBACK | FLAG_HAS_TOKEN_IDS)) == 0,
                    "FLAG_HAS_ROLLBACK/FLAG_HAS_TOKEN_IDS are forbidden on activation responses"
                );
                let _ = WireDType::from_flags_non_none(flags)?;
            }
            (WireOp::StageOutputStep, true) => {
                ensure!(
                    (flags & FLAG_HAS_TOKEN_IDS) != 0,
                    "StageOutputStepReq requires FLAG_HAS_TOKEN_IDS"
                );
                let _ = WireDType::from_flags(flags)?;
            }
            (WireOp::StageOutputStep, false) => {
                ensure!(
                    (flags & !FLAG_HAS_AUX) == 0,
                    "StageOutputStepRsp only permits FLAG_HAS_AUX, got 0x{flags:08x}"
                );
            }
            (WireOp::FinalizeTurn, _) => {
                ensure!(
                    (flags & (FLAG_HAS_ROLLBACK | FLAG_HAS_TOKEN_IDS | FLAG_HAS_AUX)) == 0,
                    "rollback/token_ids/aux flags are forbidden on FinalizeTurn"
                );
                let _ = WireDType::from_flags(flags)?;
            }
            (WireOp::ExpertEval, _) => {
                ensure!(
                    (flags & !DTYPE_FLAG_MASK) == 0,
                    "only WireDType flag bits are permitted on ExpertEval, got 0x{flags:08x}"
                );
                let _ = WireDType::from_flags_non_none(flags)?;
            }
            _ => {
                ensure!(
                    flags == 0,
                    "control op {:?} requires flags == 0, got 0x{:08x}",
                    hdr.op,
                    hdr.flags
                );
            }
        }

        let max_len = self.max_payload_bytes(hdr.op, is_request, hdr.flags)?;
        ensure!(
            (hdr.payload_len as usize) <= max_len,
            "payload_len {} exceeds pre-allocation bound {} for {:?}",
            hdr.payload_len,
            max_len,
            hdr.op
        );
        Ok(())
    }
}

/// Role-based opcode authorization enforced on all authenticated inbound requests.
pub fn authorize_request_role(sender_role: StageRole, op: WireOp) -> anyhow::Result<()> {
    match sender_role {
        StageRole::Host => Ok(()),
        StageRole::Head => match op {
            WireOp::Ping
            | WireOp::HelloReady
            | WireOp::PrefillChunk
            | WireOp::ForwardWindow
            | WireOp::ExpertHello
            | WireOp::ExpertAssign
            | WireOp::ExpertLoad
            | WireOp::ExpertEval => Ok(()),
            other => bail!("role Head is not authorized to send {other:?}"),
        },
        StageRole::Stage => match op {
            WireOp::Ping
            | WireOp::PrefillChunk
            | WireOp::ForwardWindow
            | WireOp::ExpertHello
            | WireOp::ExpertAssign
            | WireOp::ExpertLoad
            | WireOp::ExpertEval => Ok(()),
            other => bail!("role Stage is not authorized to send {other:?}"),
        },
        StageRole::Tail => match op {
            WireOp::Ping
            | WireOp::ExpertHello
            | WireOp::ExpertAssign
            | WireOp::ExpertLoad
            | WireOp::ExpertEval => Ok(()),
            other => bail!("role Tail is not authorized to initiate {other:?}"),
        },
    }
}
