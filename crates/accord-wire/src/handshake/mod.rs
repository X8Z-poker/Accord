//! Single-pass `ACRD v1` mutual HMAC-SHA256 handshake (`AuthInit` / `AuthReply`),
//! `SecurityProfile` binding (`TrustedBus = 0`, reserving `1..=255` for future opt-in Secure Mode),
//! replay guard, directional MAC key derivation, and post-handshake frame authentication state.
//!
//! Input: peer roles, credential policies, shared secrets, and frame headers/payloads.
//! Output: verified `SessionKeys`, replay-protected nonces, and per-frame HMAC tags.
//! Invariants: constant-time tag checks, monotonic `frame_seq`, and key zeroization on drop.

mod messages;

use crate::crypto::{HmacSha256Key, NONCE_BYTES, SHA256_BYTES, ct_eq_32, zeroize_bytes};
use crate::frame::HEADER_BYTES;
use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{HashSet, VecDeque};

pub use messages::{
    AuthInit, AuthReply, build_handshake_transcript, compute_auth_init_tag,
    compute_auth_reply_tag, derive_session_keys,
};

pub const MAX_PEER_ID_BYTES: usize = 128;
pub const AUTH_PROTOCOL_VERSION: u16 = 1;

/// Logical link type bound into the mutual handshake transcript.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EdgeKind {
    HostToWorker = 1,
    StageToStageTcp = 2,
    StageToStageShm = 3,
}

impl EdgeKind {
    pub fn from_u8(v: u8) -> anyhow::Result<Self> {
        match v {
            1 => Ok(Self::HostToWorker),
            2 => Ok(Self::StageToStageTcp),
            3 => Ok(Self::StageToStageShm),
            other => bail!("unknown EdgeKind {other}"),
        }
    }
}

/// Participant role bound into the mutual handshake and opcode authorization.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StageRole {
    Host = 0,
    Head = 1,
    Stage = 2,
    Tail = 3,
}

impl StageRole {
    pub fn from_u8(v: u8) -> anyhow::Result<Self> {
        match v {
            0 => Ok(Self::Host),
            1 => Ok(Self::Head),
            2 => Ok(Self::Stage),
            3 => Ok(Self::Tail),
            other => bail!("unknown StageRole {other}"),
        }
    }
}

/// Transport security profile bound into the `ACRD v1` handshake transcript.
///
/// `ACRD v1.0` defines `TrustedBus = 0` (1-RTT mutual HMAC-SHA256 authentication + directional
/// per-frame MAC integrity over a trusted LAN or WireGuard/VPN overlay, with zero payload
/// encryption overhead on the tensor bus). Profile IDs `1..=255` (together with
/// `FLAG_RESERVED_SECURE = 0x80` in `FrameHeader::flags`) are reserved for future opt-in
/// encrypted transport profiles and MUST be rejected by `v1.0` implementations.
#[repr(u8)]
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SecurityProfile {
    #[default]
    TrustedBus = 0,
}

impl SecurityProfile {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> anyhow::Result<Self> {
        match v {
            0 => Ok(Self::TrustedBus),
            other => bail!(
                "unsupported or reserved SecurityProfile {other} (ACRD v1.0 defines 0 = TrustedBus; 1..=255 reserved for future Secure Mode)"
            ),
        }
    }

    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "trusted_bus" | "trusted" | "mac_only" | "standard" => Ok(Self::TrustedBus),
            other => bail!("unknown SecurityProfile {other:?} (expected trusted_bus)"),
        }
    }
}

/// Local authorization policy binding a credential to the exact permitted initiator,
/// responder, roles, edge kind, and minimum `SecurityProfile`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerCredentialPolicy {
    pub expected_responder_id: String,
    pub expected_responder_role: StageRole,
    pub expected_edge_kind: EdgeKind,
    pub allowed_initiator_id: Option<String>,
    pub allowed_initiator_roles: Vec<StageRole>,
    pub min_security_profile: SecurityProfile,
}

impl PeerCredentialPolicy {
    pub fn host_to_stage(
        host_id: impl Into<String>,
        responder_id: impl Into<String>,
        responder_role: StageRole,
    ) -> Self {
        Self {
            expected_responder_id: responder_id.into(),
            expected_responder_role: responder_role,
            expected_edge_kind: EdgeKind::HostToWorker,
            allowed_initiator_id: Some(host_id.into()),
            allowed_initiator_roles: vec![StageRole::Host],
            min_security_profile: SecurityProfile::TrustedBus,
        }
    }
}

/// Directional 256-bit HMAC-SHA256 keys derived from a verified mutual handshake.
#[derive(Clone, PartialEq, Eq)]
pub struct SessionKeys {
    pub k_c2s: [u8; SHA256_BYTES],
    pub k_s2c: [u8; SHA256_BYTES],
}

impl std::fmt::Debug for SessionKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionKeys")
            .field("k_c2s", &"[REDACTED]")
            .field("k_s2c", &"[REDACTED]")
            .finish()
    }
}

impl Drop for SessionKeys {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.k_c2s);
        zeroize_bytes(&mut self.k_s2c);
    }
}

/// Bounded one-time handshake nonce replay guard.
pub struct ReplayGuard {
    max_entries: usize,
    seen: HashSet<(String, [u8; NONCE_BYTES])>,
    order: VecDeque<(String, [u8; NONCE_BYTES])>,
}

impl Default for ReplayGuard {
    fn default() -> Self {
        Self::new(4096)
    }
}

impl ReplayGuard {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(16),
            seen: HashSet::new(),
            order: VecDeque::new(),
        }
    }

    pub fn check_and_record(
        &mut self,
        initiator_id: &str,
        nonce_i: [u8; NONCE_BYTES],
    ) -> anyhow::Result<()> {
        let key = (initiator_id.to_string(), nonce_i);
        ensure!(!self.seen.contains(&key), "replayed AuthInit nonce from {initiator_id:?}");
        if self.order.len() >= self.max_entries
            && let Some(evicted) = self.order.pop_front()
        {
            self.seen.remove(&evicted);
        }
        self.seen.insert(key.clone());
        self.order.push_back(key);
        Ok(())
    }
}

/// Per-connection directional frame sequence and 256-bit HMAC-SHA256 integrity state.
pub struct FrameMacState {
    tx_hmac: HmacSha256Key,
    rx_hmac: HmacSha256Key,
    tx_seq: u64,
    rx_expected_seq: u64,
}

impl FrameMacState {
    pub fn new_initiator(keys: SessionKeys) -> Self {
        Self {
            tx_hmac: HmacSha256Key::new(&keys.k_c2s),
            rx_hmac: HmacSha256Key::new(&keys.k_s2c),
            tx_seq: 0,
            rx_expected_seq: 0,
        }
    }

    pub fn new_responder(keys: SessionKeys) -> Self {
        Self {
            tx_hmac: HmacSha256Key::new(&keys.k_s2c),
            rx_hmac: HmacSha256Key::new(&keys.k_c2s),
            tx_seq: 0,
            rx_expected_seq: 0,
        }
    }

    pub fn tx_seq(&self) -> u64 {
        self.tx_seq
    }

    pub fn rx_expected_seq(&self) -> u64 {
        self.rx_expected_seq
    }

    /// Sign an outbound `TrustedBus` frame (`HMAC-SHA256(tx_key, header_24b || payload)`).
    pub fn sign_outbound(
        &mut self,
        header_24b: &[u8; HEADER_BYTES],
        frame_seq: u64,
        payload: &[u8],
    ) -> anyhow::Result<[u8; SHA256_BYTES]> {
        ensure!(frame_seq == self.tx_seq, "outbound frame_seq mismatch");
        let next = self.tx_seq.checked_add(1).context("outbound frame_seq exhausted")?;
        let tag = self.tx_hmac.mac_parts(&[header_24b, payload]);
        self.tx_seq = next;
        Ok(tag)
    }

    /// Sign an outbound `TrustedBus` frame whose `[header_24b || payload]` are already contiguous.
    pub fn sign_outbound_contiguous(
        &mut self,
        header_and_payload: &[u8],
        frame_seq: u64,
    ) -> anyhow::Result<[u8; SHA256_BYTES]> {
        ensure!(
            header_and_payload.len() >= HEADER_BYTES,
            "contiguous frame buffer shorter than header"
        );
        ensure!(frame_seq == self.tx_seq, "outbound frame_seq mismatch");
        let next = self.tx_seq.checked_add(1).context("outbound frame_seq exhausted")?;
        let tag = self.tx_hmac.mac_slice(header_and_payload);
        self.tx_seq = next;
        Ok(tag)
    }

    /// Verify an inbound `TrustedBus` frame in constant time and advance `rx_expected_seq`.
    pub fn verify_inbound(
        &mut self,
        header_24b: &[u8; HEADER_BYTES],
        frame_seq: u64,
        payload: &[u8],
        mac_tag: &[u8; SHA256_BYTES],
    ) -> anyhow::Result<()> {
        ensure!(
            frame_seq == self.rx_expected_seq,
            "inbound frame_seq replay/reorder: got {frame_seq}, expected {}",
            self.rx_expected_seq
        );
        let expected = self.rx_hmac.mac_parts(&[header_24b, payload]);
        ensure!(ct_eq_32(mac_tag, &expected), "frame MAC verification failed");
        self.rx_expected_seq = self
            .rx_expected_seq
            .checked_add(1)
            .context("inbound frame_seq exhausted")?;
        Ok(())
    }

    #[cfg(test)]
    fn set_seqs_for_test(&mut self, tx_seq: u64, rx_expected_seq: u64) {
        self.tx_seq = tx_seq;
        self.rx_expected_seq = rx_expected_seq;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::{generate_nonce_32, hex_encode_32};
    use crate::frame::{ACRD_REQ_MAGIC, ACRD_RSP_MAGIC, ACRD_VERSION, FrameHeader, WireOp};

    fn hex_encode_slice(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    #[test]
    fn mutual_handshake_directional_keys_policy_reserved_profile_and_replay_guard() {
        // Reserved future Secure Mode profiles (`1..=255`) must be rejected by v1.0 decoders.
        assert!(SecurityProfile::from_u8(0).is_ok());
        assert!(SecurityProfile::from_u8(1).is_err());
        assert!(SecurityProfile::from_u8(255).is_err());

        let secret = b"accord-cluster-edge-secret-key-01";
        let nonce_i = generate_nonce_32().unwrap();
        let nonce_r = generate_nonce_32().unwrap();
        assert_ne!(nonce_i, nonce_r);

        let policy =
            PeerCredentialPolicy::host_to_stage("island_a", "island_b.gpu1", StageRole::Stage);
        let init = AuthInit::build(
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Stage,
            SecurityProfile::TrustedBus,
            "island_a",
            "island_b.gpu1",
            nonce_i,
        )
        .unwrap();
        let init_bytes = init.encode().unwrap();
        let init_hdr = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::AuthInit,
            flags: 0,
            payload_len: init_bytes.len() as u32,
            frame_seq: 0,
        };
        let init_hb = init_hdr.encode();
        let init_tag = compute_auth_init_tag(secret, &init_hb, &init_bytes);
        let parsed_init = AuthInit::decode(&init_bytes).unwrap();

        let mut guard = ReplayGuard::default();
        let (reply, transcript, srv_keys) = parsed_init
            .verify_and_reply(secret, &init_hb, &init_tag, &policy, nonce_r, &mut guard)
            .unwrap();

        assert_eq!(
            format!("{srv_keys:?}"),
            "SessionKeys { k_c2s: \"[REDACTED]\", k_s2c: \"[REDACTED]\" }"
        );

        // Replay of the exact same AuthInit is rejected.
        assert!(
            parsed_init
                .verify_and_reply(
                    secret,
                    &init_hb,
                    &init_tag,
                    &policy,
                    generate_nonce_32().unwrap(),
                    &mut guard
                )
                .is_err()
        );

        // Rogue role rejected.
        let rogue_role = AuthInit::build(
            EdgeKind::HostToWorker,
            StageRole::Stage,
            StageRole::Stage,
            SecurityProfile::TrustedBus,
            "island_a",
            "island_b.gpu1",
            generate_nonce_32().unwrap(),
        )
        .unwrap();
        let rr_b = rogue_role.encode().unwrap();
        let rr_hb = FrameHeader {
            payload_len: rr_b.len() as u32,
            ..init_hdr
        }
        .encode();
        let rr_tag = compute_auth_init_tag(secret, &rr_hb, &rr_b);
        assert!(
            rogue_role
                .verify_and_reply(
                    secret,
                    &rr_hb,
                    &rr_tag,
                    &policy,
                    generate_nonce_32().unwrap(),
                    &mut guard
                )
                .is_err()
        );

        let reply_bytes = reply.encode().unwrap();
        let reply_hdr = FrameHeader {
            magic: ACRD_RSP_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::AuthReply,
            flags: 0,
            payload_len: reply_bytes.len() as u32,
            frame_seq: 0,
        };
        let reply_hb = reply_hdr.encode();
        let reply_tag = compute_auth_reply_tag(secret, &reply_hb, &reply_bytes, &transcript);
        let parsed_reply = AuthReply::decode(&reply_bytes).unwrap();
        let cli_keys = parsed_reply
            .verify_against_init(secret, &init, &reply_hb, &reply_tag)
            .unwrap();
        assert_eq!(cli_keys, srv_keys);
        assert_ne!(cli_keys.k_c2s, cli_keys.k_s2c);

        let mut cli_mac = FrameMacState::new_initiator(cli_keys);
        let mut srv_mac = FrameMacState::new_responder(srv_keys);
        let hdr0 = [0x11u8; 24];
        let tag0 = cli_mac.sign_outbound(&hdr0, 0, b"hello").unwrap();
        srv_mac.verify_inbound(&hdr0, 0, b"hello", &tag0).unwrap();

        cli_mac.set_seqs_for_test(u64::MAX, u64::MAX);
        srv_mac.set_seqs_for_test(u64::MAX, u64::MAX);
        assert!(cli_mac.sign_outbound(&hdr0, u64::MAX, b"end").is_err());
        let forged = srv_mac.rx_hmac.mac_parts(&[&hdr0, b"end"]);
        assert!(srv_mac.verify_inbound(&hdr0, u64::MAX, b"end", &forged).is_err());
    }

    #[test]
    fn deterministic_acrd_v1_spec_section_3_6_golden_vector() {
        // Bit-exact verification of `docs/ACRD_WIRE_SPEC.md` §3.6!
        let secret = b"accord-golden-interop-secret-v1";
        let nonce_i = [0x11u8; 32];
        let nonce_r = [0x22u8; 32];

        let init = AuthInit::build(
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Tail,
            SecurityProfile::TrustedBus,
            "host_0",
            "stage_2",
            nonce_i,
        )
        .unwrap();
        let init_payload = init.encode().unwrap();
        assert_eq!(init_payload.len(), 55);
        assert_eq!(
            hex_encode_slice(&init_payload),
            "0100010003000600686f73745f30070073746167655f321111111111111111111111111111111111111111111111111111111111111111"
        );

        let init_hb = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::AuthInit,
            flags: 0,
            payload_len: init_payload.len() as u32,
            frame_seq: 0,
        }
        .encode();
        assert_eq!(
            hex_encode_slice(&init_hb),
            "414352440100020000000000370000000000000000000000"
        );
        let init_tag = compute_auth_init_tag(secret, &init_hb, &init_payload);
        assert_eq!(
            hex_encode_32(&init_tag),
            "0f94478af4056e079832e27db44b8e832692a7950a5a22fd26316111c9cfd5a3"
        );

        let mut guard = ReplayGuard::default();
        let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_2", StageRole::Tail);
        let (reply, transcript, resp_keys) = init
            .verify_and_reply(secret, &init_hb, &init_tag, &policy, nonce_r, &mut guard)
            .unwrap();
        let reply_payload = reply.encode().unwrap();
        assert_eq!(reply_payload.len(), 87);
        let reply_hb = FrameHeader {
            magic: ACRD_RSP_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::AuthReply,
            flags: 0,
            payload_len: reply_payload.len() as u32,
            frame_seq: 0,
        }
        .encode();
        assert_eq!(
            hex_encode_slice(&reply_hb),
            "414352520100030000000000570000000000000000000000"
        );
        let reply_tag = compute_auth_reply_tag(secret, &reply_hb, &reply_payload, &transcript);
        assert_eq!(
            hex_encode_32(&reply_tag),
            "775e91cde7948b0e3e12ba43a0092ffe53f500bde2670b558c94a21859793d09"
        );

        let init_keys = reply
            .verify_against_init(secret, &init, &reply_hb, &reply_tag)
            .unwrap();
        assert_eq!(init_keys, resp_keys);
        assert_eq!(
            hex_encode_32(&init_keys.k_c2s),
            "a73afc0ceef3ec2225b9a14e104d4b5866306fe1efc2f01c4d37e806ef6c81ba"
        );
        assert_eq!(
            hex_encode_32(&init_keys.k_s2c),
            "34e0a39736442205a2671d78da5022b0e1f7ef22aa1f286c7de98c916f6e3394"
        );

        let mut cli_state = FrameMacState::new_initiator(init_keys);
        let mut srv_state = FrameMacState::new_responder(resp_keys);
        let mac_hdr = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::Ping,
            flags: 0,
            payload_len: 12,
            frame_seq: 0,
        }
        .encode();
        assert_eq!(
            hex_encode_slice(&mac_hdr),
            "4143524401000100000000000c0000000000000000000000"
        );
        let mac_tag = cli_state.sign_outbound(&mac_hdr, 0, b"golden-frame").unwrap();
        assert_eq!(
            hex_encode_32(&mac_tag),
            "055092a3639e5cd41df39dcc55a647da461d52da174afd98d6132a612c711a18"
        );
        srv_state
            .verify_inbound(&mac_hdr, 0, b"golden-frame", &mac_tag)
            .unwrap();
    }
}
