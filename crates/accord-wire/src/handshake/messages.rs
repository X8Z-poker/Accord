//! `ACRD v1` mutual handshake message codecs (`AuthInit` / `AuthReply`),
//! canonical handshake transcript construction, and directional key derivation.
//!
//! Input: handshake metadata, shared secrets, 24-byte headers, and wire payload slices.
//! Output: encoded handshake frames, verified peer identities, and derived `SessionKeys`.
//! Invariants: non-zero distinct nonces, tag verification before trusting fields, and
//! strict policy/replay enforcement.

use super::{
    AUTH_PROTOCOL_VERSION, EdgeKind, MAX_PEER_ID_BYTES, PeerCredentialPolicy, ReplayGuard,
    SecurityProfile, SessionKeys, StageRole,
};
use crate::crypto::{NONCE_BYTES, SHA256_BYTES, ct_eq_32, hmac_sha256_parts};
use crate::cursor::{push_len_str, read_hash32, read_string, read_u8, read_u16_le};
use crate::frame::HEADER_BYTES;
use anyhow::ensure;

/// Single-pass mutual authentication initiation payload (`WireOp::AuthInit`).
///
/// Authenticated by the outer 32-byte frame tag:
/// `HMAC-SHA256(shared_secret, b"ACRD-1.0-AUTH-INIT" || header_24b || payload)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthInit {
    pub protocol_ver: u16,
    pub edge_kind: EdgeKind,
    pub initiator_role: StageRole,
    pub responder_role: StageRole,
    pub security_profile: SecurityProfile,
    pub initiator_id: String,
    pub responder_id: String,
    pub nonce_i: [u8; NONCE_BYTES],
}

/// Single-pass mutual authentication response payload (`WireOp::AuthReply`).
///
/// Wire body is `AuthInit_payload || nonce_r (32B)`. Authenticated by the outer 32-byte frame tag:
/// `HMAC-SHA256(shared_secret, b"ACRD-1.0-AUTH-REPLY" || header_24b || payload || transcript)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthReply {
    pub protocol_ver: u16,
    pub edge_kind: EdgeKind,
    pub initiator_role: StageRole,
    pub responder_role: StageRole,
    pub security_profile: SecurityProfile,
    pub initiator_id: String,
    pub responder_id: String,
    pub nonce_i: [u8; NONCE_BYTES],
    pub nonce_r: [u8; NONCE_BYTES],
}

fn validate_peer_id(label: &str, id: &str) -> anyhow::Result<()> {
    ensure!(!id.is_empty(), "{label} must not be empty");
    ensure!(
        id.len() <= MAX_PEER_ID_BYTES,
        "{label} exceeds max length {MAX_PEER_ID_BYTES}"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn encode_auth_init_body(
    protocol_ver: u16,
    edge_kind: EdgeKind,
    initiator_role: StageRole,
    responder_role: StageRole,
    security_profile: SecurityProfile,
    initiator_id: &str,
    responder_id: &str,
    nonce_i: &[u8; NONCE_BYTES],
) -> anyhow::Result<Vec<u8>> {
    validate_peer_id("initiator_id", initiator_id)?;
    validate_peer_id("responder_id", responder_id)?;
    ensure!(nonce_i != &[0u8; NONCE_BYTES], "nonce_i must be non-zero");
    let mut out = Vec::with_capacity(42 + initiator_id.len() + responder_id.len());
    out.extend_from_slice(&protocol_ver.to_le_bytes());
    out.push(edge_kind as u8);
    out.push(initiator_role as u8);
    out.push(responder_role as u8);
    out.push(security_profile.as_u8());
    push_len_str(&mut out, initiator_id, "peer id")?;
    push_len_str(&mut out, responder_id, "peer id")?;
    out.extend_from_slice(nonce_i);
    Ok(out)
}

/// Outer 32B frame tag for `AuthInit`:
/// `HMAC-SHA256(shared_secret, b"ACRD-1.0-AUTH-INIT" || header_24b || init_payload)`.
pub fn compute_auth_init_tag(
    shared_secret: &[u8],
    header_24b: &[u8; HEADER_BYTES],
    init_payload: &[u8],
) -> [u8; SHA256_BYTES] {
    hmac_sha256_parts(
        shared_secret,
        &[b"ACRD-1.0-AUTH-INIT", header_24b, init_payload],
    )
}

/// Outer 32B frame tag for `AuthReply`:
/// `HMAC-SHA256(shared_secret, b"ACRD-1.0-AUTH-REPLY" || header_24b || reply_payload || transcript)`.
pub fn compute_auth_reply_tag(
    shared_secret: &[u8],
    header_24b: &[u8; HEADER_BYTES],
    reply_payload: &[u8],
    transcript: &[u8],
) -> [u8; SHA256_BYTES] {
    hmac_sha256_parts(
        shared_secret,
        &[b"ACRD-1.0-AUTH-REPLY", header_24b, reply_payload, transcript],
    )
}

/// Build canonical `ACRD v1` handshake transcript:
/// `b"ACRD-1.0-HANDSHAKE" || AuthInit_payload || nonce_r`.
#[allow(clippy::too_many_arguments)]
pub fn build_handshake_transcript(
    protocol_ver: u16,
    edge_kind: EdgeKind,
    initiator_role: StageRole,
    responder_role: StageRole,
    security_profile: SecurityProfile,
    initiator_id: &str,
    responder_id: &str,
    nonce_i: &[u8; NONCE_BYTES],
    nonce_r: &[u8; NONCE_BYTES],
) -> anyhow::Result<Vec<u8>> {
    ensure!(nonce_r != &[0u8; NONCE_BYTES], "nonce_r must be non-zero");
    ensure!(!ct_eq_32(nonce_i, nonce_r), "nonce_r must differ from nonce_i");
    let init_body = encode_auth_init_body(
        protocol_ver,
        edge_kind,
        initiator_role,
        responder_role,
        security_profile,
        initiator_id,
        responder_id,
        nonce_i,
    )?;
    let mut t = Vec::with_capacity(18 + init_body.len() + NONCE_BYTES);
    t.extend_from_slice(b"ACRD-1.0-HANDSHAKE");
    t.extend_from_slice(&init_body);
    t.extend_from_slice(nonce_r);
    Ok(t)
}

/// Derive directional `SessionKeys` (`k_c2s`, `k_s2c`).
pub fn derive_session_keys(shared_secret: &[u8], transcript: &[u8]) -> anyhow::Result<SessionKeys> {
    ensure!(!shared_secret.is_empty(), "shared_secret must not be empty");
    let k_c2s = hmac_sha256_parts(shared_secret, &[transcript, b"mac-c2s"]);
    let k_s2c = hmac_sha256_parts(shared_secret, &[transcript, b"mac-s2c"]);
    Ok(SessionKeys { k_c2s, k_s2c })
}

impl AuthInit {
    pub fn build(
        edge_kind: EdgeKind,
        initiator_role: StageRole,
        responder_role: StageRole,
        security_profile: SecurityProfile,
        initiator_id: impl Into<String>,
        responder_id: impl Into<String>,
        nonce_i: [u8; NONCE_BYTES],
    ) -> anyhow::Result<Self> {
        let initiator_id = initiator_id.into();
        let responder_id = responder_id.into();
        validate_peer_id("initiator_id", &initiator_id)?;
        validate_peer_id("responder_id", &responder_id)?;
        ensure!(nonce_i != [0u8; NONCE_BYTES], "nonce_i must be non-zero");
        Ok(Self {
            protocol_ver: AUTH_PROTOCOL_VERSION,
            edge_kind,
            initiator_role,
            responder_role,
            security_profile,
            initiator_id,
            responder_id,
            nonce_i,
        })
    }

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        encode_auth_init_body(
            self.protocol_ver,
            self.edge_kind,
            self.initiator_role,
            self.responder_role,
            self.security_profile,
            &self.initiator_id,
            &self.responder_id,
            &self.nonce_i,
        )
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() >= 10 + NONCE_BYTES, "AuthInit too short");
        let mut off = 0usize;
        let protocol_ver = read_u16_le(buf, &mut off)?;
        ensure!(
            protocol_ver == AUTH_PROTOCOL_VERSION,
            "unsupported AuthInit protocol_ver {protocol_ver}"
        );
        let edge_kind = EdgeKind::from_u8(read_u8(buf, &mut off)?)?;
        let initiator_role = StageRole::from_u8(read_u8(buf, &mut off)?)?;
        let responder_role = StageRole::from_u8(read_u8(buf, &mut off)?)?;
        let security_profile = SecurityProfile::from_u8(read_u8(buf, &mut off)?)?;
        let initiator_id = read_string(buf, &mut off, 1, MAX_PEER_ID_BYTES, "initiator_id")?;
        let responder_id = read_string(buf, &mut off, 1, MAX_PEER_ID_BYTES, "responder_id")?;
        ensure!(buf.len() == off + NONCE_BYTES, "AuthInit length mismatch");
        let nonce_i = read_hash32(buf, &mut off)?;
        ensure!(nonce_i != [0u8; NONCE_BYTES], "AuthInit nonce_i must be non-zero");
        Ok(Self {
            protocol_ver,
            edge_kind,
            initiator_role,
            responder_role,
            security_profile,
            initiator_id,
            responder_id,
            nonce_i,
        })
    }

    /// Responder verifies outer `AuthInit` frame tag BEFORE inspecting untrusted fields,
    /// enforces `policy` (including `min_security_profile`) + `replay_guard`, and derives `SessionKeys`.
    pub fn verify_and_reply(
        &self,
        shared_secret: &[u8],
        init_header_24b: &[u8; HEADER_BYTES],
        init_frame_tag: &[u8; SHA256_BYTES],
        policy: &PeerCredentialPolicy,
        nonce_r: [u8; NONCE_BYTES],
        replay_guard: &mut ReplayGuard,
    ) -> anyhow::Result<(AuthReply, Vec<u8>, SessionKeys)> {
        ensure!(!shared_secret.is_empty(), "shared_secret must not be empty");
        let body = self.encode()?;
        let expected_tag = compute_auth_init_tag(shared_secret, init_header_24b, &body);
        ensure!(
            ct_eq_32(init_frame_tag, &expected_tag),
            "AuthInit frame MAC verification failed"
        );

        ensure!(self.protocol_ver == AUTH_PROTOCOL_VERSION, "unsupported protocol_ver");
        ensure!(
            self.responder_id == policy.expected_responder_id,
            "responder_id mismatch"
        );
        ensure!(self.edge_kind == policy.expected_edge_kind, "edge_kind mismatch");
        ensure!(
            self.responder_role == policy.expected_responder_role,
            "responder_role mismatch"
        );
        ensure!(
            self.security_profile >= policy.min_security_profile,
            "security_profile {:?} below required policy minimum {:?}",
            self.security_profile,
            policy.min_security_profile
        );
        if let Some(ref allowed_id) = policy.allowed_initiator_id {
            ensure!(
                &self.initiator_id == allowed_id,
                "initiator_id {:?} not authorized by credential policy (expected {:?})",
                self.initiator_id,
                allowed_id
            );
        }
        ensure!(
            policy.allowed_initiator_roles.contains(&self.initiator_role),
            "initiator_role {:?} not authorized by credential policy",
            self.initiator_role
        );

        let transcript = build_handshake_transcript(
            self.protocol_ver,
            self.edge_kind,
            self.initiator_role,
            self.responder_role,
            self.security_profile,
            &self.initiator_id,
            &self.responder_id,
            &self.nonce_i,
            &nonce_r,
        )?;
        replay_guard.check_and_record(&self.initiator_id, self.nonce_i)?;

        let keys = derive_session_keys(shared_secret, &transcript)?;
        let reply = AuthReply {
            protocol_ver: self.protocol_ver,
            edge_kind: self.edge_kind,
            initiator_role: self.initiator_role,
            responder_role: self.responder_role,
            security_profile: self.security_profile,
            initiator_id: self.initiator_id.clone(),
            responder_id: self.responder_id.clone(),
            nonce_i: self.nonce_i,
            nonce_r,
        };
        Ok((reply, transcript, keys))
    }
}

impl AuthReply {
    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        ensure!(self.nonce_r != [0u8; NONCE_BYTES], "nonce_r must be non-zero");
        ensure!(
            !ct_eq_32(&self.nonce_i, &self.nonce_r),
            "nonce_r must differ from nonce_i"
        );
        let mut out = encode_auth_init_body(
            self.protocol_ver,
            self.edge_kind,
            self.initiator_role,
            self.responder_role,
            self.security_profile,
            &self.initiator_id,
            &self.responder_id,
            &self.nonce_i,
        )?;
        out.extend_from_slice(&self.nonce_r);
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(buf.len() >= 10 + NONCE_BYTES * 2, "AuthReply too short");
        let mut off = 0usize;
        let protocol_ver = read_u16_le(buf, &mut off)?;
        ensure!(
            protocol_ver == AUTH_PROTOCOL_VERSION,
            "unsupported AuthReply protocol_ver {protocol_ver}"
        );
        let edge_kind = EdgeKind::from_u8(read_u8(buf, &mut off)?)?;
        let initiator_role = StageRole::from_u8(read_u8(buf, &mut off)?)?;
        let responder_role = StageRole::from_u8(read_u8(buf, &mut off)?)?;
        let security_profile = SecurityProfile::from_u8(read_u8(buf, &mut off)?)?;
        let initiator_id = read_string(buf, &mut off, 1, MAX_PEER_ID_BYTES, "initiator_id")?;
        let responder_id = read_string(buf, &mut off, 1, MAX_PEER_ID_BYTES, "responder_id")?;
        ensure!(buf.len() == off + NONCE_BYTES * 2, "AuthReply length mismatch");
        let nonce_i = read_hash32(buf, &mut off)?;
        let nonce_r = read_hash32(buf, &mut off)?;
        ensure!(nonce_i != [0u8; NONCE_BYTES], "AuthReply nonce_i must be non-zero");
        ensure!(nonce_r != [0u8; NONCE_BYTES], "AuthReply nonce_r must be non-zero");
        ensure!(
            !ct_eq_32(&nonce_i, &nonce_r),
            "AuthReply nonce_r must differ from nonce_i"
        );
        Ok(Self {
            protocol_ver,
            edge_kind,
            initiator_role,
            responder_role,
            security_profile,
            initiator_id,
            responder_id,
            nonce_i,
            nonce_r,
        })
    }

    /// Initiator verifies `AuthReply` + outer frame tag against `init` and derives `SessionKeys`.
    pub fn verify_against_init(
        &self,
        shared_secret: &[u8],
        init: &AuthInit,
        reply_header_24b: &[u8; HEADER_BYTES],
        reply_frame_tag: &[u8; SHA256_BYTES],
    ) -> anyhow::Result<SessionKeys> {
        ensure!(self.protocol_ver == init.protocol_ver, "AuthReply protocol_ver mismatch");
        ensure!(self.edge_kind == init.edge_kind, "AuthReply edge_kind mismatch");
        ensure!(self.initiator_role == init.initiator_role, "AuthReply initiator_role mismatch");
        ensure!(self.responder_role == init.responder_role, "AuthReply responder_role mismatch");
        ensure!(
            self.security_profile == init.security_profile,
            "AuthReply security_profile mismatch"
        );
        ensure!(self.initiator_id == init.initiator_id, "AuthReply initiator_id mismatch");
        ensure!(self.responder_id == init.responder_id, "AuthReply responder_id mismatch");
        ensure!(ct_eq_32(&self.nonce_i, &init.nonce_i), "AuthReply nonce_i mismatch");
        ensure!(!ct_eq_32(&self.nonce_r, &init.nonce_i), "AuthReply nonce_r == nonce_i");

        let transcript = build_handshake_transcript(
            self.protocol_ver,
            self.edge_kind,
            self.initiator_role,
            self.responder_role,
            self.security_profile,
            &self.initiator_id,
            &self.responder_id,
            &self.nonce_i,
            &self.nonce_r,
        )?;
        let reply_payload = self.encode()?;
        let expected_tag = compute_auth_reply_tag(
            shared_secret,
            reply_header_24b,
            &reply_payload,
            &transcript,
        );
        ensure!(
            ct_eq_32(reply_frame_tag, &expected_tag),
            "AuthReply frame MAC verification failed"
        );
        derive_session_keys(shared_secret, &transcript)
    }
}
