//! One-time pairing envelopes (`WireOp::PairInit`, `WireOp::PairAccept`) and pairing KDF helpers.
//!
//! Inputs: human-typable pairing codes, 32-byte nonces, host/island metadata, and island secrets.
//! Outputs: stretched pairing keys, XOR-masked secrets, and length-prefixed HMAC-authenticated JSON.
//! Invariants: binary nonces and MACs serialize as lowercase 64-char hex strings; transcripts use
//! `u32_len + bytes` framing to prevent delimiter-collision attacks across fields.

use crate::bounds::MAX_PAIR_FRAME_BYTES;
use crate::crypto::{
    NONCE_BYTES, SHA256_BYTES, ct_eq_32, hex_decode_32, hex_encode_32, hmac_sha256,
    hmac_sha256_parts,
};
use crate::cursor::push_u32_bytes;
use anyhow::{Context, bail, ensure};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub const PAIR_KDF_ITERS: u32 = 65_536;

mod hex32 {
    use super::*;

    pub fn serialize<S: Serializer>(bytes: &[u8; 32], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&hex_encode_32(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[u8; 32], D::Error> {
        let s = String::deserialize(deserializer)?;
        hex_decode_32(&s).map_err(serde::de::Error::custom)
    }
}

/// Normalize a user-entered pairing code or token (strips spaces and hyphens, ASCII uppercases
/// human-typable codes `<= 32` chars while preserving case for long tokens).
pub fn normalize_pairing_code(raw: &str) -> String {
    let compact: String = raw
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .collect();
    if compact.len() <= 32 {
        compact.to_ascii_uppercase()
    } else {
        compact
    }
}

/// Stretch a normalized pairing code with `client_nonce` across `PAIR_KDF_ITERS` (65,536)
/// HMAC-SHA256 iterations (~15 ms on CPU).
pub fn stretch_pairing_key(
    code_norm: &str,
    client_nonce: &[u8; NONCE_BYTES],
) -> [u8; SHA256_BYTES] {
    let mut key = hmac_sha256_parts(
        code_norm.as_bytes(),
        &[b"ACRD-1.0-PAIR-KDF", client_nonce],
    );
    for round in 0u32..PAIR_KDF_ITERS {
        key = hmac_sha256_parts(&key, &[client_nonce, &round.to_le_bytes()]);
    }
    key
}

/// Mask or unmask a 32-byte island secret using a directional pad derived from the stretched pairing key.
pub fn xor_mask_secret_32(
    code_norm: &str,
    client_nonce: &[u8; NONCE_BYTES],
    server_nonce: &[u8; NONCE_BYTES],
    input: &[u8; SHA256_BYTES],
) -> [u8; SHA256_BYTES] {
    let stretched = stretch_pairing_key(code_norm, client_nonce);
    let pad = hmac_sha256_parts(
        &stretched,
        &[b"ACRD-1.0-PAIR-PAD", client_nonce, server_nonce],
    );
    let mut out = [0u8; SHA256_BYTES];
    for i in 0..SHA256_BYTES {
        out[i] = input[i] ^ pad[i];
    }
    out
}

fn build_pair_init_transcript(
    host_id: &str,
    desired_island_id: Option<&str>,
    agent_listen_port: Option<u16>,
    agent_hardware_json: Option<&str>,
    client_nonce: &[u8; NONCE_BYTES],
) -> Vec<u8> {
    let mut t = Vec::with_capacity(128 + host_id.len());
    t.extend_from_slice(b"ACRD-1.0-PAIR-INIT");
    push_u32_bytes(&mut t, host_id.as_bytes());
    push_u32_bytes(&mut t, desired_island_id.unwrap_or("").as_bytes());
    t.extend_from_slice(&agent_listen_port.unwrap_or(0).to_le_bytes());
    push_u32_bytes(&mut t, agent_hardware_json.unwrap_or("").as_bytes());
    t.extend_from_slice(client_nonce);
    t
}

fn build_pair_accept_transcript(
    host_id: &str,
    island_id: &str,
    cache_dir: &str,
    hardware_json: &str,
    client_nonce: &[u8; NONCE_BYTES],
    server_nonce: &[u8; NONCE_BYTES],
    island_secret: &[u8; SHA256_BYTES],
) -> Vec<u8> {
    let mut t = Vec::with_capacity(
        160 + host_id.len() + island_id.len() + cache_dir.len() + hardware_json.len(),
    );
    t.extend_from_slice(b"ACRD-1.0-PAIR-ACCEPT");
    push_u32_bytes(&mut t, host_id.as_bytes());
    push_u32_bytes(&mut t, island_id.as_bytes());
    push_u32_bytes(&mut t, cache_dir.as_bytes());
    push_u32_bytes(&mut t, hardware_json.as_bytes());
    t.extend_from_slice(client_nonce);
    t.extend_from_slice(server_nonce);
    t.extend_from_slice(island_secret);
    t
}

/// Unauthenticated pairing initiation (`WireOp::PairInit`).
///
/// Serializes binary nonces and MACs as lowercase 64-char hex strings in JSON and binds fields
/// with a collision-free length-prefixed (`u32_len + bytes`) `b"ACRD-1.0-PAIR-INIT"` transcript.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairInitPayload {
    pub host_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub desired_island_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_listen_port: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_hardware_json: Option<String>,
    #[serde(with = "hex32")]
    pub client_nonce: [u8; NONCE_BYTES],
    #[serde(with = "hex32")]
    pub auth_mac: [u8; SHA256_BYTES],
}

impl PairInitPayload {
    pub fn build(
        code_raw: &str,
        host_id: impl Into<String>,
        desired_island_id: Option<String>,
        agent_listen_port: Option<u16>,
        agent_hardware_json: Option<String>,
        client_nonce: [u8; NONCE_BYTES],
    ) -> Self {
        let code_norm = normalize_pairing_code(code_raw);
        let stretched = stretch_pairing_key(&code_norm, &client_nonce);
        let host_id = host_id.into();
        let transcript = build_pair_init_transcript(
            &host_id,
            desired_island_id.as_deref(),
            agent_listen_port,
            agent_hardware_json.as_deref(),
            &client_nonce,
        );
        let auth_mac = hmac_sha256(&stretched, &transcript);
        Self {
            host_id,
            desired_island_id,
            agent_listen_port,
            agent_hardware_json,
            client_nonce,
            auth_mac,
        }
    }

    pub fn verify_code(&self, expected_code_raw: &str) -> bool {
        let code_norm = normalize_pairing_code(expected_code_raw);
        let stretched = stretch_pairing_key(&code_norm, &self.client_nonce);
        let transcript = build_pair_init_transcript(
            &self.host_id,
            self.desired_island_id.as_deref(),
            self.agent_listen_port,
            self.agent_hardware_json.as_deref(),
            &self.client_nonce,
        );
        let exp = hmac_sha256(&stretched, &transcript);
        ct_eq_32(&self.auth_mac, &exp)
    }

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let b = serde_json::to_vec(self).context("serialize PairInitPayload")?;
        ensure!(b.len() <= MAX_PAIR_FRAME_BYTES, "PairInitPayload too large");
        Ok(b)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            buf.len() <= MAX_PAIR_FRAME_BYTES,
            "PairInitPayload exceeds max bytes"
        );
        serde_json::from_slice(buf).context("deserialize PairInitPayload")
    }
}

/// Pairing completion response (`WireOp::PairAccept`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairAcceptPayload {
    pub host_id: String,
    pub island_id: String,
    pub cache_dir: String,
    pub hardware_json: String,
    #[serde(with = "hex32")]
    pub server_nonce: [u8; NONCE_BYTES],
    #[serde(with = "hex32")]
    pub masked_island_secret: [u8; SHA256_BYTES],
    #[serde(with = "hex32")]
    pub confirm_mac: [u8; SHA256_BYTES],
}

impl PairAcceptPayload {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        code_raw: &str,
        client_nonce: &[u8; NONCE_BYTES],
        server_nonce: [u8; NONCE_BYTES],
        host_id: impl Into<String>,
        island_id: impl Into<String>,
        cache_dir: impl Into<String>,
        hardware_json: impl Into<String>,
        island_secret: &[u8; SHA256_BYTES],
    ) -> Self {
        let code_norm = normalize_pairing_code(code_raw);
        let stretched = stretch_pairing_key(&code_norm, client_nonce);
        let host_id = host_id.into();
        let island_id = island_id.into();
        let cache_dir = cache_dir.into();
        let hardware_json = hardware_json.into();
        let masked_island_secret =
            xor_mask_secret_32(&code_norm, client_nonce, &server_nonce, island_secret);
        let transcript = build_pair_accept_transcript(
            &host_id,
            &island_id,
            &cache_dir,
            &hardware_json,
            client_nonce,
            &server_nonce,
            island_secret,
        );
        let confirm_mac = hmac_sha256(&stretched, &transcript);
        Self {
            host_id,
            island_id,
            cache_dir,
            hardware_json,
            server_nonce,
            masked_island_secret,
            confirm_mac,
        }
    }

    pub fn verify_and_unmask(
        &self,
        code_raw: &str,
        client_nonce: &[u8; NONCE_BYTES],
    ) -> anyhow::Result<[u8; SHA256_BYTES]> {
        let code_norm = normalize_pairing_code(code_raw);
        let stretched = stretch_pairing_key(&code_norm, client_nonce);
        let secret = xor_mask_secret_32(
            &code_norm,
            client_nonce,
            &self.server_nonce,
            &self.masked_island_secret,
        );
        let transcript = build_pair_accept_transcript(
            &self.host_id,
            &self.island_id,
            &self.cache_dir,
            &self.hardware_json,
            client_nonce,
            &self.server_nonce,
            &secret,
        );
        let exp = hmac_sha256(&stretched, &transcript);
        if !ct_eq_32(&self.confirm_mac, &exp) {
            bail!("pairing confirmation MAC mismatch (invalid or expired pairing code)");
        }
        Ok(secret)
    }

    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let b = serde_json::to_vec(self).context("serialize PairAcceptPayload")?;
        ensure!(
            b.len() <= MAX_PAIR_FRAME_BYTES,
            "PairAcceptPayload too large"
        );
        Ok(b)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            buf.len() <= MAX_PAIR_FRAME_BYTES,
            "PairAcceptPayload exceeds max bytes"
        );
        serde_json::from_slice(buf).context("deserialize PairAcceptPayload")
    }
}
