//! Canonical `ClusterManifest` schema, semantic validation, and deterministic `manifest_id` hashing.
//!
//! Inputs: stage layer ranges, quantization geometry, tap ownership, and hex SHA-256 digests.
//! Outputs: validated `ManifestBody` and constant-time-verified `ClusterManifest`.
//! Invariants: `manifest_id` is computed solely over canonical JSON of `ManifestBody` with
//! contiguous layer coverage, valid stage roles, and aligned quantization widths.

use accord_wire::{
    ACRD_VERSION, ActivationQuant, MAX_OWNED_TAPS, Q8_0_BLOCK, SHA256_BYTES, StageRole,
    compute_row_width, ct_eq_32, hex_encode_32, sha256,
};
use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Stage assignment entry hashed inside `ManifestBody`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestStageSpec {
    pub stage_id: u16,
    pub island_id: String,
    pub unit_id: String,
    pub role: StageRole,
    pub first_layer: u32,
    pub end_layer: u32,
    pub slice_sha256: String,
    pub owned_tap_layers: Vec<u32>,
    /// True when this stage relies on a disk/NVMe cold spill tier beyond RAM/VRAM budgets.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub disk_spill: bool,
}

/// Canonical manifest body excluding `manifest_id` itself so hashing is strictly self-consistent.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestBody {
    pub protocol_version: u16,
    pub model_id: String,
    pub arch: String,
    pub source_shard_digests: Vec<String>,
    pub auxiliary_digests: BTreeMap<String, String>,
    pub hidden_dim: u32,
    pub hc_n: u32,
    pub wire_quant: ActivationQuant,
    pub stages: Vec<ManifestStageSpec>,
}

fn is_valid_hex_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Parse a 64-character hex SHA-256 string (case-insensitive) into raw 32 bytes.
pub fn parse_hex_sha256(s: &str) -> anyhow::Result<[u8; SHA256_BYTES]> {
    ensure!(is_valid_hex_sha256(s), "invalid 64-char hex SHA-256: {s:?}");
    let mut out = [0u8; SHA256_BYTES];
    for i in 0..SHA256_BYTES {
        out[i] = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16)
            .with_context(|| format!("invalid hex byte at offset {i}"))?;
    }
    Ok(out)
}

impl ManifestBody {
    /// Validate manifest semantics (protocol version, positive geometry, quant alignment,
    /// contiguous non-overlapping layer ranges, valid stage roles, unique stage IDs, valid hex
    /// digests, and valid owned tap ownership).
    pub fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.protocol_version == ACRD_VERSION,
            "unsupported manifest protocol_version {}",
            self.protocol_version
        );
        ensure!(!self.model_id.is_empty(), "manifest model_id must not be empty");
        ensure!(!self.arch.is_empty(), "manifest arch must not be empty");
        ensure!(self.hc_n >= 1, "manifest hc_n must be >= 1, got {}", self.hc_n);
        ensure!(!self.source_shard_digests.is_empty(), "manifest must include at least one source_shard_digest");
        for d in &self.source_shard_digests {
            ensure!(is_valid_hex_sha256(d), "invalid source_shard_digest {d:?}");
        }
        for (k, d) in &self.auxiliary_digests {
            ensure!(!k.is_empty(), "empty auxiliary digest key");
            ensure!(is_valid_hex_sha256(d), "invalid auxiliary digest for {k:?}");
        }
        let row_width = compute_row_width(self.hidden_dim, self.hc_n)?;
        let _ = u32::try_from(row_width).context("manifest row_width exceeds u32::MAX")?;
        ensure!(self.wire_quant != ActivationQuant::None, "manifest wire_quant cannot be WireDType::None");
        let any_taps = self.stages.iter().any(|s| !s.owned_tap_layers.is_empty());
        if self.wire_quant == ActivationQuant::Q8_0 {
            ensure!(row_width % Q8_0_BLOCK == 0, "Q8_0 manifest requires row_width % 32 == 0, got {row_width}");
            if any_taps {
                ensure!(
                    (self.hidden_dim as usize) % Q8_0_BLOCK == 0,
                    "Q8_0 manifest with taps requires hidden_dim % 32 == 0, got {}",
                    self.hidden_dim
                );
            }
        }
        ensure!(!self.stages.is_empty(), "manifest must contain at least one stage");
        let mut seen_stage_ids = BTreeSet::new();
        let mut expected_first = 0u32;
        let last_idx = self.stages.len() - 1;
        for (idx, st) in self.stages.iter().enumerate() {
            ensure!(seen_stage_ids.insert(st.stage_id), "duplicate stage_id {}", st.stage_id);
            ensure!(!st.island_id.is_empty() && !st.unit_id.is_empty(), "empty island/unit id");
            ensure!(st.role != StageRole::Host, "stage cannot have Host role");
            if self.stages.len() > 1 {
                if idx == 0 {
                    ensure!(st.role == StageRole::Head, "first stage must have Head role");
                } else if idx == last_idx {
                    ensure!(
                        matches!(st.role, StageRole::Tail | StageRole::Stage),
                        "final stage must have Tail or Stage role"
                    );
                } else {
                    ensure!(st.role == StageRole::Stage, "middle stage must have Stage role");
                }
            }
            ensure!(
                st.first_layer < st.end_layer,
                "stage {} has empty or inverted layer range {}..{}",
                st.stage_id,
                st.first_layer,
                st.end_layer
            );
            ensure!(
                st.first_layer == expected_first,
                "non-contiguous layer range at stage {}: got {}, expected {expected_first}",
                st.stage_id,
                st.first_layer
            );
            expected_first = st.end_layer;
            ensure!(
                is_valid_hex_sha256(&st.slice_sha256),
                "invalid slice_sha256 on stage {}",
                st.stage_id
            );
            ensure!(
                st.owned_tap_layers.len() <= MAX_OWNED_TAPS,
                "stage {} exceeds MAX_OWNED_TAPS",
                st.stage_id
            );
            let mut seen_taps = BTreeSet::new();
            for &tap in &st.owned_tap_layers {
                ensure!(
                    tap >= st.first_layer && tap < st.end_layer,
                    "tap layer {tap} outside stage {} range {}..{}",
                    st.stage_id,
                    st.first_layer,
                    st.end_layer
                );
                ensure!(seen_taps.insert(tap), "duplicate tap layer {tap} on stage {}", st.stage_id);
            }
        }
        Ok(())
    }

    /// Compute canonical deterministic `manifest_id = SHA-256(canonical_json(self))`.
    pub fn compute_manifest_id(&self) -> anyhow::Result<[u8; SHA256_BYTES]> {
        self.validate()?;
        let canonical = serde_json::to_vec(self).context("failed to serialize canonical manifest")?;
        Ok(sha256(&canonical))
    }
}

/// Complete manifest binding its body to the verified `manifest_id` digest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterManifest {
    pub manifest_id: [u8; SHA256_BYTES],
    pub body: ManifestBody,
}

impl ClusterManifest {
    pub fn from_body(body: ManifestBody) -> anyhow::Result<Self> {
        let manifest_id = body.compute_manifest_id()?;
        Ok(Self { manifest_id, body })
    }

    pub fn verify_id(&self) -> anyhow::Result<()> {
        let computed = self.body.compute_manifest_id()?;
        ensure!(
            ct_eq_32(&self.manifest_id, &computed),
            "manifest_id mismatch: declared {}, computed {}",
            hex_encode_32(&self.manifest_id),
            hex_encode_32(&computed)
        );
        Ok(())
    }
}
