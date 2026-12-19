//! `ACRD v1` Host -> stage chat preparation (`WireOp::LeaderChatPrepare`) and shared sampling
//! / logprob types (`LogprobEntry`, `validate_sampling_params`) used by `StageOutputStep`.
//!
//! Input: chat messages, sampling parameters, or JSON/binary wire payloads.
//! Output: validated chat-prepare RPC structs, logprob entries, and bounded wire encodings.
//! Invariants: finite sampling parameters, bounded logprob/piece sizes, and non-empty
//! `prompt_ids` on decoded `LeaderChatPrepareRsp`.

use anyhow::{Context, ensure};
use serde::{Deserialize, Serialize};

pub const MAX_LEADER_CHAT_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_LEADER_RECENT_TOKENS: usize = 4096;
pub const MAX_LEADER_PIECE_BYTES: usize = 4096;
pub const MAX_TOP_LOGPROBS: u8 = 16;

/// Top-K log-probability candidate returned inside `StageOutputStepRsp`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogprobEntry {
    pub token_id: u32,
    pub logprob: f32,
}

impl LogprobEntry {
    pub const BYTES: usize = 8;

    pub fn encode_into(&self, out: &mut Vec<u8>) -> anyhow::Result<()> {
        ensure!(self.logprob.is_finite(), "non-finite logprob {}", self.logprob);
        out.extend_from_slice(&self.token_id.to_le_bytes());
        out.extend_from_slice(&self.logprob.to_le_bytes());
        Ok(())
    }

    pub fn decode_from(buf: &[u8], off: &mut usize) -> anyhow::Result<Self> {
        ensure!(
            buf.len().saturating_sub(*off) >= Self::BYTES,
            "truncated LogprobEntry"
        );
        let token_id = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
        let logprob = f32::from_le_bytes(buf[*off + 4..*off + 8].try_into().unwrap());
        ensure!(logprob.is_finite(), "incoming non-finite logprob {logprob}");
        *off += Self::BYTES;
        Ok(Self { token_id, logprob })
    }
}

/// Single chat message passed to `Head` for model-native template rendering.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaderChatMessage {
    pub role: String,
    pub content: String,
}

/// Request payload for `WireOp::LeaderChatPrepare` (UTF-8 JSON).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaderChatPrepareReq {
    #[serde(default)]
    pub messages: Vec<LeaderChatMessage>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
}

impl LeaderChatPrepareReq {
    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        let bytes = serde_json::to_vec(self).context("serialize LeaderChatPrepareReq")?;
        ensure!(
            bytes.len() <= MAX_LEADER_CHAT_BYTES,
            "LeaderChatPrepareReq size {} exceeds limit {}",
            bytes.len(),
            MAX_LEADER_CHAT_BYTES
        );
        Ok(bytes)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            buf.len() <= MAX_LEADER_CHAT_BYTES,
            "LeaderChatPrepareReq exceeds max bytes"
        );
        serde_json::from_slice(buf).context("deserialize LeaderChatPrepareReq")
    }
}

/// Response payload for `WireOp::LeaderChatPrepare` (UTF-8 JSON).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaderChatPrepareRsp {
    #[serde(default)]
    pub prompt_ids: Vec<u32>,
    #[serde(default)]
    pub generation_suffix_ids: Vec<u32>,
    #[serde(default)]
    pub eos_ids: Vec<u32>,
    #[serde(default)]
    pub vocab_size: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_reasoning_close_tag: Option<String>,
}

impl LeaderChatPrepareRsp {
    pub fn encode(&self) -> anyhow::Result<Vec<u8>> {
        ensure!(
            !self.prompt_ids.is_empty(),
            "LeaderChatPrepareRsp prompt_ids must not be empty"
        );
        let bytes = serde_json::to_vec(self).context("serialize LeaderChatPrepareRsp")?;
        ensure!(
            bytes.len() <= MAX_LEADER_CHAT_BYTES,
            "LeaderChatPrepareRsp size {} exceeds limit {}",
            bytes.len(),
            MAX_LEADER_CHAT_BYTES
        );
        Ok(bytes)
    }

    pub fn decode(buf: &[u8]) -> anyhow::Result<Self> {
        ensure!(
            buf.len() <= MAX_LEADER_CHAT_BYTES,
            "LeaderChatPrepareRsp exceeds max bytes"
        );
        let parsed: Self = serde_json::from_slice(buf).context("deserialize LeaderChatPrepareRsp")?;
        ensure!(
            !parsed.prompt_ids.is_empty(),
            "decoded empty LeaderChatPrepareRsp prompt_ids"
        );
        Ok(parsed)
    }
}

pub(crate) fn validate_sampling_params(
    temperature: f32,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    top_logprobs: u8,
    recent_len: usize,
) -> anyhow::Result<()> {
    ensure!(
        temperature.is_finite() && temperature >= 0.0,
        "invalid temperature {temperature}"
    );
    ensure!(
        top_p.is_finite() && top_p > 0.0 && top_p <= 1.0,
        "invalid top_p {top_p}"
    );
    ensure!(
        min_p.is_finite() && min_p >= 0.0 && min_p <= 1.0,
        "invalid min_p {min_p}"
    );
    ensure!(
        repeat_penalty.is_finite() && repeat_penalty > 0.0,
        "invalid repeat_penalty {repeat_penalty} (must be > 0.0)"
    );
    ensure!(
        top_logprobs <= MAX_TOP_LOGPROBS,
        "top_logprobs {top_logprobs} exceeds limit {MAX_TOP_LOGPROBS}"
    );
    ensure!(
        recent_len <= MAX_LEADER_RECENT_TOKENS,
        "recent_tokens len {recent_len} exceeds {MAX_LEADER_RECENT_TOKENS}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leader_chat_prepare_and_logprob_entry_roundtrip() {
        let prep = LeaderChatPrepareReq {
            messages: vec![LeaderChatMessage {
                role: "user".into(),
                content: "こんにちは".into(),
            }],
            enable_thinking: Some(false),
        };
        assert_eq!(LeaderChatPrepareReq::decode(&prep.encode().unwrap()).unwrap(), prep);

        let rsp = LeaderChatPrepareRsp {
            prompt_ids: vec![1, 2, 3, 4],
            generation_suffix_ids: vec![3, 4],
            eos_ids: vec![2],
            vocab_size: 151936,
            open_reasoning_close_tag: None,
        };
        let encoded_none = rsp.encode().unwrap();
        assert!(
            !std::str::from_utf8(&encoded_none)
                .unwrap()
                .contains("open_reasoning_close_tag"),
            "None open_reasoning_close_tag must be omitted on wire"
        );
        assert_eq!(LeaderChatPrepareRsp::decode(&encoded_none).unwrap(), rsp);

        let rsp_open = LeaderChatPrepareRsp {
            open_reasoning_close_tag: Some("</think>".into()),
            ..rsp.clone()
        };
        assert_eq!(
            LeaderChatPrepareRsp::decode(&rsp_open.encode().unwrap()).unwrap(),
            rsp_open
        );

        let legacy_json = br#"{"prompt_ids":[1,2],"generation_suffix_ids":[],"eos_ids":[2],"vocab_size":100}"#;
        let decoded_legacy = LeaderChatPrepareRsp::decode(legacy_json).unwrap();
        assert_eq!(decoded_legacy.open_reasoning_close_tag, None);

        let lp = LogprobEntry {
            token_id: 777,
            logprob: -0.125,
        };
        let mut lp_buf = Vec::new();
        lp.encode_into(&mut lp_buf).unwrap();
        let mut off = 0usize;
        assert_eq!(LogprobEntry::decode_from(&lp_buf, &mut off).unwrap(), lp);
        assert_eq!(off, LogprobEntry::BYTES);

        let bad_lp = LogprobEntry {
            token_id: 777,
            logprob: f32::NAN,
        };
        let mut bad_buf = Vec::new();
        assert!(bad_lp.encode_into(&mut bad_buf).is_err());
    }

    #[test]
    fn validate_sampling_params_rejects_zero_negative_and_non_finite_repeat_penalty() {
        for bad in [0.0f32, -0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                validate_sampling_params(0.7, 0.9, 0.05, bad, 0, 0).is_err(),
                "expected repeat_penalty={bad} to be rejected"
            );
        }
        for good in [0.5f32, 1.0, 1.15] {
            validate_sampling_params(0.7, 0.9, 0.05, good, 0, 0).unwrap();
        }
    }
}
