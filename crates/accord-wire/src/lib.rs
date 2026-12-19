//! Canonical `ACRD v1` virtual tensor bus protocol: single-pass mutual HMAC-SHA256 handshake
//! (`SecurityProfile::TrustedBus = 0`, with `1..=255` and `FLAG_RESERVED_SECURE` reserved for
//! future opt-in Secure Mode), 24-byte authenticated framing with pre-allocation bounds checks,
//! 64-byte-aligned activation codecs (`None`, `F32`, `BF16`, `F16`, `Q8_0`), universal 32-byte
//! `OpHeader`, `TapBlock` / `AuxBlock` sidebands, 1-shot `StageOutputStep` (`op = 23`) completion,
//! unified Expert Fabric (`op = 24..=27`), low-latency `tcp_tune` helpers, and optional managed
//! Island Agent pairing/control RPCs (`agent-rpc` feature, op `32..=35`).

#[cfg(feature = "agent-rpc")]
pub mod agent_ops;
pub mod aux_tap;
pub mod bounds;
pub mod codec;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod codec_aarch64;
mod codec_simd;
#[cfg(target_arch = "x86_64")]
mod codec_x86;
pub mod control;
pub mod crypto;
pub(crate) mod cursor;
pub mod expert;
pub mod frame;
pub mod handshake;
pub mod header;
pub mod leader_ops;
pub mod protocol;
pub mod stage_output_step;
pub mod tcp_tune;

#[cfg(feature = "agent-rpc")]
pub use agent_ops::{
    AGENT_LOG_RING_MAX_BYTES, AGENT_LOG_RING_MAX_LINES, AGENT_LOG_RSP_MAX_BYTES, AgentControlReq,
    AgentControlRsp, AgentLogLine, AgentLogRing, AgentLogRole, AgentLogsReq, AgentLogsRsp,
    AgentTelemetryReq, AgentTelemetryRsp, CpuClusterFreq, MAX_AGENT_LOG_LINE_BYTES,
    MAX_AGENT_LOG_TAIL_LINES, PAIR_KDF_ITERS, PairAcceptPayload, PairInitPayload, PerfSummary,
    ResourceBox, SliceChunkPayload, TelemetrySample, decode_slice_chunk, derive_edge_secret,
    encode_slice_chunk, normalize_pairing_code, stretch_pairing_key, xor_mask_secret_32,
};
pub use aux_tap::{
    ALLOWED_AUX_FLAGS, AUX_BLOCK_HEADER_BYTES, AUX_FLAG_OPTIONAL, AUX_KIND_REMOTE_TAP_TAG,
    AuxBlock, AuxBlockRef, AuxKind, MAX_AUX_BLOCKS, MAX_AUX_SECTION_BYTES, MAX_AUX_TOTAL_BYTES,
    MAX_OWNED_TAPS, TAP_DESC_BYTES, TapBlock, TapBlockRef, TapDescriptor, aux_blocks_encoded_bytes,
    decode_aux_blocks, decode_aux_blocks_ref, decode_tap_blocks, decode_tap_blocks_ref,
    encode_aux_blocks, encode_tap_block_f32_append, encode_tap_blocks, tap_blocks_encoded_bytes,
};
pub use bounds::{MAX_AUTH_FRAME_PAYLOAD_BYTES, MAX_FRAME_PAYLOAD_BYTES};
#[cfg(feature = "agent-rpc")]
pub use bounds::{
    MAX_AGENT_RPC_BYTES, MAX_PAIR_FRAME_BYTES, MAX_SLICE_CHUNK_BYTES, SLICE_CHUNK_HEADER_BYTES,
};
pub use codec::{
    ALLOWED_WIRE_FLAGS, ActivationQuant, DTYPE_FLAG_MASK, FLAG_HAS_AUX, FLAG_HAS_ROLLBACK,
    FLAG_HAS_TOKEN_IDS, FLAG_RESERVED_SECURE, FP16_MAX_FINITE, Q8_0_BLOCK, Q8_0_BLOCK_BYTES,
    WireDType, align_up_64, compute_row_width, decode_rows, encode_rows, encode_rows_append,
    pad_payload_to_64, pad_to_64, verify_zero_pad_64,
};
pub use control::{
    ErrorRspPayload, FinalizeTurnReq, FinalizeTurnReqRef, FinalizeTurnRsp, MAX_ERROR_MSG_BYTES,
    RESET_ALL_SLOTS, ResetSessionReq, ResetSessionRsp, RestoreStateReq, RestoreStateRsp,
    SaveStateReq, SaveStateRsp, ShutdownReq, ShutdownRsp, WireErrorCode,
    encode_finalize_turn_rsp_f32_append, encode_finalize_turn_rsp_from_slices_into,
};
pub use crypto::{
    HMAC_BLOCK_BYTES, HmacSha256Key, NONCE_BYTES, SHA256_BYTES, Sha256, ct_eq_32,
    generate_nonce_32, hex_decode_32, hex_encode_32, hmac_sha256, hmac_sha256_parts, sha256,
    zeroize_bytes,
};
pub use expert::{
    ASSIGN_FLAG_HAS_MODEL_HASH, ASSIGN_FLAG_KEEP_EXISTING, ASSIGN_FLAG_RESET, EXPERT_ACT_GEGLU,
    EXPERT_ACT_MASK, EXPERT_ACT_RELU2, EXPERT_ACT_SILU_NO_GATE, EXPERT_ACT_SWIGLU,
    EXPERT_ASSIGN_ALLOWED_FLAGS, EXPERT_CLAMP_F16_MASK, EXPERT_CLAMP_F16_SHIFT,
    EXPERT_LOAD_FLAG_FINAL, EXPERT_PROTOCOL_VERSION, EXPERT_RESERVED_FLAGS_MASK,
    ExpertAssignKeepExisting, ExpertAssignReq, ExpertAssignRsp, ExpertEvalPair, ExpertEvalReq,
    ExpertEvalReqHeader, ExpertEvalReqRef, ExpertEvalRsp, ExpertEvalRspRef, ExpertHelloReq,
    ExpertHelloRsp, ExpertIdPair, ExpertLayerSpec, ExpertLoadItem, ExpertLoadItemRef,
    ExpertLoadReq, ExpertLoadReqRef, ExpertLoadRsp, MAX_EXPERT_ASSIGNMENTS_PER_FRAME,
    MAX_EXPERT_EVAL_ACTIVE_TOKENS, MAX_EXPERT_EVAL_PAIRS, MAX_EXPERT_HELLO_FORMATS,
    MAX_EXPERT_LAYERS, MAX_EXPERT_LOAD_FRAME_BYTES, MAX_EXPERT_LOAD_ITEMS_PER_FRAME,
    MAX_EXPERT_N_EMBD, decode_expert_eval_req_into, encode_expert_eval_req_f32_append,
    encode_expert_eval_req_into, encode_expert_eval_rsp_f32_append, encode_expert_eval_rsp_into,
    encode_expert_load_req_refs, expert_assign_bitmap_bytes, validate_expert_assign_bitmap,
};
pub use frame::{
    ACRD_REQ_MAGIC, ACRD_RSP_MAGIC, ACRD_VERSION, AuthenticatedChannel, FrameBounds, FrameHeader,
    HEADER_BYTES, MAC_BYTES, WireOp, authorize_request_role,
};
#[cfg(feature = "agent-rpc")]
pub use frame::{recv_unauth_pair_frame, send_unauth_pair_frame};
pub use handshake::{
    AUTH_PROTOCOL_VERSION, AuthInit, AuthReply, EdgeKind, FrameMacState, MAX_PEER_ID_BYTES,
    PeerCredentialPolicy, ReplayGuard, SecurityProfile, SessionKeys, StageRole,
    build_handshake_transcript, compute_auth_init_tag, compute_auth_reply_tag, derive_session_keys,
};
pub use leader_ops::{
    LeaderChatMessage, LeaderChatPrepareReq, LeaderChatPrepareRsp, LogprobEntry,
    MAX_LEADER_CHAT_BYTES, MAX_LEADER_PIECE_BYTES, MAX_LEADER_RECENT_TOKENS, MAX_TOP_LOGPROBS,
};
pub use protocol::{
    ALLOWED_OP_FLAGS, ActivationRsp, ActivationRspRef, CAP_EXPERT_FABRIC, CAP_EXPERT_SWIGLU_CLAMP,
    CAP_IN_PLACE_HEAD_EMBED, CAP_MULTI_SLOT, CAP_NATIVE_DRAFT, CAP_NO_HIDDEN_OUT, CAP_OUTPUT_HEAD,
    CAP_STAGE_OUTPUT_STEP, CAP_TOKENIZER, CAP_VIRTUAL_SLICE, ForwardWindowReq, ForwardWindowReqRef,
    NO_PENDING_TOKEN, OP_FLAG_CLEAR_SNAPS, OP_FLAG_FLUSHED, OP_FLAG_NO_HIDDEN_OUT, OP_FLAG_PARK,
    OP_FLAG_PREFILL_FINAL, OP_FLAG_TAIL_REDUCE, OP_HEADER_BYTES, OpHeader, PrefillChunkReq,
    PrefillChunkReqRef, ReadyAck, encode_activation_rsp_f32_append,
    encode_activation_rsp_from_slices_into, encode_forward_window_req_from_slices_into,
    encode_prefill_chunk_req_from_slices_into,
};
pub use stage_output_step::{
    LeaderDraftTokenOut, LeaderDraftTokenOutRef, StageOutputStepReq, StageOutputStepReqRef,
    StageOutputStepRsp, encode_stage_output_step_req_from_slices_into,
    encode_stage_output_step_rsp_from_slices_into,
};
pub use tcp_tune::{
    DelayedAckTuning, rearm_linux_quickack, tune_low_latency_only, tune_tcp_stream,
};
