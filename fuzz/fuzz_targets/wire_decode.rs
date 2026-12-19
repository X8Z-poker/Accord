//! `cargo-fuzz` target for `accord-wire` binary protocol decoders.
//!
//! - **Inputs**: Arbitrary byte slices supplied by libFuzzer (first 6 bytes steer flags,
//!   hidden dimension, window bound, and codec parameters; remaining bytes form the payload).
//! - **Outputs**: Exercises frame, handshake, agent RPC, activation, `StageOutputStep`,
//!   leader chat prepare, Expert Fabric (`op = 24..=27`), tap/aux, control, and row-codec
//!   decoders with no panics or OOMs.
//! - **Invariants**: Malformed wire payloads return `Err` cleanly; successful `decode_rows`
//!   calls never yield non-finite floats.

#![no_main]

use accord_wire::{
    ACRD_REQ_MAGIC, ACRD_RSP_MAGIC, ActivationRsp, AgentControlReq, AgentControlRsp, AuthInit,
    AuthReply, AuxBlock, ErrorRspPayload, ExpertAssignReq, ExpertAssignRsp, ExpertEvalReqRef,
    ExpertEvalRspRef, ExpertHelloReq, ExpertHelloRsp, ExpertLoadReqRef, ExpertLoadRsp,
    FinalizeTurnReq, FinalizeTurnRsp, ForwardWindowReq, FrameHeader, HEADER_BYTES,
    LeaderChatPrepareReq, LeaderChatPrepareRsp, MAX_OWNED_TAPS, OpHeader, PairAcceptPayload,
    PairInitPayload, PrefillChunkReq, ReadyAck, ResetSessionReq, ResetSessionRsp, RestoreStateReq,
    RestoreStateRsp, SaveStateReq, SaveStateRsp, ShutdownReq, ShutdownRsp, StageOutputStepReq,
    StageOutputStepRsp, TapBlock, TapDescriptor, WireDType, decode_aux_blocks, decode_rows,
    decode_slice_chunk, decode_tap_blocks, recv_unauth_pair_frame, verify_zero_pad_64,
};
use libfuzzer_sys::fuzz_target;
use std::io::Cursor;

fuzz_target!(|data: &[u8]| {
    if data.len() >= HEADER_BYTES {
        let mut raw = [0u8; HEADER_BYTES];
        raw.copy_from_slice(&data[..HEADER_BYTES]);
        let _ = FrameHeader::decode(&raw, ACRD_REQ_MAGIC);
        let _ = FrameHeader::decode(&raw, ACRD_RSP_MAGIC);
    }

    let mut req_cur = Cursor::new(data);
    let _ = recv_unauth_pair_frame(&mut req_cur, true);
    let mut rsp_cur = Cursor::new(data);
    let _ = recv_unauth_pair_frame(&mut rsp_cur, false);

    let (flags, hdim, max_window, q_idx, payload) = if data.len() >= 6 {
        let flags = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let hdim_pool = [0u32, 1, 32, 64, 128, 4096, u32::MAX];
        let win_pool = [0u32, 1, 4, 16, 64, u32::MAX];
        let hdim = hdim_pool[(data[4] as usize) % hdim_pool.len()];
        let max_window = win_pool[(data[5] as usize) % win_pool.len()];
        (flags, hdim, max_window, data[4] as usize, &data[6..])
    } else {
        (0u32, 32u32, 16u32, 0usize, data)
    };

    // Handshake, agent RPC, header, and ReadyAck.
    let _ = AuthInit::decode(payload);
    let _ = AuthReply::decode(payload);
    let _ = PairInitPayload::decode(payload);
    let _ = PairAcceptPayload::decode(payload);
    let _ = AgentControlReq::decode(payload);
    let _ = AgentControlRsp::decode(payload);
    let _ = decode_slice_chunk(payload);
    let _ = OpHeader::decode(payload);
    let _ = ReadyAck::decode(payload);

    // Control operations.
    let _ = ResetSessionReq::decode(payload);
    let _ = ResetSessionRsp::decode(payload);
    let _ = SaveStateReq::decode(payload);
    let _ = SaveStateRsp::decode(payload);
    let _ = RestoreStateReq::decode(payload);
    let _ = RestoreStateRsp::decode(payload);
    let _ = FinalizeTurnReq::decode(payload);
    let _ = FinalizeTurnRsp::decode(payload);
    let _ = ShutdownReq::decode(payload);
    let _ = ShutdownRsp::decode(payload);
    let _ = ErrorRspPayload::decode(payload);

    // Activation and StageOutputStep operations.
    let _ = PrefillChunkReq::decode(payload, flags, hdim);
    let _ = ForwardWindowReq::decode(payload, flags, hdim);
    let _ = ActivationRsp::decode(payload, flags, hdim);
    let _ = StageOutputStepReq::decode(payload, flags, hdim);
    let _ = StageOutputStepRsp::decode(payload, flags, max_window);

    // Tap and Aux sidebands.
    let _ = TapDescriptor::decode(payload);
    let mut off = 0usize;
    let _ = TapBlock::decode_from(payload, &mut off);
    off = 0;
    let _ = decode_tap_blocks(payload, &mut off, MAX_OWNED_TAPS);
    off = 0;
    let _ = AuxBlock::decode_from(payload, &mut off);
    off = 0;
    let _ = decode_aux_blocks(payload, &mut off);
    off = if payload.is_empty() {
        0
    } else {
        (flags as usize) % (payload.len() + 1)
    };
    let _ = verify_zero_pad_64(payload, &mut off);

    // Leader chat prepare operations.
    let _ = LeaderChatPrepareReq::decode(payload);
    let _ = LeaderChatPrepareRsp::decode(payload);

    let quant_pool = [
        WireDType::None,
        WireDType::F32,
        WireDType::Bf16,
        WireDType::F16,
        WireDType::Q8_0,
    ];
    let quant = quant_pool[q_idx % quant_pool.len()];

    // Expert Fabric operations (op = 24..=27).
    let eval_flags = if (flags & 0x80) == 0 {
        quant.flag_bits()
    } else {
        flags
    };
    let _ = ExpertHelloReq::decode(payload);
    let _ = ExpertHelloRsp::decode(payload);
    let _ = ExpertAssignReq::decode(payload);
    let _ = ExpertAssignRsp::decode(payload);
    let _ = ExpertAssignRsp::decode_for_request(
        payload,
        (flags & 1) != 0,
        ((flags >> 1) as usize) % 64,
    );
    let _ = ExpertLoadReqRef::decode(payload);
    let _ = ExpertLoadRsp::decode(payload);
    let _ = ExpertEvalReqRef::decode(payload, eval_flags);
    let _ = ExpertEvalRspRef::decode(payload, eval_flags);

    // Row activation codec.
    let n_rows = (flags as usize) % 4;
    let row_width = match (flags >> 8) % 3 {
        0 => 0,
        1 => 32,
        _ => 64,
    };
    let mut dst = vec![0.0f32; n_rows * row_width];
    if decode_rows(quant, payload, n_rows, row_width, &mut dst).is_ok() {
        assert!(dst.iter().all(|v| v.is_finite()));
    }
});
