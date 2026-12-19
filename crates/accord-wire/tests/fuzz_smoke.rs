//! Deterministic zero-dependency fuzz/mutation smoke suite for `accord-wire`.
//!
//! Exercises every canonical `ACRD v1` frame, handshake, activation, `StageOutputStep`,
//! tap/aux, control, agent, and leader/draft decoder against thousands of adversarial,
//! truncated, oversized, and seed-mutated payloads to guarantee zero panics, zero OOM
//! allocations, and strict `Err` rejection on malformed wire inputs (`< 1s` wall time).

#[cfg(feature = "agent-rpc")]
use accord_wire::{
    AgentControlReq, AgentControlRsp, PairAcceptPayload, PairInitPayload, decode_slice_chunk,
    recv_unauth_pair_frame,
};
use accord_wire::{
    ACRD_REQ_MAGIC, ACRD_RSP_MAGIC, ACRD_VERSION, ASSIGN_FLAG_HAS_MODEL_HASH,
    ASSIGN_FLAG_KEEP_EXISTING, ASSIGN_FLAG_RESET, ActivationRsp, ActivationRspRef, AuthInit,
    AuthReply, AuxBlock, AuxBlockRef, AuxKind, CAP_EXPERT_FABRIC, EdgeKind, ErrorRspPayload,
    ExpertAssignKeepExisting, ExpertAssignReq, ExpertAssignRsp, ExpertEvalPair, ExpertEvalReq,
    ExpertEvalReqRef, ExpertEvalRsp, ExpertEvalRspRef, ExpertHelloReq, ExpertHelloRsp,
    ExpertIdPair, ExpertLayerSpec, ExpertLoadItem, ExpertLoadReq, ExpertLoadReqRef, ExpertLoadRsp,
    EXPERT_LOAD_FLAG_FINAL, FLAG_HAS_AUX, FLAG_HAS_ROLLBACK, FLAG_HAS_TOKEN_IDS,
    FLAG_RESERVED_SECURE, FinalizeTurnReq, FinalizeTurnReqRef, FinalizeTurnRsp, ForwardWindowReq,
    ForwardWindowReqRef, FrameBounds, FrameHeader, HEADER_BYTES, LeaderChatMessage,
    LeaderChatPrepareReq, LeaderChatPrepareRsp, LeaderDraftTokenOut, LogprobEntry, MAX_AUX_BLOCKS,
    MAX_OWNED_TAPS, OP_HEADER_BYTES, OpHeader, PrefillChunkReq, PrefillChunkReqRef, ReadyAck,
    ResetSessionReq, ResetSessionRsp, RestoreStateReq, RestoreStateRsp, SaveStateReq,
    SaveStateRsp, SecurityProfile, ShutdownReq, ShutdownRsp, StageOutputStepReq,
    StageOutputStepReqRef, StageOutputStepRsp, StageRole, TapBlock, TapBlockRef, TapDescriptor,
    WireDType, WireOp, decode_aux_blocks, decode_aux_blocks_ref, decode_rows, decode_tap_blocks,
    decode_tap_blocks_ref, encode_rows, verify_zero_pad_64,
};
#[cfg(feature = "agent-rpc")]
use std::io::Cursor;

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper <= 1 {
            0
        } else {
            (self.next_u64() as usize) % upper
        }
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&v[..chunk.len()]);
        }
    }

    fn random_buf(&mut self, max_len: usize) -> Vec<u8> {
        let len = self.gen_range(max_len + 1);
        let mut out = vec![0u8; len];
        self.fill_bytes(&mut out);
        out
    }

    fn mutate_seed(&mut self, seed: &[u8]) -> Vec<u8> {
        let mut out = seed.to_vec();
        match self.gen_range(6) {
            0 if !out.is_empty() => {
                // Truncate at random offset.
                let new_len = self.gen_range(out.len());
                out.truncate(new_len);
            }
            1 if !out.is_empty() => {
                // Flip 1..=4 random bytes.
                let flips = 1 + self.gen_range(4);
                for _ in 0..flips {
                    let idx = self.gen_range(out.len());
                    out[idx] ^= (self.next_u64() as u8).max(1);
                }
            }
            2 if out.len() >= 4 => {
                // Inject a `u32::MAX` OOM/overflow length bomb at a random 4-byte slot.
                let idx = self.gen_range(out.len() - 3);
                out[idx..idx + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            }
            3 if out.len() >= 8 => {
                // Inject a `u64::MAX` bomb.
                let idx = self.gen_range(out.len() - 7);
                out[idx..idx + 8].copy_from_slice(&u64::MAX.to_le_bytes());
            }
            4 => {
                // Append trailing garbage bytes.
                let extra = 1 + self.gen_range(32);
                let base = out.len();
                out.resize(base + extra, 0);
                self.fill_bytes(&mut out[base..]);
            }
            _ if !out.is_empty() => {
                // Zero a random slice.
                let start = self.gen_range(out.len());
                let span = 1 + self.gen_range((out.len() - start).min(16));
                out[start..start + span].fill(0);
            }
            _ => {}
        }
        out
    }
}

#[test]
fn fuzz_smoke_frame_header_and_unauth_pair_bounds() {
    let mut rng = SplitMix64::new(0xAC4D_0001_5EED_0001);
    let hs_bounds = FrameBounds::handshake_only();

    // Explicit adversarial handshake headers: oversized payload claim and reserved secure bit.
    let oom_auth_hdr = FrameHeader {
        magic: ACRD_REQ_MAGIC,
        version: ACRD_VERSION,
        op: WireOp::AuthInit,
        flags: 0,
        payload_len: u32::MAX,
        frame_seq: 0,
    }
    .encode();
    let decoded_auth = FrameHeader::decode(&oom_auth_hdr, ACRD_REQ_MAGIC).unwrap();
    assert_eq!(decoded_auth.payload_len, u32::MAX);
    assert!(
        hs_bounds
            .validate_header(&decoded_auth, true, false, None)
            .is_err(),
        "oversized AuthInit claim must fail pre-allocation bounds"
    );

    let sec_auth_hdr = FrameHeader {
        magic: ACRD_REQ_MAGIC,
        version: ACRD_VERSION,
        op: WireOp::AuthInit,
        flags: FLAG_RESERVED_SECURE,
        payload_len: 0,
        frame_seq: 0,
    };
    assert!(
        hs_bounds
            .validate_header(&sec_auth_hdr, true, false, None)
            .is_err()
    );

    // Pure ACRD core (`--no-default-features`) must reject Accord agent-rpc opcodes 32..=35.
    #[cfg(not(feature = "agent-rpc"))]
    for op_id in 32u16..=35 {
        assert!(WireOp::from_u16(op_id).is_err());
    }

    #[cfg(feature = "agent-rpc")]
    {
        // Explicit adversarial pairing headers: oversized payload claims and reserved secure bit.
        let oom_hdr = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::PairInit,
            flags: 0,
            payload_len: u32::MAX,
            frame_seq: 0,
        }
        .encode();
        let decoded_hdr = FrameHeader::decode(&oom_hdr, ACRD_REQ_MAGIC).unwrap();
        assert_eq!(decoded_hdr.payload_len, u32::MAX);

        // Pre-allocation OOM check: `recv_unauth_pair_frame` MUST reject `u32::MAX` before allocating.
        let mut wire = Vec::from(oom_hdr);
        wire.extend_from_slice(&[0u8; 32]);
        let mut cur = Cursor::new(wire);
        assert!(
            recv_unauth_pair_frame(&mut cur, true).is_err(),
            "oversized pair frame claim must fail pre-allocation"
        );

        // Reserved secure flag must be rejected on the wire by `recv_unauth_pair_frame`.
        let sec_hdr = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::PairInit,
            flags: FLAG_RESERVED_SECURE,
            payload_len: 0,
            frame_seq: 0,
        }
        .encode();
        let mut sec_wire = Vec::from(sec_hdr);
        sec_wire.extend_from_slice(&[0u8; 32]);
        let mut sec_cur = Cursor::new(sec_wire);
        assert!(recv_unauth_pair_frame(&mut sec_cur, true).is_err());
    }

    for i in 0..3_000 {
        let mut raw = [0u8; HEADER_BYTES];
        rng.fill_bytes(&mut raw);
        let expect_req = i % 2 == 0;
        let expected_magic = if expect_req {
            ACRD_REQ_MAGIC
        } else {
            ACRD_RSP_MAGIC
        };
        if i % 3 == 0 {
            raw[0..4].copy_from_slice(&expected_magic);
            raw[4..6].copy_from_slice(&ACRD_VERSION.to_le_bytes());
        }
        if let Ok(hdr) = FrameHeader::decode(&raw, expected_magic) {
            let _ = hs_bounds.validate_header(&hdr, expect_req, false, None);
        }

        #[cfg(feature = "agent-rpc")]
        {
            let stream_buf = rng.random_buf(HEADER_BYTES + 48);
            let mut cursor = Cursor::new(stream_buf);
            let _ = recv_unauth_pair_frame(&mut cursor, expect_req);
        }
    }
}

#[test]
fn fuzz_smoke_handshake_agent_and_control_decoders() {
    let mut rng = SplitMix64::new(0xAC4D_0002_5EED_0002);

    let seed_auth_init = AuthInit::build(
        EdgeKind::HostToWorker,
        StageRole::Host,
        StageRole::Stage,
        SecurityProfile::TrustedBus,
        "host_0",
        "stage_1",
        [0x11; 32],
    )
    .unwrap()
    .encode()
    .unwrap();
    let seed_auth_reply = AuthReply {
        protocol_ver: 1,
        edge_kind: EdgeKind::HostToWorker,
        initiator_role: StageRole::Host,
        responder_role: StageRole::Stage,
        security_profile: SecurityProfile::TrustedBus,
        initiator_id: "host_0".into(),
        responder_id: "stage_1".into(),
        nonce_i: [0x11; 32],
        nonce_r: [0x33; 32],
    }
    .encode()
    .unwrap();
    let seed_op_hdr = OpHeader::control(1, 0, 1, 7, 16).encode().unwrap();
    let seed_ready = ReadyAck {
        manifest_id: [0xAA; 32],
        slice_sha256: [0xBB; 32],
        plan_epoch: 1,
        stage_id: 0,
        role: StageRole::Head,
        first_layer: 0,
        end_layer: 4,
        hidden_dim: 32,
        hc_n: 1,
        max_chunk: 64,
        max_window: 8,
        max_slots: 1,
        capabilities: 0,
        owned_tap_layers: vec![1, 3],
    }
    .encode()
    .unwrap();
    #[cfg(feature = "agent-rpc")]
    let seed_agent_req = AgentControlReq::Probe.encode().unwrap();
    #[cfg(feature = "agent-rpc")]
    let seed_agent_rsp = AgentControlRsp::UploadAck.encode().unwrap();

    #[cfg(feature = "agent-rpc")]
    let seeds: Vec<&[u8]> = vec![
        &seed_auth_init,
        &seed_auth_reply,
        &seed_op_hdr,
        &seed_ready,
        &seed_agent_req,
        &seed_agent_rsp,
    ];
    #[cfg(not(feature = "agent-rpc"))]
    let seeds: Vec<&[u8]> = vec![&seed_auth_init, &seed_auth_reply, &seed_op_hdr, &seed_ready];

    for i in 0..2_500 {
        let buf = if i % 2 == 0 {
            rng.random_buf(192)
        } else {
            rng.mutate_seed(seeds[i % seeds.len()])
        };
        let _ = AuthInit::decode(&buf);
        let _ = AuthReply::decode(&buf);
        #[cfg(feature = "agent-rpc")]
        {
            let _ = PairInitPayload::decode(&buf);
            let _ = PairAcceptPayload::decode(&buf);
            let _ = AgentControlReq::decode(&buf);
            let _ = AgentControlRsp::decode(&buf);
            let _ = decode_slice_chunk(&buf);
        }
        let _ = OpHeader::decode(&buf);
        let _ = ReadyAck::decode(&buf);
        let _ = ResetSessionReq::decode(&buf);
        let _ = ResetSessionRsp::decode(&buf);
        let _ = SaveStateReq::decode(&buf);
        let _ = SaveStateRsp::decode(&buf);
        let _ = RestoreStateReq::decode(&buf);
        let _ = RestoreStateRsp::decode(&buf);
        let _ = FinalizeTurnReq::decode(&buf);
        let _ = FinalizeTurnReqRef::decode(&buf);
        let _ = FinalizeTurnRsp::decode(&buf);
        let _ = ShutdownReq::decode(&buf);
        let _ = ShutdownRsp::decode(&buf);
        let _ = ErrorRspPayload::decode(&buf);
    }
}

#[test]
fn fuzz_smoke_activation_tap_aux_leader_and_codec_decoders() {
    let mut rng = SplitMix64::new(0xAC4D_0003_5EED_0003);

    let sample_tap = TapBlock::from_f32(
        TapDescriptor {
            layer_id: 2,
            tap_order: 0,
            dtype: WireDType::Q8_0,
            owner_stage_id: 1,
            tap_width: 32,
            n_rows: 1,
        },
        &[0.25f32; 32],
    )
    .unwrap();
    let sample_aux = AuxBlock {
        kind: AuxKind::PositionNd,
        dtype: WireDType::None,
        aux_flags: 0,
        target_layer: u32::MAX,
        dim0: 3,
        dim1: 2,
        data: vec![0u8; 24],
    };
    let seed_chat = LeaderChatPrepareReq {
        messages: vec![LeaderChatMessage {
            role: "user".into(),
            content: "hi".into(),
        }],
        enable_thinking: Some(false),
    }
    .encode()
    .unwrap();
    let mut seed_tap = Vec::new();
    sample_tap.encode_into(&mut seed_tap).unwrap();
    let mut seed_aux = Vec::new();
    sample_aux.encode_into(&mut seed_aux).unwrap();

    // Explicit OOM / huge-dimension rejection checks before allocation.
    let huge_count = u32::MAX.to_le_bytes();
    let mut off = 0usize;
    assert!(decode_tap_blocks(&huge_count, &mut off, MAX_OWNED_TAPS).is_err());
    off = 0;
    assert!(decode_aux_blocks(&huge_count, &mut off).is_err());
    assert!(MAX_AUX_BLOCKS > 0);

    let flag_pool = [
        0u32,
        FLAG_HAS_AUX,
        FLAG_HAS_ROLLBACK,
        FLAG_HAS_TOKEN_IDS,
        FLAG_HAS_AUX | FLAG_HAS_ROLLBACK | FLAG_HAS_TOKEN_IDS,
        FLAG_RESERVED_SECURE,
        u32::MAX,
    ];
    let dim_pool = [0u32, 1, 32, 64, 4096, u32::MAX];
    let quant_pool = [
        WireDType::None,
        WireDType::F32,
        WireDType::Bf16,
        WireDType::F16,
        WireDType::Q8_0,
    ];

    for i in 0..2_500 {
        let buf = match i % 4 {
            0 => rng.random_buf(256),
            1 => rng.mutate_seed(&seed_tap),
            2 => rng.mutate_seed(&seed_aux),
            _ => rng.mutate_seed(&seed_chat),
        };
        let flags = flag_pool[i % flag_pool.len()] | (rng.next_u32() & 0xFF);
        let hdim = dim_pool[i % dim_pool.len()];

        let _ = PrefillChunkReq::decode(&buf, flags, hdim);
        let _ = PrefillChunkReqRef::decode(&buf, flags, hdim);
        let _ = ForwardWindowReq::decode(&buf, flags, hdim);
        let _ = ForwardWindowReqRef::decode(&buf, flags, hdim);
        let _ = ActivationRsp::decode(&buf, flags, hdim);
        let _ = ActivationRspRef::decode(&buf, flags, hdim);

        let _ = TapDescriptor::decode(&buf);
        let mut off = 0usize;
        let _ = TapBlock::decode_from(&buf, &mut off);
        off = 0;
        let _ = TapBlockRef::decode_from(&buf, &mut off);
        off = 0;
        let _ = decode_tap_blocks(&buf, &mut off, MAX_OWNED_TAPS);
        off = 0;
        let _ = decode_tap_blocks_ref(&buf, &mut off, MAX_OWNED_TAPS);
        off = 0;
        let _ = AuxBlock::decode_from(&buf, &mut off);
        off = 0;
        let _ = AuxBlockRef::decode_from(&buf, &mut off);
        off = 0;
        let _ = decode_aux_blocks(&buf, &mut off);
        off = 0;
        let _ = decode_aux_blocks_ref(&buf, &mut off);
        off = rng.gen_range(buf.len().saturating_add(1));
        let _ = verify_zero_pad_64(&buf, &mut off);

        let _ = LeaderChatPrepareReq::decode(&buf);
        let _ = LeaderChatPrepareRsp::decode(&buf);

        let q = quant_pool[i % quant_pool.len()];
        let n_rows = i % 3;
        let row_width = if i % 5 == 0 { 0 } else { 32 };
        let mut dst = vec![0.0f32; n_rows * row_width];
        if decode_rows(q, &buf, n_rows, row_width, &mut dst).is_ok() {
            assert!(
                dst.iter().all(|v| v.is_finite()),
                "decode_rows must never yield non-finite floats on Ok"
            );
        }
    }
}

#[test]
fn fuzz_smoke_stage_output_step_decoders() {
    let mut rng = SplitMix64::new(0xAC4D_0004_5EED_0004);
    let hidden_dim = 32u32;

    let sample_tap = TapBlock::from_f32(
        TapDescriptor {
            layer_id: 2,
            tap_order: 0,
            dtype: WireDType::Q8_0,
            owner_stage_id: 0,
            tap_width: hidden_dim,
            n_rows: 2,
        },
        &[0.25f32; 64],
    )
    .unwrap();
    let sample_aux = AuxBlock {
        kind: AuxKind::PositionNd,
        dtype: WireDType::None,
        aux_flags: 0,
        target_layer: u32::MAX,
        dim0: 1,
        dim1: 2,
        data: [10u32, 11].iter().flat_map(|v| v.to_le_bytes()).collect(),
    };

    let mut hidden_encoded = Vec::new();
    encode_rows(
        WireDType::Q8_0,
        &[0.25f32; 64],
        2,
        hidden_dim as usize,
        &mut hidden_encoded,
    )
    .unwrap();
    let req_q8 = StageOutputStepReq {
        hdr: OpHeader::new(1, 2, 3, 16, 0, WireDType::Q8_0, 0),
        rollback_tokens: 0,
        n_tokens: 2,
        row_width: hidden_dim,
        max_draft_tokens: 4,
        temperature: 0.7,
        top_p: 0.9,
        min_p: 0.05,
        top_k: 40,
        repeat_penalty: 1.05,
        seed: 42,
        top_logprobs: 1,
        recent_tokens: vec![10, 20],
        token_ids: vec![100, 101],
        remote_taps: vec![sample_tap],
        hidden_encoded,
        aux: vec![sample_aux.clone()],
    };
    let seed_req_q8 = req_q8.encode(hidden_dim).unwrap();
    assert_eq!(
        StageOutputStepReq::decode(&seed_req_q8, req_q8.wire_flags(), hidden_dim).unwrap(),
        req_q8
    );

    let req_none = StageOutputStepReq {
        hdr: OpHeader::new(1, 2, 4, 18, 0, WireDType::None, 0),
        rollback_tokens: 1,
        n_tokens: 2,
        row_width: hidden_dim,
        max_draft_tokens: 4,
        temperature: 0.0,
        top_p: 1.0,
        min_p: 0.0,
        top_k: 0,
        repeat_penalty: 1.0,
        seed: 0,
        top_logprobs: 0,
        recent_tokens: Vec::new(),
        token_ids: vec![102, 103],
        remote_taps: Vec::new(),
        hidden_encoded: Vec::new(),
        aux: Vec::new(),
    };
    let seed_req_none = req_none.encode(hidden_dim).unwrap();
    assert_eq!(
        StageOutputStepReq::decode(&seed_req_none, req_none.wire_flags(), hidden_dim).unwrap(),
        req_none
    );

    let rsp = StageOutputStepRsp {
        hdr: OpHeader::control(1, 2, 3, 18, 0),
        accepted_count: 1,
        emitted: vec![
            LeaderDraftTokenOut {
                token_id: 101,
                is_eos: false,
                is_stop: false,
                piece_bytes: b"hi".to_vec(),
                logprobs: vec![LogprobEntry {
                    token_id: 101,
                    logprob: -0.25,
                }],
            },
            LeaderDraftTokenOut {
                token_id: 102,
                is_eos: true,
                is_stop: false,
                piece_bytes: b"!".to_vec(),
                logprobs: Vec::new(),
            },
        ],
        next_window_tokens: vec![102, 200],
        upstream_rollback_tokens: 1,
        aux_out: vec![sample_aux],
    };
    let seed_rsp = rsp.encode().unwrap();
    assert_eq!(
        StageOutputStepRsp::decode(&seed_rsp, rsp.wire_flags(), 16).unwrap(),
        rsp
    );

    // Explicit u32::MAX length-bomb checks before allocation.
    let req_flags = req_q8.wire_flags();
    for offset in [
        OP_HEADER_BYTES + 4,  // n_tokens
        OP_HEADER_BYTES + 8,  // row_width
        OP_HEADER_BYTES + 48, // n_recent
    ] {
        let mut bomb = seed_req_q8.clone();
        bomb[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(
            StageOutputStepReq::decode(&bomb, req_flags, hidden_dim).is_err(),
            "StageOutputStepReq must reject u32::MAX bomb at offset {offset}"
        );
    }

    let rsp_flags = rsp.wire_flags();
    for offset in [
        OP_HEADER_BYTES,      // accepted_count
        OP_HEADER_BYTES + 4,  // emitted_count
        OP_HEADER_BYTES + 8,  // next_window_len
        OP_HEADER_BYTES + 24, // first emitted piece_len
    ] {
        let mut bomb = seed_rsp.clone();
        bomb[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(
            StageOutputStepRsp::decode(&bomb, rsp_flags, u32::MAX).is_err(),
            "StageOutputStepRsp must reject u32::MAX bomb at offset {offset}"
        );
    }
    assert!(StageOutputStepRsp::decode(&seed_rsp, rsp_flags, 0).is_err());

    let req_flag_pool = [
        0u32,
        FLAG_HAS_TOKEN_IDS,
        WireDType::Q8_0.flag_bits() | FLAG_HAS_TOKEN_IDS,
        WireDType::Q8_0.flag_bits() | FLAG_HAS_TOKEN_IDS | FLAG_HAS_AUX,
        WireDType::None.flag_bits() | FLAG_HAS_TOKEN_IDS | FLAG_HAS_ROLLBACK,
        WireDType::F32.flag_bits() | FLAG_HAS_TOKEN_IDS | FLAG_HAS_ROLLBACK | FLAG_HAS_AUX,
        FLAG_RESERVED_SECURE | FLAG_HAS_TOKEN_IDS,
        u32::MAX,
    ];
    let rsp_flag_pool = [0u32, FLAG_HAS_AUX, FLAG_RESERVED_SECURE, u32::MAX];
    let dim_pool = [0u32, 1, 32, 64, 4096, u32::MAX];
    let window_pool = [0u32, 1, 4, 16, 64, u32::MAX];
    let seeds: [&[u8]; 3] = [&seed_req_q8, &seed_req_none, &seed_rsp];

    for i in 0..3_000 {
        let mut buf = if i % 4 == 0 {
            rng.random_buf(384)
        } else {
            let mut mutated = rng.mutate_seed(seeds[i % seeds.len()]);
            if i % 5 == 0 {
                mutated = rng.mutate_seed(&mutated);
            }
            mutated
        };
        if i % 7 == 0 && buf.len() >= 4 {
            let pos = rng.gen_range(buf.len() - 3);
            buf[pos..pos + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        }

        let rflags = req_flag_pool[i % req_flag_pool.len()];
        let hdim = dim_pool[i % dim_pool.len()];
        let _ = StageOutputStepReq::decode(&buf, rflags, hdim);
        let _ = StageOutputStepReqRef::decode(&buf, rflags, hdim);

        let sflags = rsp_flag_pool[i % rsp_flag_pool.len()];
        let max_win = window_pool[i % window_pool.len()];
        let _ = StageOutputStepRsp::decode(&buf, sflags, max_win);
    }
}

#[test]
fn fuzz_smoke_expert_fabric_decoders() {
    let mut rng = SplitMix64::new(0xAC4D_0005_5EED_0005);

    let seed_hello_req = ExpertHelloReq::new().encode().unwrap().to_vec();
    let seed_hello_rsp = ExpertHelloRsp {
        server_version: 1,
        cpu_threads: 8,
        max_ram_bytes: 16 << 30,
        capabilities: CAP_EXPERT_FABRIC,
        max_batch_tokens: 8,
        format_ids: vec![8, 12, 23],
        reserved: 0,
    }
    .encode()
    .unwrap();
    let seed_assign_req = ExpertAssignReq {
        plan_epoch: 1,
        n_layers: 1,
        n_experts: 4,
        n_embd: 32,
        ff_dim: 16,
        flags: ASSIGN_FLAG_RESET,
        model_hash: None,
        layer_specs: vec![ExpertLayerSpec {
            gate_format_id: 8,
            up_format_id: 8,
            down_format_id: 8,
            flags: 0,
        }],
        assignments: vec![ExpertIdPair {
            layer_id: 0,
            expert_id: 2,
        }],
    }
    .encode()
    .unwrap();
    let seed_assign_req_ex = ExpertAssignReq {
        plan_epoch: 2,
        n_layers: 1,
        n_experts: 4,
        n_embd: 32,
        ff_dim: 16,
        flags: ASSIGN_FLAG_RESET | ASSIGN_FLAG_KEEP_EXISTING | ASSIGN_FLAG_HAS_MODEL_HASH,
        model_hash: Some([0x3Cu8; 32]),
        layer_specs: vec![ExpertLayerSpec {
            gate_format_id: 8,
            up_format_id: 8,
            down_format_id: 8,
            flags: 0,
        }],
        assignments: vec![
            ExpertIdPair { layer_id: 0, expert_id: 1 },
            ExpertIdPair { layer_id: 0, expert_id: 2 },
        ],
    }
    .encode()
    .unwrap();
    let seed_assign_rsp_ex = ExpertAssignRsp {
        plan_epoch: 2,
        accepted_count: 2,
        total_assigned: 2,
        allocated_bytes: 4096,
        keep_existing: Some(ExpertAssignKeepExisting {
            already_loaded_count: 1,
            missing_bitmap: vec![0b0000_0010],
        }),
    }
    .encode()
    .unwrap();
    let seed_load_req = ExpertLoadReq {
        plan_epoch: 1,
        flags: EXPERT_LOAD_FLAG_FINAL,
        items: vec![ExpertLoadItem {
            layer_id: 0,
            expert_id: 2,
            gate_bytes: vec![1; 8],
            up_bytes: vec![2; 8],
            down_bytes: vec![3; 8],
            extra_bytes: vec![4; 4],
        }],
    }
    .encode()
    .unwrap();
    let mut x_enc = Vec::new();
    encode_rows(WireDType::Q8_0, &[0.25f32; 32], 1, 32, &mut x_enc).unwrap();
    let seed_eval_req = ExpertEvalReq {
        plan_epoch: 1,
        layer_id: 0,
        n_embd: 32,
        n_active_tokens: 1,
        dtype: WireDType::Q8_0,
        eval_flags: 0,
        pairs: vec![ExpertEvalPair {
            active_tok_idx: 0,
            expert_id: 2,
        }],
        weights: vec![0.75],
        x_rows: x_enc.clone(),
    }
    .encode()
    .unwrap();
    let seed_eval_rsp = ExpertEvalRsp {
        plan_epoch: 1,
        layer_id: 0,
        n_embd: 32,
        n_out_rows: 1,
        dtype: WireDType::Q8_0,
        eval_flags: 0,
        compute_us: 99,
        out_rows: x_enc,
    }
    .encode()
    .unwrap();

    let seeds: [&[u8]; 8] = [
        &seed_hello_req,
        &seed_hello_rsp,
        &seed_assign_req,
        &seed_assign_req_ex,
        &seed_assign_rsp_ex,
        &seed_load_req,
        &seed_eval_req,
        &seed_eval_rsp,
    ];
    let eval_flags = [
        0u32,
        WireDType::F32.flag_bits(),
        WireDType::Bf16.flag_bits(),
        WireDType::F16.flag_bits(),
        WireDType::Q8_0.flag_bits(),
        FLAG_RESERVED_SECURE | WireDType::Q8_0.flag_bits(),
        u32::MAX,
    ];

    for i in 0..3_000 {
        let buf = if i % 3 == 0 {
            rng.random_buf(256)
        } else {
            rng.mutate_seed(seeds[i % seeds.len()])
        };
        let fl = eval_flags[i % eval_flags.len()];
        let _ = ExpertHelloReq::decode(&buf);
        let _ = ExpertHelloRsp::decode(&buf);
        let _ = ExpertAssignReq::decode(&buf);
        let _ = ExpertAssignRsp::decode(&buf);
        let _ = ExpertLoadReqRef::decode(&buf);
        let _ = ExpertLoadRsp::decode(&buf);
        let _ = ExpertEvalReqRef::decode(&buf, fl);
        let _ = ExpertEvalRspRef::decode(&buf, fl);
    }
}
