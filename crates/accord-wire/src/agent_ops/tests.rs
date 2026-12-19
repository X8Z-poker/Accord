//! Unit tests for `agent_ops` pairing envelopes, slice chunks, and `AgentControlReq`/`Rsp` codecs.

use super::*;
use crate::crypto::hex_encode_32;
use crate::handshake::StageRole;

#[test]
fn pairing_hex_json_delimiter_immunity_slice_chunk_and_tagged_agent_rpc() {
    let nc = [0x11u8; 32];
    let ns = [0x22u8; 32];
    let secret = [0xA5u8; 32];
    let init = PairInitPayload::build(
        "K9W2-7R4M",
        "host_main",
        Some("mini_pc".into()),
        None,
        None,
        nc,
    );
    assert!(init.verify_code("k9w27r4m"));
    assert!(!init.verify_code("K9W2-7R4N"));

    let init_json = String::from_utf8(init.encode().unwrap()).unwrap();
    assert!(
        init_json.contains(&"11".repeat(32)),
        "client_nonce must serialize as lowercase hex"
    );
    assert!(
        !init_json.contains("[17,17"),
        "must not serialize byte array as JSON ints"
    );
    assert_eq!(PairInitPayload::decode(init_json.as_bytes()).unwrap(), init);

    // Length-prefixed binary HMAC prevents ':' boundary collision attacks!
    let p_a = PairInitPayload::build("K9W2-7R4M", "a:b", Some("c".into()), None, None, nc);
    let p_b = PairInitPayload::build("K9W2-7R4M", "a", Some("b:c".into()), None, None, nc);
    assert_ne!(p_a.auth_mac, p_b.auth_mac);

    let acc = PairAcceptPayload::build(
        "K9W27R4M",
        &nc,
        ns,
        "host_main",
        "mini_pc",
        "/var/cache/accord",
        "{}",
        &secret,
    );
    assert_ne!(acc.masked_island_secret, secret);
    let acc_json = String::from_utf8(acc.encode().unwrap()).unwrap();
    assert!(acc_json.contains(&"22".repeat(32)));
    let dec_acc = PairAcceptPayload::decode(acc_json.as_bytes()).unwrap();
    assert_eq!(dec_acc, acc);
    assert_eq!(dec_acc.verify_and_unmask("k9w2-7r4m", &nc).unwrap(), secret);
    assert!(dec_acc.verify_and_unmask("ZZZZ-ZZZZ", &nc).is_err());

    // SliceChunk zero-copy + struct roundtrip.
    let chunk_wire = encode_slice_chunk(0x1234_5678_9ABC_DEF0, b"gguf-slice-bytes");
    assert_eq!(chunk_wire.len(), 8 + 16);
    let (off, slice) = decode_slice_chunk(&chunk_wire).unwrap();
    assert_eq!(off, 0x1234_5678_9ABC_DEF0);
    assert_eq!(slice, b"gguf-slice-bytes");
    let parsed_chunk = SliceChunkPayload::decode(&chunk_wire).unwrap();
    assert_eq!(parsed_chunk.encode().unwrap(), chunk_wire);
    assert!(decode_slice_chunk(&[0u8; 7]).is_err());

    // Internally-tagged snake_case JSON (`"op":"..."`).
    let probe_wire = AgentControlReq::Probe.encode().unwrap();
    assert_eq!(
        std::str::from_utf8(&probe_wire).unwrap(),
        r#"{"op":"probe"}"#
    );
    assert_eq!(
        AgentControlReq::decode(&probe_wire).unwrap(),
        AgentControlReq::Probe
    );

    let req = AgentControlReq::HasSlice {
        slice_sha256: "ab".repeat(32),
        expected_bytes: 1024,
    };
    let req_str = String::from_utf8(req.encode().unwrap()).unwrap();
    assert!(req_str.contains(r#""op":"has_slice""#));
    assert_eq!(AgentControlReq::decode(req_str.as_bytes()).unwrap(), req);

    // Probe response without max_active_stages or newer metadata fields defaults cleanly.
    let probe_rsp_json = br#"{"op":"probe","island_id":"w1","cache_dir":"/tmp","has_engine_bin":true,"hardware_json":"{}"}"#;
    let decoded_probe = AgentControlRsp::decode(probe_rsp_json).unwrap();
    assert_eq!(
        decoded_probe,
        AgentControlRsp::Probe {
            island_id: "w1".into(),
            cache_dir: "/tmp".into(),
            has_engine_bin: true,
            hardware_json: "{}".into(),
            max_active_stages: 1,
            protocol_version: None,
            accord_version: None,
            plugins_json: None,
            worker_busy: false,
            active_group: None,
        }
    );

    let start = AgentControlReq::StartWorker {
        stage_id: 0,
        role: StageRole::Head,
        first_layer: 0,
        end_layer: 20,
        manifest_id_hex: "aa".repeat(32),
        slice_sha256_hex: "bb".repeat(32),
        local_model_override: None,
        plan_epoch: 1,
        backend: "cuda".into(),
        device: 0,
        devices: vec![],
        device_vram_budgets: vec![],
        device_splits: vec![],
        wire_quant: "q8_0".into(),
        ctx_len: 4096,
        tap_layers: vec![],
        drafter: None,
        draft_slice_sha256: None,
        adapter_id: None,
        kv_cache: None,
        resource_box: ResourceBox::default(),
        engine_args: vec![],
        trace_stage: None,
        engine: None,
        group: None,
    };
    let start_bytes = start.encode().unwrap();
    let start_str = std::str::from_utf8(&start_bytes).unwrap();
    assert!(start_str.contains(r#""op":"start_worker""#));
    for omitted_key in [
        "devices",
        "device_vram_budgets",
        "device_splits",
        "draft_slice_sha256",
        "kv_cache",
        "resource_box",
        "engine_args",
        "trace_stage",
        "engine",
        "group",
    ] {
        assert!(!start_str.contains(omitted_key));
    }
    assert_eq!(AgentControlReq::decode(&start_bytes).unwrap(), start);

    // Optional ResourceBox, engine_args, and per-island engine plugin name roundtrip cleanly.
    let mut start_cpu = start.clone();
    if let AgentControlReq::StartWorker {
        ref mut engine,
        ref mut resource_box,
        ref mut engine_args,
        ..
    } = start_cpu
    {
        *engine = Some("accord-engine-cpu".into());
        resource_box.ram_budget_bytes = Some(16 * 1024 * 1024 * 1024);
        resource_box.cpu_cores = Some("0-7".into());
        *engine_args = vec!["--custom-flag".into(), "42".into()];
    }
    let cpu_bytes = start_cpu.encode().unwrap();
    let cpu_str = std::str::from_utf8(&cpu_bytes).unwrap();
    assert!(cpu_str.contains(r#""engine":"accord-engine-cpu""#));
    assert!(cpu_str.contains(r#""cpu_cores":"0-7""#));
    assert!(cpu_str.contains(r#""--custom-flag""#));
    assert_eq!(AgentControlReq::decode(&cpu_bytes).unwrap(), start_cpu);

    // Edge secret derivation: Host and Agent derive identical 32B keys from island_secret + edge_nonce + stage_id,
    // while WorkerStarted JSON transmits ONLY edge_nonce_hex (never the derived secret!).
    let island_sec = [0x42u8; 32];
    let edge_nonce = [0x99u8; 32];
    let host_derived = derive_edge_secret(&island_sec, &edge_nonce, 1);
    let agent_derived = derive_edge_secret(&island_sec, &edge_nonce, 1);
    assert_eq!(host_derived, agent_derived);
    assert_ne!(host_derived, derive_edge_secret(&island_sec, &edge_nonce, 2));
    assert_ne!(
        host_derived,
        derive_edge_secret(&island_sec, &[0x98u8; 32], 1)
    );

    let ws = AgentControlRsp::WorkerStarted {
        stage_addr: "192.0.2.30:30552".into(),
        responder_id: "w1.stage_1".into(),
        edge_nonce_hex: hex_encode_32(&edge_nonce),
    };
    let ws_json = String::from_utf8(ws.encode().unwrap()).unwrap();
    assert!(ws_json.contains(r#""edge_nonce_hex""#));
    assert!(!ws_json.contains("edge_secret_hex"));
    assert!(!ws_json.contains(&hex_encode_32(&agent_derived)));
    assert_eq!(AgentControlRsp::decode(ws_json.as_bytes()).unwrap(), ws);
}

#[test]
fn rel_cli_agent_ops_roundtrip_and_backward_compat() {
    // ShutdownAgent & AgentShuttingDown
    let shut_req = AgentControlReq::ShutdownAgent.encode().unwrap();
    assert_eq!(
        std::str::from_utf8(&shut_req).unwrap(),
        r#"{"op":"shutdown_agent"}"#
    );
    assert_eq!(
        AgentControlReq::decode(&shut_req).unwrap(),
        AgentControlReq::ShutdownAgent
    );
    let shut_rsp = AgentControlRsp::AgentShuttingDown.encode().unwrap();
    assert_eq!(
        std::str::from_utf8(&shut_rsp).unwrap(),
        r#"{"op":"agent_shutting_down"}"#
    );
    assert_eq!(
        AgentControlRsp::decode(&shut_rsp).unwrap(),
        AgentControlRsp::AgentShuttingDown
    );

    // RevokeLink with and without group + LinkRevoked
    let rev_none = AgentControlReq::RevokeLink { group: None }.encode().unwrap();
    assert_eq!(
        std::str::from_utf8(&rev_none).unwrap(),
        r#"{"op":"revoke_link"}"#
    );
    assert_eq!(
        AgentControlReq::decode(&rev_none).unwrap(),
        AgentControlReq::RevokeLink { group: None }
    );
    let rev_grp = AgentControlReq::RevokeLink {
        group: Some("lab".into()),
    }
    .encode()
    .unwrap();
    assert_eq!(
        std::str::from_utf8(&rev_grp).unwrap(),
        r#"{"op":"revoke_link","group":"lab"}"#
    );
    assert_eq!(
        AgentControlReq::decode(&rev_grp).unwrap(),
        AgentControlReq::RevokeLink {
            group: Some("lab".into())
        }
    );
    let rev_rsp = AgentControlRsp::LinkRevoked.encode().unwrap();
    assert_eq!(
        std::str::from_utf8(&rev_rsp).unwrap(),
        r#"{"op":"link_revoked"}"#
    );
    assert_eq!(
        AgentControlRsp::decode(&rev_rsp).unwrap(),
        AgentControlRsp::LinkRevoked
    );

    // Probe with full metadata roundtrip
    let full_probe = AgentControlRsp::Probe {
        island_id: "mini_pc".into(),
        cache_dir: "/var/cache/accord".into(),
        has_engine_bin: true,
        hardware_json: "{}".into(),
        max_active_stages: 1,
        protocol_version: Some("0.6.0".into()),
        accord_version: Some("0.6.1".into()),
        plugins_json: Some(r#"[{"name":"accord-engine-cpu"}]"#.into()),
        worker_busy: true,
        active_group: Some("lab".into()),
    };
    let encoded_probe = full_probe.encode().unwrap();
    assert_eq!(AgentControlRsp::decode(&encoded_probe).unwrap(), full_probe);

    // StartWorker with group set roundtrips, and legacy JSON without group decodes to None.
    let legacy_start = br#"{"op":"start_worker","stage_id":1,"role":"Stage","first_layer":10,"end_layer":20,"manifest_id_hex":"aa","slice_sha256_hex":"bb","plan_epoch":1,"backend":"cpu","device":0,"wire_quant":"q8_0","ctx_len":4096,"tap_layers":[]}"#;
    let decoded_legacy = AgentControlReq::decode(legacy_start).unwrap();
    match decoded_legacy {
        AgentControlReq::StartWorker {
            group,
            draft_slice_sha256,
            ..
        } => {
            assert_eq!(group, None);
            assert_eq!(draft_slice_sha256, None);
        }
        other => panic!("expected StartWorker, got {other:?}"),
    }
    let grouped_start = AgentControlReq::StartWorker {
        stage_id: 1,
        role: StageRole::Stage,
        first_layer: 10,
        end_layer: 20,
        manifest_id_hex: "aa".repeat(32),
        slice_sha256_hex: "bb".repeat(32),
        local_model_override: None,
        plan_epoch: 1,
        backend: "cpu".into(),
        device: 0,
        devices: vec![0, 1],
        device_vram_budgets: vec![12 * 1024 * 1024 * 1024, 10 * 1024 * 1024 * 1024],
        device_splits: vec![15],
        wire_quant: "q8_0".into(),
        ctx_len: 4096,
        tap_layers: vec![],
        drafter: Some("dflash2".into()),
        draft_slice_sha256: Some("cc".repeat(32)),
        adapter_id: None,
        kv_cache: None,
        resource_box: ResourceBox::default(),
        engine_args: vec![],
        trace_stage: None,
        engine: None,
        group: Some("office".into()),
    };
    let grouped_bytes = grouped_start.encode().unwrap();
    let grouped_str = std::str::from_utf8(&grouped_bytes).unwrap();
    assert!(grouped_str.contains(r#""group":"office""#));
    assert!(grouped_str.contains(r#""draft_slice_sha256""#));
    assert!(grouped_str.contains(r#""devices":[0,1]"#));
    assert!(grouped_str.contains(r#""device_splits":[15]"#));
    assert_eq!(AgentControlReq::decode(&grouped_bytes).unwrap(), grouped_start);
}

#[test]
fn start_expert_worker_serde_roundtrip_and_defaults() {
    // Minimal payload with all optional fields defaulted.
    let minimal = br#"{"op":"start_expert_worker"}"#;
    let decoded_min = AgentControlReq::decode(minimal).unwrap();
    assert_eq!(
        decoded_min,
        AgentControlReq::StartExpertWorker {
            backend: String::new(),
            device: 0,
            threads: None,
            max_ram_bytes: None,
            io_timeout_secs: None,
            engine: None,
            engine_args: Vec::new(),
            group: None,
        }
    );

    // Full payload roundtrip.
    let full = AgentControlReq::StartExpertWorker {
        backend: "cpu".into(),
        device: 1,
        threads: Some(8),
        max_ram_bytes: Some(20 * 1024 * 1024 * 1024),
        io_timeout_secs: Some(300),
        engine: Some("accord-engine-cpu".into()),
        engine_args: vec!["--verbose".into()],
        group: Some("home".into()),
    };
    let encoded = full.encode().unwrap();
    let json_str = std::str::from_utf8(&encoded).unwrap();
    assert!(json_str.contains(r#""op":"start_expert_worker""#));
    assert!(json_str.contains(r#""backend":"cpu""#));
    assert!(json_str.contains(r#""threads":8"#));
    assert!(json_str.contains(r#""io_timeout_secs":300"#));
    assert_eq!(AgentControlReq::decode(&encoded).unwrap(), full);

    // EP key derivation uses stage_id = 0 and matches on both sides.
    let island_sec = [0x7Bu8; 32];
    let edge_nonce = [0x3Cu8; 32];
    assert_eq!(
        derive_edge_secret(&island_sec, &edge_nonce, 0),
        derive_edge_secret(&island_sec, &edge_nonce, 0)
    );
    assert_ne!(
        derive_edge_secret(&island_sec, &edge_nonce, 0),
        derive_edge_secret(&island_sec, &edge_nonce, 1)
    );
}

#[test]
fn agent_log_role_display_from_str_and_serde() {
    assert_eq!(AgentLogRole::default(), AgentLogRole::All);
    for (role, expected) in [
        (AgentLogRole::All, "all"),
        (AgentLogRole::Agent, "agent"),
        (AgentLogRole::Stage, "stage"),
        (AgentLogRole::Expert, "expert"),
    ] {
        assert_eq!(role.as_str(), expected);
        assert_eq!(role.to_string(), expected);
        assert_eq!(expected.parse::<AgentLogRole>().unwrap(), role);
        assert_eq!(
            format!("  {} ", expected.to_uppercase())
                .parse::<AgentLogRole>()
                .unwrap(),
            role
        );
        let json = serde_json::to_string(&role).unwrap();
        assert_eq!(json, format!(r#""{expected}""#));
        assert_eq!(serde_json::from_str::<AgentLogRole>(&json).unwrap(), role);
    }
    assert!("unknown".parse::<AgentLogRole>().is_err());
}

#[test]
fn get_logs_and_get_telemetry_serde_roundtrip_and_defaults() {
    // Minimal backward-compatible GetLogs JSON uses defaults (role = all, tail_lines = 100).
    let min_logs_req = AgentControlReq::decode(br#"{"op":"get_logs"}"#).unwrap();
    assert_eq!(
        min_logs_req,
        AgentControlReq::GetLogs(AgentLogsReq {
            role: AgentLogRole::All,
            tail_lines: 100,
            since_seq: None,
        })
    );
    let min_logs_wire = min_logs_req.encode().unwrap();
    let min_logs_str = std::str::from_utf8(&min_logs_wire).unwrap();
    assert!(min_logs_str.contains(r#""op":"get_logs""#));
    assert!(!min_logs_str.contains("since_seq"));

    let full_logs_req = AgentControlReq::GetLogs(AgentLogsReq {
        role: AgentLogRole::Expert,
        tail_lines: 250,
        since_seq: Some(42),
    });
    let full_logs_wire = full_logs_req.encode().unwrap();
    let full_logs_str = std::str::from_utf8(&full_logs_wire).unwrap();
    assert!(full_logs_str.contains(r#""role":"expert""#));
    assert!(full_logs_str.contains(r#""since_seq":42"#));
    assert_eq!(
        AgentControlReq::decode(&full_logs_wire).unwrap(),
        full_logs_req
    );

    // Minimal backward-compatible GetTelemetry JSON defaults include_clocks = true.
    let min_tel_req = AgentControlReq::decode(br#"{"op":"get_telemetry"}"#).unwrap();
    assert_eq!(
        min_tel_req,
        AgentControlReq::GetTelemetry(AgentTelemetryReq {
            include_clocks: true,
            include_ring_samples: false,
        })
    );
    let full_tel_req = AgentControlReq::GetTelemetry(AgentTelemetryReq {
        include_clocks: false,
        include_ring_samples: true,
    });
    let full_tel_wire = full_tel_req.encode().unwrap();
    assert_eq!(
        AgentControlReq::decode(&full_tel_wire).unwrap(),
        full_tel_req
    );

    // Logs response roundtrip.
    let logs_rsp = AgentControlRsp::Logs(AgentLogsRsp {
        lines: vec![AgentLogLine {
            seq: 7,
            ts_ms: 1_700_000_000_000,
            source: "expert.stderr".into(),
            text: "loaded 128 experts".into(),
        }],
        next_seq: 8,
        truncated: true,
    });
    let logs_rsp_wire = logs_rsp.encode().unwrap();
    let logs_rsp_str = std::str::from_utf8(&logs_rsp_wire).unwrap();
    assert!(logs_rsp_str.contains(r#""op":"logs""#));
    assert_eq!(AgentControlRsp::decode(&logs_rsp_wire).unwrap(), logs_rsp);

    // Minimal Telemetry response omits None fields cleanly and decodes with defaults.
    let min_tel_rsp = AgentControlRsp::decode(br#"{"op":"telemetry","os":"ios"}"#).unwrap();
    assert_eq!(
        min_tel_rsp,
        AgentControlRsp::Telemetry(AgentTelemetryRsp {
            os: "ios".into(),
            ..AgentTelemetryRsp::default()
        })
    );
    let min_tel_rsp_wire = min_tel_rsp.encode().unwrap();
    let min_tel_rsp_str = std::str::from_utf8(&min_tel_rsp_wire).unwrap();
    assert_eq!(min_tel_rsp_str, r#"{"op":"telemetry","os":"ios"}"#);

    // Full Telemetry response roundtrip with all optional fields populated.
    let full_tel_rsp = AgentControlRsp::Telemetry(AgentTelemetryRsp {
        os: "linux".into(),
        cpu_freq_mhz: Some(vec![
            CpuClusterFreq {
                label: "cluster0".into(),
                cur_mhz: 2_400,
                max_mhz: Some(4_500),
            },
            CpuClusterFreq {
                label: "cluster1".into(),
                cur_mhz: 1_800,
                max_mhz: None,
            },
        ]),
        gpu_freq_mhz: Some(2_610),
        gpu_temp_c: Some(54.5),
        gpu_power_w: Some(142.25),
        gpu_util_pct: Some(88.0),
        thermal_state: Some("nominal".into()),
        battery_pct: Some(92),
        battery_temp_c: Some(31.25),
        charging: Some(true),
        mem_avail_bytes: Some(24 * 1024 * 1024 * 1024),
        mem_total_bytes: Some(32 * 1024 * 1024 * 1024),
        swap_used_bytes: Some(512 * 1024 * 1024),
        worker_rss_bytes: Some(4 * 1024 * 1024 * 1024),
        metal_working_set_bytes: Some(10 * 1024 * 1024 * 1024),
        last_perf_summary: Some(PerfSummary {
            label: "selftest-perf".into(),
            eff_bw_gbs: Some(42.5),
            median_us: Some(1_234.5),
            ts_ms: Some(1_700_000_000_123),
        }),
        ring_samples: Some(vec![TelemetrySample {
            ts_ms: 1_700_000_000_100,
            cpu_max_mhz: Some(4_200),
            gpu_freq_mhz: Some(2_610),
            temp_c: Some(53.0),
            mem_avail_bytes: Some(24 * 1024 * 1024 * 1024),
        }]),
    });
    let full_tel_rsp_wire = full_tel_rsp.encode().unwrap();
    assert_eq!(
        AgentControlRsp::decode(&full_tel_rsp_wire).unwrap(),
        full_tel_rsp
    );
}

#[test]
fn agent_log_ring_monotonic_seq_since_seq_and_role_filtering() {
    let ring = AgentLogRing::new();
    assert!(ring.is_empty());
    assert_eq!(ring.next_seq(), 1);

    // Query on empty ring returns next_seq = 1, truncated = false.
    let empty_rsp = ring.query(&AgentLogsReq::default());
    assert!(empty_rsp.lines.is_empty());
    assert_eq!(empty_rsp.next_seq, 1);
    assert!(!empty_rsp.truncated);

    // Push first line: seq == 1, next_seq == 2; polling since_seq = Some(2) returns 0 lines.
    assert_eq!(ring.push(AgentLogRole::Agent, "agent", 10, "boot"), 1);
    assert_eq!(ring.next_seq(), 2);
    let caught_up = ring.query(&AgentLogsReq {
        role: AgentLogRole::All,
        tail_lines: 100,
        since_seq: Some(2),
    });
    assert!(caught_up.lines.is_empty());
    assert_eq!(caught_up.next_seq, 2);
    assert!(!caught_up.truncated);

    // Push mixed roles and verify role filtering preserves global next_seq.
    assert_eq!(ring.push(AgentLogRole::Stage, "stage.stderr", 20, "s1"), 2);
    assert_eq!(ring.push(AgentLogRole::Expert, "expert.stderr", 30, "e1"), 3);
    assert_eq!(ring.push(AgentLogRole::Stage, "stage.stdout", 40, "s2"), 4);

    let stage_only = ring.query(&AgentLogsReq {
        role: AgentLogRole::Stage,
        tail_lines: 100,
        since_seq: None,
    });
    assert_eq!(stage_only.next_seq, 5);
    assert!(!stage_only.truncated);
    assert_eq!(
        stage_only
            .lines
            .iter()
            .map(|l| (l.seq, l.text.as_str()))
            .collect::<Vec<_>>(),
        vec![(2, "s1"), (4, "s2")]
    );

    // Incremental polling from previous next_seq returns only strictly newer matching lines.
    assert_eq!(ring.push(AgentLogRole::Agent, "agent", 50, "hb"), 5);
    assert_eq!(ring.push(AgentLogRole::Expert, "expert.stderr", 60, "e2"), 6);
    let delta_all = ring.query(&AgentLogsReq {
        role: AgentLogRole::All,
        tail_lines: 100,
        since_seq: Some(stage_only.next_seq),
    });
    assert_eq!(delta_all.next_seq, 7);
    assert!(!delta_all.truncated);
    assert_eq!(
        delta_all
            .lines
            .iter()
            .map(|l| l.seq)
            .collect::<Vec<_>>(),
        vec![5, 6]
    );

    let delta_stage = ring.query(&AgentLogsReq {
        role: AgentLogRole::Stage,
        tail_lines: 100,
        since_seq: Some(stage_only.next_seq),
    });
    assert!(delta_stage.lines.is_empty());
    assert_eq!(delta_stage.next_seq, 7);
    assert!(!delta_stage.truncated);
}

#[test]
fn agent_log_ring_eviction_bounds_and_utf8_clamping() {
    // Line-count eviction with standard 2,000-line ring.
    let ring = AgentLogRing::new();
    for i in 1..=2_150u64 {
        let seq = ring.push(AgentLogRole::Agent, "agent", i, format!("line-{i}"));
        assert_eq!(seq, i);
    }
    assert_eq!(ring.len(), AGENT_LOG_RING_MAX_LINES);
    assert_eq!(ring.next_seq(), 2_151);

    // seq 1..=150 were evicted, so since_seq <= 150 must flag truncated = true.
    let evicted = ring.query(&AgentLogsReq {
        role: AgentLogRole::All,
        tail_lines: 500,
        since_seq: Some(150),
    });
    assert!(evicted.truncated);
    assert_eq!(evicted.next_seq, 2_151);
    assert_eq!(evicted.lines.len(), 500);
    assert_eq!(evicted.lines.last().unwrap().seq, 2_150);

    // Small ring to verify exact eviction boundary on since_seq.
    let small = AgentLogRing::with_limits(5, 4_096);
    for i in 1..=8u64 {
        small.push(AgentLogRole::Stage, "st", i, format!("m{i}"));
    }
    // Retained: 4, 5, 6, 7, 8 (1..=3 evicted).
    let at_evicted = small.query(&AgentLogsReq {
        role: AgentLogRole::All,
        tail_lines: 10,
        since_seq: Some(3),
    });
    assert!(at_evicted.truncated);
    assert_eq!(at_evicted.lines.first().unwrap().seq, 4);

    let at_oldest = small.query(&AgentLogsReq {
        role: AgentLogRole::All,
        tail_lines: 10,
        since_seq: Some(4),
    });
    assert!(!at_oldest.truncated);
    assert_eq!(
        at_oldest.lines.iter().map(|l| l.seq).collect::<Vec<_>>(),
        vec![4, 5, 6, 7, 8]
    );

    // Byte-cap eviction (512 KiB) and UTF-8 char-boundary clamping (> 4,096 B).
    let byte_ring = AgentLogRing::new();
    // 3-byte Japanese character repeated 2,000 times = 6,000 bytes > 4,096 B.
    let huge_utf8 = "あ".repeat(2_000);
    for i in 1..=200u64 {
        byte_ring.push(AgentLogRole::Expert, "ep", i, &huge_utf8);
    }
    assert!(byte_ring.total_bytes() <= AGENT_LOG_RING_MAX_BYTES);
    assert!(byte_ring.len() < 200);
    let sample = byte_ring.query(&AgentLogsReq {
        role: AgentLogRole::All,
        tail_lines: 5,
        since_seq: None,
    });
    assert!(sample.truncated);
    assert_eq!(sample.lines.len(), 5);
    for line in &sample.lines {
        assert!(line.text.len() <= MAX_AGENT_LOG_LINE_BYTES);
        // 4096 / 3 = 1365 chars -> 4095 bytes on a clean UTF-8 boundary.
        assert_eq!(line.text.len(), 4_095);
        assert!(line.text.chars().all(|c| c == 'あ'));
    }
}

#[test]
fn agent_log_ring_tail_clamp_and_rpc_byte_budget_safety() {
    // Tail limit clamps requests > MAX_AGENT_LOG_TAIL_LINES (500).
    let ring = AgentLogRing::new();
    for i in 1..=600u64 {
        ring.push(AgentLogRole::Agent, "a", i, format!("msg-{i}"));
    }
    let clamped = ring.query(&AgentLogsReq {
        role: AgentLogRole::All,
        tail_lines: 10_000,
        since_seq: None,
    });
    assert_eq!(clamped.lines.len(), MAX_AGENT_LOG_TAIL_LINES as usize);
    assert!(clamped.truncated);
    assert_eq!(clamped.lines.first().unwrap().seq, 101);
    assert_eq!(clamped.lines.last().unwrap().seq, 600);

    // Tight byte budget returns newest fitting suffix in ascending order with truncated = true.
    let tight = ring.query_with_max_bytes(
        &AgentLogsReq {
            role: AgentLogRole::All,
            tail_lines: 500,
            since_seq: None,
        },
        200,
    );
    assert!(tight.truncated);
    assert!(!tight.lines.is_empty());
    assert!(tight.lines.len() < 10);
    assert_eq!(tight.lines.last().unwrap().seq, 600);
    for pair in tight.lines.windows(2) {
        assert!(pair[0].seq < pair[1].seq);
    }

    // Worst-case JSON escape expansion: 4,096 bytes of ESC (\x1b) expands 6x to \u001b (~24.6 KiB/line).
    // Even with 100 such lines (~2.46 MiB raw JSON > 1 MiB MAX_AGENT_RPC_BYTES), query() must trim
    // safely so AgentControlRsp::Logs::encode() always succeeds within MAX_AGENT_RPC_BYTES.
    let escape_ring = AgentLogRing::new();
    let esc_line = "\x1b".repeat(MAX_AGENT_LOG_LINE_BYTES);
    for i in 1..=100u64 {
        escape_ring.push(AgentLogRole::Stage, "st", i, &esc_line);
    }
    let rsp = escape_ring.query(&AgentLogsReq {
        role: AgentLogRole::All,
        tail_lines: MAX_AGENT_LOG_TAIL_LINES,
        since_seq: None,
    });
    assert!(rsp.truncated);
    assert!(!rsp.lines.is_empty());
    assert_eq!(rsp.lines.last().unwrap().seq, 100);
    let encoded = AgentControlRsp::Logs(rsp.clone()).encode().unwrap();
    assert!(encoded.len() <= MAX_AGENT_RPC_BYTES);
    assert_eq!(
        AgentControlRsp::decode(&encoded).unwrap(),
        AgentControlRsp::Logs(rsp)
    );
}
