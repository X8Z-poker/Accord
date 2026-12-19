//! End-to-end protocol tests wired directly to real `accord-engine::ClusterCoordinator` +
//! `StageWorkerSession` (`ACRD v1` handshake, owner-isolated prefix checkpoints, and `FinalizeTurn`).

use crate::cluster_backend::CoordinatorCompletionBackend;
use crate::gateway::{GatewayConfig, GatewayServer};
use crate::secrets::{ApiKeyEntry, SecretString};
use accord_engine::{
    ClusterCoordinator, ClusterManifest, ManifestBody, ManifestStageSpec, PipelineRoutingMode,
    ReferenceStageBackend, StageConnectTarget, StageWorkerConfig, StageWorkerSession,
};
use accord_wire::{
    ActivationQuant, AuthenticatedChannel, PeerCredentialPolicy, ReplayGuard, StageRole,
    hex_encode_32, sha256,
};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::Duration;

fn send_authed_chat(addr: SocketAddr, token: &str, content: &str, stream_mode: bool) -> String {
    let payload = format!(
        r#"{{"messages":[{{"role":"user","content":{:?}}}],"max_tokens":3,"stream":{stream_mode}}}"#,
        content
    );
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        payload.len(),
        payload
    );
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    resp
}

#[test]
fn gateway_completes_real_authenticated_accord_engine_pipeline_and_owner_checkpoint_isolation() {
    let secret = b"cli-e2e-shared-cluster-secret-01".to_vec();
    let slice_sha = sha256(b"stage-0-slice");
    let body = ManifestBody {
        protocol_version: 1,
        model_id: "tiny-e2e-model".to_string(),
        arch: "qwen3moe".to_string(),
        source_shard_digests: vec![hex_encode_32(&slice_sha)],
        auxiliary_digests: BTreeMap::new(),
        hidden_dim: 32,
        hc_n: 1,
        wire_quant: ActivationQuant::Q8_0,
        stages: vec![ManifestStageSpec {
            stage_id: 0,
            island_id: "rtx_box".to_string(),
            unit_id: "gpu1".to_string(),
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 2,
            slice_sha256: hex_encode_32(&slice_sha),
            owned_tap_layers: vec![],
            disk_spill: false,
        }],
    };
    let manifest = ClusterManifest::from_body(body).unwrap();
    let manifest_id = manifest.manifest_id;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let stage_addr = listener.local_addr().unwrap();
    let worker_secret = secret.clone();
    let worker_handle = thread::spawn(move || -> anyhow::Result<()> {
        let (stream, _) = listener.accept()?;
        let cfg = StageWorkerConfig {
            stage_id: 0,
            role: StageRole::Head,
            first_layer: 0,
            end_layer: 2,
            slice_sha256: slice_sha,
            manifest_id,
            initial_plan_epoch: 1,
            hidden_dim: 32,
            hc_n: 1,
            max_chunk: 256,
            max_window: 16,
            max_slots: 1,
            owned_tap_layers: vec![],
        };
        let bounds = cfg.frame_bounds()?;
        let policy = PeerCredentialPolicy::host_to_stage("rtx_box", "rtx_box.gpu1", StageRole::Head);
        let mut replay = ReplayGuard::new(64);
        let mut ch = AuthenticatedChannel::accept_responder(
            stream,
            &worker_secret,
            &policy,
            bounds,
            &mut replay,
        )?;
        let backend = ReferenceStageBackend::new(0, 0, 2, 32);
        let mut session = StageWorkerSession::new(cfg, backend);
        session.serve(&mut ch)
    });

    let targets = vec![StageConnectTarget::tcp(
        0,
        "rtx_box",
        "rtx_box.gpu1",
        StageRole::Head,
        stage_addr,
        secret,
    )];
    let coord = ClusterCoordinator::connect(
        "rtx_box",
        manifest,
        1,
        &targets,
        PipelineRoutingMode::HostRelay,
        256,
        16,
        Duration::from_secs(5),
    )
    .expect("connect real ACRD v1 stage worker");

    let backend = Arc::new(CoordinatorCompletionBackend::new(
        coord,
        ActivationQuant::Q8_0,
        1024 * 1024,
        1024 * 1024,
    ));
    let coord_handle = backend.coordinator_handle();

    let mut gw_cfg = GatewayConfig::default();
    gw_cfg.bind = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
    gw_cfg.api_keys.push(ApiKeyEntry::from_secret(
        "alice".to_string(),
        SecretString::new("alice-secret-key".to_string()).unwrap(),
    ));
    gw_cfg.api_keys.push(ApiKeyEntry::from_secret(
        "bob".to_string(),
        SecretString::new("bob-secret-key".to_string()).unwrap(),
    ));

    let server = GatewayServer::bind(gw_cfg, backend.clone()).unwrap();
    let gw_addr = server.local_addr();
    let shutdown = server.shutdown_flag();
    let srv_handle = thread::spawn(move || {
        let _ = server.serve_until_shutdown();
    });

    // 1. Alice turn 1 (SSE): saves/parks checkpoints scoped to "alice" (cold start -> restored_pos == 0).
    let resp_a1 = send_authed_chat(gw_addr, "alice-secret-key", "hello accord pipeline", true);
    assert!(resp_a1.starts_with("HTTP/1.1 200 OK"), "alice turn 1 failed: {resp_a1}");
    assert!(resp_a1.contains("data: [DONE]\n\n"));
    assert!(resp_a1.contains("\"finish_reason\":\"length\""));

    // 2. Bob turn 1 (buffered) with the EXACT SAME prompt: MUST NOT hit Alice's checkpoint (`restored_pos == 0`)!
    let resp_b1 = send_authed_chat(gw_addr, "bob-secret-key", "hello accord pipeline", false);
    assert!(resp_b1.starts_with("HTTP/1.1 200 OK"), "bob turn 1 failed: {resp_b1}");
    let (_, body_b1) = resp_b1.split_once("\r\n\r\n").unwrap();
    let vb: serde_json::Value = serde_json::from_str(body_b1).unwrap();
    assert_eq!(vb["choices"][0]["finish_reason"], "length");
    assert_eq!(vb["usage"]["completion_tokens"], 3);

    // 3. Alice turn 2 with matching prefix: MUST hit Alice's own checkpoint (`restored_pos > 0`)!
    let resp_a2 = send_authed_chat(gw_addr, "alice-secret-key", "hello accord pipeline", false);
    assert!(resp_a2.starts_with("HTTP/1.1 200 OK"), "alice turn 2 failed: {resp_a2}");

    let restored = backend.restored_positions();
    assert_eq!(restored.len(), 3);
    assert_eq!(restored[0], ("alice".to_string(), 0));
    assert_eq!(restored[1], ("bob".to_string(), 0), "Bob MUST miss Alice's checkpoint");
    assert!(
        restored[2].0 == "alice" && restored[2].1 > 0,
        "Alice turn 2 MUST hit her own checkpoint, got {:?}",
        restored[2]
    );

    // Inspect coordinator checkpoint index directly for distinct per-owner records & clean FinalizeTurn state.
    {
        let c = coord_handle.lock().unwrap();
        assert!(!c.is_tainted());
        assert!(c.forwarded_pos() > 0);
        assert!(c.pending_token().is_none());
        let prompt_ids = crate::cluster_backend::tokenize_rendered_text(
            "<|im_start|>user\nhello accord pipeline<|im_end|>\n<|im_start|>assistant\n",
        );
        let alice_rec = c
            .checkpoints()
            .find_longest_exact_prefix("alice", &manifest_id, 1, &prompt_ids)
            .expect("alice must have a published checkpoint");
        let bob_rec = c
            .checkpoints()
            .find_longest_exact_prefix("bob", &manifest_id, 1, &prompt_ids)
            .expect("bob must have a published checkpoint");
        assert_eq!(alice_rec.owner_id, "alice");
        assert_eq!(bob_rec.owner_id, "bob");
        assert_ne!(
            alice_rec.snapshot_id, bob_rec.snapshot_id,
            "alice and bob must have distinct snapshot IDs"
        );
        assert!(
            c.checkpoints()
                .find_longest_exact_prefix("charlie", &manifest_id, 1, &prompt_ids)
                .is_none(),
            "unrelated owner charlie must not match alice/bob checkpoints"
        );
    }

    // Cleanly shut down server & coordinator so worker exits cleanly and we assert zero worker error!
    shutdown.store(true, Ordering::Relaxed);
    srv_handle.join().unwrap();
    drop(backend);
    drop(coord_handle);
    worker_handle
        .join()
        .expect("worker thread panicked")
        .expect("worker session exited with unexpected error");
}
