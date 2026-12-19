//! End-to-end TCP <-> MockUsbTransport <-> Android-mirror loopback tests for `accord-usb-bridge`.
//!
//! Input: paired `MockUsbTransport` simulating split/coalesced USB bulk transfers.
//! Output: verification of `OPEN`/`DATA`/`CLOSE`, > 64 KiB multi-chunk transfers, stale
//! `stream_id` close isolation, `PING`/`PONG` keepalives, and all 4 `bench` sub-benchmarks.
//! Invariants: test-only module compiled exclusively under `#[cfg(test)]`.

use crate::bench::{format_bench_report, run_benchmarks};
use crate::bridge::{BridgeConfig, start_bridge};
use crate::protocol::{
    CH_CONTROL, CH_EP, CH_STAGE, FLAG_CLOSE, FLAG_DATA, FLAG_OPEN, FLAG_PING, FLAG_SINK,
    MAX_PAYLOAD_LEN, MAX_TX_PAYLOAD_LEN, MAX_TX_WIRE_LEN, MAX_USB_CHUNK, StreamDecoder,
    TunnelFrame, encode_frame, encode_frame_into,
};
use crate::transport::{
    MockUsbTransport, UsbBulkTransport, is_transient_recovery_abort, is_winusb_gen_failure,
};
use crate::winusb_io::should_retry_bulk_read_zlp;
use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Duration;

/// Simulates the Android-side `UsbTunnelService` echoing channel data and servicing `CH_CONTROL`.
struct AndroidMirrorHandle {
    sink_bytes: Arc<AtomicU64>,
    inject_close_on_open: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl AndroidMirrorHandle {
    fn spawn(device_usb: Arc<MockUsbTransport>, inject_stale_close: bool) -> Self {
        let sink_bytes = Arc::new(AtomicU64::new(0));
        let inject_close_on_open = Arc::new(AtomicBool::new(inject_stale_close));
        let sink_ref = Arc::clone(&sink_bytes);
        let inject_ref = Arc::clone(&inject_close_on_open);

        let join = thread::spawn(move || {
            let mut buf = vec![0u8; MAX_USB_CHUNK];
            let mut dec = StreamDecoder::new();
            let mut active_streams: HashMap<u8, u32> = HashMap::new();
            let mut wire = Vec::with_capacity(MAX_USB_CHUNK);

            while let Ok(n) = device_usb.read_bulk(&mut buf) {
                if n == 0 {
                    break;
                }
                dec.push(&buf[..n]);
                while let Some(frame) = dec.next_frame() {
                    if frame.channel == CH_CONTROL {
                        match frame.flags {
                            FLAG_PING => {
                                wire.clear();
                                let pong = TunnelFrame::pong(frame.payload);
                                if encode_frame_into(pong.channel, pong.flags, &pong.payload, &mut wire)
                                    .is_ok()
                                {
                                    let _ = device_usb.write_bulk(&wire);
                                }
                            }
                            FLAG_SINK => {
                                sink_ref.fetch_add(frame.payload.len() as u64, Ordering::Relaxed);
                            }
                            _ => {}
                        }
                        continue;
                    }

                    match frame.flags {
                        FLAG_OPEN => {
                            if let Some(new_id) = frame.stream_id_le() {
                                let prev = active_streams.insert(frame.channel, new_id);
                                if inject_ref.load(Ordering::Acquire)
                                    && let Some(old_id) = prev
                                {
                                    // Simulate a delayed FLAG_CLOSE for the previous stream_id!
                                    let stale = TunnelFrame::close(frame.channel, Some(old_id));
                                    if let Ok(bytes) = encode_frame(&stale) {
                                        let _ = device_usb.write_bulk(&bytes);
                                    }
                                }
                            }
                        }
                        FLAG_DATA => {
                            if active_streams.contains_key(&frame.channel) {
                                for chunk in frame.payload.chunks(MAX_PAYLOAD_LEN) {
                                    wire.clear();
                                    if encode_frame_into(frame.channel, FLAG_DATA, chunk, &mut wire)
                                        .is_ok()
                                    {
                                        let _ = device_usb.write_bulk(&wire);
                                    }
                                }
                            }
                        }
                        FLAG_CLOSE => {
                            let target = frame.stream_id_le();
                            let matches = match (active_streams.get(&frame.channel), target) {
                                (Some(&cur), Some(id)) => cur == id,
                                (Some(_), None) => true,
                                (None, _) => false,
                            };
                            if matches {
                                active_streams.remove(&frame.channel);
                            }
                        }
                        _ => {}
                    }
                }
            }
        });

        Self {
            sink_bytes,
            inject_close_on_open,
            join: Some(join),
        }
    }

    fn finish(mut self, device_usb: &MockUsbTransport) -> u64 {
        let _ = self.inject_close_on_open.load(Ordering::Relaxed);
        device_usb.abort();
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
        self.sink_bytes.load(Ordering::Relaxed)
    }
}

#[test]
fn e2e_tcp_bridge_large_multi_chunk_transfer_and_keepalive() {
    // Split mock USB writes at 4099 bytes to force partial-header & cross-chunk reassembly.
    let (host_usb, dev_usb) = MockUsbTransport::pair(Some(4099));
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), false);

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: Some(0),
        stage_port: Some(0),
        ep_port: Some(0),
        keepalive_interval: Some(Duration::from_millis(80)),
    };
    let bridge = start_bridge(host_usb, cfg, shutdown).expect("bridge must start");
    let agent_addr = bridge.bound.agent.expect("agent bound");
    let stage_addr = bridge.bound.stage.expect("stage bound");
    let ep_addr = bridge.bound.ep.expect("ep bound");

    // 1. Transfer 131,072 bytes (> 64 KiB, > 8 USB chunks) over CH_EP.
    let big_payload: Vec<u8> = (0..131_072usize)
        .map(|i| ((i.wrapping_mul(29) ^ (i >> 5)) & 0xFF) as u8)
        .collect();
    let mut ep_sock = TcpStream::connect(ep_addr).expect("connect ep");
    ep_sock
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    let mut ep_reader = ep_sock.try_clone().unwrap();
    let expected_len = big_payload.len();
    let read_thread = thread::spawn(move || {
        let mut received = vec![0u8; expected_len];
        ep_reader.read_exact(&mut received).expect("read big echo");
        received
    });
    ep_sock.write_all(&big_payload).expect("write big payload");
    let echoed = read_thread.join().unwrap();
    assert_eq!(echoed, big_payload);

    // 2. Verify CH_AGENT and CH_STAGE work concurrently on distinct channels.
    for (addr, msg) in [
        (agent_addr, b"accord-agent-rpc-check".as_slice()),
        (stage_addr, b"accord-stage-activation-check".as_slice()),
    ] {
        let mut s = TcpStream::connect(addr).expect("connect channel");
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(msg).unwrap();
        let mut reply = vec![0u8; msg.len()];
        s.read_exact(&mut reply).unwrap();
        assert_eq!(reply, msg);
    }

    // 3. Wait briefly so at least one keepalive PING -> PONG completes.
    thread::sleep(Duration::from_millis(220));
    assert!(
        bridge.pongs_received() >= 1,
        "expected keepalive PONG on CH_CONTROL"
    );

    drop(ep_sock);
    bridge.stop().expect("clean bridge stop");
    mirror.finish(&dev_usb);
}

#[test]
fn e2e_stale_close_does_not_terminate_replacement_stream() {
    let (host_usb, dev_usb) = MockUsbTransport::pair(None);
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), true);

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: None,
        ep_port: Some(0),
        keepalive_interval: None,
    };
    let bridge = start_bridge(host_usb, cfg, shutdown).expect("bridge start");
    let ep_addr = bridge.bound.ep.expect("ep bound");

    // Stream #1 opens and echoes once.
    let mut s1 = TcpStream::connect(ep_addr).expect("connect s1");
    s1.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s1.write_all(b"first-stream").unwrap();
    let mut b1 = [0u8; 12];
    s1.read_exact(&mut b1).unwrap();
    assert_eq!(&b1, b"first-stream");

    // Stream #2 connects while #1 is still open. AndroidMirror injects a stale FLAG_CLOSE(id=1).
    let mut s2 = TcpStream::connect(ep_addr).expect("connect s2");
    s2.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    thread::sleep(Duration::from_millis(80));

    // Stream #2 MUST survive the stale close of stream #1 and echo normally!
    s2.write_all(b"second-stream-alive").unwrap();
    let mut b2 = [0u8; 19];
    s2.read_exact(&mut b2).unwrap();
    assert_eq!(&b2, b"second-stream-alive");

    // Now Android explicitly sends FLAG_CLOSE for stream #2 (wildcard None or exact id=2).
    let close_active = TunnelFrame::close(crate::protocol::CH_EP, Some(2));
    dev_usb
        .write_bulk(&encode_frame(&close_active).unwrap())
        .unwrap();
    let mut eof_buf = [0u8; 8];
    let n = s2.read(&mut eof_buf).unwrap_or(0);
    assert_eq!(n, 0, "matching stream_id close must yield clean TCP EOF");

    drop(s1);
    drop(s2);
    bridge.stop().expect("clean stop");
    mirror.finish(&dev_usb);
}

#[test]
fn zlp_retry_policy_and_e2e_trailing_zlp_survival() {
    assert!(should_retry_bulk_read_zlp(0, false));
    assert!(!should_retry_bulk_read_zlp(0, true));
    assert!(!should_retry_bulk_read_zlp(512, false));
    assert!(!should_retry_bulk_read_zlp(16_384, false));

    let (host_usb, dev_usb) = MockUsbTransport::pair(None);
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), false);

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: None,
        ep_port: Some(0),
        keepalive_interval: None,
    };
    let bridge = start_bridge(host_usb, cfg, shutdown).expect("bridge must start");
    let ep_addr = bridge.bound.ep.expect("ep bound");

    let mut sock = TcpStream::connect(ep_addr).expect("connect ep");
    sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();

    // Send exact USB packet-size-multiple frames (512B, 1024B, 16384B wire = 504B, 1016B, 16376B payload)
    // interspersed with injected 0-byte ZLPs from the device side.
    for payload_len in [504usize, 1_016, MAX_PAYLOAD_LEN] {
        dev_usb.write_zlp().unwrap();
        let data: Vec<u8> = (0..payload_len).map(|i| (i % 251) as u8).collect();
        sock.write_all(&data).unwrap();
        dev_usb.write_zlp().unwrap();
        let mut echoed = vec![0u8; payload_len];
        sock.read_exact(&mut echoed).unwrap();
        assert_eq!(echoed, data);
    }

    drop(sock);
    bridge.stop().expect("clean stop after ZLPs");
    mirror.finish(&dev_usb);
}

#[test]
fn e2e_bench_suite_all_four_benchmarks() {
    let (host_usb, dev_usb) = MockUsbTransport::pair(Some(5003));
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), false);

    let report = run_benchmarks(host_usb, 12, 2).expect("bench suite must succeed");
    assert_eq!(report.ping_64b.iterations, 12);
    assert_eq!(report.ping_64b.payload_bytes_per_iter, 64);
    assert_eq!(report.ping_8192b.payload_bytes_per_iter, 8_192);
    assert_eq!(report.ping_32768b_2chunk.chunks_per_iter, 2);
    assert_eq!(
        report.ping_32768b_2chunk.payload_bytes_per_iter,
        2 * MAX_TX_PAYLOAD_LEN
    );
    assert_eq!(
        report.ping_32768b_2chunk.wire_bytes_per_iter,
        2 * MAX_TX_WIRE_LEN
    );
    assert_eq!(report.sink_stream.total_payload_bytes, 2 * 1024 * 1024);
    assert!(report.sink_stream.throughput_mb_s > 0.0);

    let text = format_bench_report(&report);
    assert!(text.contains("64B PING RTT"));
    assert!(text.contains("8192B PING RTT"));
    assert!(text.contains("32768B (2-chunk) PING RTT"));
    assert!(text.contains("Unidirectional SINK"));

    let total_sink = mirror.finish(&dev_usb);
    assert_eq!(total_sink, (2 * 1024 * 1024) as u64);
}

#[test]
fn win32_error_classifiers_match_exact_codes() {
    assert!(is_winusb_gen_failure(&anyhow::anyhow!(
        "WinUSB overlapped I/O on pipe 0x81 failed (Win32 error 31, ntstatus=0xc0000001)"
    )));
    assert!(is_winusb_gen_failure(&anyhow::anyhow!(
        "WinUsb_ReadPipe failed (Win32 error 31)"
    )));
    assert!(!is_winusb_gen_failure(&anyhow::anyhow!(
        "WinUsb_ReadPipe failed (Win32 error 310)"
    )));
    assert!(!is_winusb_gen_failure(&anyhow::anyhow!(
        "WinUsb_ReadPipe failed (Win32 error 22)"
    )));
    assert!(is_transient_recovery_abort(&anyhow::anyhow!(
        "WinUSB pipe 0x01 aborted during transient USB pipe recovery (Win32 error 995)"
    )));
    assert!(!is_transient_recovery_abort(&anyhow::anyhow!(
        "WinUsb_WritePipe failed (Win32 error 22)"
    )));
}

#[test]
fn e2e_pipe_reset_recovery_on_win32_error_31_and_budget_limit() {
    let (host_usb, dev_usb) = MockUsbTransport::pair(None);
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), false);

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: None,
        ep_port: Some(0),
        keepalive_interval: None,
    };
    let bridge = start_bridge(
        Arc::clone(&host_usb) as Arc<dyn UsbBulkTransport>,
        cfg,
        Arc::clone(&shutdown),
    )
    .expect("bridge start");
    let ep_addr = bridge.bound.ep.expect("ep bound");

    // 1. Establish stream #1 and verify normal echo.
    let mut s1 = TcpStream::connect(ep_addr).expect("connect s1");
    s1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s1.write_all(b"before-error-31").unwrap();
    let mut b1 = [0u8; 15];
    s1.read_exact(&mut b1).unwrap();
    assert_eq!(&b1, b"before-error-31");

    // Push a truncated partial header from device side so StreamDecoder holds mid-frame state,
    // then inject a simulated Win32 error 31 on host bulk IN.
    dev_usb
        .write_bulk(&[0x41, 0x55, CH_EP, FLAG_DATA, 0x10, 0x00])
        .unwrap();
    thread::sleep(Duration::from_millis(30));
    host_usb.inject_read_error(
        "WinUSB overlapped I/O on pipe 0x81 failed (Win32 error 31, ntstatus=0xc0000001)",
    );

    // Active TCP stream #1 MUST receive clean EOF (zero silent corruption).
    let mut eof_buf = [0u8; 16];
    let n = s1.read(&mut eof_buf).unwrap_or(0);
    assert_eq!(n, 0, "pipe reset recovery must close active TCP stream cleanly");
    let rec_deadline = std::time::Instant::now() + Duration::from_secs(2);
    while host_usb.recover_count() < 1 && std::time::Instant::now() < rec_deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(host_usb.recover_count(), 1);
    assert!(!shutdown.load(Ordering::Acquire));

    // Also verify a transient TX recovery abort does not tear down the bridge.
    host_usb.inject_write_error(
        "WinUSB pipe 0x01 aborted during transient USB pipe recovery (Win32 error 995)",
    );

    // 2. Reconnect fresh stream #2; decoder must be reset and data must echo cleanly.
    let s2_probe = TcpStream::connect(ep_addr).expect("connect s2 probe");
    thread::sleep(Duration::from_millis(50));
    drop(s2_probe);
    thread::sleep(Duration::from_millis(30));

    let mut s2 = TcpStream::connect(ep_addr).expect("connect s2");
    s2.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s2.write_all(b"after-pipe-recovery").unwrap();
    let mut b2 = [0u8; 19];
    s2.read_exact(&mut b2).unwrap();
    assert_eq!(&b2, b"after-pipe-recovery");
    drop(s2);

    // 3. Inject recoveries #2 and #3 (within 3/10s budget) -> bridge stays alive.
    for expected_count in [2usize, 3] {
        host_usb.inject_read_error(
            "WinUSB overlapped I/O on pipe 0x81 failed (Win32 error 31, ntstatus=0xc0000001)",
        );
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while host_usb.recover_count() < expected_count && std::time::Instant::now() < deadline {
            thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(host_usb.recover_count(), expected_count);
        assert!(!shutdown.load(Ordering::Acquire));
    }

    // Confirm bridge is still healthy after 3rd recovery.
    let mut s3 = TcpStream::connect(ep_addr).expect("connect s3");
    s3.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s3.write_all(b"third-recovery-ok").unwrap();
    let mut b3 = [0u8; 17];
    s3.read_exact(&mut b3).unwrap();
    assert_eq!(&b3, b"third-recovery-ok");
    drop(s3);

    // 4. 4th error within 10s exceeds budget -> bridge shuts down with fatal error.
    host_usb.inject_read_error(
        "WinUSB overlapped I/O on pipe 0x81 failed (Win32 error 31, ntstatus=0xc0000001)",
    );
    let err = bridge
        .wait()
        .expect_err("4th error 31 in 10s must exceed recovery budget");
    assert!(
        err.to_string().contains("recovery budget"),
        "unexpected fatal error: {err}"
    );
    assert_eq!(host_usb.recover_count(), 3);
    mirror.finish(&dev_usb);
}

#[test]
fn e2e_tx_win32_error_31_triggers_coordinated_recovery() {
    let (host_usb, dev_usb) = MockUsbTransport::pair(None);
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), false);

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: None,
        ep_port: Some(0),
        keepalive_interval: None,
    };
    let bridge = start_bridge(
        Arc::clone(&host_usb) as Arc<dyn UsbBulkTransport>,
        cfg,
        Arc::clone(&shutdown),
    )
    .expect("bridge start");
    let ep_addr = bridge.bound.ep.expect("ep bound");

    let mut s1 = TcpStream::connect(ep_addr).expect("connect s1");
    s1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s1.write_all(b"tx-warmup").unwrap();
    let mut b1 = [0u8; 9];
    s1.read_exact(&mut b1).unwrap();
    assert_eq!(&b1, b"tx-warmup");

    // Push partial garbage on IN so we also confirm usb-rx resets its decoder after a TX recovery.
    dev_usb
        .write_bulk(&[0x41, 0x55, CH_EP, FLAG_DATA, 0x20, 0x00])
        .unwrap();
    thread::sleep(Duration::from_millis(20));

    // Inject Win32 error 31 on bulk OUT, then write on s1 to trigger usb-tx failure.
    host_usb.inject_write_error(
        "WinUSB overlapped I/O on pipe 0x01 failed (Win32 error 31, ntstatus=0xc0000001)",
    );
    let _ = s1.write_all(b"trigger-tx-err31");

    let mut eof_buf = [0u8; 16];
    let n = s1.read(&mut eof_buf).unwrap_or(0);
    assert_eq!(n, 0, "TX error 31 recovery must close active TCP stream cleanly");
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while host_usb.recover_count() < 1 && std::time::Instant::now() < deadline {
        thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(host_usb.recover_count(), 1);
    assert!(!shutdown.load(Ordering::Acquire));
    drop(s1);

    // Fresh reconnect immediately succeeds with clean byte-exact echo.
    let mut s2 = TcpStream::connect(ep_addr).expect("connect s2");
    s2.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s2.write_all(b"tx-recovered-cleanly").unwrap();
    let mut b2 = [0u8; 20];
    s2.read_exact(&mut b2).unwrap();
    assert_eq!(&b2, b"tx-recovered-cleanly");
    drop(s2);

    bridge.stop().expect("clean bridge stop");
    mirror.finish(&dev_usb);
}

#[test]
fn e2e_post_recovery_reconnect_not_killed_by_stale_frames_or_close() {
    let (host_usb, dev_usb) = MockUsbTransport::pair(None);
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), false);

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: None,
        ep_port: Some(0),
        keepalive_interval: None,
    };
    let bridge = start_bridge(
        Arc::clone(&host_usb) as Arc<dyn UsbBulkTransport>,
        cfg,
        Arc::clone(&shutdown),
    )
    .expect("bridge start");
    let ep_addr = bridge.bound.ep.expect("ep bound");

    let mut s1 = TcpStream::connect(ep_addr).expect("connect s1");
    s1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s1.write_all(b"stream1-live").unwrap();
    let mut b1 = [0u8; 12];
    s1.read_exact(&mut b1).unwrap();
    assert_eq!(&b1, b"stream1-live");

    // Queue stale pre-recovery bytes from s1 right as Win32 error 31 fires on bulk IN.
    let _ = s1.write_all(&vec![0x58u8; 8192]);
    host_usb.inject_read_error(
        "WinUSB overlapped I/O on pipe 0x81 failed (Win32 error 31, ntstatus=0xc0000001)",
    );

    // Wait for s1 to see EOF, then reconnect s2 IMMEDIATELY with zero artificial sleep.
    let mut drain = [0u8; 1024];
    while matches!(s1.read(&mut drain), Ok(n) if n > 0) {}
    drop(s1);

    let mut s2 = TcpStream::connect(ep_addr).expect("connect s2 immediately");
    s2.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    // Send multiple distinct messages on s2 to verify no stale pre-recovery bytes leak in
    // and no wildcard FLAG_CLOSE tears down s2 on the Android side.
    for msg in [b"post-recovery-msg-1".as_slice(), b"post-recovery-msg-2".as_slice()] {
        s2.write_all(msg).unwrap();
        let mut got = vec![0u8; msg.len()];
        s2.read_exact(&mut got).expect("s2 must stay alive and clean");
        assert_eq!(got, msg);
    }

    drop(s2);
    bridge.stop().expect("clean bridge stop");
    mirror.finish(&dev_usb);
}

#[test]
fn e2e_stop_does_not_stall_on_detached_gracefully_closed_writer() {
    let (host_usb, dev_usb) = MockUsbTransport::pair(None);
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), false);

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: Some(0),
        ep_port: None,
        keepalive_interval: None,
    };
    let bridge = start_bridge(
        Arc::clone(&host_usb) as Arc<dyn UsbBulkTransport>,
        cfg,
        shutdown,
    )
    .expect("bridge start");
    let stage_addr = bridge.bound.stage.expect("stage bound");

    // Slow client never reads; push ~2 MiB so tcp-tx is blocked in write_all while draining,
    // then send FLAG_CLOSE to detach it gracefully from ChannelTable::slots.
    let slow = TcpStream::connect(stage_addr).expect("connect slow stage");
    thread::sleep(Duration::from_millis(40));
    let chunk = encode_frame(&TunnelFrame::data(CH_STAGE, vec![0xCD; MAX_PAYLOAD_LEN])).unwrap();
    for _ in 0..160 {
        dev_usb.write_bulk(&chunk).unwrap();
    }
    dev_usb
        .write_bulk(&encode_frame(&TunnelFrame::close(CH_STAGE, None)).unwrap())
        .unwrap();
    thread::sleep(Duration::from_millis(40));

    let t0 = std::time::Instant::now();
    bridge.stop().expect("clean bridge stop");
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "bridge.stop() stalled for {:?} on detached draining writer",
        t0.elapsed()
    );
    drop(slow);
    mirror.finish(&dev_usb);
}

#[test]
fn e2e_slow_tcp_client_never_blocks_usb_rx_or_other_channels() {
    let (host_usb, dev_usb) = MockUsbTransport::pair(None);
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), false);

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: Some(0),
        ep_port: Some(0),
        keepalive_interval: None,
    };
    let bridge = start_bridge(Arc::clone(&host_usb) as Arc<dyn UsbBulkTransport>, cfg, shutdown)
        .expect("bridge start");
    let stage_addr = bridge.bound.stage.expect("stage bound");
    let ep_addr = bridge.bound.ep.expect("ep bound");

    // Slow client connects to CH_STAGE and NEVER calls read().
    let slow_stage = TcpStream::connect(stage_addr).expect("connect slow stage");
    thread::sleep(Duration::from_millis(50));

    // Flood 420 * 16 KiB (~6.8 MiB) of inbound FLAG_DATA on CH_STAGE directly from the USB side
    // so both the kernel TCP send buffer and the 256-slot per-stream queue saturate.
    let full_chunk = TunnelFrame::data(CH_STAGE, vec![0xAB; MAX_PAYLOAD_LEN]);
    let wire_chunk = encode_frame(&full_chunk).unwrap();
    for _ in 0..420 {
        dev_usb.write_bulk(&wire_chunk).unwrap();
    }

    // Meanwhile CH_EP MUST remain responsive and echo immediately without waiting on CH_STAGE.
    let mut fast_ep = TcpStream::connect(ep_addr).expect("connect fast ep");
    fast_ep
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    fast_ep.write_all(b"ep-not-stalled").unwrap();
    let mut reply = [0u8; 14];
    fast_ep
        .read_exact(&mut reply)
        .expect("CH_EP must not be blocked by slow CH_STAGE client");
    assert_eq!(&reply, b"ep-not-stalled");

    drop(fast_ep);
    drop(slow_stage);
    bridge.stop().expect("clean bridge stop");
    mirror.finish(&dev_usb);
}

#[test]
fn e2e_failed_pipe_recovery_aborts_cleanly() {
    let (host_usb, dev_usb) = MockUsbTransport::pair(None);
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), false);
    host_usb.set_fail_recover(true);

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: None,
        ep_port: Some(0),
        keepalive_interval: None,
    };
    let bridge = start_bridge(
        Arc::clone(&host_usb) as Arc<dyn UsbBulkTransport>,
        cfg,
        Arc::clone(&shutdown),
    )
    .expect("bridge start");

    host_usb.inject_read_error(
        "WinUSB overlapped I/O on pipe 0x81 failed (Win32 error 31, ntstatus=0xc0000001)",
    );
    let err = bridge
        .wait()
        .expect_err("failed recover_pipes must return fatal error");
    assert!(
        err.to_string().contains("pipe recovery failed"),
        "unexpected error: {err}"
    );
    assert_eq!(host_usb.recover_count(), 1);
    mirror.finish(&dev_usb);
}

#[test]
fn tx_wire_cap_avoids_usb_packet_multiples_and_coalescing_never_strands_frames() {
    assert_eq!(MAX_TX_WIRE_LEN, 16_383);
    assert_eq!(MAX_TX_PAYLOAD_LEN, 16_375);
    assert_ne!(MAX_TX_WIRE_LEN % 512, 0);
    assert_ne!(MAX_TX_WIRE_LEN % 1024, 0);

    // Custom recording transport that captures every host bulk OUT write size while delegating
    // to a paired MockUsbTransport.
    struct RecordingTransport {
        inner: Arc<MockUsbTransport>,
        write_sizes: std::sync::Mutex<Vec<usize>>,
    }

    impl UsbBulkTransport for RecordingTransport {
        fn read_bulk(&self, buf: &mut [u8]) -> anyhow::Result<usize> {
            self.inner.read_bulk(buf)
        }
        fn write_bulk(&self, data: &[u8]) -> anyhow::Result<()> {
            self.write_sizes.lock().unwrap().push(data.len());
            self.inner.write_bulk(data)
        }
        fn flush_out(&self) -> anyhow::Result<()> {
            self.inner.flush_out()
        }
        fn abort(&self) {
            self.inner.abort()
        }
        fn label(&self) -> String {
            self.inner.label()
        }
    }

    let (host_inner, dev_usb) = MockUsbTransport::pair(None);
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), false);
    let rec = Arc::new(RecordingTransport {
        inner: host_inner,
        write_sizes: std::sync::Mutex::new(Vec::new()),
    });

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: None,
        ep_port: Some(0),
        keepalive_interval: None,
    };
    let bridge = start_bridge(
        Arc::clone(&rec) as Arc<dyn UsbBulkTransport>,
        cfg,
        shutdown,
    )
    .expect("bridge start");
    let ep_addr = bridge.bound.ep.expect("ep bound");

    // Stream 64 KiB + an odd tail (forces multiple max-size chunks + boundary deferred frames).
    let payload: Vec<u8> = (0..(65_536 + 777)).map(|i| ((i * 13) & 0xFF) as u8).collect();
    let mut sock = TcpStream::connect(ep_addr).expect("connect ep");
    sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let mut reader = sock.try_clone().unwrap();
    let expected_len = payload.len();
    let rx_thread = thread::spawn(move || {
        let mut got = vec![0u8; expected_len];
        reader.read_exact(&mut got).expect("all bytes must echo without stranding");
        got
    });
    sock.write_all(&payload).unwrap();
    let echoed = rx_thread.join().unwrap();
    assert_eq!(echoed, payload);

    // Every host bulk OUT write must be <= MAX_TX_WIRE_LEN (16,383 B), never 16,384 B.
    let sizes = rec.write_sizes.lock().unwrap().clone();
    assert!(!sizes.is_empty());
    assert!(
        sizes.iter().all(|&sz| sz <= MAX_TX_WIRE_LEN),
        "found host bulk OUT write exceeding MAX_TX_WIRE_LEN ({MAX_TX_WIRE_LEN}): {sizes:?}"
    );

    drop(sock);
    bridge.stop().expect("clean stop");
    mirror.finish(&dev_usb);
}

#[cfg(windows)]
#[test]
fn tcp_tune_sets_delayed_ack_and_socket_buffers_on_windows() {
    use crate::tcp_tune::{DelayedAckTuning, tune_low_latency};
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let client = TcpStream::connect(addr).unwrap();
    let (server, _) = listener.accept().unwrap();
    assert_eq!(tune_low_latency(&client), DelayedAckTuning::Applied);
    assert_eq!(tune_low_latency(&server), DelayedAckTuning::Applied);
}

#[test]
fn short_packet_pad_and_512b_multiple_boundaries_4096_8192_16384() {
    use crate::protocol::{
        HEADER_LEN, SHORT_PACKET_PAD_FRAME, USB_HIGH_SPEED_PACKET_LEN,
        append_short_packet_pad_if_needed,
    };

    // 1. Direct helper checks on exact 512 B, 4096 B, 8192 B, 16384 B, and 65024 B wire frames.
    for wire_len in [512usize, 4_096, 8_192, 16_384, 65_024] {
        let mut wire = Vec::with_capacity(wire_len + HEADER_LEN);
        if wire_len <= MAX_USB_CHUNK {
            let payload = vec![0x5Au8; wire_len - HEADER_LEN];
            encode_frame_into(CH_EP, FLAG_DATA, &payload, &mut wire).unwrap();
        } else {
            // Build a multi-frame batch summing to exact 65,024 B (127 * 512 B).
            let mut rem = wire_len;
            while rem > 0 {
                let take_wire = rem.min(16_384);
                let payload = vec![0x3Cu8; take_wire - HEADER_LEN];
                encode_frame_into(CH_EP, FLAG_DATA, &payload, &mut wire).unwrap();
                rem -= take_wire;
            }
        }
        assert_eq!(wire.len(), wire_len);
        assert_eq!(wire.len() % USB_HIGH_SPEED_PACKET_LEN, 0);
        assert!(append_short_packet_pad_if_needed(&mut wire));
        assert_eq!(wire.len(), wire_len + HEADER_LEN);
        assert_ne!(wire.len() % USB_HIGH_SPEED_PACKET_LEN, 0);
        assert_eq!(&wire[wire_len..], &SHORT_PACKET_PAD_FRAME);

        // Calling a second time must be a no-op since len % 512 == 8.
        assert!(!append_short_packet_pad_if_needed(&mut wire));

        // Zero-copy StreamDecoder::feed_with must decode all data frames + trailing empty SINK.
        let mut dec = StreamDecoder::new();
        let mut decoded_data_bytes = 0usize;
        let mut sink_frames = 0usize;
        dec.feed_with(&wire, |ch, flags, payload| {
            if ch == CH_CONTROL && flags == FLAG_SINK {
                assert!(payload.is_empty());
                sink_frames += 1;
            } else {
                assert_eq!(ch, CH_EP);
                assert_eq!(flags, FLAG_DATA);
                decoded_data_bytes += payload.len();
            }
        });
        assert_eq!(sink_frames, 1);
        assert!(decoded_data_bytes > 0);
        assert_eq!(dec.buffered_len(), 0);
        assert_eq!(dec.resync_discarded_bytes(), 0);
    }

    // 2. End-to-end bridge test across exact 512 B / 4096 B / 8192 B / 16384 B wire boundaries.
    struct RecordingTransport {
        inner: Arc<MockUsbTransport>,
        write_sizes: std::sync::Mutex<Vec<usize>>,
    }

    impl UsbBulkTransport for RecordingTransport {
        fn read_bulk(&self, buf: &mut [u8]) -> anyhow::Result<usize> {
            self.inner.read_bulk(buf)
        }
        fn write_bulk(&self, data: &[u8]) -> anyhow::Result<()> {
            self.write_sizes.lock().unwrap().push(data.len());
            self.inner.write_bulk(data)
        }
        fn flush_out(&self) -> anyhow::Result<()> {
            self.inner.flush_out()
        }
        fn abort(&self) {
            self.inner.abort()
        }
        fn label(&self) -> String {
            self.inner.label()
        }
    }

    let (host_inner, dev_usb) = MockUsbTransport::pair(None);
    let mirror = AndroidMirrorHandle::spawn(Arc::clone(&dev_usb), false);
    let rec = Arc::new(RecordingTransport {
        inner: host_inner,
        write_sizes: std::sync::Mutex::new(Vec::new()),
    });

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: None,
        ep_port: Some(0),
        keepalive_interval: None,
    };
    let bridge = start_bridge(
        Arc::clone(&rec) as Arc<dyn UsbBulkTransport>,
        cfg,
        shutdown,
    )
    .expect("bridge start");
    let ep_addr = bridge.bound.ep.expect("ep bound");

    let mut sock = TcpStream::connect(ep_addr).expect("connect ep");
    sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();

    // Test exact wire multiples of 512 B: 512 B (504), 4096 B (4088), 8192 B (8184), 16384 B (16376).
    for payload_len in [504usize, 4_088, 8_184, 16_376] {
        let data: Vec<u8> = (0..payload_len)
            .map(|i| ((i.wrapping_mul(37) ^ payload_len) & 0xFF) as u8)
            .collect();
        sock.write_all(&data).unwrap();
        let mut echoed = vec![0u8; payload_len];
        sock.read_exact(&mut echoed)
            .unwrap_or_else(|e| panic!("echo failed for payload_len={payload_len}: {e}"));
        assert_eq!(echoed, data, "payload mismatch for payload_len={payload_len}");
    }

    // Also test device -> host 4096 B / 8192 B / 16384 B frames padded with 8 B FLAG_SINK
    // (simulating Android UsbTxBatcher short-packet termination over 64 KiB WinUSB IN reads).
    for wire_len in [4_096usize, 8_192, 16_384] {
        let payload_len = wire_len - HEADER_LEN;
        let payload: Vec<u8> = (0..payload_len).map(|i| ((i * 19 + 3) & 0xFF) as u8).collect();
        let mut wire = Vec::with_capacity(wire_len + HEADER_LEN);
        encode_frame_into(CH_EP, FLAG_DATA, &payload, &mut wire).unwrap();
        assert!(append_short_packet_pad_if_needed(&mut wire));
        dev_usb.write_bulk(&wire).unwrap();
        let mut received = vec![0u8; payload_len];
        sock.read_exact(&mut received).unwrap();
        assert_eq!(received, payload);
    }

    // Verify no host bulk OUT transfer ever landed on a 512 B packet multiple.
    let sizes = rec.write_sizes.lock().unwrap().clone();
    assert!(!sizes.is_empty());
    assert!(
        sizes
            .iter()
            .all(|&sz| sz <= MAX_TX_WIRE_LEN && sz % USB_HIGH_SPEED_PACKET_LEN != 0),
        "found host bulk OUT write on 512 B multiple or > MAX_TX_WIRE_LEN: {sizes:?}"
    );

    drop(sock);
    bridge.stop().expect("clean stop");
    mirror.finish(&dev_usb);
}

#[cfg(windows)]
#[test]
fn windows_thread_priority_helpers_succeed_on_spawned_threads() {
    use crate::priority::{boost_tcp_io_thread, boost_usb_io_thread};

    let usb_ok = thread::spawn(boost_usb_io_thread).join().unwrap();
    let tcp_ok = thread::spawn(boost_tcp_io_thread).join().unwrap();
    assert!(usb_ok, "expected THREAD_PRIORITY_HIGHEST boost to succeed");
    assert!(
        tcp_ok,
        "expected THREAD_PRIORITY_ABOVE_NORMAL boost to succeed"
    );
}

#[test]
fn e2e_flag_close_evicts_rx_cache_and_delivers_tcp_fin() {
    let (host_usb, dev_usb) = MockUsbTransport::pair(None);
    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: Some(0),
        ep_port: None,
        keepalive_interval: None,
    };
    let bridge = start_bridge(host_usb, cfg, shutdown).expect("bridge must start");
    let stage_addr = bridge.bound.stage.expect("stage bound");

    let mut sock = TcpStream::connect(stage_addr).expect("connect stage");
    sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();

    // Read the initial FLAG_OPEN frame to learn the assigned stream_id.
    let mut raw = vec![0u8; MAX_USB_CHUNK];
    let mut dec = StreamDecoder::new();
    let stream_id = loop {
        let n = dev_usb.read_bulk(&mut raw).expect("read FLAG_OPEN");
        dec.push(&raw[..n]);
        if let Some(frame) = dec.next_frame()
            && frame.channel == CH_STAGE
            && frame.flags == FLAG_OPEN
        {
            break frame.stream_id_le().expect("stream_id in FLAG_OPEN");
        }
    };

    // Send FLAG_DATA to populate RxChannelCache, followed by FLAG_CLOSE with no further frames.
    let payload = b"final-before-close";
    let data_wire = encode_frame(&TunnelFrame::data(CH_STAGE, payload.to_vec())).unwrap();
    let close_wire = encode_frame(&TunnelFrame::close(CH_STAGE, Some(stream_id))).unwrap();
    dev_usb.write_bulk(&data_wire).unwrap();
    dev_usb.write_bulk(&close_wire).unwrap();

    // Host TCP client must receive all queued bytes and then EOF (TCP FIN) promptly without hanging.
    let mut all = Vec::new();
    sock.read_to_end(&mut all)
        .expect("TCP client should observe clean EOF after FLAG_CLOSE");
    assert_eq!(all, payload);

    drop(sock);
    dev_usb.abort();
    bridge.stop().expect("clean stop");
}

#[test]
fn rx_channel_cache_invalidate_and_clear_all_drop_senders() {
    use crate::channel_writer::{ChannelTable, RxChannelCache};
    use crate::protocol::CH_AGENT;
    use std::net::TcpListener;
    use std::sync::mpsc;

    let table = Arc::new(ChannelTable::default());
    let shutdown = Arc::new(AtomicBool::new(false));
    let (usb_tx, _usb_rx) = mpsc::sync_channel(8);

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let mut client = TcpStream::connect(addr).unwrap();
    client.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    let (server, _) = listener.accept().unwrap();

    let (sid, _, _) = table.open_stream(CH_AGENT, 0, server, usb_tx, Arc::clone(&shutdown));
    let mut cache = RxChannelCache::new();
    assert_eq!(cache.enqueue(&table, CH_AGENT, b"hi".to_vec()), None);

    // Mismatched stream_id must not evict the active sender.
    cache.invalidate_channel(CH_AGENT, Some(sid + 99));
    assert_eq!(cache.enqueue(&table, CH_AGENT, b"!".to_vec()), None);

    // Detach from table; clear_all drops the last cached sender so tcp-tx emits TCP FIN.
    assert_eq!(table.close_stream_graceful(CH_AGENT, Some(sid)), Some(sid));
    cache.clear_all();

    let mut received = Vec::new();
    client
        .read_to_end(&mut received)
        .expect("clear_all must drop cached SyncSender and close TCP stream");
    assert_eq!(received, b"hi!");

    shutdown.store(true, Ordering::Release);
    table.join_writers();
}

#[test]
fn outbound_tx_filter_drops_stale_stream_data_after_close_and_open() {
    use crate::bridge_tx::{record_outbound_frame, should_send_outbound};
    use crate::protocol::CH_AGENT;
    use crate::recovery::{QueuedFrame, make_barrier_ping, parse_barrier_pong};

    let mut open_ids: [Option<u32>; 3] = [None, None, None];

    let data_ep_1 = QueuedFrame::data(0, 1, TunnelFrame::data(CH_EP, b"s1".to_vec()));
    let data_ep_2 = QueuedFrame::data(0, 2, TunnelFrame::data(CH_EP, b"s2".to_vec()));
    let data_ep_untagged = QueuedFrame::control(0, TunnelFrame::data(CH_EP, b"??".to_vec()));
    let data_agent_1 = QueuedFrame::data(0, 1, TunnelFrame::data(CH_AGENT, b"a1".to_vec()));
    let open_ep_1 = QueuedFrame::control(0, TunnelFrame::open(CH_EP, 1));
    let open_ep_2 = QueuedFrame::control(0, TunnelFrame::open(CH_EP, 2));
    let open_agent_1 = QueuedFrame::control(0, TunnelFrame::open(CH_AGENT, 1));
    let stale_close = QueuedFrame::control(0, TunnelFrame::close(CH_EP, Some(99)));
    let close_ep_1 = QueuedFrame::control(0, TunnelFrame::close(CH_EP, Some(1)));

    // Before FLAG_OPEN, all DATA frames on CH_EP are rejected.
    assert!(!should_send_outbound(&open_ids, &data_ep_1));
    assert!(!should_send_outbound(&open_ids, &data_ep_untagged));

    // Open stream 1 on CH_EP; only stream_id=1 passes.
    assert!(should_send_outbound(&open_ids, &open_ep_1));
    record_outbound_frame(&mut open_ids, &open_ep_1);
    assert!(should_send_outbound(&open_ids, &data_ep_1));
    assert!(!should_send_outbound(&open_ids, &data_ep_2));
    assert!(!should_send_outbound(&open_ids, &data_ep_untagged));

    // Mismatched FLAG_CLOSE leaves stream 1 active.
    record_outbound_frame(&mut open_ids, &stale_close);
    assert!(should_send_outbound(&open_ids, &data_ep_1));

    // Open CH_AGENT stream 1 independently.
    record_outbound_frame(&mut open_ids, &open_agent_1);
    assert!(should_send_outbound(&open_ids, &data_agent_1));

    // Closing CH_EP stream 1 drops late DATA(1) without affecting CH_AGENT.
    record_outbound_frame(&mut open_ids, &close_ep_1);
    assert!(!should_send_outbound(&open_ids, &data_ep_1));
    assert!(should_send_outbound(&open_ids, &data_agent_1));

    // Opening CH_EP stream 2 accepts DATA(2) and keeps dropping stale DATA(1).
    record_outbound_frame(&mut open_ids, &open_ep_2);
    assert!(!should_send_outbound(&open_ids, &data_ep_1));
    assert!(should_send_outbound(&open_ids, &data_ep_2));

    // Barrier PING/PONG helper distinguishes 12-byte barrier tokens from 4-byte keepalives.
    let ping = make_barrier_ping(0x0102_0304);
    assert_eq!(ping.channel, CH_CONTROL);
    assert_eq!(ping.flags, FLAG_PING);
    assert_eq!(parse_barrier_pong(&ping.payload), Some(0x0102_0304));
    assert_eq!(parse_barrier_pong(&42u32.to_le_bytes()), None);
}

#[test]
fn e2e_reconnect_barrier_drains_stale_inbound_data_before_opening_next_stream() {
    let (host_usb, dev_usb) = MockUsbTransport::pair(None);
    let dev_ref = Arc::clone(&dev_usb);
    let saw_barrier_ping = Arc::new(AtomicBool::new(false));
    let saw_barrier_ref = Arc::clone(&saw_barrier_ping);

    let dev_thread = thread::spawn(move || {
        let mut buf = vec![0u8; MAX_USB_CHUNK];
        let mut dec = StreamDecoder::new();
        let mut active_stream: Option<u32> = None;
        let mut wire = Vec::with_capacity(MAX_USB_CHUNK);

        while let Ok(n) = dev_ref.read_bulk(&mut buf) {
            if n == 0 {
                break;
            }
            dec.push(&buf[..n]);
            while let Some(frame) = dec.next_frame() {
                if frame.channel == CH_CONTROL && frame.flags == FLAG_PING {
                    if frame.payload.len() == 12 {
                        saw_barrier_ref.store(true, Ordering::Release);
                    }
                    wire.clear();
                    if encode_frame_into(CH_CONTROL, crate::protocol::FLAG_PONG, &frame.payload, &mut wire)
                        .is_ok()
                    {
                        let _ = dev_ref.write_bulk(&wire);
                    }
                    continue;
                }
                if frame.channel != CH_EP {
                    continue;
                }
                match frame.flags {
                    FLAG_OPEN => {
                        active_stream = frame.stream_id_le();
                    }
                    FLAG_CLOSE => {
                        if frame.stream_id_le() == Some(1) {
                            // Inject stale queued inbound DATA from stream 1 right before
                            // replying to the reconnect barrier PING.
                            let stale = encode_frame(&TunnelFrame::data(
                                CH_EP,
                                b"STALE-FROM-S1".to_vec(),
                            ))
                            .unwrap();
                            let _ = dev_ref.write_bulk(&stale);
                        }
                        if frame.stream_id_le().is_none() || frame.stream_id_le() == active_stream {
                            active_stream = None;
                        }
                    }
                    FLAG_DATA => {
                        if active_stream.is_some() {
                            wire.clear();
                            if encode_frame_into(CH_EP, FLAG_DATA, &frame.payload, &mut wire).is_ok() {
                                let _ = dev_ref.write_bulk(&wire);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    });

    let shutdown = Arc::new(AtomicBool::new(false));
    let cfg = BridgeConfig {
        bind_ip: "127.0.0.1".to_string(),
        agent_port: None,
        stage_port: None,
        ep_port: Some(0),
        keepalive_interval: None,
    };
    let bridge = start_bridge(host_usb, cfg, shutdown).expect("bridge must start");
    let ep_addr = bridge.bound.ep.expect("ep bound");

    // Stream 1 connects and echoes normally.
    let mut s1 = TcpStream::connect(ep_addr).expect("connect s1");
    s1.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s1.write_all(b"s1-ok").unwrap();
    let mut b1 = [0u8; 5];
    s1.read_exact(&mut b1).unwrap();
    assert_eq!(&b1, b"s1-ok");

    // Stream 2 connects immediately while stream 1 is still active. The host must drain
    // stale DATA from stream 1 behind the PING/PONG barrier before opening stream 2.
    let mut s2 = TcpStream::connect(ep_addr).expect("connect s2");
    s2.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    s2.write_all(b"s2-clean-echo").unwrap();
    let mut b2 = [0u8; 13];
    s2.read_exact(&mut b2).unwrap();
    assert_eq!(&b2, b"s2-clean-echo");

    assert!(
        saw_barrier_ping.load(Ordering::Acquire),
        "expected reconnect stream-drain barrier PING"
    );
    assert_eq!(
        bridge.pongs_received(),
        0,
        "barrier PONG must not increment keepalive pong counter"
    );

    drop(s1);
    drop(s2);
    bridge.stop().expect("clean bridge stop");
    dev_usb.abort();
    let _ = dev_thread.join();
}
