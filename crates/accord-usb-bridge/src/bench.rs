//! Real USB bulk latency and throughput benchmark suite over the AOA tunnel.
//!
//! Input: an open `UsbBulkTransport`, iteration count (`iters`), and sink volume (`load_mib`).
//! Output: structured `BenchReport` with p50/p95/p99 RTT and MB/s across 4 benchmarks:
//! 1. 64 B `FLAG_PING` RTT
//! 2. 8,192 B `FLAG_PING` RTT (Decode `ExpertEval` proxy)
//! 3. 32,768 B wire / 2-chunk `FLAG_PING` RTT (small-batch `ExpertEval` proxy)
//! 4. `load_mib` MiB unidirectional `FLAG_SINK` stream + `FLAG_PING` barrier (`ExpertLoad` proxy).
//! Invariants: validates byte-for-byte `FLAG_PONG` payload echo integrity on every RTT sample.

use crate::protocol::{
    CH_CONTROL, FLAG_PING, FLAG_PONG, FLAG_SINK, MAX_TX_PAYLOAD_LEN, MAX_USB_CHUNK, StreamDecoder,
    TunnelFrame, encode_frame_into,
};
use crate::transport::UsbBulkTransport;
use anyhow::{Result, bail};
use serde::Serialize;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Latency percentiles and effective throughput for one `FLAG_PING` / `FLAG_PONG` benchmark.
#[derive(Clone, Debug, Serialize)]
pub struct RttBenchResult {
    pub name: String,
    pub iterations: usize,
    pub chunks_per_iter: usize,
    pub payload_bytes_per_iter: usize,
    pub wire_bytes_per_iter: usize,
    pub min_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub mean_rtt_mb_s: f64,
}

/// Throughput result for unidirectional `FLAG_SINK` streaming + `FLAG_PING` barrier.
#[derive(Clone, Debug, Serialize)]
pub struct SinkBenchResult {
    pub total_payload_bytes: usize,
    pub chunks_sent: usize,
    pub elapsed_ms: f64,
    pub throughput_mb_s: f64,
    pub throughput_mib_s: f64,
}

/// Combined report returned by `run_benchmarks`.
#[derive(Clone, Debug, Serialize)]
pub struct BenchReport {
    pub transport_label: String,
    pub ping_64b: RttBenchResult,
    pub ping_8192b: RttBenchResult,
    pub ping_32768b_2chunk: RttBenchResult,
    pub sink_stream: SinkBenchResult,
}

/// Execute all 4 AOA USB bulk benchmarks sequentially over `transport`.
pub fn run_benchmarks(
    transport: Arc<dyn UsbBulkTransport>,
    iters: usize,
    load_mib: usize,
) -> Result<BenchReport> {
    let iters = iters.max(1);
    let load_mib = load_mib.max(1);
    let mut decoder = StreamDecoder::new();
    let mut rx_buf = vec![0u8; MAX_USB_CHUNK];

    // Warm up the USB bulk endpoints and peer thread before timing.
    for w in 0..4u32 {
        let payload = w.to_le_bytes().to_vec();
        send_and_expect_pong(
            transport.as_ref(),
            &payload,
            &mut decoder,
            &mut rx_buf,
        )?;
    }

    let ping_64b = bench_ping_rtt(
        "64B PING RTT",
        transport.as_ref(),
        iters,
        64,
        1,
        &mut decoder,
        &mut rx_buf,
    )?;
    let ping_8192b = bench_ping_rtt(
        "8192B PING RTT (Decode ExpertEval proxy)",
        transport.as_ref(),
        iters,
        8_192,
        1,
        &mut decoder,
        &mut rx_buf,
    )?;
    // Two ZLP-free bulk OUT chunks = 2 * 16,383 B wire (2 * 16,375 B = 32,750 B payload).
    let ping_32768b_2chunk = bench_ping_rtt(
        "32768B (2-chunk) PING RTT (Batch ExpertEval proxy)",
        transport.as_ref(),
        iters,
        MAX_TX_PAYLOAD_LEN,
        2,
        &mut decoder,
        &mut rx_buf,
    )?;
    let sink_stream = bench_sink_stream(
        transport.as_ref(),
        load_mib,
        &mut decoder,
        &mut rx_buf,
    )?;

    Ok(BenchReport {
        transport_label: transport.label(),
        ping_64b,
        ping_8192b,
        ping_32768b_2chunk,
        sink_stream,
    })
}

/// Format a human-readable summary table for terminal output.
pub fn format_bench_report(r: &BenchReport) -> String {
    let mut out = String::new();
    out.push_str(&format!("Transport: {}\n", r.transport_label));
    out.push_str("--------------------------------------------------------------------------------\n");
    for item in [&r.ping_64b, &r.ping_8192b, &r.ping_32768b_2chunk] {
        out.push_str(&format!(
            "{} (n={}, payload={} B, wire={} B, {} chunk(s)):\n  \
             min={:.3} ms  p50={:.3} ms  p95={:.3} ms  p99={:.3} ms  max={:.3} ms  \
             roundtrip={:.2} MB/s\n",
            item.name,
            item.iterations,
            item.payload_bytes_per_iter,
            item.wire_bytes_per_iter,
            item.chunks_per_iter,
            item.min_ms,
            item.p50_ms,
            item.p95_ms,
            item.p99_ms,
            item.max_ms,
            item.mean_rtt_mb_s,
        ));
    }
    out.push_str(&format!(
        "Unidirectional SINK + PING barrier ({} bytes, {} chunks):\n  \
         elapsed={:.2} ms  throughput={:.2} MB/s ({:.2} MiB/s)\n",
        r.sink_stream.total_payload_bytes,
        r.sink_stream.chunks_sent,
        r.sink_stream.elapsed_ms,
        r.sink_stream.throughput_mb_s,
        r.sink_stream.throughput_mib_s,
    ));
    out
}

fn bench_ping_rtt(
    name: &str,
    transport: &dyn UsbBulkTransport,
    iters: usize,
    chunk_payload_len: usize,
    chunks_per_iter: usize,
    decoder: &mut StreamDecoder,
    rx_buf: &mut [u8],
) -> Result<RttBenchResult> {
    let mut samples_us: Vec<f64> = Vec::with_capacity(iters);
    let mut payloads: Vec<Vec<u8>> = (0..chunks_per_iter)
        .map(|c| {
            (0..chunk_payload_len)
                .map(|i| ((i.wrapping_mul(31) + c * 17) & 0xFF) as u8)
                .collect()
        })
        .collect();
    let mut wire_buf = Vec::with_capacity(MAX_USB_CHUNK);

    let total_start = Instant::now();
    for iter in 0..iters {
        for (c_idx, p) in payloads.iter_mut().enumerate() {
            if p.len() >= 8 {
                p[0..4].copy_from_slice(&(iter as u32).to_le_bytes());
                p[4..8].copy_from_slice(&(c_idx as u32).to_le_bytes());
            } else if p.len() >= 4 {
                p[0..4].copy_from_slice(&(iter as u32).to_le_bytes());
            }
        }

        let t0 = Instant::now();
        // Pipelined write_bulk submits all chunks immediately so multi-chunk TX overlaps RX
        // against the pre-armed 4-slot WinUSB IN ring.
        for p in &payloads {
            wire_buf.clear();
            encode_frame_into(CH_CONTROL, FLAG_PING, p, &mut wire_buf)?;
            transport.write_bulk(&wire_buf)?;
        }
        for expected in &payloads {
            let reply = read_next_pong(transport, decoder, rx_buf)?;
            if reply.payload != *expected {
                bail!(
                    "{name}: PONG payload mismatch on iter {iter} \
                     (expected {} bytes, got {} bytes)",
                    expected.len(),
                    reply.payload.len()
                );
            }
        }
        samples_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    transport.flush_out()?;
    let total_elapsed = total_start.elapsed().as_secs_f64().max(1e-9);

    samples_us.sort_by(|a, b| a.total_cmp(b));
    let payload_bytes = chunk_payload_len * chunks_per_iter;
    let wire_bytes = (chunk_payload_len + 8) * chunks_per_iter;
    // Bidirectional bytes moved per iteration (request + echo reply).
    let total_bytes_moved = (payload_bytes * 2 * iters) as f64;
    let mean_rtt_mb_s = (total_bytes_moved / total_elapsed) / 1_000_000.0;

    Ok(RttBenchResult {
        name: name.to_string(),
        iterations: iters,
        chunks_per_iter,
        payload_bytes_per_iter: payload_bytes,
        wire_bytes_per_iter: wire_bytes,
        min_ms: samples_us[0] / 1_000.0,
        p50_ms: percentile(&samples_us, 0.50) / 1_000.0,
        p95_ms: percentile(&samples_us, 0.95) / 1_000.0,
        p99_ms: percentile(&samples_us, 0.99) / 1_000.0,
        max_ms: *samples_us.last().unwrap() / 1_000.0,
        mean_rtt_mb_s,
    })
}

fn bench_sink_stream(
    transport: &dyn UsbBulkTransport,
    load_mib: usize,
    decoder: &mut StreamDecoder,
    rx_buf: &mut [u8],
) -> Result<SinkBenchResult> {
    let total_bytes = load_mib * 1024 * 1024;
    let full_payload = vec![0x5Au8; MAX_TX_PAYLOAD_LEN];
    let mut full_wire = Vec::with_capacity(MAX_USB_CHUNK);
    encode_frame_into(CH_CONTROL, FLAG_SINK, &full_payload, &mut full_wire)?;

    let mut remaining = total_bytes;
    let mut chunks_sent = 0usize;
    let mut tail_wire = Vec::with_capacity(MAX_USB_CHUNK);

    let t0 = Instant::now();
    while remaining > 0 {
        if remaining >= MAX_TX_PAYLOAD_LEN {
            transport.write_bulk(&full_wire)?;
            remaining -= MAX_TX_PAYLOAD_LEN;
        } else {
            tail_wire.clear();
            encode_frame_into(CH_CONTROL, FLAG_SINK, &full_payload[..remaining], &mut tail_wire)?;
            transport.write_bulk(&tail_wire)?;
            remaining = 0;
        }
        chunks_sent += 1;
    }

    // Flush all pipelined host OUT slots and await barrier PONG so the device has drained
    // every preceding SINK frame before stopping the timer.
    let barrier = b"SINKDONE".to_vec();
    send_and_expect_pong(transport, &barrier, decoder, rx_buf)?;
    let elapsed: Duration = t0.elapsed();
    let secs = elapsed.as_secs_f64().max(1e-9);
    let mb_s = (total_bytes as f64 / secs) / 1_000_000.0;
    let mib_s = (total_bytes as f64 / secs) / (1024.0 * 1024.0);

    Ok(SinkBenchResult {
        total_payload_bytes: total_bytes,
        chunks_sent,
        elapsed_ms: secs * 1_000.0,
        throughput_mb_s: mb_s,
        throughput_mib_s: mib_s,
    })
}

fn send_and_expect_pong(
    transport: &dyn UsbBulkTransport,
    payload: &[u8],
    decoder: &mut StreamDecoder,
    rx_buf: &mut [u8],
) -> Result<()> {
    let mut wire = Vec::with_capacity(payload.len() + 8);
    encode_frame_into(CH_CONTROL, FLAG_PING, payload, &mut wire)?;
    transport.write_bulk(&wire)?;
    transport.flush_out()?;
    let reply = read_next_pong(transport, decoder, rx_buf)?;
    if reply.payload != payload {
        bail!("barrier PONG payload mismatch");
    }
    Ok(())
}

fn read_next_pong(
    transport: &dyn UsbBulkTransport,
    decoder: &mut StreamDecoder,
    rx_buf: &mut [u8],
) -> Result<TunnelFrame> {
    loop {
        while let Some(frame) = decoder.next_frame() {
            if frame.channel == CH_CONTROL && frame.flags == FLAG_PONG {
                return Ok(frame);
            }
        }
        let n = transport.read_bulk(rx_buf)?;
        if n == 0 {
            bail!("USB bulk transport closed while waiting for FLAG_PONG");
        }
        decoder.push(&rx_buf[..n]);
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() as f64) * p).ceil() as usize;
    let clamped = idx.saturating_sub(1).min(sorted.len() - 1);
    sorted[clamped]
}
