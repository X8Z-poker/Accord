//! Authenticated remote Island Agent RPC calls and paced streaming slice uploads for `accord up`.
//!
//! - **Inputs**: authenticated [`AuthenticatedChannel`], local slice path/digest/size, and
//!   [`SliceUploadPacing`] profile (`usb_ncm_safe` vs `lan_fast`).
//! - **Outputs**: verified remote slice cache-commit confirmations (`UploadAck`).
//! - **Invariants**: reuses a single `[8B offset | chunk]` wire buffer (zero per-chunk heap
//!   allocations), enforces periodic `WireOp::Ping` flow-control barriers with temporary 15s
//!   timeouts, and always restores prior `SO_SNDBUF` and socket timeouts on exit or error.

use super::upload_pacing::{PING_BARRIER_TIMEOUT, SliceUploadPacing, UploadStreamExt};
use accord_wire::{
    AgentControlReq, AgentControlRsp, AuthenticatedChannel, MAX_SLICE_CHUNK_BYTES,
    SLICE_CHUNK_HEADER_BYTES, WireOp,
};
use anyhow::{Context, Result, bail, ensure};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

pub(crate) fn agent_rpc_call<S: Read + Write>(
    ch: &mut AuthenticatedChannel<S>,
    req: &AgentControlReq,
) -> Result<AgentControlRsp> {
    ch.send_frame(WireOp::AgentRpc, 0, &req.encode()?)?;
    let (hdr, payload) = ch
        .recv_frame()?
        .context("remote Island Agent closed connection unexpectedly")?;
    if hdr.op == WireOp::ErrorRsp {
        let err = accord_wire::ErrorRspPayload::decode(payload)?;
        bail!("remote Island Agent error: {}", err.message);
    }
    ensure!(
        hdr.op == WireOp::AgentRpc,
        "expected AgentRpc reply, got {:?}",
        hdr.op
    );
    let rsp = AgentControlRsp::decode(payload)?;
    if let AgentControlRsp::Error { message } = rsp {
        bail!("remote Island Agent error: {message}");
    }
    Ok(rsp)
}

fn send_upload_ping_barrier<S: UploadStreamExt>(
    ch: &mut AuthenticatedChannel<S>,
    sent: u64,
) -> Result<()> {
    let saved_timeouts = ch.stream_mut().as_upload_tcp().map(|sock| {
        let prev_r = sock.read_timeout().ok().flatten();
        let prev_w = sock.write_timeout().ok().flatten();
        let _ = sock.set_read_timeout(Some(PING_BARRIER_TIMEOUT));
        let _ = sock.set_write_timeout(Some(PING_BARRIER_TIMEOUT));
        (prev_r, prev_w)
    });
    let res = (|| -> Result<()> {
        let token = sent.to_le_bytes();
        ch.send_frame(WireOp::Ping, 0, &token)?;
        let (hdr, payload) = ch
            .recv_frame()?
            .context("remote Island Agent closed connection during upload Ping barrier")?;
        if hdr.op == WireOp::ErrorRsp {
            let err = accord_wire::ErrorRspPayload::decode(payload)?;
            bail!("remote Island Agent error during upload barrier: {}", err.message);
        }
        ensure!(
            hdr.op == WireOp::Ping && payload == token,
            "unexpected upload Ping barrier reply (op={:?}, len={})",
            hdr.op,
            payload.len()
        );
        Ok(())
    })();
    if let Some((prev_r, prev_w)) = saved_timeouts
        && let Some(sock) = ch.stream_mut().as_upload_tcp()
    {
        let _ = sock.set_read_timeout(prev_r);
        let _ = sock.set_write_timeout(prev_w);
    }
    res
}

/// Check `HasSlice` on a remote Island Agent; on cache miss, stream `slice_path` using default
/// `lan_fast()` pacing and verify atomic SHA-256 commit (`CommitSliceUpload`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn ensure_remote_slice_cached<S: UploadStreamExt>(
    ch: &mut AuthenticatedChannel<S>,
    island_id: &str,
    slice_path: &Path,
    slice_sha256: &str,
    expected_bytes: u64,
) -> Result<()> {
    ensure_remote_slice_cached_with_pacing(
        ch,
        island_id,
        slice_path,
        slice_sha256,
        expected_bytes,
        SliceUploadPacing::lan_fast(),
    )
}

/// Check `HasSlice` on a remote Island Agent; on cache miss, stream `slice_path` with explicit
/// [`SliceUploadPacing`] (reusable wire buffer, optional `SO_SNDBUF` cap + restore, rate limit,
/// and periodic `WireOp::Ping` barriers) and verify atomic SHA-256 commit (`CommitSliceUpload`).
pub(crate) fn ensure_remote_slice_cached_with_pacing<S: UploadStreamExt>(
    ch: &mut AuthenticatedChannel<S>,
    island_id: &str,
    slice_path: &Path,
    slice_sha256: &str,
    expected_bytes: u64,
    pacing: SliceUploadPacing,
) -> Result<()> {
    match agent_rpc_call(
        ch,
        &AgentControlReq::HasSlice {
            slice_sha256: slice_sha256.to_string(),
            expected_bytes,
        },
    )? {
        AgentControlRsp::SliceStatus { cached: true } => {
            println!("Remote island '{island_id}' cache hit for slice {:.12}", slice_sha256);
            return Ok(());
        }
        AgentControlRsp::SliceStatus { cached: false } => {}
        other => bail!("unexpected HasSlice reply: {other:?}"),
    }

    println!(
        "Streaming slice {:.12} ({}) to island '{island_id}' ...",
        slice_sha256,
        accord_config::format_bytes_human(expected_bytes)
    );
    let ack = agent_rpc_call(
        ch,
        &AgentControlReq::BeginSliceUpload {
            slice_sha256: slice_sha256.to_string(),
            expected_bytes,
        },
    )?;
    ensure!(ack == AgentControlRsp::UploadAck, "expected UploadAck on BeginSliceUpload");

    let mut file = File::open(slice_path)
        .with_context(|| format!("failed to open local slice {}", slice_path.display()))?;
    let chunk_cap = pacing.chunk_bytes.clamp(1, MAX_SLICE_CHUNK_BYTES);
    let mut wire_buf = vec![0u8; SLICE_CHUNK_HEADER_BYTES + chunk_cap];
    let mut sent = 0u64;
    let mut since_barrier = 0u64;
    let mut next_report = 512 * 1024 * 1024_u64;
    let upload_start = Instant::now();

    // Apply SO_SNDBUF override for the streaming loop and guarantee restoration before Commit.
    let saved_sndbuf = pacing.sndbuf_bytes.and_then(|sz| {
        ch.stream_mut()
            .as_upload_tcp()
            .and_then(|s| accord_wire::tcp_tune::set_socket_sndbuf_best_effort(s, sz))
    });
    let stream_res = (|| -> Result<()> {
        loop {
            let n = file.read(
                &mut wire_buf[SLICE_CHUNK_HEADER_BYTES..SLICE_CHUNK_HEADER_BYTES + chunk_cap],
            )?;
            if n == 0 {
                break;
            }
            wire_buf[..SLICE_CHUNK_HEADER_BYTES].copy_from_slice(&sent.to_le_bytes());
            ch.send_frame(WireOp::SliceChunk, 0, &wire_buf[..SLICE_CHUNK_HEADER_BYTES + n])?;
            sent += n as u64;
            since_barrier += n as u64;

            if let Some(max_bps) = pacing.max_bytes_per_sec
                && max_bps > 0
            {
                let target_ns = (sent as u128).saturating_mul(1_000_000_000) / (max_bps as u128);
                let target = Duration::from_nanos(target_ns.min(u64::MAX as u128) as u64);
                let elapsed = upload_start.elapsed();
                if target > elapsed {
                    std::thread::sleep(target - elapsed);
                }
            }

            if let Some(barrier) = pacing.ping_barrier_bytes
                && barrier > 0
                && since_barrier >= barrier
                && sent < expected_bytes
            {
                send_upload_ping_barrier(ch, sent)?;
                since_barrier = 0;
            }

            if sent >= next_report && sent < expected_bytes {
                println!(
                    "  -> '{island_id}' uploaded {} / {}",
                    accord_config::format_bytes_human(sent),
                    accord_config::format_bytes_human(expected_bytes)
                );
                next_report = sent + 512 * 1024 * 1024;
            }
        }
        Ok(())
    })();
    if let Some(prev) = saved_sndbuf
        && let Some(sock) = ch.stream_mut().as_upload_tcp()
    {
        let _ = accord_wire::tcp_tune::set_socket_sndbuf_best_effort(sock, prev);
    }
    stream_res?;

    ensure!(
        sent == expected_bytes,
        "local slice size changed mid-upload ({sent} != {expected_bytes})"
    );

    let commit_ack = agent_rpc_call(
        ch,
        &AgentControlReq::CommitSliceUpload {
            slice_sha256: slice_sha256.to_string(),
        },
    )?;
    ensure!(
        commit_ack == AgentControlRsp::UploadAck,
        "expected UploadAck on CommitSliceUpload"
    );
    Ok(())
}
