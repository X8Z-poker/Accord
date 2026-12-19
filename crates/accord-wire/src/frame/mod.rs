//! 24-byte little-endian `ACRD v1` framing with pre-allocation payload bounds checks,
//! role-based opcode authorization, directional `frame_seq` + HMAC-SHA256 protection,
//! pre-auth handshake vs optional pairing context separation, and strict `UnexpectedEof` detection.
//!
//! Opcodes `32..=63` are reserved for higher-level orchestrator/control extensions (e.g. Accord's
//! `agent-rpc` feature) and are absent from pure engine-neutral ACRD core (`--no-default-features`).
//! Input: raw byte streams, frame headers, `FrameBounds`, and optional pairing payloads.
//! Output: validated `FrameHeader`s, bounded frame slices, and authenticated channels.
//! Invariants: bounds validated before heap allocation and mid-frame EOF treated as error.

mod channel;

use crate::crypto::SHA256_BYTES;
#[cfg(feature = "agent-rpc")]
use crate::crypto::{ct_eq_32, hmac_sha256_parts};
use crate::handshake::StageRole;
use anyhow::{Context, bail, ensure};
use std::io::{self, Read};
#[cfg(feature = "agent-rpc")]
use std::io::Write;

pub use channel::AuthenticatedChannel;
pub use crate::aux_tap::{MAX_AUX_BLOCKS, MAX_OWNED_TAPS, TAP_DESC_BYTES};
pub use crate::bounds::{FrameBounds, MAX_FRAME_PAYLOAD_BYTES, authorize_request_role};
#[cfg(feature = "agent-rpc")]
pub use crate::bounds::{MAX_AGENT_RPC_BYTES, MAX_PAIR_FRAME_BYTES, MAX_SLICE_CHUNK_BYTES};
pub use crate::control::MAX_ERROR_MSG_BYTES;
pub use crate::handshake::AUTH_PROTOCOL_VERSION;
pub use crate::leader_ops::{
    MAX_LEADER_CHAT_BYTES, MAX_LEADER_PIECE_BYTES, MAX_LEADER_RECENT_TOKENS,
};
pub use crate::protocol::{NO_PENDING_TOKEN, OP_HEADER_BYTES};

pub const ACRD_REQ_MAGIC: [u8; 4] = *b"ACRD";
pub const ACRD_RSP_MAGIC: [u8; 4] = *b"ACRR";
pub const ACRD_VERSION: u16 = 1;
pub const HEADER_BYTES: usize = 24;
pub const MAC_BYTES: usize = SHA256_BYTES;

/// Canonical `ACRD v1` frame opcodes.
///
/// Opcodes `32..=63` are reserved for higher-level orchestrator/control extensions
/// (such as the Accord `agent-rpc` feature) and are absent from pure engine-neutral
/// ACRD core builds (`--no-default-features`).
#[repr(u16)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WireOp {
    Ping = 1,
    AuthInit = 2,
    AuthReply = 3,
    HelloReady = 4,
    PrefillChunk = 5,
    ForwardWindow = 6,
    FinalizeTurn = 7,
    SaveState = 8,
    RestoreState = 9,
    ResetSession = 12,
    Shutdown = 13,
    LeaderChatPrepare = 16,
    // Opcodes 17..=22 are reserved (unassigned).
    StageOutputStep = 23,
    ExpertHello = 24,
    ExpertAssign = 25,
    ExpertLoad = 26,
    ExpertEval = 27,
    #[cfg(feature = "agent-rpc")]
    AgentRpc = 32,
    #[cfg(feature = "agent-rpc")]
    SliceChunk = 33,
    #[cfg(feature = "agent-rpc")]
    PairInit = 34,
    #[cfg(feature = "agent-rpc")]
    PairAccept = 35,
    ErrorRsp = 255,
}

impl WireOp {
    pub fn from_u16(v: u16) -> anyhow::Result<Self> {
        match v {
            1 => Ok(Self::Ping),
            2 => Ok(Self::AuthInit),
            3 => Ok(Self::AuthReply),
            4 => Ok(Self::HelloReady),
            5 => Ok(Self::PrefillChunk),
            6 => Ok(Self::ForwardWindow),
            7 => Ok(Self::FinalizeTurn),
            8 => Ok(Self::SaveState),
            9 => Ok(Self::RestoreState),
            12 => Ok(Self::ResetSession),
            13 => Ok(Self::Shutdown),
            16 => Ok(Self::LeaderChatPrepare),
            // Opcodes 17..=22 are reserved (unassigned).
            23 => Ok(Self::StageOutputStep),
            24 => Ok(Self::ExpertHello),
            25 => Ok(Self::ExpertAssign),
            26 => Ok(Self::ExpertLoad),
            27 => Ok(Self::ExpertEval),
            #[cfg(feature = "agent-rpc")]
            32 => Ok(Self::AgentRpc),
            #[cfg(feature = "agent-rpc")]
            33 => Ok(Self::SliceChunk),
            #[cfg(feature = "agent-rpc")]
            34 => Ok(Self::PairInit),
            #[cfg(feature = "agent-rpc")]
            35 => Ok(Self::PairAccept),
            255 => Ok(Self::ErrorRsp),
            other => bail!("unknown WireOp {other}"),
        }
    }
}

/// 24-byte outer `ACRD v1` frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub op: WireOp,
    pub flags: u32,
    pub payload_len: u32,
    pub frame_seq: u64,
}

impl FrameHeader {
    pub fn encode(&self) -> [u8; HEADER_BYTES] {
        let mut b = [0u8; HEADER_BYTES];
        b[0..4].copy_from_slice(&self.magic);
        b[4..6].copy_from_slice(&self.version.to_le_bytes());
        b[6..8].copy_from_slice(&(self.op as u16).to_le_bytes());
        b[8..12].copy_from_slice(&self.flags.to_le_bytes());
        b[12..16].copy_from_slice(&self.payload_len.to_le_bytes());
        b[16..24].copy_from_slice(&self.frame_seq.to_le_bytes());
        b
    }

    pub fn decode(b: &[u8; HEADER_BYTES], expected_magic: [u8; 4]) -> anyhow::Result<Self> {
        let magic = [b[0], b[1], b[2], b[3]];
        ensure!(
            magic == expected_magic,
            "invalid ACRD magic {:?} (expected {:?})",
            magic,
            expected_magic
        );
        let version = u16::from_le_bytes([b[4], b[5]]);
        ensure!(
            version == ACRD_VERSION,
            "unsupported ACRD version {version} (expected {ACRD_VERSION})"
        );
        let op = WireOp::from_u16(u16::from_le_bytes([b[6], b[7]]))?;
        let flags = u32::from_le_bytes([b[8], b[9], b[10], b[11]]);
        let payload_len = u32::from_le_bytes([b[12], b[13], b[14], b[15]]);
        let frame_seq = u64::from_le_bytes(b[16..24].try_into().unwrap());
        Ok(Self {
            magic,
            version,
            op,
            flags,
            payload_len,
            frame_seq,
        })
    }
}

fn read_exact_or_clean_eof<R: Read>(stream: &mut R, buf: &mut [u8]) -> io::Result<bool> {
    let mut read_so_far = 0usize;
    while read_so_far < buf.len() {
        match stream.read(&mut buf[read_so_far..]) {
            Ok(0) => {
                if read_so_far == 0 {
                    return Ok(false);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("mid-frame EOF after {read_so_far}/{} bytes", buf.len()),
                ));
            }
            Ok(n) => read_so_far += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn read_raw_frame_strict<'a, R: Read>(
    stream: &mut R,
    expected_magic: [u8; 4],
    bounds: &FrameBounds,
    is_request: bool,
    authenticated: bool,
    pairing_channel: bool,
    peer_role: Option<StageRole>,
    rx_buf: &'a mut Vec<u8>,
) -> anyhow::Result<Option<(FrameHeader, &'a mut [u8], [u8; MAC_BYTES], [u8; HEADER_BYTES])>> {
    let mut hb = [0u8; HEADER_BYTES];
    if !read_exact_or_clean_eof(stream, &mut hb)? {
        return Ok(None);
    }
    let hdr = FrameHeader::decode(&hb, expected_magic)?;
    // CRITICAL: validate opcode, context, flags, and payload bounds BEFORE allocating `rx_buf`!
    bounds.validate_header_in_context(&hdr, is_request, authenticated, pairing_channel, peer_role)?;

    #[cfg(feature = "agent-rpc")]
    const PRE_AUTH_HARD_CAP_BYTES: usize = MAX_PAIR_FRAME_BYTES;
    #[cfg(not(feature = "agent-rpc"))]
    const PRE_AUTH_HARD_CAP_BYTES: usize = 1024;

    let len = hdr.payload_len as usize;
    if !authenticated {
        ensure!(
            len <= PRE_AUTH_HARD_CAP_BYTES,
            "pre-auth frame payload_len {len} exceeds hard cap {PRE_AUTH_HARD_CAP_BYTES}"
        );
    }
    let total = len
        .checked_add(MAC_BYTES)
        .context("frame payload + trailer len overflow")?;
    if rx_buf.len() < total {
        rx_buf.resize(total, 0);
    }
    stream.read_exact(&mut rx_buf[..total])?;
    let mut trailer = [0u8; MAC_BYTES];
    trailer.copy_from_slice(&rx_buf[len..total]);
    Ok(Some((hdr, &mut rx_buf[..len], trailer, hb)))
}

/// Send an unauthenticated pairing frame (`PairInit`, `PairAccept`, or `ErrorRsp` reply) signed
/// with the fixed pairing wire MAC (`b"ACRD-1.0-PAIR-WIRE"`).
#[cfg(feature = "agent-rpc")]
pub fn send_unauth_pair_frame<W: Write>(
    stream: &mut W,
    is_request: bool,
    op: WireOp,
    payload: &[u8],
) -> anyhow::Result<()> {
    let bounds = FrameBounds::handshake_only();
    let hdr = FrameHeader {
        magic: if is_request {
            ACRD_REQ_MAGIC
        } else {
            ACRD_RSP_MAGIC
        },
        version: ACRD_VERSION,
        op,
        flags: 0,
        payload_len: u32::try_from(payload.len()).context("pair payload len overflow")?,
        frame_seq: 0,
    };
    bounds.validate_header_in_context(&hdr, is_request, false, true, None)?;
    let hb = hdr.encode();
    let tag = hmac_sha256_parts(b"ACRD-1.0-PAIR-WIRE", &[&hb, payload]);
    channel::write_raw_signed_frame(stream, hdr, payload, &tag)?;
    Ok(())
}

/// Receive an unauthenticated pairing frame with strict bounds & wire MAC check.
#[cfg(feature = "agent-rpc")]
pub fn recv_unauth_pair_frame<R: Read>(
    stream: &mut R,
    expect_request: bool,
) -> anyhow::Result<Option<(WireOp, Vec<u8>)>> {
    let bounds = FrameBounds::handshake_only();
    let magic = if expect_request {
        ACRD_REQ_MAGIC
    } else {
        ACRD_RSP_MAGIC
    };
    let mut rx_buf = Vec::new();
    let Some((hdr, payload, tag, hb)) = read_raw_frame_strict(
        stream,
        magic,
        &bounds,
        expect_request,
        false,
        true,
        None,
        &mut rx_buf,
    )?
    else {
        return Ok(None);
    };
    ensure!(hdr.frame_seq == 0, "unauthenticated pairing frame_seq must be 0");
    let exp = hmac_sha256_parts(b"ACRD-1.0-PAIR-WIRE", &[&hb, payload]);
    ensure!(ct_eq_32(&tag, &exp), "unauthenticated pairing frame MAC mismatch");
    Ok(Some((hdr.op, payload.to_vec())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::{FLAG_HAS_TOKEN_IDS, FLAG_RESERVED_SECURE, WireDType};
    use crate::control::ResetSessionReq;
    use crate::handshake::{EdgeKind, PeerCredentialPolicy, ReplayGuard, SecurityProfile};
    use std::io::{Cursor, Write};
    use std::net::{TcpListener, TcpStream};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn pre_allocation_bounds_reserved_secure_flag_preauth_error_and_rbac_checks() {
        let bounds = FrameBounds::new(64, 1, 8, 4, 2).unwrap();
        let q8 = WireDType::Q8_0.flag_bits();

        let ok_hdr = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::PrefillChunk,
            flags: q8,
            payload_len: 128,
            frame_seq: 0,
        };
        bounds
            .validate_header(&ok_hdr, true, true, Some(StageRole::Host))
            .unwrap();

        // Reserved Secure Mode flag (0x80) MUST be rejected in ACRD v1.0 TrustedBus!
        let reserved_sec = FrameHeader {
            flags: q8 | FLAG_RESERVED_SECURE,
            ..ok_hdr
        };
        assert!(
            bounds
                .validate_header(&reserved_sec, true, true, Some(StageRole::Host))
                .is_err()
        );

        // Missing quant without FLAG_HAS_TOKEN_IDS rejected; None + FLAG_HAS_TOKEN_IDS accepted!
        let no_quant = FrameHeader { flags: 0, ..ok_hdr };
        assert!(
            bounds
                .validate_header(&no_quant, true, true, Some(StageRole::Host))
                .is_err()
        );
        let head_in_place = FrameHeader {
            flags: FLAG_HAS_TOKEN_IDS,
            payload_len: 56,
            ..ok_hdr
        };
        bounds
            .validate_header(&head_in_place, true, true, Some(StageRole::Host))
            .unwrap();

        // Huge geometry bound caps cleanly at MAX_FRAME_PAYLOAD_BYTES (256 MiB <= u32::MAX)!
        let extreme_bounds = FrameBounds::new(16384, 4, 4096, 16, 4).unwrap();
        assert_eq!(
            extreme_bounds
                .max_payload_bytes(WireOp::PrefillChunk, true, WireDType::F32.flag_bits())
                .unwrap(),
            MAX_FRAME_PAYLOAD_BYTES
        );

        // Pre-auth ErrorRsp is FORBIDDEN on handshake channels, ALLOWED only on pairing channels
        // when the `agent-rpc` extension feature is enabled.
        let pre_err = FrameHeader {
            magic: ACRD_RSP_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::ErrorRsp,
            flags: 0,
            payload_len: 32,
            frame_seq: 0,
        };
        assert!(bounds.validate_header(&pre_err, false, false, None).is_err());
        #[cfg(feature = "agent-rpc")]
        bounds
            .validate_header_in_context(&pre_err, false, false, true, None)
            .unwrap();
        #[cfg(not(feature = "agent-rpc"))]
        assert!(
            bounds
                .validate_header_in_context(&pre_err, false, false, true, None)
                .is_err()
        );

        // Reserved opcodes 17..=22 MUST be rejected on decode.
        for op_id in 17u16..=22 {
            assert!(WireOp::from_u16(op_id).is_err());
        }

        // Opcodes 32..=35 exist only when the `agent-rpc` feature is enabled.
        for op_id in 32u16..=35 {
            #[cfg(feature = "agent-rpc")]
            assert!(WireOp::from_u16(op_id).is_ok());
            #[cfg(not(feature = "agent-rpc"))]
            assert!(WireOp::from_u16(op_id).is_err());
        }

        // Tail role cannot send ResetSession.
        let unauth_op = FrameHeader {
            op: WireOp::ResetSession,
            flags: 0,
            payload_len: ResetSessionReq::BYTES as u32,
            ..ok_hdr
        };
        assert!(
            bounds
                .validate_header(&unauth_op, true, true, Some(StageRole::Tail))
                .is_err()
        );
    }

    #[test]
    fn mid_header_mid_payload_and_mid_mac_eof_are_strict_errors() {
        let bounds = FrameBounds::new(64, 1, 8, 4, 2).unwrap();
        let mut rx = Vec::new();

        let mut empty = Cursor::new(Vec::<u8>::new());
        assert!(
            read_raw_frame_strict(
                &mut empty,
                ACRD_REQ_MAGIC,
                &bounds,
                true,
                true,
                false,
                None,
                &mut rx
            )
            .unwrap()
            .is_none()
        );

        let mut mid_hdr = Cursor::new(vec![b'A'; 10]);
        let err = read_raw_frame_strict(
            &mut mid_hdr,
            ACRD_REQ_MAGIC,
            &bounds,
            true,
            true,
            false,
            None,
            &mut rx,
        )
        .unwrap_err();
        assert_eq!(
            err.downcast_ref::<io::Error>().map(|e| e.kind()),
            Some(io::ErrorKind::UnexpectedEof)
        );

        let hdr = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::Ping,
            flags: 0,
            payload_len: 16,
            frame_seq: 0,
        };
        let mut wire = hdr.encode().to_vec();
        wire.extend_from_slice(&[0x55; 7]);
        let mut mid_pay = Cursor::new(wire);
        let err2 = read_raw_frame_strict(
            &mut mid_pay,
            ACRD_REQ_MAGIC,
            &bounds,
            true,
            true,
            false,
            None,
            &mut rx,
        )
        .unwrap_err();
        assert_eq!(
            err2.downcast_ref::<io::Error>().map(|e| e.kind()),
            Some(io::ErrorKind::UnexpectedEof)
        );

        let mut wire_mac = hdr.encode().to_vec();
        wire_mac.extend_from_slice(&[0x55; 16]);
        wire_mac.extend_from_slice(&[0xAA; 15]);
        let mut mid_mac = Cursor::new(wire_mac);
        let err3 = read_raw_frame_strict(
            &mut mid_mac,
            ACRD_REQ_MAGIC,
            &bounds,
            true,
            true,
            false,
            None,
            &mut rx,
        )
        .unwrap_err();
        assert_eq!(
            err3.downcast_ref::<io::Error>().map(|e| e.kind()),
            Some(io::ErrorKind::UnexpectedEof)
        );
    }

    #[test]
    fn tcp_loopback_authenticated_channel_roundtrip() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let secret = b"loopback-test-shared-secret-2026".to_vec();
        let bounds = FrameBounds::new(64, 1, 16, 8, 2).unwrap();

        let srv_secret = secret.clone();
        let srv = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let mut guard = ReplayGuard::default();
            let policy = PeerCredentialPolicy::host_to_stage("host_0", "head_0", StageRole::Head);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock,
                &srv_secret,
                &policy,
                bounds,
                &mut guard,
            )
            .unwrap();
            assert_eq!(ch.security_profile(), SecurityProfile::TrustedBus);

            let (hdr0, pay0) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(hdr0.op, WireOp::Ping);
            assert_eq!(hdr0.flags, 0);
            assert_eq!(pay0, b"ping-0");
            ch.send_frame(WireOp::Ping, 0, b"pong-0").unwrap();

            let (hdr1, pay1) = ch.recv_frame().unwrap().unwrap();
            assert_eq!(hdr1.op, WireOp::LeaderChatPrepare);
            assert_eq!(pay1, br#"{"messages":[]}"#);
            ch.send_frame(WireOp::LeaderChatPrepare, 0, br#"{"prompt_ids":[1]}"#)
                .unwrap();

            assert!(ch.recv_frame().unwrap().is_none());
        });

        let sock = TcpStream::connect(addr).unwrap();
        let mut cli = AuthenticatedChannel::connect_initiator(
            sock,
            &secret,
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Head,
            "host_0",
            "head_0",
            bounds,
        )
        .unwrap();
        assert_eq!(cli.security_profile(), SecurityProfile::TrustedBus);
        cli.send_frame(WireOp::Ping, 0, b"ping-0").unwrap();
        let (rh0, rp0) = cli.recv_frame().unwrap().unwrap();
        assert_eq!(rh0.op, WireOp::Ping);
        assert_eq!(rp0, b"pong-0");

        cli.send_frame(WireOp::LeaderChatPrepare, 0, br#"{"messages":[]}"#)
            .unwrap();
        let (rh1, rp1) = cli.recv_frame().unwrap().unwrap();
        assert_eq!(rh1.op, WireOp::LeaderChatPrepare);
        assert_eq!(rp1, br#"{"prompt_ids":[1]}"#);

        drop(cli);
        srv.join().unwrap();
    }

    #[test]
    fn pre_auth_frames_reject_oversized_payload_claim_before_allocation() {
        // Malicious unauthenticated AuthInit claiming 256 MiB payload with 0 body bytes.
        let huge_auth = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::AuthInit,
            flags: 0,
            payload_len: MAX_FRAME_PAYLOAD_BYTES as u32,
            frame_seq: 0,
        }
        .encode();
        let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_0", StageRole::Head);
        let mut guard = ReplayGuard::default();
        let mut cur = Cursor::new(huge_auth.to_vec());
        let err = AuthenticatedChannel::accept_responder(
            &mut cur,
            b"shared-secret-32-bytes-minimum!!",
            &policy,
            FrameBounds::handshake_only(),
            &mut guard,
        )
        .err()
        .expect("oversized pre-auth AuthInit must be rejected before allocation")
        .to_string();
        assert!(err.contains("exceeds pre-allocation bound"), "got: {err}");

        #[cfg(feature = "agent-rpc")]
        {
            // Malicious unauthenticated PairInit claiming 256 MiB payload with 0 body bytes.
            let huge_pair = FrameHeader {
                magic: ACRD_REQ_MAGIC,
                version: ACRD_VERSION,
                op: WireOp::PairInit,
                flags: 0,
                payload_len: MAX_FRAME_PAYLOAD_BYTES as u32,
                frame_seq: 0,
            }
            .encode();
            let mut pair_cur = Cursor::new(huge_pair.to_vec());
            let perr = recv_unauth_pair_frame(&mut pair_cur, true)
                .unwrap_err()
                .to_string();
            assert!(perr.contains("exceeds pre-allocation bound"), "got: {perr}");
        }
    }

    struct FailWriteStream {
        inner: TcpStream,
        fail_writes: bool,
    }

    impl Read for FailWriteStream {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.inner.read(buf)
        }
    }

    impl Write for FailWriteStream {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.fail_writes {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "injected mid-frame write failure",
                ));
            }
            self.inner.write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.fail_writes {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "injected flush failure",
                ));
            }
            self.inner.flush()
        }
    }

    #[test]
    fn channel_poisons_after_send_io_failure_and_rejects_subsequent_ops() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let secret = b"poison-send-test-secret-32-bytes".to_vec();
        let bounds = FrameBounds::new(64, 1, 16, 8, 2).unwrap();

        let srv_secret = secret.clone();
        let srv = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let mut guard = ReplayGuard::default();
            let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_0", StageRole::Stage);
            let mut ch = AuthenticatedChannel::accept_responder(
                sock,
                &srv_secret,
                &policy,
                bounds,
                &mut guard,
            )
            .unwrap();
            let _ = ch.recv_frame();
        });

        let sock = TcpStream::connect(addr).unwrap();
        let mut cli = AuthenticatedChannel::connect_initiator(
            FailWriteStream {
                inner: sock,
                fail_writes: false,
            },
            &secret,
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Stage,
            "host_0",
            "stage_0",
            bounds,
        )
        .unwrap();
        assert!(!cli.is_poisoned());

        cli.stream_mut().fail_writes = true;
        assert!(cli.send_frame(WireOp::Ping, 0, b"boom").is_err());
        assert!(cli.is_poisoned());

        // Even if underlying stream recovers, the poisoned channel MUST refuse further ops.
        cli.stream_mut().fail_writes = false;
        let send_err = cli.send_frame(WireOp::Ping, 0, b"retry").unwrap_err().to_string();
        assert!(send_err.contains("poisoned"), "unexpected error: {send_err}");
        let recv_err = cli.recv_frame().unwrap_err().to_string();
        assert!(recv_err.contains("poisoned"), "unexpected error: {recv_err}");

        drop(cli);
        srv.join().unwrap();
    }

    #[test]
    fn channel_poisons_after_recv_timeout_and_rejects_subsequent_ops() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let secret = b"poison-recv-test-secret-32-bytes".to_vec();
        let bounds = FrameBounds::new(64, 1, 16, 8, 2).unwrap();

        let srv_secret = secret.clone();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let srv = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let mut guard = ReplayGuard::default();
            let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_0", StageRole::Stage);
            let _ch = AuthenticatedChannel::accept_responder(
                sock,
                &srv_secret,
                &policy,
                bounds,
                &mut guard,
            )
            .unwrap();
            // Hold connection open silently until client finishes testing timeout poisoning.
            let _ = done_rx.recv();
        });

        let sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_millis(80))).unwrap();
        sock.set_write_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut cli = AuthenticatedChannel::connect_initiator(
            sock,
            &secret,
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Stage,
            "host_0",
            "stage_0",
            bounds,
        )
        .unwrap();
        cli.send_frame(WireOp::Ping, 0, b"hb").unwrap();
        assert!(cli.recv_frame().is_err(), "silent peer must trigger read timeout");
        assert!(cli.is_poisoned());

        let send_err = cli.send_frame(WireOp::Ping, 0, b"after").unwrap_err().to_string();
        assert!(send_err.contains("poisoned"), "unexpected error: {send_err}");
        let recv_err = cli.recv_frame().unwrap_err().to_string();
        assert!(recv_err.contains("poisoned"), "unexpected error: {recv_err}");

        let _ = done_tx.send(());
        drop(cli);
        srv.join().unwrap();
    }

    #[test]
    fn recv_frame_into_raw_keeps_high_water_len_and_send_frame_prefixed_roundtrips() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let secret = b"wire09-highwater-secret-32-bytes".to_vec();
        let bounds = FrameBounds::expert_worker();

        let srv_secret = secret.clone();
        let srv = thread::spawn(move || {
            let (sock, _) = listener.accept().unwrap();
            let mut guard = ReplayGuard::default();
            let policy = PeerCredentialPolicy::host_to_stage("host_0", "stage_0", StageRole::Stage);
            let mut ch = AuthenticatedChannel::accept_responder(
                crate::tcp_tune::BufferedTcpStream::new(sock),
                &srv_secret,
                &policy,
                bounds,
                &mut guard,
            )
            .unwrap();
            let mut rx_buf = Vec::new();
            let mut on_recv_calls = 0usize;

            // 1. Large 256 KiB payload
            let (h0, len0) = ch
                .recv_frame_into_raw_on_recv(&mut rx_buf, |s| {
                    s.rearm_quickack();
                    on_recv_calls += 1;
                })
                .unwrap()
                .unwrap();
            assert_eq!(h0.op, WireOp::ExpertLoad);
            assert_eq!(len0, 256 * 1024);
            assert!(rx_buf.len() >= 256 * 1024 + MAC_BYTES);
            assert_eq!(rx_buf[0], 0xAB);
            assert_eq!(rx_buf[len0 - 1], 0xCD);
            ch.send_frame(WireOp::ExpertLoad, 0, b"ack0").unwrap();

            // 2. Tiny 4-byte Ping -> high-water len preserved across swap!
            let (h1, len1) = ch
                .recv_frame_into_raw_on_recv(&mut rx_buf, |_| on_recv_calls += 1)
                .unwrap()
                .unwrap();
            assert_eq!(h1.op, WireOp::Ping);
            assert_eq!(&rx_buf[..len1], b"tiny");
            ch.send_frame(WireOp::Ping, 0, b"pong").unwrap();

            // 3. Second large 256 KiB payload -> rx_buf stays >= 256 KiB + MAC_BYTES (no zero-fill shrink!)
            let (h2, len2) = ch
                .recv_frame_into_raw_on_recv(&mut rx_buf, |_| on_recv_calls += 1)
                .unwrap()
                .unwrap();
            assert_eq!(h2.op, WireOp::ExpertLoad);
            assert_eq!(len2, 256 * 1024);
            assert!(rx_buf.len() >= 256 * 1024 + MAC_BYTES);
            assert_eq!(rx_buf[0], 0x11);
            assert_eq!(rx_buf[len2 - 1], 0x22);
            ch.send_frame(WireOp::ExpertLoad, 0, b"ack2").unwrap();

            assert_eq!(on_recv_calls, 3);
            assert!(ch.recv_frame_into_raw(&mut rx_buf).unwrap().is_none());
        });

        let sock = TcpStream::connect(addr).unwrap();
        let mut cli = AuthenticatedChannel::connect_initiator(
            crate::tcp_tune::BufferedTcpStream::new(sock),
            &secret,
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Stage,
            "host_0",
            "stage_0",
            bounds,
        )
        .unwrap();

        let mut tx = Vec::with_capacity(HEADER_BYTES + 256 * 1024 + MAC_BYTES);
        tx.resize(HEADER_BYTES, 0);
        tx.resize(HEADER_BYTES + 256 * 1024, 0x55);
        tx[HEADER_BYTES] = 0xAB;
        tx[HEADER_BYTES + 256 * 1024 - 1] = 0xCD;
        cli.send_frame_prefixed(WireOp::ExpertLoad, 0, &mut tx).unwrap();
        let mut rx = Vec::new();
        let (_, rlen) = cli.recv_frame_into_raw(&mut rx).unwrap().unwrap();
        assert_eq!(&rx[..rlen], b"ack0");

        cli.send_frame(WireOp::Ping, 0, b"tiny").unwrap();
        let (_, rlen) = cli.recv_frame_into_raw(&mut rx).unwrap().unwrap();
        assert_eq!(&rx[..rlen], b"pong");

        tx.clear();
        tx.resize(HEADER_BYTES, 0);
        tx.resize(HEADER_BYTES + 256 * 1024, 0x77);
        tx[HEADER_BYTES] = 0x11;
        tx[HEADER_BYTES + 256 * 1024 - 1] = 0x22;
        cli.send_frame_prefixed(WireOp::ExpertLoad, 0, &mut tx).unwrap();
        let (_, rlen) = cli.recv_frame_into_raw(&mut rx).unwrap().unwrap();
        assert_eq!(&rx[..rlen], b"ack2");

        drop(cli);
        srv.join().unwrap();
    }
}
