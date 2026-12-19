//! Authenticated `ACRD v1` transport channel (`AuthenticatedChannel<S>`)
//! and single-write signed frame transmission helpers.
//!
//! Input: `Read + Write` streams, shared secrets, credential policies, and `FrameBounds`.
//! Output: mutually authenticated channels enforcing directional HMAC-SHA256 and `frame_seq`.
//! Invariants: buffer zeroization on drop/unwrap, poison-on-error semantics, and
//! zero-copy `recv_frame_into` buffer swapping.

use super::{
    ACRD_REQ_MAGIC, ACRD_RSP_MAGIC, ACRD_VERSION, FrameBounds, FrameHeader, HEADER_BYTES,
    MAC_BYTES, WireOp, read_raw_frame_strict,
};
use crate::crypto::{generate_nonce_32, zeroize_bytes};
use crate::handshake::{
    AuthInit, AuthReply, EdgeKind, FrameMacState, PeerCredentialPolicy, ReplayGuard,
    SecurityProfile, StageRole, compute_auth_init_tag, compute_auth_reply_tag,
};
use anyhow::{Context, ensure};
use std::io::{self, Read, Write};

#[allow(clippy::too_many_arguments)]
fn finish_prefixed_frame<W: Write>(
    stream: &mut W,
    mac: &mut FrameMacState,
    bounds: &FrameBounds,
    is_initiator: bool,
    poisoned: &mut bool,
    op: WireOp,
    flags: u32,
    frame_buf: &mut Vec<u8>,
) -> anyhow::Result<u64> {
    let magic = if is_initiator { ACRD_REQ_MAGIC } else { ACRD_RSP_MAGIC };
    let payload_len = u32::try_from(frame_buf.len() - HEADER_BYTES).context("payload_len overflow")?;
    let seq = mac.tx_seq();
    let hdr = FrameHeader {
        magic,
        version: ACRD_VERSION,
        op,
        flags,
        payload_len,
        frame_seq: seq,
    };
    bounds.validate_header(&hdr, is_initiator, true, None)?;
    frame_buf[..HEADER_BYTES].copy_from_slice(&hdr.encode());
    let tag = match mac.sign_outbound_contiguous(frame_buf, seq) {
        Ok(t) => t,
        Err(err) => {
            *poisoned = true;
            return Err(err);
        }
    };
    frame_buf.extend_from_slice(&tag);
    if let Err(err) = stream.write_all(frame_buf).and_then(|()| stream.flush()) {
        *poisoned = true;
        return Err(err.into());
    }
    Ok(seq)
}

pub(super) fn write_raw_signed_frame<W: Write>(
    stream: &mut W,
    hdr: FrameHeader,
    payload: &[u8],
    trailer: &[u8; MAC_BYTES],
) -> anyhow::Result<()> {
    let total = HEADER_BYTES
        .checked_add(payload.len())
        .and_then(|n| n.checked_add(MAC_BYTES))
        .context("outbound frame length overflow")?;
    let mut tx_buf = ZeroizeBuf(Vec::with_capacity(total));
    tx_buf.0.extend_from_slice(&hdr.encode());
    tx_buf.0.extend_from_slice(payload);
    tx_buf.0.extend_from_slice(trailer);
    stream.write_all(&tx_buf.0)?;
    stream.flush()?;
    Ok(())
}

/// Byte buffer that volatile-zeroizes its initialized contents when dropped, allowing
/// `AuthenticatedChannel` to destructure its fields in safe Rust without a custom `Drop`.
#[derive(Default)]
struct ZeroizeBuf(Vec<u8>);

impl Drop for ZeroizeBuf {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

/// Authenticated `ACRD v1` channel enforcing monotonic `frame_seq`, directional HMAC-SHA256,
/// `SecurityProfile::TrustedBus`, RBAC, and pre-allocation payload bounds.
pub struct AuthenticatedChannel<S> {
    stream: S,
    mac: FrameMacState,
    bounds: FrameBounds,
    security_profile: SecurityProfile,
    peer_role: StageRole,
    peer_id: String,
    is_initiator: bool,
    rx_buf: ZeroizeBuf,
    tx_buf: ZeroizeBuf,
    poisoned: bool,
}

impl<S: Read + Write> AuthenticatedChannel<S> {
    /// Initiator performs single-pass mutual handshake under `SecurityProfile::TrustedBus`.
    #[allow(clippy::too_many_arguments)]
    pub fn connect_initiator(
        mut stream: S,
        shared_secret: &[u8],
        edge_kind: EdgeKind,
        initiator_role: StageRole,
        responder_role: StageRole,
        initiator_id: &str,
        responder_id: &str,
        bounds: FrameBounds,
    ) -> anyhow::Result<Self> {
        ensure!(!shared_secret.is_empty(), "shared_secret must not be empty");
        let nonce_i = generate_nonce_32()?;
        let init = AuthInit::build(
            edge_kind,
            initiator_role,
            responder_role,
            SecurityProfile::TrustedBus,
            initiator_id,
            responder_id,
            nonce_i,
        )?;
        let init_payload = init.encode()?;
        let init_hdr = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::AuthInit,
            flags: 0,
            payload_len: u32::try_from(init_payload.len())?,
            frame_seq: 0,
        };
        let hb = init_hdr.encode();
        let init_tag = compute_auth_init_tag(shared_secret, &hb, &init_payload);
        write_raw_signed_frame(&mut stream, init_hdr, &init_payload, &init_tag)?;

        let mut rx_buf = ZeroizeBuf::default();
        let hs_bounds = FrameBounds::handshake_only();
        let (rsp_hdr, rsp_payload, rsp_tag, rsp_hb) = read_raw_frame_strict(
            &mut stream,
            ACRD_RSP_MAGIC,
            &hs_bounds,
            false,
            false,
            false,
            None,
            &mut rx_buf.0,
        )?
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "EOF awaiting AuthReply"))?;
        ensure!(rsp_hdr.op == WireOp::AuthReply, "expected AuthReply, got {:?}", rsp_hdr.op);
        ensure!(rsp_hdr.frame_seq == 0, "AuthReply frame_seq must be 0");

        let reply = AuthReply::decode(rsp_payload)?;
        let keys = reply.verify_against_init(shared_secret, &init, &rsp_hb, &rsp_tag)?;
        Ok(Self {
            stream,
            mac: FrameMacState::new_initiator(keys),
            bounds,
            security_profile: init.security_profile,
            peer_role: responder_role,
            peer_id: responder_id.to_string(),
            is_initiator: true,
            rx_buf,
            tx_buf: ZeroizeBuf::default(),
            poisoned: false,
        })
    }

    /// Responder verifies `AuthInit` against `policy` (closing TCP immediately without `ErrorRsp`
    /// on any failure), enforces `ReplayGuard`, sends `AuthReply`, and installs directional MAC keys.
    pub fn accept_responder(
        stream: S,
        shared_secret: &[u8],
        policy: &PeerCredentialPolicy,
        bounds: FrameBounds,
        replay_guard: &mut ReplayGuard,
    ) -> anyhow::Result<Self> {
        Self::accept_responder_with_guard(stream, shared_secret, policy, bounds, |f| {
            f(replay_guard)
        })
    }

    /// Responder handshake using a shared `Mutex<ReplayGuard>`, acquiring the lock ONLY for the
    /// in-memory replay check after `AuthInit` has been read and MAC-verified (never across I/O).
    pub fn accept_responder_with_replay_mutex(
        stream: S,
        shared_secret: &[u8],
        policy: &PeerCredentialPolicy,
        bounds: FrameBounds,
        replay_guard: &std::sync::Mutex<ReplayGuard>,
    ) -> anyhow::Result<Self> {
        Self::accept_responder_with_guard(stream, shared_secret, policy, bounds, |f| {
            let mut guard = replay_guard.lock().unwrap_or_else(|e| e.into_inner());
            f(&mut guard)
        })
    }

    fn accept_responder_with_guard<F>(
        mut stream: S,
        shared_secret: &[u8],
        policy: &PeerCredentialPolicy,
        bounds: FrameBounds,
        with_guard: F,
    ) -> anyhow::Result<Self>
    where
        F: FnOnce(
            &mut dyn FnMut(&mut ReplayGuard) -> anyhow::Result<(AuthReply, Vec<u8>, crate::handshake::SessionKeys)>,
        ) -> anyhow::Result<(AuthReply, Vec<u8>, crate::handshake::SessionKeys)>,
    {
        let mut rx_buf = ZeroizeBuf::default();
        let hs_bounds = FrameBounds::handshake_only();
        let (req_hdr, req_payload, req_tag, req_hb) = read_raw_frame_strict(
            &mut stream,
            ACRD_REQ_MAGIC,
            &hs_bounds,
            true,
            false,
            false,
            None,
            &mut rx_buf.0,
        )?
        .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "EOF awaiting AuthInit"))?;
        ensure!(req_hdr.op == WireOp::AuthInit, "expected AuthInit, got {:?}", req_hdr.op);
        ensure!(req_hdr.frame_seq == 0, "AuthInit frame_seq must be 0");
        ensure!(!shared_secret.is_empty(), "shared_secret must not be empty");
        let expected_init_tag = compute_auth_init_tag(shared_secret, &req_hb, req_payload);
        ensure!(
            crate::crypto::ct_eq_32(&req_tag, &expected_init_tag),
            "AuthInit frame MAC verification failed"
        );

        let init = AuthInit::decode(req_payload)?;
        let nonce_r = generate_nonce_32()?;
        let (reply, transcript, keys) = with_guard(&mut |rg| {
            init.verify_and_reply(shared_secret, &req_hb, &req_tag, policy, nonce_r, rg)
        })?;
        let reply_payload = reply.encode()?;
        let reply_hdr = FrameHeader {
            magic: ACRD_RSP_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::AuthReply,
            flags: 0,
            payload_len: u32::try_from(reply_payload.len())?,
            frame_seq: 0,
        };
        let reply_hb = reply_hdr.encode();
        let reply_tag =
            compute_auth_reply_tag(shared_secret, &reply_hb, &reply_payload, &transcript);
        write_raw_signed_frame(&mut stream, reply_hdr, &reply_payload, &reply_tag)?;

        Ok(Self {
            stream,
            mac: FrameMacState::new_responder(keys),
            bounds,
            security_profile: init.security_profile,
            peer_role: init.initiator_role,
            peer_id: init.initiator_id,
            is_initiator: false,
            rx_buf,
            tx_buf: ZeroizeBuf::default(),
            poisoned: false,
        })
    }

    pub fn update_bounds(&mut self, bounds: FrameBounds) { self.bounds = bounds; }
    pub fn bounds(&self) -> FrameBounds { self.bounds }
    pub fn security_profile(&self) -> SecurityProfile { self.security_profile }
    pub fn peer_role(&self) -> StageRole { self.peer_role }
    pub fn peer_id(&self) -> &str { &self.peer_id }
    pub fn stream_mut(&mut self) -> &mut S { &mut self.stream }

    /// Returns `true` if a prior send/recv I/O or verification error poisoned this channel.
    pub fn is_poisoned(&self) -> bool { self.poisoned }

    /// Transform the underlying transport stream (e.g. unwrapping a pre-auth deadline wrapper)
    /// while preserving authenticated session MAC state and buffers.
    pub fn map_stream<T>(self, f: impl FnOnce(S) -> T) -> AuthenticatedChannel<T> {
        let Self {
            stream,
            mac,
            bounds,
            security_profile,
            peer_role,
            peer_id,
            is_initiator,
            rx_buf,
            tx_buf,
            poisoned,
        } = self;
        let stream = f(stream);
        AuthenticatedChannel {
            stream,
            mac,
            bounds,
            security_profile,
            peer_role,
            peer_id,
            is_initiator,
            rx_buf,
            tx_buf,
            poisoned,
        }
    }

    /// Consume the channel and return the underlying stream while zeroizing session keys
    /// and frame buffers.
    pub fn into_inner(self) -> S {
        // `mac`, `rx_buf`, and `tx_buf` drop and zeroize automatically when `self` is consumed.
        self.stream
    }

    /// Send an authenticated frame using the next monotonic `frame_seq` in a single `write_all`.
    pub fn send_frame(&mut self, op: WireOp, flags: u32, payload: &[u8]) -> anyhow::Result<u64> {
        self.send_frame_with(op, flags, |buf| {
            let need = payload
                .len()
                .checked_add(MAC_BYTES)
                .context("outbound frame length overflow")?;
            buf.reserve(need);
            buf.extend_from_slice(payload);
            Ok(())
        })
    }

    /// Sign and transmit an authenticated frame whose payload is already in `frame_buf[HEADER_BYTES..]`
    /// (with `frame_buf[..HEADER_BYTES]` reserved for the header) in one `write_all`, with zero copy
    /// into `self.tx_buf`.
    pub fn send_frame_prefixed(
        &mut self,
        op: WireOp,
        flags: u32,
        frame_buf: &mut Vec<u8>,
    ) -> anyhow::Result<u64> {
        ensure!(
            !self.poisoned,
            "refusing send_frame_prefixed on poisoned AuthenticatedChannel (stream/sequence desynchronized)"
        );
        ensure!(
            frame_buf.len() >= HEADER_BYTES,
            "send_frame_prefixed buffer len {} < HEADER_BYTES ({HEADER_BYTES})",
            frame_buf.len()
        );
        finish_prefixed_frame(
            &mut self.stream,
            &mut self.mac,
            &self.bounds,
            self.is_initiator,
            &mut self.poisoned,
            op,
            flags,
            frame_buf,
        )
    }

    /// Build an authenticated frame payload directly inside the channel's reusable outbound buffer,
    /// sign `[header_24b || payload]`, append the 32-byte MAC, and transmit in a single `write_all`.
    pub fn send_frame_with<F>(&mut self, op: WireOp, flags: u32, write_payload: F) -> anyhow::Result<u64>
    where
        F: FnOnce(&mut Vec<u8>) -> anyhow::Result<()>,
    {
        ensure!(
            !self.poisoned,
            "refusing send_frame_with on poisoned AuthenticatedChannel (stream/sequence desynchronized)"
        );
        self.tx_buf.0.clear();
        self.tx_buf.0.resize(HEADER_BYTES, 0);
        if let Err(err) = write_payload(&mut self.tx_buf.0) {
            self.tx_buf.0.clear();
            return Err(err);
        }
        let res = finish_prefixed_frame(
            &mut self.stream,
            &mut self.mac,
            &self.bounds,
            self.is_initiator,
            &mut self.poisoned,
            op,
            flags,
            &mut self.tx_buf.0,
        );
        if res.is_err() {
            self.tx_buf.0.clear();
        }
        res
    }

    /// Receive and verify an authenticated frame into `rx_buf`, invoking `on_stream(&self.stream)`
    /// immediately once raw frame bytes are read (e.g. per-frame Linux `TCP_QUICKACK` re-arm).
    pub fn recv_frame_on_recv<F>(&mut self, on_stream: F) -> anyhow::Result<Option<(FrameHeader, &[u8])>>
    where
        F: FnOnce(&S),
    {
        ensure!(
            !self.poisoned,
            "refusing recv_frame on poisoned AuthenticatedChannel (stream/sequence desynchronized)"
        );
        let is_request = !self.is_initiator;
        let expected_magic = if is_request { ACRD_REQ_MAGIC } else { ACRD_RSP_MAGIC };
        let parsed = match read_raw_frame_strict(
            &mut self.stream,
            expected_magic,
            &self.bounds,
            is_request,
            true,
            false,
            Some(self.peer_role),
            &mut self.rx_buf.0,
        ) {
            Ok(p) => p,
            Err(err) => {
                self.poisoned = true;
                return Err(err);
            }
        };
        let Some((hdr, payload_slice, trailer, hb)) = parsed else {
            return Ok(None);
        };
        on_stream(&self.stream);
        if let Err(err) = self.mac.verify_inbound(&hb, hdr.frame_seq, payload_slice, &trailer) {
            self.poisoned = true;
            return Err(err);
        }
        Ok(Some((hdr, payload_slice)))
    }

    /// Receive and verify an authenticated frame into `rx_buf` (`rx_buf[0..]` holds raw payload
    /// so 64-byte-aligned tensor offsets inside `payload` stay 64-byte aligned!).
    pub fn recv_frame(&mut self) -> anyhow::Result<Option<(FrameHeader, &[u8])>> {
        self.recv_frame_on_recv(|_| {})
    }

    /// Zero-shrink high-water receive: swaps the verified payload buffer into `dst` and returns
    /// `(FrameHeader, payload_len)` WITHOUT shrinking `dst.len()`, avoiding multi-MiB `memset(0)`
    /// when small and large frames alternate. Valid payload bytes are `&dst[..payload_len]`.
    pub fn recv_frame_into_raw_on_recv<F>(
        &mut self,
        dst: &mut Vec<u8>,
        on_stream: F,
    ) -> anyhow::Result<Option<(FrameHeader, usize)>>
    where
        F: FnOnce(&S),
    {
        let Some((hdr, payload_slice)) = self.recv_frame_on_recv(on_stream)? else {
            return Ok(None);
        };
        let len = payload_slice.len();
        std::mem::swap(&mut self.rx_buf.0, dst);
        Ok(Some((hdr, len)))
    }

    /// Zero-shrink high-water variant of [`Self::recv_frame_into`]: valid payload is `&dst[..len]`.
    pub fn recv_frame_into_raw(
        &mut self,
        dst: &mut Vec<u8>,
    ) -> anyhow::Result<Option<(FrameHeader, usize)>> {
        self.recv_frame_into_raw_on_recv(dst, |_| {})
    }

    /// Receive and verify an authenticated frame into `dst` (`dst.len() == payload_len`). Small
    /// frames (`<= 4 KiB`) copy into `dst` when `rx_buf` holds a large (`> 64 KiB`) high-water
    /// buffer so callers do not shrink and re-zero large buffers on interleaved control frames.
    pub fn recv_frame_into(&mut self, dst: &mut Vec<u8>) -> anyhow::Result<Option<FrameHeader>> {
        let Some((hdr, payload_slice)) = self.recv_frame()? else {
            return Ok(None);
        };
        let len = payload_slice.len();
        if len <= 4096 && self.rx_buf.0.len() > 64 * 1024 {
            dst.clear();
            dst.extend_from_slice(&self.rx_buf.0[..len]);
        } else {
            std::mem::swap(&mut self.rx_buf.0, dst);
            dst.truncate(len);
        }
        Ok(Some(hdr))
    }
}
