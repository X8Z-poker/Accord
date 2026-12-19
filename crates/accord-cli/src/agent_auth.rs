//! Multi-Host `AuthInit` credential resolution, buffered replay stream,
//! and RAII session/worker leases for `ManagedAgentServer`.
//!
//! Input: pre-auth `DeadlineStream`, `AuthMode` credentials, `ReplayGuard`, and active session/slot
//! mutexes.
//! Output: authenticated `(AuthenticatedChannel<TcpStream>, AuthSessionContext)`, RAII leases
//! (`ActiveSessionLease`, `SessionWorkerLease`), and `SliceChunk` upload framing helper.
//! Invariants: `AuthInit` frame length is bounded (`<= MAX_AUTH_FRAME_PAYLOAD_BYTES`) before
//! allocation; candidate secrets are checked via constant-time `compute_auth_init_tag` + `ct_eq_32`
//! and zeroized on `Drop`; worker lease teardown matches monotonic `worker_gen` to prevent ABA races.

use crate::agent_preauth::{DeadlineStream, SESSION_TIMEOUT};
use crate::agent_rpc::{ActiveSliceUpload, SupervisedWorkerSlot};
use crate::keystore::{AgentHostEntry, AgentState};
use crate::secrets::SecretString;
#[cfg(test)]
use accord_wire::AgentControlRsp;
use accord_wire::{
    ACRD_REQ_MAGIC, AuthInit, AuthenticatedChannel, EdgeKind, ErrorRspPayload, FrameBounds,
    FrameHeader, HEADER_BYTES, MAC_BYTES, MAX_AUTH_FRAME_PAYLOAD_BYTES, PeerCredentialPolicy,
    ReplayGuard, StageRole, WireErrorCode, WireOp, compute_auth_init_tag, ct_eq_32,
    decode_slice_chunk, zeroize_bytes,
};
use anyhow::{Context, Result, bail, ensure};
use std::fs;
use std::io::{self, Read, Write};
use std::net::{IpAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static SESSION_ID_SEQ: AtomicU64 = AtomicU64::new(1);

pub(crate) enum AuthMode {
    Unpaired,
    PairedState(AgentState),
    LockedSecret {
        island_id: String,
        secret: SecretString,
        cache_dir: PathBuf,
    },
}

pub(crate) struct ZeroizeBuf(pub Vec<u8>);

impl Drop for ZeroizeBuf {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

pub(crate) struct AuthSessionContext {
    pub local_conn_ip: IpAddr,
    pub island_id: String,
    pub host_id: String,
    pub cache_dir: PathBuf,
    pub island_secret: ZeroizeBuf,
}

pub(crate) struct ActiveSessionLease<'a> {
    owner: &'a Mutex<Option<u64>>,
    session_id: u64,
    held: bool,
}

impl<'a> ActiveSessionLease<'a> {
    pub(crate) fn new(owner: &'a Mutex<Option<u64>>) -> Self {
        Self {
            owner,
            session_id: SESSION_ID_SEQ.fetch_add(1, Ordering::Relaxed),
            held: false,
        }
    }

    pub(crate) fn try_acquire(&mut self) -> bool {
        if self.held {
            return true;
        }
        let mut guard = self.owner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            *guard = Some(self.session_id);
            self.held = true;
            true
        } else {
            false
        }
    }
}

impl Drop for ActiveSessionLease<'_> {
    fn drop(&mut self) {
        if self.held {
            let mut guard = self.owner.lock().unwrap_or_else(|e| e.into_inner());
            if *guard == Some(self.session_id) {
                *guard = None;
            }
        }
    }
}

pub(crate) struct SessionWorkerLease<'a> {
    slot: &'a Mutex<Option<SupervisedWorkerSlot>>,
    pub owned_worker_gen: Option<u64>,
}

impl<'a> SessionWorkerLease<'a> {
    pub(crate) fn new(slot: &'a Mutex<Option<SupervisedWorkerSlot>>) -> Self {
        Self {
            slot,
            owned_worker_gen: None,
        }
    }
}

impl Drop for SessionWorkerLease<'_> {
    fn drop(&mut self) {
        if let Some(worker_gen) = self.owned_worker_gen {
            let mut guard = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            if guard.as_ref().is_some_and(|s| s.worker_gen == worker_gen)
                && let Some(mut s) = guard.take()
            {
                s.stop();
            }
        }
    }
}

/// Wraps an underlying `Read + Write` stream so an already-read prefix frame can be replayed
/// verbatim to `AuthenticatedChannel::accept_responder_with_replay_mutex`.
pub(crate) struct PrefixedStream<S> {
    prefix: Vec<u8>,
    pos: usize,
    inner: S,
}

impl<S> PrefixedStream<S> {
    pub(crate) fn new(prefix: Vec<u8>, inner: S) -> Self {
        Self {
            prefix,
            pos: 0,
            inner,
        }
    }

    pub(crate) fn into_inner(mut self) -> S {
        zeroize_bytes(&mut self.prefix);
        self.pos = self.prefix.len();
        let me = std::mem::ManuallyDrop::new(self);
        // SAFETY: `prefix` is zeroized and dropped explicitly; `inner` is read out once and
        // `me` is ManuallyDrop so `Drop` will not run a second time.
        unsafe {
            let prefix = std::ptr::read(&me.prefix);
            drop(prefix);
            std::ptr::read(&me.inner)
        }
    }
}

impl<S> Drop for PrefixedStream<S> {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.prefix);
    }
}

impl<S: Read> Read for PrefixedStream<S> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.pos < self.prefix.len() {
            let avail = &self.prefix[self.pos..];
            let n = avail.len().min(buf.len());
            buf[..n].copy_from_slice(&avail[..n]);
            self.pos += n;
            return Ok(n);
        }
        self.inner.read(buf)
    }
}

impl<S: Write> Write for PrefixedStream<S> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.inner.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

/// Read one strictly-bounded `AuthInit` frame from `stream` and match it in constant time across
/// all paired Host `candidates`, returning the exact matching [`AgentHostEntry`] and the raw frame
/// bytes for full handshake verification.
pub(crate) fn read_and_match_multihost_auth_init<S: Read>(
    stream: &mut S,
    candidates: &[AgentHostEntry],
) -> Result<(AgentHostEntry, Vec<u8>)> {
    ensure!(
        !candidates.is_empty(),
        "rejected AuthInit: no paired hosts configured on this agent"
    );

    let mut hdr_bytes = [0u8; HEADER_BYTES];
    stream.read_exact(&mut hdr_bytes)?;
    let hdr = FrameHeader::decode(&hdr_bytes, ACRD_REQ_MAGIC)?;
    ensure!(
        hdr.op == WireOp::AuthInit,
        "expected AuthInit, got {:?}",
        hdr.op
    );
    ensure!(hdr.frame_seq == 0, "AuthInit frame_seq must be 0");
    let pay_len = hdr.payload_len as usize;
    ensure!(
        pay_len > 0 && pay_len <= MAX_AUTH_FRAME_PAYLOAD_BYTES,
        "AuthInit payload_len {pay_len} exceeds pre-auth bound {MAX_AUTH_FRAME_PAYLOAD_BYTES}"
    );

    let mut raw_frame = vec![0u8; HEADER_BYTES + pay_len + MAC_BYTES];
    raw_frame[..HEADER_BYTES].copy_from_slice(&hdr_bytes);
    stream.read_exact(&mut raw_frame[HEADER_BYTES..])?;

    let payload = &raw_frame[HEADER_BYTES..HEADER_BYTES + pay_len];
    let mut tag = [0u8; MAC_BYTES];
    tag.copy_from_slice(&raw_frame[HEADER_BYTES + pay_len..]);

    let decoded_init = AuthInit::decode(payload).ok();
    let mut matched: Option<AgentHostEntry> = None;
    for cand in candidates {
        let Ok(mut secret) = cand.secret_bytes() else {
            continue;
        };
        let expected = compute_auth_init_tag(&secret, &hdr_bytes, payload);
        let mac_ok = ct_eq_32(&tag, &expected);
        zeroize_bytes(&mut secret);
        if mac_ok
            && matched.is_none()
            && let Some(ref init) = decoded_init
            && init.initiator_id == cand.host_id
            && init.responder_id == cand.island_id
        {
            matched = Some(cand.clone());
        }
    }

    match matched {
        Some(entry) => Ok((entry, raw_frame)),
        None => {
            zeroize_bytes(&mut raw_frame);
            bail!("AuthInit did not match any paired host credential")
        }
    }
}

/// Authenticate an incoming `AuthInit` connection against either multi-Host `AgentState`
/// credentials or a static `LockedSecret`, releasing `auth` before any network I/O.
pub(crate) fn authenticate_agent_session(
    auth: &Mutex<AuthMode>,
    replay_guard: &Mutex<ReplayGuard>,
    mut deadline_sock: DeadlineStream,
) -> Result<(AuthenticatedChannel<TcpStream>, AuthSessionContext)> {
    let local_conn_ip = deadline_sock.inner().local_addr()?.ip();
    let bounds = FrameBounds::new(8192, 4, 4096, 16, 64)?;

    enum AuthSnapshot {
        Paired(Vec<AgentHostEntry>),
        Locked {
            island_id: String,
            secret: ZeroizeBuf,
            cache_dir: PathBuf,
        },
    }

    let snap = {
        let auth_guard = auth.lock().unwrap_or_else(|e| e.into_inner());
        match &*auth_guard {
            AuthMode::Unpaired => bail!("rejected AuthInit on unpaired agent"),
            AuthMode::PairedState(st) => {
                let entries: Vec<AgentHostEntry> =
                    st.active_hosts().into_iter().cloned().collect();
                ensure!(!entries.is_empty(), "rejected AuthInit: no paired hosts");
                AuthSnapshot::Paired(entries)
            }
            AuthMode::LockedSecret {
                island_id,
                secret,
                cache_dir,
            } => AuthSnapshot::Locked {
                island_id: island_id.clone(),
                secret: ZeroizeBuf(secret.as_bytes().to_vec()),
                cache_dir: cache_dir.clone(),
            },
        }
    };

    let (mut ch, ctx) = match snap {
        AuthSnapshot::Paired(entries) => {
            let (entry, raw_frame) =
                read_and_match_multihost_auth_init(&mut deadline_sock, &entries)?;
            let mut sb = entry.secret_bytes()?;
            let island_secret = ZeroizeBuf(sb.to_vec());
            zeroize_bytes(&mut sb);
            let policy = PeerCredentialPolicy::host_to_stage(
                &entry.host_id,
                &entry.island_id,
                StageRole::Stage,
            );
            let prefixed = PrefixedStream::new(raw_frame, deadline_sock);
            let ch = AuthenticatedChannel::accept_responder_with_replay_mutex(
                prefixed,
                &island_secret.0,
                &policy,
                bounds,
                replay_guard,
            )?
            .map_stream(|ps| ps.into_inner().into_inner());
            let ctx = AuthSessionContext {
                local_conn_ip,
                island_id: entry.island_id.clone(),
                host_id: entry.host_id.clone(),
                cache_dir: PathBuf::from(&entry.cache_dir),
                island_secret,
            };
            (ch, ctx)
        }
        AuthSnapshot::Locked {
            island_id,
            secret,
            cache_dir,
        } => {
            let island_secret = secret;
            let policy = PeerCredentialPolicy {
                expected_responder_id: island_id.clone(),
                expected_responder_role: StageRole::Stage,
                expected_edge_kind: EdgeKind::HostToWorker,
                allowed_initiator_id: None,
                allowed_initiator_roles: vec![StageRole::Host],
                min_security_profile: accord_wire::SecurityProfile::TrustedBus,
            };
            let ch = AuthenticatedChannel::accept_responder_with_replay_mutex(
                deadline_sock,
                &island_secret.0,
                &policy,
                bounds,
                replay_guard,
            )?
            .map_stream(DeadlineStream::into_inner);
            let ctx = AuthSessionContext {
                local_conn_ip,
                island_id,
                host_id: "host_main".to_string(),
                cache_dir,
                island_secret,
            };
            (ch, ctx)
        }
    };

    let _ = ch.stream_mut().set_read_timeout(Some(SESSION_TIMEOUT));
    let _ = ch.stream_mut().set_write_timeout(Some(SESSION_TIMEOUT));
    Ok((ch, ctx))
}

pub(crate) fn process_active_slice_chunk(up: &mut ActiveSliceUpload, payload: &[u8]) {
    if up.failed_err.is_some() {
        return;
    }
    let res = (|| -> Result<()> {
        let (offset, data) = decode_slice_chunk(payload)?;
        ensure!(
            offset == up.written_bytes,
            "out-of-order SliceChunk offset {offset} (expected {})",
            up.written_bytes
        );
        let next = up
            .written_bytes
            .checked_add(data.len() as u64)
            .context("slice upload byte overflow")?;
        ensure!(
            next <= up.expected_bytes,
            "slice upload exceeded expected_bytes ({})",
            up.expected_bytes
        );
        up.hasher.update(data);
        up.file
            .as_mut()
            .context("upload handle closed")?
            .write_all(data)?;
        up.written_bytes = next;
        Ok(())
    })();
    if let Err(e) = res {
        up.file.take();
        let _ = fs::remove_file(&up.part_path);
        up.failed_err = Some(e.to_string());
    }
}

#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn handle_slice_chunk_frame(
    ch: &mut AuthenticatedChannel<TcpStream>,
    active_upload: &mut Option<ActiveSliceUpload>,
    payload: &[u8],
) -> Result<()> {
    if let Some(up) = active_upload.as_mut() {
        process_active_slice_chunk(up, payload);
    } else {
        let rsp = AgentControlRsp::Error {
            message: "SliceChunk received without BeginSliceUpload".to_string(),
        };
        ch.send_frame(WireOp::AgentRpc, 0, &rsp.encode()?)?;
    }
    Ok(())
}

pub(crate) fn make_wire_err(msg: &str) -> ErrorRspPayload {
    ErrorRspPayload {
        code: WireErrorCode::ProtocolViolation,
        plan_epoch: 0,
        req_id: 0,
        op_seq: 0,
        slot_id: 0,
        message: msg.to_string(),
    }
}

pub(crate) fn send_busy_and_drain(ch: &mut AuthenticatedChannel<TcpStream>) {
    let _ = ch
        .stream_mut()
        .set_write_timeout(Some(Duration::from_secs(2)));
    let err = make_wire_err("agent busy: another host session is already active");
    if let Ok(bytes) = err.encode() {
        let _ = ch.send_frame(WireOp::ErrorRsp, 0, &bytes);
    }
    let _ = ch.stream_mut().shutdown(std::net::Shutdown::Write);
    let _ = ch
        .stream_mut()
        .set_read_timeout(Some(Duration::from_millis(50)));
    let mut sink = [0u8; 512];
    let _ = io::Read::read(ch.stream_mut(), &mut sink);
}

#[cfg(test)]
mod tests {
    use super::*;
    use accord_wire::{
        ACRD_VERSION, EdgeKind, SecurityProfile, StageRole, generate_nonce_32, hex_encode_32,
    };
    use std::io::Cursor;

    fn build_signed_auth_init_frame(
        secret: &[u8; 32],
        host_id: &str,
        island_id: &str,
    ) -> Vec<u8> {
        let init = AuthInit::build(
            EdgeKind::HostToWorker,
            StageRole::Host,
            StageRole::Stage,
            SecurityProfile::TrustedBus,
            host_id,
            island_id,
            generate_nonce_32().unwrap(),
        )
        .unwrap();
        let payload = init.encode().unwrap();
        let hdr = FrameHeader {
            magic: ACRD_REQ_MAGIC,
            version: ACRD_VERSION,
            op: WireOp::AuthInit,
            flags: 0,
            payload_len: payload.len() as u32,
            frame_seq: 0,
        };
        let hb = hdr.encode();
        let tag = compute_auth_init_tag(secret, &hb, &payload);
        let mut frame = Vec::with_capacity(HEADER_BYTES + payload.len() + MAC_BYTES);
        frame.extend_from_slice(&hb);
        frame.extend_from_slice(&payload);
        frame.extend_from_slice(&tag);
        frame
    }

    #[test]
    fn matches_distinct_host_secrets_and_rejects_mismatched_identities() {
        let sec_home = [0x11u8; 32];
        let sec_work = [0x22u8; 32];
        let sec_wrong = [0x99u8; 32];
        let cands = vec![
            AgentHostEntry {
                host_id: "host_home".into(),
                island_id: "worker_1".into(),
                secret_hex: hex_encode_32(&sec_home),
                cache_dir: "/tmp/home".into(),
            },
            AgentHostEntry {
                host_id: "host_work".into(),
                island_id: "worker_1".into(),
                secret_hex: hex_encode_32(&sec_work),
                cache_dir: "/tmp/work".into(),
            },
        ];

        let frame_work = build_signed_auth_init_frame(&sec_work, "host_work", "worker_1");
        let mut cursor = Cursor::new(frame_work.clone());
        let (matched, raw) = read_and_match_multihost_auth_init(&mut cursor, &cands).unwrap();
        assert_eq!(matched.host_id, "host_work");
        assert_eq!(raw, frame_work);

        let mut ps = PrefixedStream::new(raw, Cursor::new(b"TAIL".to_vec()));
        let mut out = Vec::new();
        ps.read_to_end(&mut out).unwrap();
        assert_eq!(&out[..frame_work.len()], &frame_work[..]);
        assert_eq!(&out[frame_work.len()..], b"TAIL");

        // Wrong secret fails.
        let frame_bad = build_signed_auth_init_frame(&sec_wrong, "host_work", "worker_1");
        let mut bad_cursor = Cursor::new(frame_bad);
        assert!(read_and_match_multihost_auth_init(&mut bad_cursor, &cands).is_err());

        // Valid secret with wrong host_id fails.
        let frame_spoof = build_signed_auth_init_frame(&sec_work, "host_home", "worker_1");
        let mut spoof_cursor = Cursor::new(frame_spoof);
        assert!(read_and_match_multihost_auth_init(&mut spoof_cursor, &cands).is_err());
    }
}
