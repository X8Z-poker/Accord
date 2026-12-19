//! Shared authenticated TCP server runner and unified secret loader for `accord-wire-c`.
//!
//! Role: executes the single TCP accept -> `tcp_tune` -> `BufferedTcpStream` -> 1-RTT mutual
//! HMAC-SHA256 `AuthenticatedChannel::accept_responder` -> `recv_frame_into` loop shared by
//! `acrd_serve_stage_tcp` and `acrd_serve_expert_tcp`, plus strict secret loading (raw bytes or
//! 64-char hex file/env with Unix `0600` check and zero `"raw:"` bypasses).
//! Input: validated `AcrdServerConfig`, `PeerCredentialPolicy`, `FrameBounds`, stop flag, handler.
//! Output: `Ok(())` on clean `Shutdown` or cooperative stop, or `Err` on startup/bind error.
//! Invariants: secret buffers are zeroized on drop; `reserved0 == 0` enforced; pre-auth failures
//! drop TCP cleanly without sending unkeyed errors.

use crate::buf_stream::BufferedTcpStream;
use crate::ffi_types::{AcrdServerConfig, OnListeningFn};
use crate::stoppable_io::{StoppableStream, accept_stoppable, stop_requested};
use crate::{ZeroizeBytes, ZeroizeString, read_c_str};
use accord_wire::{
    AuthenticatedChannel, EdgeKind, FrameBounds, FrameHeader, PeerCredentialPolicy, ReplayGuard,
    SecurityProfile, StageRole, hex_decode_32, tcp_tune, zeroize_bytes,
};
use anyhow::{Context, bail, ensure};
use std::ffi::{c_char, c_void};
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::AtomicU8;
use std::time::Duration;

const MIN_RAW_SECRET_BYTES: usize = 32;
const MAX_RAW_SECRET_BYTES: usize = 128;
pub(crate) const PRE_AUTH_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(15);

fn read_secret_file_checked(path: &Path) -> anyhow::Result<ZeroizeString> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let meta = std::fs::metadata(path)
            .with_context(|| format!("stat secret file {}", path.display()))?;
        let mode = meta.permissions().mode() & 0o777;
        ensure!(
            (mode & 0o077) == 0,
            "secret file {} has insecure permissions {:04o} (expected 0600)",
            path.display(),
            mode
        );
    }
    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("read secret file {}", path.display()))?;
    Ok(ZeroizeString(contents))
}

/// Unified secret loader shared across Stage Server, Expert Server, and Expert Client.
///
/// - If `secret != NULL`: exact raw bytes with `32 <= secret_len <= 128`.
/// - Else (`secret == NULL`, requires `secret_len == 0`): reads `secret_file_path` (if non-NULL),
///   else `ACCORD_EDGE_SECRET_FILE`, else `ACCORD_CLUSTER_SECRET`, and strictly decodes 64 hex
///   characters into exact 32 bytes (rejecting `"raw:..."` and any non-64-hex string).
///
/// # Safety
/// If `secret` is non-null, caller guarantees `secret_len` readable bytes. If `secret_file_path`
/// is non-null, caller guarantees a valid NUL-terminated UTF-8 C string.
pub(crate) unsafe fn load_secret_unified(
    secret: *const u8,
    secret_len: usize,
    secret_file_path: *const c_char,
) -> anyhow::Result<ZeroizeBytes> {
    if !secret.is_null() {
        ensure!(
            (MIN_RAW_SECRET_BYTES..=MAX_RAW_SECRET_BYTES).contains(&secret_len),
            "secret_len {secret_len} out of range {MIN_RAW_SECRET_BYTES}..={MAX_RAW_SECRET_BYTES}"
        );
        // SAFETY: `secret` is non-null (`u8` alignment is 1) and caller guarantees `secret_len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(secret, secret_len) };
        return Ok(ZeroizeBytes(bytes.to_vec()));
    }
    ensure!(secret_len == 0, "secret_len must be 0 when secret is NULL");

    let raw = if !secret_file_path.is_null() {
        // SAFETY: `secret_file_path` verified non-null; caller guarantees valid C string.
        let path_str = unsafe { read_c_str(secret_file_path, "secret_file_path")? };
        ensure!(!path_str.trim().is_empty(), "secret_file_path must not be empty");
        read_secret_file_checked(Path::new(path_str.trim()))?
    } else if let Ok(path) = std::env::var("ACCORD_EDGE_SECRET_FILE") {
        ensure!(!path.trim().is_empty(), "ACCORD_EDGE_SECRET_FILE must not be empty");
        read_secret_file_checked(Path::new(path.trim()))?
    } else if let Ok(v) = std::env::var("ACCORD_CLUSTER_SECRET") {
        ZeroizeString(v)
    } else {
        bail!(
            "missing shared secret: pass raw (secret, secret_len), secret_file_path, or set ACCORD_EDGE_SECRET_FILE / ACCORD_CLUSTER_SECRET"
        );
    };

    let trimmed = raw.as_str().trim();
    ensure!(
        !trimmed.starts_with("raw:"),
        "\"raw:\" secret bypass is forbidden; pass raw (secret, secret_len) or a 64-char hex secret"
    );
    let mut decoded =
        hex_decode_32(trimmed).context("secret file/env must contain exactly 64 hex characters")?;
    let out = ZeroizeBytes(decoded.to_vec());
    zeroize_bytes(&mut decoded);
    Ok(out)
}

pub(crate) struct ServerSpec<'a> {
    pub(crate) default_peer_id: Option<&'a str>,
    pub(crate) responder_role: StageRole,
    pub(crate) allowed_initiator_roles: Vec<StageRole>,
    pub(crate) bounds: FrameBounds,
    pub(crate) default_io_timeout_secs: u64,
    pub(crate) fallback_on_listening: OnListeningFn,
    pub(crate) fallback_on_listening_ctx: *mut c_void,
}

/// Bind TCP, invoke `on_listening`, accept authenticated sessions, and dispatch frames via `on_frame`.
///
/// `on_frame` returns `Ok(true)` to stop the server cleanly (e.g. `Shutdown`), `Ok(false)` to
/// keep serving the connection, or `Err(_)` to close the connection and continue accepting.
pub(crate) fn serve_authenticated_tcp<F>(
    srv_cfg: &AcrdServerConfig,
    spec: ServerSpec<'_>,
    stop_flag: Option<&AtomicU8>,
    on_frame: F,
) -> anyhow::Result<()>
where
    F: FnMut(
        &mut AuthenticatedChannel<BufferedTcpStream<StoppableStream<'_>>>,
        FrameHeader,
        &[u8],
    ) -> anyhow::Result<bool>,
{
    serve_authenticated_tcp_with_pre_auth_timeout(
        srv_cfg,
        spec,
        stop_flag,
        PRE_AUTH_HANDSHAKE_TIMEOUT,
        on_frame,
    )
}

pub(crate) fn serve_authenticated_tcp_with_pre_auth_timeout<F>(
    srv_cfg: &AcrdServerConfig,
    spec: ServerSpec<'_>,
    stop_flag: Option<&AtomicU8>,
    pre_auth_limit: Duration,
    mut on_frame: F,
) -> anyhow::Result<()>
where
    F: FnMut(
        &mut AuthenticatedChannel<BufferedTcpStream<StoppableStream<'_>>>,
        FrameHeader,
        &[u8],
    ) -> anyhow::Result<bool>,
{
    ensure!(
        srv_cfg.reserved0 == 0,
        "acrd_server_config_t.reserved0 must be 0, got {}",
        srv_cfg.reserved0
    );
    // SAFETY: Caller guarantees `listen_addr`, `peer_id`, `allowed_initiator_id`, `secret`, and
    // `secret_file_path` satisfy `AcrdServerConfig` C-ABI preconditions.
    let listen_addr = unsafe { read_c_str(srv_cfg.listen_addr, "listen_addr")? };
    let peer_id = if srv_cfg.peer_id.is_null() {
        spec.default_peer_id
            .context("acrd_server_config_t.peer_id is required")?
            .to_owned()
    } else {
        // SAFETY: Checked non-null; caller guarantees valid NUL-terminated UTF-8 string.
        let s = unsafe { read_c_str(srv_cfg.peer_id, "peer_id")? };
        ensure!(!s.is_empty(), "acrd_server_config_t.peer_id must not be empty");
        s
    };
    let allowed_initiator_id = if srv_cfg.allowed_initiator_id.is_null() {
        None
    } else {
        // SAFETY: Checked non-null; caller guarantees valid NUL-terminated UTF-8 string.
        let s = unsafe { read_c_str(srv_cfg.allowed_initiator_id, "allowed_initiator_id")? };
        ensure!(
            !s.is_empty(),
            "acrd_server_config_t.allowed_initiator_id must not be empty when non-NULL"
        );
        Some(s)
    };
    // SAFETY: Caller guarantees valid secret pointer/length or secret file path.
    let secret = unsafe {
        load_secret_unified(
            srv_cfg.secret,
            srv_cfg.secret_len,
            srv_cfg.secret_file_path,
        )?
    };

    let listener = TcpListener::bind(&listen_addr)
        .with_context(|| format!("bind ACRD TCP listener on {listen_addr}"))?;
    tcp_tune::tune_listener_buffers(&listener);
    if stop_flag.is_some() {
        listener
            .set_nonblocking(true)
            .context("set ACRD TCP listener nonblocking")?;
    }
    let bound_port = listener.local_addr()?.port();
    if let Some(on_listen) = srv_cfg.on_listening {
        // SAFETY: Caller-provided C-ABI callback and context valid for this call.
        unsafe { on_listen(srv_cfg.on_listening_ctx, bound_port) };
    } else if let Some(on_listen) = spec.fallback_on_listening {
        // SAFETY: Caller-provided C-ABI fallback callback and context valid for this call.
        unsafe { on_listen(spec.fallback_on_listening_ctx, bound_port) };
    }

    let io_timeout = Duration::from_secs(if srv_cfg.io_timeout_secs == 0 {
        spec.default_io_timeout_secs
    } else {
        srv_cfg.io_timeout_secs as u64
    });
    let policy = PeerCredentialPolicy {
        expected_responder_id: peer_id,
        expected_responder_role: spec.responder_role,
        expected_edge_kind: EdgeKind::HostToWorker,
        allowed_initiator_id,
        allowed_initiator_roles: spec.allowed_initiator_roles,
        min_security_profile: SecurityProfile::TrustedBus,
    };

    let mut replay_guard = ReplayGuard::default();
    let mut rx_payload = Vec::new();
    let mut shutdown_requested = false;
    while !shutdown_requested && !stop_requested(stop_flag) {
        let Some(stream) = accept_stoppable(&listener, stop_flag)? else {
            break;
        };
        tcp_tune::tune_low_latency_only(&stream);
        let pre_auth_timeout = pre_auth_limit.min(io_timeout);
        let framed = BufferedTcpStream::new(StoppableStream::with_deadline(
            stream,
            stop_flag,
            io_timeout,
            pre_auth_timeout,
        ));

        let mut ch = match AuthenticatedChannel::accept_responder(
            framed,
            secret.as_slice(),
            &policy,
            spec.bounds,
            &mut replay_guard,
        ) {
            Ok(c) => c,
            Err(_) => continue,
        };
        ch.stream_mut().inner_mut().restore_io_timeout(io_timeout);

        while !stop_requested(stop_flag) {
            match ch.recv_frame_into_raw_on_recv(&mut rx_payload, |s| s.rearm_quickack()) {
                Ok(Some((fh, len))) => match on_frame(&mut ch, fh, &rx_payload[..len]) {
                    Ok(true) => {
                        shutdown_requested = true;
                        break;
                    }
                    Ok(false) => {}
                    Err(_) => break,
                },
                Ok(None) | Err(_) => break,
            }
        }
    }

    Ok(())
}
