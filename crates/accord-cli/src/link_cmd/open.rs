//! Host-side pairing receiver (`accord link open`) and hardened pairing accept loop.
//!
//! Input: `LinkOpenArgs`, TCP `PairInit` frames carrying an 8-char Pair Code (31-char alphabet), and
//! `<ACCORD_HOME>/cluster.toml` + `HostKeystore`.
//! Output: persisted `HostKeystore` entry, atomically validated cluster TOML update, and
//! `PairAccept` frame containing a fresh 256-bit island secret.
//! Invariants: enforces security notice consent gate, 5-attempt lockout with backoff,
//! client-nonce replay rejection, Host island ID protection, and keystore rollback on TOML error.

use super::{
    LINK_FAIL_BACKOFF, LinkOpenArgs, MAX_LINK_FAILED_ATTEMPTS, format_worker_join_cmd,
    generate_pair_code,
};
use crate::keystore::{HostKeystore, PairedIslandEntry, invalid_island_id_message, is_safe_ident};
use crate::link_manage::{replace_island_base_sections, write_text_atomic};
use crate::local_cfg::resolve_writable_cluster_config_path;
use crate::pair_cmd::{
    DEFAULT_JOIN_PORT, InitArgs, detect_local_ip_hint, render_island_toml_block, run_init,
};
use crate::tui::prompt_confirm;
use accord_config::ClusterConfig;
use accord_wire::{
    ErrorRspPayload, PairAcceptPayload, PairInitPayload, WireErrorCode, WireOp, generate_nonce_32,
    hex_encode_32, recv_unauth_pair_frame, send_unauth_pair_frame, zeroize_bytes,
};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashSet;
use std::fs;
use std::io::{self, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const LINK_PREAUTH_READ_TIMEOUT: Duration = Duration::from_secs(5);
const LINK_WRITE_TIMEOUT: Duration = Duration::from_secs(15);
pub(crate) const MAX_SEEN_NONCES: usize = 4096;

const PAIRING_SECURITY_BANNER: &str = "\
[!] Security Notice: Accord pairing does not encrypt traffic (no PAKE/TLS).\n\
    Run only on a trusted private LAN or an encrypted tunnel (WireGuard / Tailscale).\n\
    Tip: use `-b <tunnel-ip>:30551` to bind only your tunnel interface.\n";

pub(super) fn confirm_pairing_security_gate<R: io::BufRead, W: Write>(
    auto_accept: bool,
    reader: &mut R,
    writer: &mut W,
) -> Result<()> {
    writeln!(writer)?;
    write!(writer, "{PAIRING_SECURITY_BANNER}")?;
    if auto_accept {
        writer.flush()?;
        return Ok(());
    }
    write!(
        writer,
        "Press Enter to open pairing and display the Pair Code (Ctrl+C to cancel): "
    )?;
    writer.flush()?;
    let mut line = String::new();
    let n = reader.read_line(&mut line)?;
    if n == 0 {
        bail!("pairing cancelled before opening listener (EOF on stdin)");
    }
    Ok(())
}

/// `accord link open [-y]` — display IP & session-fixed 8-char Pair Code (`XXXX-XXXX`, 31-char alphabet).
pub fn run_link_open(args: LinkOpenArgs) -> Result<()> {
    let config_path = resolve_writable_cluster_config_path(args.config_override.as_deref())?;
    if config_path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        bail!(
            "`accord link open` only updates `.toml` cluster configs (got {})",
            config_path.display()
        );
    }

    {
        let stdin = io::stdin();
        let stdout = io::stdout();
        let mut reader = stdin.lock();
        let mut writer = stdout.lock();
        confirm_pairing_security_gate(args.auto_accept, &mut reader, &mut writer)?;
    }

    if !config_path.exists() {
        run_init(InitArgs {
            config: config_path.clone(),
            force: true,
        })?;
    }

    let raw = ClusterConfig::load_path(&config_path)?;
    let norm = raw.validate()?;
    let mut ks = HostKeystore::load_or_init(&norm.host_island)?;

    let bind_addr = args
        .bind
        .unwrap_or_else(|| SocketAddr::from(([0, 0, 0, 0], DEFAULT_JOIN_PORT)));
    let listener = TcpListener::bind(bind_addr)
        .with_context(|| format!("failed to bind link listener on {bind_addr}"))?;
    listener.set_nonblocking(true)?;
    let bound = listener.local_addr()?;
    let display_ip = if bound.ip().is_unspecified() {
        detect_local_ip_hint()
    } else {
        bound.ip()
    };

    let code = generate_pair_code()?;
    let worker_cmd = format_worker_join_cmd(display_ip, bound.port(), &code);
    println!();
    println!("Accord Link OPEN — {}", config_path.display());
    println!("  Host address : {}:{}", display_ip, bound.port());
    println!("  Pair Code    : {code}  (valid for this link open session)");
    println!("  Worker cmd   : {worker_cmd}");
    if args.timeout_secs > 0 {
        println!(
            "  Window       : {}s timeout, max {} failed attempts",
            args.timeout_secs, MAX_LINK_FAILED_ATTEMPTS
        );
    } else {
        println!(
            "  Window       : no timeout, max {} failed attempts",
            MAX_LINK_FAILED_ATTEMPTS
        );
    }
    if args.auto_accept {
        println!(
            "  Mode         : auto-accept new links with matching Pair Code (-y; existing islands require interactive re-link); press Ctrl+C to stop"
        );
    } else {
        println!("  Mode         : interactive approval [y/N]; press Ctrl+C to stop");
    }
    println!();

    let _ = crate::signal::install_signal_handlers();
    let timeout = (args.timeout_secs > 0).then(|| Duration::from_secs(args.timeout_secs));
    let stop = Arc::new(AtomicBool::new(false));
    accept_link_loop(
        &listener,
        &code,
        &norm.host_island,
        args.auto_accept,
        args.max_accept,
        timeout,
        LINK_FAIL_BACKOFF,
        &config_path,
        &mut ks,
        &stop,
    )
}

fn replace_or_append_island_in_toml_atomic(
    config_path: &Path,
    island_id: &str,
    snippet: &str,
) -> Result<()> {
    ensure!(
        config_path.exists(),
        "cluster config {} disappeared before pairing could be recorded",
        config_path.display()
    );
    let existing = fs::read_to_string(config_path)
        .with_context(|| format!("failed to read {}", config_path.display()))?;
    let updated = replace_island_base_sections(&existing, island_id, snippet);
    let _ = ClusterConfig::parse_accord_toml(&updated)
        .and_then(|c| c.validate())
        .with_context(|| {
            format!(
                "refusing to write {}: updated config failed validation for island '{island_id}'",
                config_path.display()
            )
        })?;
    write_text_atomic(config_path, &updated)
}

/// Hardened pairing accept loop:
/// - Keeps one fresh 8-char Pair Code (31-char alphabet) valid for the entire `link open` session
/// - Rejects replayed `client_nonce`s (`HashSet<[u8; 32]>`, bounded at `MAX_SEEN_NONCES`) and
///   generates fresh `server_nonce` + fresh `island_secret` for every accepted peer
/// - Enforces max 5 cumulative failed attempts with failure backoff and optional window timeout
/// - Supports in-place Re-link when a peer matches an existing paired island (by explicit
///   `desired_island_id` or `worker_addr`, never overwriting `host_id`) with explicit interactive
///   confirmation (refusing silent overwrite even under `-y`) and atomic validated TOML replace.
#[allow(clippy::too_many_arguments)]
pub(crate) fn accept_link_loop(
    listener: &TcpListener,
    session_pair_code: &str,
    host_id: &str,
    auto_accept: bool,
    max_accept: Option<usize>,
    timeout: Option<Duration>,
    fail_backoff: Duration,
    config_path: &Path,
    ks: &mut HostKeystore,
    stop: &Arc<AtomicBool>,
) -> Result<()> {
    accept_link_loop_with_confirm(
        listener,
        session_pair_code,
        host_id,
        auto_accept,
        max_accept,
        timeout,
        fail_backoff,
        MAX_SEEN_NONCES,
        config_path,
        ks,
        stop,
        |prompt| prompt_confirm(prompt, false).unwrap_or(false),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accept_link_loop_with_confirm<F>(
    listener: &TcpListener,
    session_pair_code: &str,
    host_id: &str,
    auto_accept: bool,
    max_accept: Option<usize>,
    timeout: Option<Duration>,
    fail_backoff: Duration,
    max_seen_nonces: usize,
    config_path: &Path,
    ks: &mut HostKeystore,
    stop: &Arc<AtomicBool>,
    mut confirm: F,
) -> Result<()>
where
    F: FnMut(&str) -> bool,
{
    let mut accepted = 0usize;
    let mut failed_attempts = 0usize;
    let mut seen_nonces: HashSet<[u8; 32]> = HashSet::new();
    let deadline = timeout.map(|t| Instant::now() + t);

    while !stop.load(Ordering::Relaxed) && !crate::signal::is_interrupted() {
        if let Some(limit) = max_accept
            && accepted >= limit
        {
            break;
        }
        if let Some(dl) = deadline
            && Instant::now() >= dl
        {
            println!("[link] Pairing window timed out; closing listener.");
            break;
        }
        let (mut sock, peer_addr) = match listener.accept() {
            Ok(pair) => pair,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(25));
                continue;
            }
            Err(e) => return Err(e.into()),
        };
        let _ = sock.set_nonblocking(false);
        let _ = sock.set_read_timeout(Some(LINK_PREAUTH_READ_TIMEOUT));
        let _ = sock.set_write_timeout(Some(LINK_WRITE_TIMEOUT));

        let (op, payload) = match recv_unauth_pair_frame(&mut sock, true) {
            Ok(Some(pair)) => pair,
            Ok(None) => continue,
            Err(err) => {
                eprintln!("[link] ignoring malformed frame from {peer_addr}: {err:#}");
                continue;
            }
        };
        if op != WireOp::PairInit {
            continue;
        }
        let init = match PairInitPayload::decode(&payload) {
            Ok(v) => v,
            Err(err) => {
                eprintln!("[link] ignoring invalid PairInit from {peer_addr}: {err:#}");
                continue;
            }
        };

        let peer_hostname = extract_hostname_from_hw(init.agent_hardware_json.as_deref())
            .unwrap_or_else(|| "unknown".to_string());

        if seen_nonces.contains(&init.client_nonce) {
            failed_attempts += 1;
            eprintln!("[link] REJECTED {peer_hostname} ({peer_addr}): replayed client_nonce ({failed_attempts}/{MAX_LINK_FAILED_ATTEMPTS})");
            send_pair_err(&mut sock, "replayed pairing nonce")?;
            if !fail_backoff.is_zero() { std::thread::sleep(fail_backoff); }
            if failed_attempts >= MAX_LINK_FAILED_ATTEMPTS {
                bail!("pairing locked out after {MAX_LINK_FAILED_ATTEMPTS} failed attempts; closing listener");
            }
            continue;
        }
        if seen_nonces.len() >= max_seen_nonces {
            eprintln!("[link] REJECTED {peer_hostname} ({peer_addr}): pairing nonce table full ({max_seen_nonces})");
            send_pair_err(&mut sock, "pairing session nonce limit reached; reopen pairing window")?;
            bail!("pairing session reached max nonce table capacity ({max_seen_nonces}); closing listener");
        }
        seen_nonces.insert(init.client_nonce);

        if !init.verify_code(session_pair_code) {
            failed_attempts += 1;
            eprintln!("[link] REJECTED {peer_hostname} ({peer_addr}): Pair Code mismatch ({failed_attempts}/{MAX_LINK_FAILED_ATTEMPTS})");
            send_pair_err(&mut sock, "invalid pair code")?;
            if !fail_backoff.is_zero() { std::thread::sleep(fail_backoff); }
            if failed_attempts >= MAX_LINK_FAILED_ATTEMPTS {
                bail!("pairing locked out after {MAX_LINK_FAILED_ATTEMPTS} failed attempts; closing listener");
            }
            continue;
        }

        let worker_addr = SocketAddr::new(peer_addr.ip(), init.agent_listen_port.unwrap_or(30550));
        let mut taken: std::collections::BTreeSet<String> = ks.all_islands().keys().cloned().collect();
        taken.insert(host_id.to_string());
        taken.insert(ks.host_id.clone());
        let mut toml_islands = std::collections::BTreeSet::new();
        if config_path.exists()
            && let Ok(parsed) = ClusterConfig::load_path(config_path)
        {
            for id in parsed.islands.keys() {
                taken.insert(id.clone());
                toml_islands.insert(id.clone());
            }
        }

        // Resolve whether this peer is an in-place re-link or a brand-new island.
        let mut relink_existing: Option<PairedIslandEntry> = None;
        let island_id = match init.desired_island_id.as_deref() {
            Some(id) => {
                if !is_safe_ident(id) {
                    let msg = invalid_island_id_message("island id", id);
                    eprintln!("[link] REJECTED {peer_hostname} ({peer_addr}): {msg}");
                    send_pair_err(&mut sock, &msg)?;
                    continue;
                }
                if id == host_id || id == ks.host_id {
                    let msg = format!(
                        "island id {id:?} is reserved as the Host island; choose another id ({})",
                        crate::keystore::ISLAND_ID_ALLOWED_PATTERN
                    );
                    eprintln!("[link] REJECTED {peer_hostname} ({peer_addr}): {msg}");
                    send_pair_err(&mut sock, &msg)?;
                    continue;
                }
                if let Some(existing) = ks.all_islands().get(id) {
                    relink_existing = Some(existing.clone());
                    existing.island_id.clone()
                } else if toml_islands.contains(id) {
                    let msg = format!("island id {id:?} already exists in cluster config (run `accord link rm {id}` first or choose another --island)");
                    eprintln!("[link] REJECTED {peer_hostname} ({peer_addr}): {msg}");
                    send_pair_err(&mut sock, &msg)?;
                    continue;
                } else {
                    id.to_string()
                }
            }
            None => match ks.find_by_address(worker_addr).filter(|e| e.island_id != host_id && e.island_id != ks.host_id) {
                Some(existing) => {
                    relink_existing = Some(existing.clone());
                    existing.island_id.clone()
                }
                None => next_worker_id(&taken),
            },
        };

        if let Some(existing) = &relink_existing
            && auto_accept
        {
            let msg = format!(
                "refusing to overwrite existing island '{}' in auto-accept (-y) mode; \
                 re-run `accord link open` without `-y` to confirm re-linking",
                existing.island_id
            );
            eprintln!("[link] REJECTED {peer_hostname} ({peer_addr}): {msg}");
            send_pair_err(&mut sock, &msg)?;
            continue;
        }

        if !auto_accept {
            let prompt = match &relink_existing {
                Some(existing) => format!("Re-link existing '{}' ({peer_hostname}, {worker_addr})?", existing.island_id),
                None => format!("Incoming link from {peer_hostname} ({peer_addr}) — accept?"),
            };
            if !confirm(&prompt) {
                eprintln!("[link] DENIED {peer_hostname} ({peer_addr}) by operator");
                send_pair_err(&mut sock, "denied by Host operator")?;
                continue;
            }
        }

        let slot_num = relink_existing
            .as_ref()
            .and_then(|e| e.slot_num)
            .unwrap_or_else(|| next_monotonic_slot_num(ks));
        let hw_json = init.agent_hardware_json.unwrap_or_else(|| "{}".to_string());
        let parsed_hw: Option<crate::probe::LocalProbeReport> = serde_json::from_str(&hw_json).ok();
        let mut island_secret = generate_nonce_32()?;
        let server_nonce = generate_nonce_32()?;
        let accept = PairAcceptPayload::build(
            session_pair_code,
            &init.client_nonce,
            server_nonce,
            host_id,
            &island_id,
            "",
            &hw_json,
            &island_secret,
        );

        // Persist Host keystore + validated atomic TOML BEFORE acknowledging PairAccept.
        let secret_hex = hex_encode_32(&island_secret);
        zeroize_bytes(&mut island_secret);
        let prev_entry = ks.upsert_island(PairedIslandEntry {
            island_id: island_id.clone(),
            address: worker_addr,
            secret_hex,
            cache_dir: String::new(),
            slot_num: Some(slot_num),
            hostname: Some(peer_hostname.clone()),
        });
        ks.save()?;

        let snippet = render_island_toml_block(&island_id, worker_addr, parsed_hw.as_ref(), None);
        if let Err(e) = replace_or_append_island_in_toml_atomic(config_path, &island_id, &snippet) {
            if let Some(prev) = prev_entry { ks.upsert_island(prev); } else { ks.remove_island(&island_id); }
            let _ = ks.save();
            return Err(e);
        }

        if let Err(e) = send_unauth_pair_frame(&mut sock, false, WireOp::PairAccept, &accept.encode()?) {
            eprintln!("[link] WARNING: paired '{island_id}' ({worker_addr}) on Host, but sending PairAccept failed: {e}");
            continue;
        }
        accepted += 1;
        let action_verb = if relink_existing.is_some() { "Re-linked" } else { "Linked" };
        println!("[link] {action_verb} #{slot_num} {peer_hostname} ({worker_addr}) as '{island_id}' -> {}", config_path.display());
    }
    Ok(())
}

fn send_pair_err(sock: &mut std::net::TcpStream, msg: &str) -> Result<()> {
    let err = ErrorRspPayload {
        code: WireErrorCode::ProtocolViolation,
        plan_epoch: 0,
        req_id: 0,
        op_seq: 0,
        slot_id: 0,
        message: msg.to_string(),
    };
    let _ = send_unauth_pair_frame(sock, false, WireOp::ErrorRsp, &err.encode()?);
    Ok(())
}

fn next_worker_id(taken: &std::collections::BTreeSet<String>) -> String {
    for idx in 1..=10_000usize {
        let cand = format!("worker_{idx}");
        if !taken.contains(&cand) {
            return cand;
        }
    }
    "worker_extra".to_string()
}

fn next_monotonic_slot_num(ks: &HostKeystore) -> u32 {
    ks.all_islands()
        .values()
        .filter_map(|e| e.slot_num)
        .max()
        .unwrap_or(0)
        + 1
}

fn extract_hostname_from_hw(hw_json: Option<&str>) -> Option<String> {
    let raw = hw_json?;
    let val: serde_json::Value = serde_json::from_str(raw).ok()?;
    val.get("hostname")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}
