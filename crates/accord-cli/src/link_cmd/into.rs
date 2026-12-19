//! Worker-side pairing join (`accord link into`) with retry loop and same-port standby handoff.
//!
//! Input: `LinkIntoArgs` (Host address, Pair Code, bind address, retry window, and cache dir).
//! Output: persisted `AgentState` under `<ACCORD_HOME>/agent_state.json` and transition into
//! the managed standby agent daemon on the requested bind port.
//! Invariants: zeroizes Pair Code and island secret immediately after exchange; gracefully
//! hands off any existing local standby agent bound to the same port without force-killing PIDs.

use super::LinkIntoArgs;
use crate::agent_daemon::{ManagedAgentArgs, run_managed_agent_with_ports};
use crate::keystore::{
    AgentHostEntry, AgentState, accord_default_cache_dir, invalid_island_id_message, is_safe_ident,
};
use crate::pair_cmd::{DEFAULT_JOIN_PORT, parse_peer_socket_addr};
use crate::run_state::{
    is_pid_alive, load_live_agent_state_in, run_state_dir, send_control_command,
};
use accord_wire::{
    ErrorRspPayload, PairAcceptPayload, PairInitPayload, WireOp, generate_nonce_32, hex_encode_32,
    recv_unauth_pair_frame, send_unauth_pair_frame, zeroize_bytes,
};
use anyhow::{Context, Result, bail, ensure};
use std::fs;
use std::io;
use std::net::SocketAddr;
use std::path::Path;
use std::time::{Duration, Instant};

const AGENT_PORT_HANDOFF_WAIT: Duration = Duration::from_secs(2);

/// Gracefully request an already-running local standby agent bound to the same port to `STOP`
/// via its authenticated loopback control socket and wait briefly for it to exit.
/// Never force-kills any PID.
pub(crate) fn stop_existing_agent_on_same_port_in(
    run_dir: &Path,
    target_bind: SocketAddr,
    wait: Duration,
) -> Result<bool> {
    let Some(existing) = load_live_agent_state_in(run_dir)? else {
        return Ok(false);
    };
    let Ok(existing_addr) = existing.bind.parse::<SocketAddr>() else {
        return Ok(false);
    };
    if existing_addr.port() != target_bind.port() {
        return Ok(false);
    }
    let cmd_timeout = wait.min(Duration::from_secs(1)).max(Duration::from_millis(200));
    if send_control_command(
        &existing.control_addr,
        &existing.control_token_hex,
        "STOP",
        cmd_timeout,
    )
    .is_err()
    {
        return Ok(false);
    }
    let state_path = run_dir.join("agent.json");
    let deadline = Instant::now() + wait;
    let same_pid = existing.pid == std::process::id();
    while Instant::now() < deadline {
        if same_pid {
            if !state_path.exists() {
                return Ok(true);
            }
        } else if !is_pid_alive(existing.pid) {
            return Ok(true);
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    Ok(true)
}

fn stop_existing_agent_on_same_port(target_bind: SocketAddr, wait: Duration) -> Result<bool> {
    let dir = run_state_dir()?;
    stop_existing_agent_on_same_port_in(&dir, target_bind, wait)
}

fn validate_link_into_ports(
    bind_port: u16,
    stage_port: Option<u16>,
    expert_port: Option<u16>,
) -> Result<()> {
    if let Some(p) = stage_port {
        ensure!(p > 0, "--stage-port must be in 1..=65535, got 0");
        ensure!(
            p != bind_port,
            "--stage-port ({p}) must differ from the standby agent --bind port ({bind_port})"
        );
    }
    if let Some(p) = expert_port {
        ensure!(p > 0, "--expert-port must be in 1..=65535, got 0");
        ensure!(
            p != bind_port,
            "--expert-port ({p}) must differ from the standby agent --bind port ({bind_port})"
        );
    }
    if let (Some(sp), Some(ep)) = (stage_port, expert_port) {
        ensure!(
            sp != ep,
            "--stage-port ({sp}) and --expert-port ({ep}) must differ"
        );
    }
    Ok(())
}

/// `accord link into <ip> [paircode]` (alias `join`): retry-connect, pair, then stay in standby.
pub fn run_link_into(args: LinkIntoArgs) -> Result<()> {
    if let Some(ref id) = args.island {
        ensure!(
            is_safe_ident(id),
            "{}",
            invalid_island_id_message("--island", id)
        );
    }
    validate_link_into_ports(args.bind.port(), args.stage_port, args.expert_port)?;
    let _ = parse_peer_socket_addr(&args.target, DEFAULT_JOIN_PORT)?;
    let default_cache = match &args.cache_dir {
        Some(c) => {
            fs::create_dir_all(c)?;
            c.clone()
        }
        None => accord_default_cache_dir()?,
    };
    let joined = join_host_from_worker_with_retry(
        &args.target,
        args.code.as_deref(),
        false,
        args.island.as_deref(),
        None,
        args.bind.port(),
        &default_cache,
        Duration::from_secs(args.retry_secs),
    )?;
    println!(
        "Linked as '{}' -> host '{}'. Staying in standby on {}...",
        joined.island_id, joined.host_id, args.bind
    );
    if let Ok(true) = stop_existing_agent_on_same_port(args.bind, AGENT_PORT_HANDOFF_WAIT) {
        println!(
            "Stopped previous local standby agent on port {} to hand off cleanly.",
            args.bind.port()
        );
    }
    run_managed_agent_with_ports(
        ManagedAgentArgs {
            island: None,
            bind: args.bind,
            engine_bin: args.engine_bin,
            cache_dir: Some(default_cache),
            secret_file: None,
            secret_env: None,
            secret_stdin: false,
            join: None,
            join_code: None,
            join_code_stdin: false,
        },
        args.stage_port,
        args.expert_port,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn join_host_from_worker_inprocess(
    join_target: &str,
    join_code: &str,
    island_override: Option<&str>,
    listen_port: u16,
    cache_dir: &Path,
) -> Result<AgentState> {
    join_host_from_worker_inner(
        join_target,
        Some(join_code),
        false,
        island_override,
        None,
        listen_port,
        cache_dir,
        Duration::from_secs(0),
        true,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn join_host_from_worker_with_retry(
    join_target: &str,
    join_code_arg: Option<&str>,
    join_code_stdin: bool,
    island_override: Option<&str>,
    group_hint: Option<&str>,
    listen_port: u16,
    cache_dir: &Path,
    retry_for: Duration,
) -> Result<AgentState> {
    join_host_from_worker_inner(
        join_target,
        join_code_arg,
        join_code_stdin,
        island_override,
        group_hint,
        listen_port,
        cache_dir,
        retry_for,
        cfg!(target_os = "ios"),
    )
}

#[allow(clippy::too_many_arguments)]
fn join_host_from_worker_inner(
    join_target: &str,
    join_code_arg: Option<&str>,
    join_code_stdin: bool,
    island_override: Option<&str>,
    _group_hint: Option<&str>,
    listen_port: u16,
    cache_dir: &Path,
    retry_for: Duration,
    disable_probe_plugins: bool,
) -> Result<AgentState> {
    use std::io::BufRead;
    use std::net::TcpStream;

    let host_addr = parse_peer_socket_addr(join_target, DEFAULT_JOIN_PORT)?;
    if let Some(id) = island_override {
        ensure!(
            is_safe_ident(id),
            "{}",
            invalid_island_id_message("--island", id)
        );
    }
    let mut code = if let Some(c) = join_code_arg {
        c.to_string()
    } else if join_code_stdin {
        let mut line = String::new();
        io::stdin().lock().read_line(&mut line)?;
        line.trim().to_string()
    } else if let Ok(v) = std::env::var("ACCORD_JOIN_CODE") {
        v
    } else {
        crate::tui::prompt_line("Enter 8-char Pair Code shown on Host", None)?
    };
    ensure!(!code.trim().is_empty(), "pair code must not be empty");

    let hw = crate::probe::run_local_probe_with_options(
        &[cache_dir.to_path_buf()],
        &[],
        Duration::from_secs(1),
        &crate::probe::ProbeOptions {
            disable_plugins: disable_probe_plugins,
            ..Default::default()
        },
    )?;
    let mut hw_val = serde_json::to_value(&hw)?;
    if let Some(obj) = hw_val.as_object_mut() {
        obj.insert(
            "hostname".to_string(),
            serde_json::Value::String(crate::keystore::local_hostname()),
        );
    }
    let hw_json = serde_json::to_string(&hw_val)?;
    let client_nonce = generate_nonce_32()?;
    let init = PairInitPayload::build(
        &code,
        "host_main",
        island_override.map(str::to_string),
        Some(listen_port),
        Some(hw_json),
        client_nonce,
    );

    let deadline = Instant::now() + retry_for;
    let mut announced_retry = false;
    let mut sock = loop {
        match TcpStream::connect_timeout(&host_addr, Duration::from_secs(5)) {
            Ok(s) => break s,
            Err(_e) if Instant::now() < deadline => {
                if !announced_retry {
                    eprintln!(
                        "Waiting for `accord link open` at {host_addr} (retrying for up to {}s)...",
                        retry_for.as_secs()
                    );
                    announced_retry = true;
                }
                std::thread::sleep(Duration::from_millis(1500));
            }
            Err(e) => {
                return Err(e).with_context(|| {
                    format!("failed to connect to Host link listener at {host_addr}")
                });
            }
        }
    };
    sock.set_read_timeout(Some(Duration::from_secs(60)))?;
    sock.set_write_timeout(Some(Duration::from_secs(10)))?;
    send_unauth_pair_frame(&mut sock, true, WireOp::PairInit, &init.encode()?)?;

    let (rsp_op, rsp_bytes) = recv_unauth_pair_frame(&mut sock, false)?
        .context("Host closed connection during link")?;
    if rsp_op == WireOp::ErrorRsp {
        unsafe {
            zeroize_bytes(code.as_bytes_mut());
        }
        let err = ErrorRspPayload::decode(&rsp_bytes)?;
        bail!("Host rejected link: {}", err.message);
    }
    ensure!(
        rsp_op == WireOp::PairAccept,
        "expected PairAccept, got {rsp_op:?}"
    );
    let accept = PairAcceptPayload::decode(&rsp_bytes)?;
    let secret_res = accept.verify_and_unmask(&code, &client_nonce);
    unsafe {
        zeroize_bytes(code.as_bytes_mut());
    }
    let mut island_secret = secret_res?;

    ensure!(
        is_safe_ident(&accept.host_id),
        "invalid host_id {:?} in PairAccept",
        accept.host_id
    );
    let entry = AgentHostEntry {
        host_id: accept.host_id,
        island_id: accept.island_id,
        secret_hex: hex_encode_32(&island_secret),
        cache_dir: cache_dir.to_string_lossy().into_owned(),
    };
    zeroize_bytes(&mut island_secret);
    let mut state = AgentState::load()
        .ok()
        .flatten()
        .unwrap_or_else(|| AgentState::from_host_entry(entry.clone()));
    state.upsert_host(entry);
    state.save()?;
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::validate_link_into_ports;

    #[test]
    fn link_into_ports_rejects_same_stage_and_expert_port() {
        validate_link_into_ports(30550, Some(30552), Some(30553)).unwrap();
        let err = validate_link_into_ports(30550, Some(30552), Some(30552))
            .unwrap_err()
            .to_string();
        assert!(err.contains("--stage-port") && err.contains("--expert-port"), "got: {err}");
        assert!(validate_link_into_ports(30550, Some(30550), None).is_err());
        assert!(validate_link_into_ports(30550, None, Some(30550)).is_err());
    }
}
