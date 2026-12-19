//! Persistent `0600` local runtime state (`<ACCORD_HOME>/run/{up,agent}.json`) and
//! `127.0.0.1:0` token-authenticated local control server (`STOP`, `PAUSE`, `RESUME`, `STATUS`).
//!
//! Role: tracks live local `accord up` and `accord link` processes, prevents duplicate `up`
//! instances, auto-cleans stale dead-PID state files, and delivers authenticated local control
//! commands from `accord down`, `accord pause`, `accord resume`, `accord status -s`, and `accord ps`.
//! Inputs: process metadata, loopback control commands (`<VERB> <64-hex-token>\n`).
//! Outputs: `UpRunState`, `AgentRunState`, `ServiceLiveStatus`, `StagePlacementView`, `LocalStopOutcome`.
//! Invariants: control tokens are 32-byte random secrets verified via `ct_eq_32`, zeroized on
//! Drop, redacted in `Debug`, and stored atomically with `0600` permissions; RAII `Drop` stops
//! the listener thread and cleans up the owned state file.

mod server;
mod types;

pub use server::LocalControlServer;
pub use types::*;

use crate::keystore::accord_data_dir;
use accord_wire::zeroize_bytes;
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub(super) const UP_STATE_FILE: &str = "up.json";
pub(super) const AGENT_STATE_FILE: &str = "agent.json";

/// Return `<ACCORD_HOME>/run`, creating it with private permissions (`0700` on Unix).
pub fn run_state_dir() -> Result<PathBuf> {
    let dir = accord_data_dir()?.join("run");
    create_run_dir(&dir)?;
    Ok(dir)
}

pub(super) fn create_run_dir(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)
        .with_context(|| format!("failed to create run-state directory {}", dir.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))
            .with_context(|| format!("failed to chmod 0700 {}", dir.display()))?;
    }
    Ok(())
}

pub(super) fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Check whether OS process `pid` is currently alive.
pub fn is_pid_alive(pid: u32) -> bool {
    pid != 0 && platform::is_pid_alive(pid)
}

fn load_live_state_in<T: for<'de> Deserialize<'de>>(
    path: &Path,
    pid_of: fn(&T) -> u32,
) -> Result<Option<T>> {
    let Some(state) = read_secret_json_opt::<T>(path)? else {
        return Ok(None);
    };
    if !is_pid_alive(pid_of(&state)) {
        let _ = fs::remove_file(path);
        return Ok(None);
    }
    Ok(Some(state))
}

/// Load `<ACCORD_HOME>/run/up.json` if its PID is alive; auto-deletes stale dead-PID files.
#[allow(dead_code)]
pub fn load_live_up_state() -> Result<Option<UpRunState>> {
    load_live_up_state_in(&run_state_dir()?)
}

pub(crate) fn load_live_up_state_in(run_dir: &Path) -> Result<Option<UpRunState>> {
    load_live_state_in(&run_dir.join(UP_STATE_FILE), |s| s.pid)
}

/// Load `<ACCORD_HOME>/run/agent.json` if its PID is alive; auto-deletes stale dead-PID files.
#[allow(dead_code)]
pub fn load_live_agent_state() -> Result<Option<AgentRunState>> {
    load_live_agent_state_in(&run_state_dir()?)
}

#[allow(dead_code)]
pub(crate) fn load_live_agent_state_in(run_dir: &Path) -> Result<Option<AgentRunState>> {
    load_live_state_in(&run_dir.join(AGENT_STATE_FILE), |s| s.pid)
}

/// Reject starting a second `accord up` while a live `up.json` exists.
#[allow(dead_code)]
pub fn guard_no_duplicate_up(bind: &SocketAddr) -> Result<()> {
    guard_no_duplicate_up_in(&run_state_dir()?, bind)
}

pub(crate) fn guard_no_duplicate_up_in(run_dir: &Path, bind: &SocketAddr) -> Result<()> {
    if let Some(existing) = load_live_up_state_in(run_dir)? {
        bail!(
            "an `accord up` instance is already running (pid={}, group={}, bind={}, model={}; requested bind={bind}). \
             Hint: run 'accord down' to stop the running instance before starting a new one.",
            existing.pid,
            existing.group,
            existing.gateway_bind,
            existing.model
        );
    }
    Ok(())
}

/// Send an authenticated single-line control command (`STOP`, `PAUSE`, `RESUME`, `STATUS`) to a
/// local `LocalControlServer` and return the payload after `OK` (or error on `ERR ...`).
pub fn send_control_command(
    control_addr: &str,
    token_hex: &str,
    verb: &str,
    timeout: Duration,
) -> Result<String> {
    let addr: SocketAddr = control_addr
        .parse()
        .with_context(|| format!("invalid control_addr {control_addr:?}"))?;
    ensure!(
        addr.ip().is_loopback(),
        "refusing to send control command to non-loopback address {addr}"
    );
    let clean_verb = verb.trim();
    ensure!(
        !clean_verb.is_empty() && !clean_verb.contains(char::is_whitespace),
        "invalid control command verb {verb:?}"
    );
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .with_context(|| format!("failed to connect to local control server at {addr}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let mut wire = format!("{clean_verb} {}\n", token_hex.trim()).into_bytes();
    let write_res = stream.write_all(&wire).and_then(|()| stream.flush());
    zeroize_bytes(&mut wire);
    write_res.context("failed to write local control command")?;

    let mut reply = String::new();
    BufReader::new(stream)
        .take(64 * 1024)
        .read_line(&mut reply)
        .context("failed to read local control reply")?;
    let trimmed = reply.trim();
    if trimmed == "OK" {
        return Ok(String::new());
    }
    if let Some(rest) = trimmed.strip_prefix("OK ") {
        return Ok(rest.to_string());
    }
    if let Some(err_msg) = trimmed.strip_prefix("ERR ") {
        bail!("{err_msg}");
    }
    if trimmed.is_empty() {
        bail!("empty reply from local control server at {addr}");
    }
    bail!("unexpected reply from local control server: {trimmed}");
}

/// Query live `ServiceLiveStatus` from a running local `accord up` process, if any.
#[allow(dead_code)]
pub fn query_live_up_status(timeout: Duration) -> Result<Option<ServiceLiveStatus>> {
    query_live_up_status_in(&run_state_dir()?, timeout)
}

pub(crate) fn query_live_up_status_in(
    run_dir: &Path,
    timeout: Duration,
) -> Result<Option<ServiceLiveStatus>> {
    let Some(state) = load_live_up_state_in(run_dir)? else {
        return Ok(None);
    };
    let json = send_control_command(&state.control_addr, &state.control_token_hex, "STATUS", timeout)?;
    Ok(Some(serde_json::from_str(&json).context("invalid ServiceLiveStatus JSON")?))
}

/// Gracefully stop the local `accord up` process via its control socket (falling back to OS kill).
#[allow(dead_code)]
pub fn stop_local_up(timeout: Duration) -> Result<LocalStopOutcome> {
    stop_local_up_in(&run_state_dir()?, timeout)
}

pub(crate) fn stop_local_up_in(run_dir: &Path, timeout: Duration) -> Result<LocalStopOutcome> {
    let path = run_dir.join(UP_STATE_FILE);
    let Some(st) = read_secret_json_opt::<UpRunState>(&path)? else {
        return Ok(LocalStopOutcome::NotRunning);
    };
    stop_local_process(&path, st.pid, &st.control_addr, &st.control_token_hex, timeout)
}

/// Gracefully stop the local `accord link` standby daemon via its control socket (fallback OS kill).
#[allow(dead_code)]
pub fn stop_local_agent(timeout: Duration) -> Result<LocalStopOutcome> {
    stop_local_agent_in(&run_state_dir()?, timeout)
}

pub(crate) fn stop_local_agent_in(run_dir: &Path, timeout: Duration) -> Result<LocalStopOutcome> {
    let path = run_dir.join(AGENT_STATE_FILE);
    let Some(st) = read_secret_json_opt::<AgentRunState>(&path)? else {
        return Ok(LocalStopOutcome::NotRunning);
    };
    stop_local_process(&path, st.pid, &st.control_addr, &st.control_token_hex, timeout)
}

fn stop_local_process(
    state_path: &Path,
    pid: u32,
    control_addr: &str,
    token_hex: &str,
    timeout: Duration,
) -> Result<LocalStopOutcome> {
    if !is_pid_alive(pid) {
        let _ = fs::remove_file(state_path);
        return Ok(LocalStopOutcome::CleanedStale { pid });
    }
    let cmd_timeout = timeout.min(Duration::from_secs(5)).max(Duration::from_millis(200));
    let sent_ok = send_control_command(control_addr, token_hex, "STOP", cmd_timeout).is_ok();
    if pid == std::process::id() {
        let deadline = Instant::now() + timeout.min(Duration::from_millis(500));
        while state_path.exists() && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        ensure!(sent_ok, "in-process control server for pid {pid} did not accept STOP");
        return Ok(LocalStopOutcome::StoppedGracefully { pid });
    }
    let deadline = Instant::now() + timeout;
    while is_pid_alive(pid) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(50));
    }
    if !is_pid_alive(pid) {
        let _ = fs::remove_file(state_path);
        return Ok(LocalStopOutcome::StoppedGracefully { pid });
    }
    platform::terminate_pid(pid)
        .with_context(|| format!("failed to force-terminate wedged process pid {pid}"))?;
    let kill_deadline = Instant::now() + Duration::from_secs(3);
    while is_pid_alive(pid) && Instant::now() < kill_deadline {
        thread::sleep(Duration::from_millis(50));
    }
    let _ = fs::remove_file(state_path);
    Ok(LocalStopOutcome::ForceTerminated { pid })
}

#[cfg(windows)]
mod platform {
    use anyhow::{Result, bail};
    use std::ffi::c_void;

    const PROCESS_TERMINATE: u32 = 0x0001;
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: u32 = 5;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(desired_access: u32, inherit_handle: i32, process_id: u32) -> *mut c_void;
        fn GetExitCodeProcess(process: *mut c_void, exit_code: *mut u32) -> i32;
        fn TerminateProcess(process: *mut c_void, exit_code: u32) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    pub fn is_pid_alive(pid: u32) -> bool {
        let h = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
        if h.is_null() {
            return unsafe { GetLastError() } == ERROR_ACCESS_DENIED;
        }
        let mut code: u32 = 0;
        let ok = unsafe { GetExitCodeProcess(h, &mut code) };
        unsafe { CloseHandle(h) };
        ok != 0 && code == STILL_ACTIVE
    }

    pub fn terminate_pid(pid: u32) -> Result<()> {
        let h = unsafe { OpenProcess(PROCESS_TERMINATE, 0, pid) };
        if h.is_null() {
            bail!("OpenProcess(PROCESS_TERMINATE) failed for pid {pid}: {}", std::io::Error::last_os_error());
        }
        let ok = unsafe { TerminateProcess(h, 130) };
        let err = std::io::Error::last_os_error();
        unsafe { CloseHandle(h) };
        if ok == 0 {
            bail!("TerminateProcess failed for pid {pid}: {err}");
        }
        Ok(())
    }
}

#[cfg(unix)]
mod platform {
    use anyhow::{Result, bail};
    use std::thread;
    use std::time::{Duration, Instant};

    const SIGTERM: i32 = 15;
    const SIGKILL: i32 = 9;
    const EPERM: i32 = 1;

    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }

    pub fn is_pid_alive(pid: u32) -> bool {
        let Ok(p) = i32::try_from(pid) else { return false };
        (unsafe { kill(p, 0) == 0 })
            || std::io::Error::last_os_error().raw_os_error() == Some(EPERM)
    }

    pub fn terminate_pid(pid: u32) -> Result<()> {
        let Ok(p) = i32::try_from(pid) else { bail!("invalid unix pid {pid}") };
        let _ = unsafe { kill(p, SIGTERM) };
        let grace = Instant::now() + Duration::from_millis(500);
        while is_pid_alive(pid) && Instant::now() < grace {
            thread::sleep(Duration::from_millis(25));
        }
        if is_pid_alive(pid) && unsafe { kill(p, SIGKILL) } != 0 && is_pid_alive(pid) {
            bail!("failed to terminate pid {pid}: {}", std::io::Error::last_os_error());
        }
        Ok(())
    }
}

#[cfg(not(any(windows, unix)))]
mod platform {
    use anyhow::{Result, bail};
    pub fn is_pid_alive(_pid: u32) -> bool { false }
    pub fn terminate_pid(pid: u32) -> Result<()> { bail!("unsupported platform for pid {pid}") }
}

#[cfg(test)]
mod tests;
