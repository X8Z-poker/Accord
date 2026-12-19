//! Engine raw probe (`<engine-bin> --accord-probe`) and trusted external probe plugin loader.
//!
//! Role: discovers and runs trusted `accord-probe-*` and `--accord-probe` subprocesses under strict
//! wall-clock and stdout byte caps, then re-exports multi-API device merging from `merge`.
//! Inputs/Outputs: trusted plugin paths, timeout bounds, and parsed `RawEngineProbe` payloads.
//! Invariants: external probe executables are loaded ONLY from trusted directories (never `PATH`
//! and never remote inputs), enforcing a 5-second timeout and 1 MiB stdout cap per subprocess.

mod merge;

pub use merge::{backend_priority, merge_raw_probes};

use crate::types::{RAW_PROBE_SCHEMA_VERSION, RawEngineProbe};
use anyhow::{Context, Result, bail, ensure};
#[cfg(not(target_os = "ios"))]
use std::io::Read;
use std::path::{Path, PathBuf};
#[cfg(not(target_os = "ios"))]
use std::process::{Command, Stdio};
use std::time::Duration;
#[cfg(not(target_os = "ios"))]
use std::time::Instant;

pub const DEFAULT_PROBE_PLUGIN_TIMEOUT: Duration = Duration::from_secs(5);
pub const MAX_PROBE_STDOUT_BYTES: usize = 1024 * 1024;

/// Resolve the default trusted plugin directory:
/// 1. `ACCORD_PLUGIN_DIR` (explicit override),
/// 2. `<ACCORD_HOME>/plugins`,
/// 3. Platform data dir (`%LOCALAPPDATA%\Accord\plugins` on Windows,
///    `$HOME/Library/Application Support/Accord/plugins` on iOS,
///    `$XDG_DATA_HOME/accord/plugins` or `$HOME/.local/share/accord/plugins` on other Unix).
pub fn default_trusted_plugin_dir() -> Option<PathBuf> {
    if let Some(explicit) = std::env::var_os("ACCORD_PLUGIN_DIR") {
        let s = explicit.to_string_lossy();
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    if let Some(accord_home) = std::env::var_os("ACCORD_HOME")
        && !accord_home.is_empty()
    {
        return Some(PathBuf::from(accord_home).join("plugins"));
    }
    #[cfg(windows)]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA")
            && !local.is_empty()
        {
            return Some(PathBuf::from(local).join("Accord").join("plugins"));
        }
        if let Some(profile) = std::env::var_os("USERPROFILE")
            && !profile.is_empty()
        {
            return Some(
                PathBuf::from(profile)
                    .join("AppData")
                    .join("Local")
                    .join("Accord")
                    .join("plugins"),
            );
        }
        None
    }
    #[cfg(not(windows))]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME")
            && !xdg.is_empty()
        {
            return Some(PathBuf::from(xdg).join("accord").join("plugins"));
        }
        if let Some(home) = std::env::var_os("HOME")
            && !home.is_empty()
            && home != "/"
        {
            #[cfg(target_os = "ios")]
            return Some(
                PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("Accord")
                    .join("plugins"),
            );
            #[cfg(not(target_os = "ios"))]
            return Some(
                PathBuf::from(home)
                    .join(".local")
                    .join("share")
                    .join("accord")
                    .join("plugins"),
            );
        }
        #[cfg(target_os = "android")]
        {
            return Some(PathBuf::from("/data/local/tmp/accord/plugins"));
        }
        #[cfg(not(target_os = "android"))]
        None
    }
}

/// Run `<engine_bin> --accord-probe` with bounded timeout and 1 MiB stdout cap.
pub fn probe_engine_raw(engine_bin: &Path, timeout: Duration) -> Result<RawEngineProbe> {
    let bytes = run_bounded_probe_command(engine_bin, &["--accord-probe"], timeout)?;
    parse_raw_engine_probe(&bytes)
}

/// Parse and strictly validate a `schema_version: 1` raw probe JSON payload.
pub fn parse_raw_engine_probe(bytes: &[u8]) -> Result<RawEngineProbe> {
    ensure!(
        bytes.len() <= MAX_PROBE_STDOUT_BYTES,
        "probe output exceeded {} byte limit",
        MAX_PROBE_STDOUT_BYTES
    );
    let parsed: RawEngineProbe =
        serde_json::from_slice(bytes).context("invalid raw probe JSON payload")?;
    ensure!(
        parsed.schema_version == RAW_PROBE_SCHEMA_VERSION,
        "unsupported raw probe schema_version {} (expected {RAW_PROBE_SCHEMA_VERSION})",
        parsed.schema_version
    );
    Ok(parsed)
}

/// Discover and execute `accord-probe-*` executables ONLY inside `trusted_dir` (NEVER `PATH`).
///
/// Invalid, non-executable, symlink-escaping, oversized, or timed-out plugins are skipped safely
/// without aborting the local hardware probe. On iOS, external subprocesses are compiled out.
#[cfg(target_os = "ios")]
pub fn run_trusted_probe_plugins(
    _trusted_dir: &Path,
    _timeout: Duration,
) -> Vec<RawEngineProbe> {
    Vec::new()
}

/// Discover and execute `accord-probe-*` executables ONLY inside `trusted_dir` (NEVER `PATH`).
///
/// Invalid, non-executable, symlink-escaping, oversized, or timed-out plugins are skipped safely
/// without aborting the local hardware probe.
#[cfg(not(target_os = "ios"))]
pub fn run_trusted_probe_plugins(
    trusted_dir: &Path,
    timeout: Duration,
) -> Vec<RawEngineProbe> {
    let Ok(canon_dir) = trusted_dir.canonicalize() else {
        return Vec::new();
    };
    let Ok(rd) = std::fs::read_dir(&canon_dir) else {
        return Vec::new();
    };
    let mut candidates: Vec<PathBuf> = rd
        .flatten()
        .filter_map(|entry| {
            let path = entry.path();
            let fname = entry.file_name().to_string_lossy().into_owned();
            if !is_allowed_probe_plugin_name(&fname) {
                return None;
            }
            let canon = path.canonicalize().ok()?;
            // Reject symlinks escaping outside the trusted plugin directory.
            if !canon.starts_with(&canon_dir) || !canon.is_file() {
                return None;
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&canon).ok()?.permissions().mode();
                if (mode & 0o111) == 0 {
                    return None;
                }
            }
            Some(canon)
        })
        .collect();
    candidates.sort();

    if candidates.len() <= 1 {
        let mut out = Vec::new();
        for plugin in candidates {
            if let Ok(bytes) = run_bounded_probe_command(&plugin, &[], timeout)
                && let Ok(parsed) = parse_raw_engine_probe(&bytes)
            {
                out.push(parsed);
            }
        }
        return out;
    }
    std::thread::scope(|scope| {
        let handles: Vec<_> = candidates
            .iter()
            .map(|plugin| {
                scope.spawn(move || {
                    run_bounded_probe_command(plugin, &[], timeout)
                        .ok()
                        .and_then(|bytes| parse_raw_engine_probe(&bytes).ok())
                })
            })
            .collect();
        handles
            .into_iter()
            .filter_map(|h| h.join().ok().flatten())
            .collect()
    })
}

#[cfg(not(target_os = "ios"))]
fn is_allowed_probe_plugin_name(fname: &str) -> bool {
    let lower = fname.to_ascii_lowercase();
    if !lower.starts_with("accord-probe-") || lower.len() <= "accord-probe-".len() {
        return false;
    }
    #[cfg(windows)]
    {
        lower.ends_with(".exe") || lower.ends_with(".cmd") || lower.ends_with(".bat")
    }
    #[cfg(not(windows))]
    {
        true
    }
}

#[cfg(not(target_os = "ios"))]
struct ProbeChildGuard {
    child: std::process::Child,
    reaped: bool,
}

#[cfg(not(target_os = "ios"))]
impl Drop for ProbeChildGuard {
    fn drop(&mut self) {
        if !self.reaped {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

/// Execute `exe` with `args`, enforcing wall-clock `timeout` and `MAX_PROBE_STDOUT_BYTES` cap.
#[cfg(target_os = "ios")]
pub fn run_bounded_probe_command(
    _exe: &Path,
    _args: &[&str],
    _timeout: Duration,
) -> Result<Vec<u8>> {
    bail!("external probe subprocesses are unsupported on iOS")
}

/// Execute `exe` with `args`, enforcing wall-clock `timeout` and `MAX_PROBE_STDOUT_BYTES` cap.
#[cfg(not(target_os = "ios"))]
pub fn run_bounded_probe_command(
    exe: &Path,
    args: &[&str],
    timeout: Duration,
) -> Result<Vec<u8>> {
    let mut cmd = Command::new(exe);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn probe executable {}", exe.display()))?;
    let mut guard = ProbeChildGuard {
        child,
        reaped: false,
    };

    let mut stdout = guard
        .child
        .stdout
        .take()
        .context("failed to capture probe stdout")?;

    let reader = std::thread::spawn(move || -> Result<Vec<u8>> {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            let n = stdout.read(&mut chunk)?;
            if n == 0 {
                break;
            }
            if buf.len().saturating_add(n) > MAX_PROBE_STDOUT_BYTES {
                bail!("probe stdout exceeded {MAX_PROBE_STDOUT_BYTES} bytes");
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        Ok(buf)
    });

    let deadline = Instant::now() + timeout;
    let status_res: Result<std::process::ExitStatus> = loop {
        match guard.child.try_wait() {
            Ok(Some(st)) => {
                guard.reaped = true;
                break Ok(st);
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = guard.child.kill();
                    let _ = guard.child.wait();
                    guard.reaped = true;
                    break Err(anyhow::anyhow!(
                        "probe executable {} exceeded {:?} timeout",
                        exe.display(),
                        timeout
                    ));
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(e) => {
                let _ = guard.child.kill();
                let _ = guard.child.wait();
                guard.reaped = true;
                break Err(e.into());
            }
        }
    };

    let status = status_res?;
    ensure!(
        status.success(),
        "probe executable {} exited with status {}",
        exe.display(),
        status
    );
    let output = reader
        .join()
        .map_err(|_| anyhow::anyhow!("probe stdout reader thread panicked"))??;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_trusted_plugin_dir_follows_plugin_dir_then_accord_home_then_platform_dir() {
        let prev_plugin = std::env::var_os("ACCORD_PLUGIN_DIR");
        let prev_home = std::env::var_os("ACCORD_HOME");

        // 1. ACCORD_PLUGIN_DIR takes highest precedence.
        // SAFETY: only test in accord-probe mutating ACCORD_PLUGIN_DIR / ACCORD_HOME.
        unsafe {
            std::env::set_var("ACCORD_PLUGIN_DIR", "/tmp/explicit_plugins");
            std::env::set_var("ACCORD_HOME", "/tmp/accord_home_test");
        }
        assert_eq!(
            default_trusted_plugin_dir(),
            Some(PathBuf::from("/tmp/explicit_plugins"))
        );

        // 2. Without ACCORD_PLUGIN_DIR, <ACCORD_HOME>/plugins is used.
        unsafe {
            std::env::remove_var("ACCORD_PLUGIN_DIR");
        }
        assert_eq!(
            default_trusted_plugin_dir(),
            Some(PathBuf::from("/tmp/accord_home_test").join("plugins"))
        );

        // 3. Without either, falls back to platform data dir (`Accord/plugins` or `accord/plugins`).
        unsafe {
            std::env::remove_var("ACCORD_HOME");
        }
        let fallback = default_trusted_plugin_dir().expect("platform plugin dir");
        assert_eq!(fallback.file_name().and_then(|s| s.to_str()), Some("plugins"));
        #[cfg(any(windows, target_os = "ios"))]
        assert_eq!(
            fallback.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()),
            Some("Accord")
        );
        #[cfg(all(not(windows), not(target_os = "ios")))]
        assert_eq!(
            fallback.parent().and_then(|p| p.file_name()).and_then(|s| s.to_str()),
            Some("accord")
        );

        // Restore env vars.
        unsafe {
            if let Some(v) = prev_plugin {
                std::env::set_var("ACCORD_PLUGIN_DIR", v);
            } else {
                std::env::remove_var("ACCORD_PLUGIN_DIR");
            }
            if let Some(v) = prev_home {
                std::env::set_var("ACCORD_HOME", v);
            } else {
                std::env::remove_var("ACCORD_HOME");
            }
        }
    }
}
