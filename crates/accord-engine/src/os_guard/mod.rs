//! OS-native subprocess lifetime guards:
//! - Windows: non-inheritable `KILL_ON_JOB_CLOSE` Job Object attached at `CreateProcessW` time
//!   via `PROC_THREAD_ATTRIBUTE_JOB_LIST` (`0x0002_000D`) with breakaway disabled, and full
//!   job-emptiness confirmation (`QueryInformationJobObject`) on termination.
//! - Linux: dedicated long-lived supervisor thread spawning children into their own process group
//!   (`setpgid(0, 0)`) with `PR_SET_PDEATHSIG(SIGKILL)`, immediate `getppid()` race check,
//!   inherited lifetime pipe FD EOF watchdog, and full process-group termination verification.

#[cfg(windows)]
#[allow(non_camel_case_types)]
mod win;

#[cfg(target_os = "linux")]
use crate::os_guard_unix::linux_impl;

#[cfg(all(unix, not(target_os = "linux")))]
use crate::os_guard_unix::unix_fallback;

#[cfg(any(windows, target_os = "linux"))]
use anyhow::Context;
use anyhow::ensure;
use std::path::PathBuf;

/// Specification for spawning a supervised worker subprocess.
///
/// Secrets MUST NEVER be placed in `args` (`argv`); pass short-lived edge tokens via stdin,
/// environment file path, or protected local pipe instead.
#[derive(Clone, Debug)]
pub struct ChildSpawnSpec {
    pub executable: PathBuf,
    pub args: Vec<String>,
    pub cwd: Option<PathBuf>,
    /// Optional path where child stderr (and stdout on Windows) is captured for startup diagnostics.
    pub stderr_log: Option<PathBuf>,
    /// Environment variables removed from the inherited child environment (applied before `env_set`).
    pub env_remove: Vec<String>,
    /// Environment variables set in the child environment (applied after `env_remove`).
    pub env_set: Vec<(String, String)>,
}

impl ChildSpawnSpec {
    pub fn new(executable: impl Into<PathBuf>, args: Vec<String>) -> Self {
        Self {
            executable: executable.into(),
            args,
            cwd: None,
            stderr_log: None,
            env_remove: Vec::new(),
            env_set: Vec::new(),
        }
    }

    pub fn with_stderr_log(mut self, path: impl Into<PathBuf>) -> Self {
        self.stderr_log = Some(path.into());
        self
    }

    pub fn with_env(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.env_set.push((key.into(), value.into()));
        self
    }

    pub fn with_env_remove(mut self, key: impl Into<String>) -> Self {
        self.env_remove.push(key.into());
        self
    }
}

/// Supervised child process handle guaranteeing child-tree termination on `terminate_and_wait`
/// or `Drop`.
pub struct SupervisedProcess {
    #[cfg(windows)]
    inner: win::WinJobChild,
    #[cfg(target_os = "linux")]
    inner: linux_impl::LinuxSupervisedChild,
    #[cfg(all(unix, not(target_os = "linux")))]
    inner: unix_fallback::UnixChild,
    stderr_log: Option<PathBuf>,
}

impl SupervisedProcess {
    pub fn spawn(spec: &ChildSpawnSpec) -> anyhow::Result<Self> {
        ensure!(
            !spec.executable.as_os_str().is_empty(),
            "child executable path must not be empty"
        );
        #[cfg(windows)]
        {
            let inner = win::spawn_in_kill_on_close_job(
                &spec.executable,
                &spec.args,
                spec.cwd.as_deref(),
                spec.stderr_log.as_deref(),
                &spec.env_remove,
                &spec.env_set,
            )
            .with_context(|| format!("failed to spawn Win32 Job-bound child {:?}", spec.executable))?;
            Ok(Self {
                inner,
                stderr_log: spec.stderr_log.clone(),
            })
        }
        #[cfg(target_os = "linux")]
        {
            let inner = linux_impl::spawn_via_supervisor_thread(spec)
                .with_context(|| format!("failed to spawn Linux supervised child {:?}", spec.executable))?;
            Ok(Self {
                inner,
                stderr_log: spec.stderr_log.clone(),
            })
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            let inner = unix_fallback::spawn_child(spec)?;
            Ok(Self {
                inner,
                stderr_log: spec.stderr_log.clone(),
            })
        }
    }

    pub fn pid(&self) -> u32 {
        self.inner.pid()
    }

    pub fn stderr_log_path(&self) -> Option<&std::path::Path> {
        self.stderr_log.as_deref()
    }

    /// Read the last `max_lines` non-empty lines from the captured stderr log, if configured.
    pub fn read_stderr_tail(&self, max_lines: usize) -> Option<String> {
        let path = self.stderr_log.as_deref()?;
        let raw = std::fs::read(path).ok()?;
        if raw.is_empty() {
            return None;
        }
        let start = raw.len().saturating_sub(16 * 1024);
        let text = String::from_utf8_lossy(&raw[start..]);
        let lines: Vec<&str> = text
            .lines()
            .map(str::trim_end)
            .filter(|l| !l.trim().is_empty())
            .collect();
        if lines.is_empty() {
            return None;
        }
        let keep_from = lines.len().saturating_sub(max_lines.max(1));
        Some(lines[keep_from..].join("\n"))
    }

    /// Wait for the root child process up to `timeout_ms` milliseconds.
    pub fn wait_timeout_ms(&mut self, timeout_ms: u32) -> anyhow::Result<Option<u32>> {
        self.inner.wait_timeout_ms(timeout_ms)
    }

    /// Forcefully terminate the entire worker tree (Job Object / process group) and verify
    /// every process in the tree has exited before returning `Ok(())`.
    pub fn terminate_and_wait(&mut self) -> anyhow::Result<()> {
        self.inner.terminate_and_wait()
    }
}

/// Child-side helper: on Linux, installs the parent-EOF watchdog thread reading
/// `ACCORD_LIFETIME_FD` and returns `Err` if thread creation fails.
pub fn install_child_parent_death_watchdog() -> anyhow::Result<()> {
    #[cfg(target_os = "linux")]
    {
        linux_impl::spawn_parent_eof_watchdog_from_env()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[cfg(windows)]
    use super::*;

    #[cfg(windows)]
    #[test]
    fn win32_job_object_abi_layout_and_spawn_exit() {
        win::verify_abi_layout();
        let comspec = std::env::var("COMSPEC").unwrap_or_else(|_| r"C:\Windows\System32\cmd.exe".into());
        let spec = ChildSpawnSpec::new(comspec, vec!["/c".into(), "exit".into(), "0".into()]);
        let mut child = SupervisedProcess::spawn(&spec).unwrap();
        assert!(child.pid() > 0);
        assert_eq!(child.wait_timeout_ms(5000).unwrap(), Some(0));
    }

    #[cfg(windows)]
    #[test]
    fn win32_job_object_captures_stderr_log_for_diagnostics() {
        let comspec = std::env::var("COMSPEC").unwrap_or_else(|_| r"C:\Windows\System32\cmd.exe".into());
        let log_path = std::env::temp_dir().join(format!("accord_stderr_cap_{}.log", std::process::id()));
        let _ = std::fs::remove_file(&log_path);
        let spec = ChildSpawnSpec::new(
            comspec,
            vec!["/c".into(), "echo wrapper_diag_line 1>&2 & exit /b 7".into()],
        )
        .with_stderr_log(&log_path);
        let mut child = SupervisedProcess::spawn(&spec).unwrap();
        assert_eq!(child.wait_timeout_ms(5000).unwrap(), Some(7));
        let tail = child.read_stderr_tail(10).expect("stderr tail should be captured");
        assert!(tail.contains("wrapper_diag_line"), "got: {tail:?}");
        let _ = std::fs::remove_file(&log_path);
    }

    #[cfg(windows)]
    #[test]
    fn win32_job_object_drop_and_terminate_kill_child_and_descendant() {
        let comspec = std::env::var("COMSPEC").unwrap_or_else(|_| r"C:\Windows\System32\cmd.exe".into());
        // Test 1: dropping `SupervisedProcess` WITHOUT calling `terminate_and_wait` kills child tree!
        let spec = ChildSpawnSpec::new(
            &comspec,
            vec!["/c".into(), "for /L %i in (1,1,50000000) do @rem".into()],
        );
        let mut child = SupervisedProcess::spawn(&spec).unwrap();
        let pid = child.pid();
        assert!(child.wait_timeout_ms(50).unwrap().is_none());
        assert!(win::is_pid_alive(pid));
        drop(child); // Triggers KILL_ON_JOB_CLOSE!
        assert!(!win::is_pid_alive(pid), "child survived Job Object handle close");

        // Test 2: explicit terminate_and_wait kills root + spawned grandchild (after verifying
        // grandchild actually started via readiness marker file) and verifies empty job!
        let pid_tag = std::process::id();
        let marker = std::env::temp_dir().join(format!("accord_grandchild_ready_{pid_tag}.tmp"));
        let child_bat = std::env::temp_dir().join(format!("accord_grandchild_{pid_tag}.bat"));
        let parent_bat = std::env::temp_dir().join(format!("accord_parent_{pid_tag}.bat"));
        let _ = std::fs::remove_file(&marker);
        std::fs::write(
            &child_bat,
            format!(
                "@echo off\r\necho READY > \"{}\"\r\nfor /L %%i in (1,1,50000000) do @rem\r\n",
                marker.display()
            ),
        )
        .unwrap();
        std::fs::write(
            &parent_bat,
            format!("@echo off\r\ncmd /c \"{}\"\r\n", child_bat.display()),
        )
        .unwrap();
        let nested_spec = ChildSpawnSpec::new(
            &comspec,
            vec!["/c".into(), parent_bat.to_string_lossy().into_owned()],
        );
        let mut parent = SupervisedProcess::spawn(&nested_spec).unwrap();
        let parent_pid = parent.pid();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !marker.exists() {
            assert!(
                std::time::Instant::now() < deadline,
                "grandchild never signaled readiness"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(parent.wait_timeout_ms(20).unwrap().is_none());
        parent.terminate_and_wait().unwrap();
        assert!(!win::is_pid_alive(parent_pid));
        let _ = std::fs::remove_file(&marker);
        let _ = std::fs::remove_file(&child_bat);
        let _ = std::fs::remove_file(&parent_bat);
    }

    #[cfg(windows)]
    #[test]
    fn win32_job_object_per_child_env_set_and_remove_does_not_mutate_parent() {
        let comspec = std::env::var("COMSPEC").unwrap_or_else(|_| r"C:\Windows\System32\cmd.exe".into());
        let pid_tag = std::process::id();
        let log_path = std::env::temp_dir().join(format!("accord_env_iso_{pid_tag}.log"));
        let script_path = std::env::temp_dir().join(format!("accord_env_iso_{pid_tag}.cmd"));
        let _ = std::fs::remove_file(&log_path);
        std::fs::write(
            &script_path,
            "@echo off\r\n\
             echo ADDED=%ACCORD_TEST_CHILD_ONLY_VAR%>&2\r\n\
             echo REMOVED=%CARGO_PKG_NAME%>&2\r\n\
             echo OVERRIDDEN=%ACCORD_TEST_REOVERRIDE%>&2\r\n",
        )
        .unwrap();

        assert_eq!(std::env::var("CARGO_PKG_NAME").as_deref(), Ok("accord-engine"));
        assert!(std::env::var_os("ACCORD_TEST_CHILD_ONLY_VAR").is_none());

        let spec = ChildSpawnSpec::new(
            &comspec,
            vec!["/c".into(), script_path.to_string_lossy().into_owned()],
        )
        .with_stderr_log(&log_path)
        .with_env("ACCORD_TEST_CHILD_ONLY_VAR", "child_value_42")
        // Verify case-insensitive removal on Windows.
        .with_env_remove("cargo_pkg_name")
        // Verify `env_set` runs after `env_remove` for the same key.
        .with_env_remove("ACCORD_TEST_REOVERRIDE")
        .with_env("ACCORD_TEST_REOVERRIDE", "fresh_val");

        let mut child = SupervisedProcess::spawn(&spec).unwrap();
        assert_eq!(child.wait_timeout_ms(5000).unwrap(), Some(0));

        // Parent environment must remain completely untouched.
        assert_eq!(std::env::var("CARGO_PKG_NAME").as_deref(), Ok("accord-engine"));
        assert!(std::env::var_os("ACCORD_TEST_CHILD_ONLY_VAR").is_none());
        assert!(std::env::var_os("ACCORD_TEST_REOVERRIDE").is_none());

        let captured = std::fs::read_to_string(&log_path).unwrap();
        let _ = std::fs::remove_file(&log_path);
        let _ = std::fs::remove_file(&script_path);
        assert!(captured.contains("ADDED=child_value_42"), "got: {captured:?}");
        assert!(!captured.contains("accord-engine"), "removed var leaked: {captured:?}");
        assert!(captured.contains("OVERRIDDEN=fresh_val"), "got: {captured:?}");
    }
}
