//! Unix/Linux process-group lifetime supervision:
//! - Dedicated long-lived supervisor thread spawns workers with `setpgid(0, 0)` + two pipes
//!   (`lifetime_pipe` and `done_pipe`) + forked in-group guardian that ignores catchable termination
//!   signals (`SIGTERM`/`SIGINT`/`SIGHUP`/`SIGQUIT`), closes all unrelated FDs (including Rust's
//!   internal exec-status pipe), survives worker exit (pinning `worker_pgid`), and is the SOLE
//!   issuer of `kill(-worker_pgid, SIGKILL)` on host death or teardown EOF.
//! - Guardian writes a 1-byte `'K'` ACK on `done_wr` ONLY after issuing `kill(-worker_pgid, SIGKILL)`;
//!   host verifies `'K'` + EOF (rejecting premature guardian death) and bounds root reaping via
//!   `try_wait` timeouts (never blocking indefinitely or resending host-side numeric `kill(-pgid)`).

#[cfg(target_os = "linux")]
mod linux_spawn;

#[cfg(not(any(
    target_os = "linux",
    target_os = "android",
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "dragonfly"
)))]
compile_error!("unsupported Unix target_os for raw O_NOFOLLOW flag");

#[cfg(all(
    any(target_os = "linux", target_os = "android"),
    not(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "riscv64",
        target_arch = "riscv32",
        target_arch = "loongarch64"
    ))
))]
compile_error!("unsupported Linux/Android target_arch for raw O_NOFOLLOW flag");

const UNIX_O_NOFOLLOW: i32 = {
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "aarch64", target_arch = "arm")
    ))]
    {
        0o100000
    }
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "x86_64",
            target_arch = "x86",
            target_arch = "riscv64",
            target_arch = "riscv32",
            target_arch = "loongarch64"
        )
    ))]
    {
        0o400000
    }
    #[cfg(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "dragonfly"
    ))]
    {
        0x0100
    }
};

fn open_stderr_log_exclusive(log_path: &std::path::Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    if let Some(parent) = log_path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(UNIX_O_NOFOLLOW)
        .open(log_path)
}

#[cfg(target_os = "linux")]
pub(crate) mod linux_impl {
    pub(crate) use super::linux_spawn::{
        spawn_parent_eof_watchdog_from_env, spawn_via_supervisor_thread,
    };
    use anyhow::bail;
    use std::ffi::{c_int, c_long, c_short, c_ulong, c_void};
    use std::io;
    use std::os::unix::io::{AsRawFd, OwnedFd};
    use std::os::unix::process::ExitStatusExt;
    use std::process::Child;
    use std::time::{Duration, Instant};

    pub(super) const SIGHUP: c_int = 1;
    pub(super) const SIGINT: c_int = 2;
    pub(super) const SIGQUIT: c_int = 3;
    pub(super) const SIGKILL: c_int = 9;
    pub(super) const SIGPIPE: c_int = 13;
    pub(super) const SIGTERM: c_int = 15;
    pub(super) const SIG_IGN: usize = 1;
    pub(super) const F_DUPFD: c_int = 0;
    pub(super) const F_SETFD: c_int = 2;
    pub(super) const FD_CLOEXEC: c_int = 1;
    pub(super) const O_CLOEXEC: c_int = 0o2000000;
    pub(super) const EINTR: i32 = 4;
    pub(super) const _SC_OPEN_MAX: c_int = 4;
    // Linux unified syscall number across x86_64, aarch64, riscv64, arm (Linux 5.9+).
    pub(super) const SYS_CLOSE_RANGE: c_long = 436;
    const POLLIN: c_short = 0x0001;
    const POLLHUP: c_short = 0x0010;

    #[repr(C)]
    pub(super) struct PollFd {
        fd: c_int,
        events: c_short,
        revents: c_short,
    }

    unsafe extern "C" {
        pub(super) fn getpid() -> c_int;
        pub(super) fn getppid() -> c_int;
        pub(super) fn fork() -> c_int;
        pub(super) fn setpgid(pid: c_int, pgid: c_int) -> c_int;
        pub(super) fn kill(pid: c_int, sig: c_int) -> c_int;
        pub(super) fn signal(sig: c_int, handler: usize) -> usize;
        pub(super) fn pipe2(fds: *mut [c_int; 2], flags: c_int) -> c_int;
        pub(super) fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
        pub(super) fn dup2(oldfd: c_int, newfd: c_int) -> c_int;
        pub(super) fn close(fd: c_int) -> c_int;
        pub(super) fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
        pub(super) fn write(fd: c_int, buf: *const c_void, count: usize) -> isize;
        pub(super) fn poll(fds: *mut PollFd, nfds: c_ulong, timeout: c_int) -> c_int;
        pub(super) fn sysconf(name: c_int) -> c_long;
        pub(super) fn syscall(num: c_long, ...) -> c_long;
        pub(super) fn _exit(status: c_int) -> !;
    }

    pub(super) enum GuardianState {
        Active { fd: OwnedFd, saw_kill_ack: bool },
        Acked,
        FailedPrematureEof,
    }

    pub(crate) struct LinuxSupervisedChild {
        pub(super) child: Child,
        pub(super) root_reaped: bool,
        pub(super) pgid_cleaned: bool,
        pub(super) cached_exit_code: Option<u32>,
        /// Dropping this write end signals the in-group guardian (sole `kill(-pgid)` issuer).
        pub(super) lifetime_pipe_wr: Option<OwnedFd>,
        /// Tracks explicit guardian completion state (`'K'` + EOF vs premature death).
        pub(super) guardian: GuardianState,
    }

    impl LinuxSupervisedChild {
        pub(crate) fn pid(&self) -> u32 {
            self.child.id()
        }

        pub(crate) fn wait_timeout_ms(&mut self, timeout_ms: u32) -> anyhow::Result<Option<u32>> {
            if let Some(code) = self.cached_exit_code {
                return Ok(Some(code));
            }
            let deadline = Instant::now() + Duration::from_millis(timeout_ms as u64);
            loop {
                if let Some(status) = self.child.try_wait()? {
                    self.root_reaped = true;
                    let code = status
                        .code()
                        .unwrap_or_else(|| 128 + status.signal().unwrap_or(9))
                        as u32;
                    self.cached_exit_code = Some(code);
                    // Keep `lifetime_pipe_wr` open and `pgid_cleaned = false` so the guardian
                    // stays alive pinning `worker_pgid` until `terminate_and_wait()` or `Drop`!
                    return Ok(Some(code));
                }
                if Instant::now() >= deadline {
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        fn wait_guardian_ack(&mut self, timeout: Duration) -> io::Result<bool> {
            let (raw_fd, mut saw_kill_ack) = match self.guardian {
                GuardianState::Acked => return Ok(true),
                GuardianState::FailedPrematureEof => {
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "Linux worker group guardian exited prematurely without kill ACK",
                    ));
                }
                GuardianState::Active { ref fd, saw_kill_ack } => (fd.as_raw_fd(), saw_kill_ack),
            };
            let deadline = Instant::now() + timeout;
            let mut b = [0u8; 1];
            loop {
                let rem = deadline.saturating_duration_since(Instant::now());
                let rem_ms = rem.as_millis().min(c_int::MAX as u128) as c_int;
                let mut pfd = PollFd {
                    fd: raw_fd,
                    events: POLLIN | POLLHUP,
                    revents: 0,
                };
                let rc = unsafe { poll(&mut pfd, 1, rem_ms) };
                if rc < 0 {
                    let err = io::Error::last_os_error();
                    if err.raw_os_error() == Some(EINTR) {
                        continue;
                    }
                    return Err(err);
                }
                if rc == 0 {
                    if let GuardianState::Active {
                        saw_kill_ack: ref mut saved,
                        ..
                    } = self.guardian
                    {
                        *saved = saw_kill_ack;
                    }
                    return Ok(false);
                }
                let n = unsafe { read(raw_fd, b.as_mut_ptr() as *mut c_void, 1) };
                if n == 1 {
                    if b[0] == b'K' {
                        saw_kill_ack = true;
                    } else if b[0] == b'F' {
                        self.guardian = GuardianState::FailedPrematureEof;
                        return Err(io::Error::new(
                            io::ErrorKind::Other,
                            "Linux worker group guardian reported kill(-pgid, SIGKILL) failure",
                        ));
                    }
                    continue;
                }
                if n == 0 {
                    if saw_kill_ack {
                        self.guardian = GuardianState::Acked;
                        return Ok(true);
                    }
                    self.guardian = GuardianState::FailedPrematureEof;
                    return Err(io::Error::new(
                        io::ErrorKind::BrokenPipe,
                        "Linux worker group guardian exited prematurely without kill ACK",
                    ));
                }
                let err = io::Error::last_os_error();
                if err.raw_os_error() == Some(EINTR) {
                    continue;
                }
                return Err(err);
            }
        }

        fn reap_root_bounded(&mut self, timeout: Duration) -> io::Result<bool> {
            if self.root_reaped {
                return Ok(true);
            }
            let deadline = Instant::now() + timeout;
            loop {
                if self.child.try_wait()?.is_some() {
                    self.root_reaped = true;
                    return Ok(true);
                }
                if Instant::now() >= deadline {
                    return Ok(false);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        pub(crate) fn terminate_and_wait(&mut self) -> anyhow::Result<()> {
            if self.pgid_cleaned {
                return Ok(());
            }
            // Release lifetime pipe write end: the in-group guardian is the SOLE issuer of
            // `kill(-worker_pgid, SIGKILL)`, eliminating any host-side numeric PGID-reuse race.
            let _ = self.lifetime_pipe_wr.take();
            if !self.wait_guardian_ack(Duration::from_secs(5))? {
                bail!("timed out waiting for Linux worker group guardian teardown ACK");
            }
            if !self.reap_root_bounded(Duration::from_secs(5))? {
                bail!("timed out reaping Linux worker root process after guardian kill ACK");
            }
            self.pgid_cleaned = true;
            Ok(())
        }
    }

    impl Drop for LinuxSupervisedChild {
        fn drop(&mut self) {
            if self.pgid_cleaned {
                return;
            }
            let _ = self.lifetime_pipe_wr.take();
            let ack_ok = self.wait_guardian_ack(Duration::from_secs(2)).unwrap_or(false);
            let reaped_ok = self.reap_root_bounded(Duration::from_secs(2)).unwrap_or(false);
            if ack_ok && reaped_ok {
                self.pgid_cleaned = true;
            }
        }
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
pub(crate) mod unix_fallback {
    use crate::os_guard::ChildSpawnSpec;
    use std::process::{Child, Command};
    use std::time::{Duration, Instant};

    pub(crate) struct UnixChild {
        child: Child,
    }

    impl UnixChild {
        pub(crate) fn pid(&self) -> u32 {
            self.child.id()
        }

        pub(crate) fn wait_timeout_ms(&mut self, timeout_ms: u32) -> anyhow::Result<Option<u32>> {
            let deadline = Instant::now() + Duration::from_millis(timeout_ms as u64);
            loop {
                if let Some(status) = self.child.try_wait()? {
                    return Ok(Some(status.code().unwrap_or(1) as u32));
                }
                if Instant::now() >= deadline {
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }

        pub(crate) fn terminate_and_wait(&mut self) -> anyhow::Result<()> {
            self.child.kill()?;
            let _ = self.child.wait()?;
            Ok(())
        }
    }

    impl Drop for UnixChild {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    pub(crate) fn spawn_child(spec: &ChildSpawnSpec) -> anyhow::Result<UnixChild> {
        let mut cmd = Command::new(&spec.executable);
        cmd.args(&spec.args);
        if let Some(ref cwd) = spec.cwd {
            cmd.current_dir(cwd);
        }
        if let Some(ref log_path) = spec.stderr_log {
            let f = super::open_stderr_log_exclusive(log_path)?;
            cmd.stderr(std::process::Stdio::from(f));
        }
        for k in &spec.env_remove {
            cmd.env_remove(k);
        }
        for (k, v) in &spec.env_set {
            cmd.env(k, v);
        }
        Ok(UnixChild { child: cmd.spawn()? })
    }
}
