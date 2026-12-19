//! Linux supervisor-thread spawn path, double-fork pinner/guardian setup, and child-side
//! `ACCORD_LIFETIME_FD` parent-EOF watchdog.
//!
//! Inputs: `ChildSpawnSpec` on the host side and `ACCORD_LIFETIME_FD` env var on the child side.
//! Outputs: `LinuxSupervisedChild` pinned by an in-group pinner and supervised by an out-of-group
//! guardian that issues `kill(-worker_pgid, SIGKILL)` and writes `'K'` / `'F'` on `done_wr`.
//! Invariants: all fallible setup completes before forking pinner/guardian, and unrelated FDs are
//! closed in both helper processes before blocking on the lifetime pipe.

use super::linux_impl::{
    _SC_OPEN_MAX, _exit, EINTR, F_DUPFD, F_SETFD, FD_CLOEXEC, GuardianState, LinuxSupervisedChild,
    O_CLOEXEC, SIG_IGN, SIGHUP, SIGINT, SIGKILL, SIGPIPE, SIGQUIT, SIGTERM, SYS_CLOSE_RANGE, close,
    dup2, fcntl, fork, getpid, getppid, kill, pipe2, poll, read, setpgid, signal, syscall, sysconf,
    write,
};
use crate::os_guard::ChildSpawnSpec;
use std::ffi::{c_int, c_ulong, c_void};
use std::io;
use std::os::unix::io::{FromRawFd, OwnedFd};
use std::os::unix::process::CommandExt;
use std::process::Command;
use std::sync::{OnceLock, mpsc};

struct SpawnReq {
    spec: ChildSpawnSpec,
    reply: mpsc::Sender<io::Result<LinuxSupervisedChild>>,
}

static SUPERVISOR_TX: OnceLock<Result<mpsc::Sender<SpawnReq>, String>> = OnceLock::new();

pub(crate) fn spawn_via_supervisor_thread(
    spec: &ChildSpawnSpec,
) -> io::Result<LinuxSupervisedChild> {
    let tx_res = SUPERVISOR_TX.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<SpawnReq>();
        std::thread::Builder::new()
            .name("accord-linux-supervisor".into())
            .spawn(move || {
                while let Ok(req) = rx.recv() {
                    let res = spawn_on_current_thread(&req.spec);
                    let _ = req.reply.send(res);
                }
            })
            .map(|_| tx)
            .map_err(|e| format!("failed to spawn accord-linux-supervisor thread: {e}"))
    });
    let tx = tx_res
        .as_ref()
        .map_err(|msg| io::Error::new(io::ErrorKind::Other, msg.clone()))?;
    let (reply_tx, reply_rx) = mpsc::channel();
    tx.send(SpawnReq {
        spec: spec.clone(),
        reply: reply_tx,
    })
    .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "supervisor thread stopped"))?;
    reply_rx
        .recv()
        .map_err(|_| io::Error::new(io::ErrorKind::BrokenPipe, "supervisor reply dropped"))?
}

fn spawn_on_current_thread(spec: &ChildSpawnSpec) -> io::Result<LinuxSupervisedChild> {
    let mut life_fds = [-1 as c_int; 2];
    if unsafe { pipe2(&mut life_fds, O_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let life_rd = life_fds[0];
    let life_wr = unsafe { OwnedFd::from_raw_fd(life_fds[1]) };

    let mut done_fds = [-1 as c_int; 2];
    if unsafe { pipe2(&mut done_fds, O_CLOEXEC) } != 0 {
        unsafe {
            close(life_rd);
        }
        return Err(io::Error::last_os_error());
    }
    let done_rd = unsafe { OwnedFd::from_raw_fd(done_fds[0]) };
    let done_wr = done_fds[1];
    let expected_ppid = unsafe { getpid() };

    let mut cmd = Command::new(&spec.executable);
    cmd.args(&spec.args);
    if let Some(ref cwd) = spec.cwd {
        cmd.current_dir(cwd);
    }
    if let Some(ref log_path) = spec.stderr_log {
        let f = match super::open_stderr_log_exclusive(log_path) {
            Ok(f) => f,
            Err(err) => {
                unsafe {
                    close(life_rd);
                    close(done_wr);
                }
                return Err(err);
            }
        };
        cmd.stderr(std::process::Stdio::from(f));
    }
    for k in &spec.env_remove {
        cmd.env_remove(k);
    }
    for (k, v) in &spec.env_set {
        cmd.env(k, v);
    }
    cmd.env("ACCORD_LIFETIME_FD", life_rd.to_string());
    unsafe {
        cmd.pre_exec(move || {
            close(life_fds[1]);
            close(done_fds[0]);
            // Complete ALL fallible checks (parent liveness, PGID, FD flags) BEFORE forking
            // `pinner` and `guardian` so zero fallible work remains after they start!
            if getppid() != expected_ppid {
                _exit(127);
            }
            if setpgid(0, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            if fcntl(life_rd, F_SETFD, 0) != 0 {
                return Err(io::Error::last_os_error());
            }
            let worker_pgid = getpid();

            // Fork a tiny in-group pinner that keeps `life_rd` on fd 3 (closing `0..2`, `done_wr`,
            // and all FDs >= 4) so `worker_pgid` remains strictly pinned until teardown, and
            // self-exits after a 200 ms grace period on pipe EOF if `guardian` ever died early.
            let pinner_pid = fork();
            if pinner_pid < 0 {
                return Err(io::Error::last_os_error());
            }
            if pinner_pid == 0 {
                signal(SIGTERM, SIG_IGN);
                signal(SIGINT, SIG_IGN);
                signal(SIGHUP, SIG_IGN);
                signal(SIGQUIT, SIG_IGN);
                signal(SIGPIPE, SIG_IGN);
                if life_rd != 3 && dup2(life_rd, 3) < 0 {
                    _exit(126);
                }
                close(0);
                close(1);
                close(2);
                if syscall(SYS_CLOSE_RANGE, 4 as c_ulong, u32::MAX as c_ulong, 0 as c_ulong) != 0 {
                    let limit = sysconf(_SC_OPEN_MAX).clamp(1024, 65536) as c_int;
                    let mut fd = 4;
                    while fd < limit {
                        close(fd);
                        fd += 1;
                    }
                }
                let mut b = [0u8; 1];
                loop {
                    let n = read(3, b.as_mut_ptr() as *mut c_void, 1);
                    if n == 0 {
                        let _ = poll(std::ptr::null_mut(), 0, 200);
                        _exit(0);
                    }
                    if n < 0 {
                        let err = io::Error::last_os_error().raw_os_error();
                        if err == Some(EINTR) {
                            continue;
                        }
                        let _ = poll(std::ptr::null_mut(), 0, 200);
                        _exit(0);
                    }
                }
            }

            let guard_pid = fork();
            if guard_pid < 0 {
                let err = io::Error::last_os_error();
                let _ = kill(pinner_pid, SIGKILL);
                return Err(err);
            }
            if guard_pid == 0 {
                // Ignore catchable termination signals AND SIGPIPE, and place the guardian in
                // its OWN process group so it survives `kill(-worker_pgid, SIGKILL)` and writes
                // `'K'` strictly AFTER `kill(-worker_pgid, SIGKILL) == 0` succeeds!
                signal(SIGTERM, SIG_IGN);
                signal(SIGINT, SIG_IGN);
                signal(SIGHUP, SIG_IGN);
                signal(SIGQUIT, SIG_IGN);
                signal(SIGPIPE, SIG_IGN);
                if setpgid(0, 0) != 0 {
                    let _ = kill(-worker_pgid, SIGKILL);
                    _exit(126);
                }

                // Move `life_rd` -> fd 3 and `done_wr` -> fd 4, then close ALL other inherited
                // FDs (including stdio & Rust's internal exec-status pipe) before blocking.
                let l_fd = life_rd;
                let mut d_fd = done_wr;
                if d_fd == 3 {
                    d_fd = fcntl(d_fd, F_DUPFD, 5);
                    if d_fd < 0 {
                        let _ = kill(-worker_pgid, SIGKILL);
                        _exit(126);
                    }
                }
                if l_fd != 3 && dup2(l_fd, 3) < 0 {
                    let _ = kill(-worker_pgid, SIGKILL);
                    _exit(126);
                }
                if d_fd != 4 && dup2(d_fd, 4) < 0 {
                    let _ = kill(-worker_pgid, SIGKILL);
                    _exit(126);
                }
                close(0);
                close(1);
                close(2);
                if syscall(SYS_CLOSE_RANGE, 5 as c_ulong, u32::MAX as c_ulong, 0 as c_ulong) != 0 {
                    let limit = sysconf(_SC_OPEN_MAX).clamp(1024, 65536) as c_int;
                    let mut fd = 5;
                    while fd < limit {
                        close(fd);
                        fd += 1;
                    }
                }
                let mut b = [0u8; 1];
                loop {
                    let n = read(3, b.as_mut_ptr() as *mut c_void, 1);
                    if n == 0 {
                        if kill(-worker_pgid, SIGKILL) == 0 {
                            let ack = [b'K'];
                            let _ = write(4, ack.as_ptr() as *const c_void, 1);
                            _exit(0);
                        } else {
                            let fail = [b'F'];
                            let _ = write(4, fail.as_ptr() as *const c_void, 1);
                            _exit(1);
                        }
                    }
                    if n < 0 {
                        let err = io::Error::last_os_error().raw_os_error();
                        if err == Some(EINTR) {
                            continue;
                        }
                        if kill(-worker_pgid, SIGKILL) == 0 {
                            let ack = [b'K'];
                            let _ = write(4, ack.as_ptr() as *const c_void, 1);
                            _exit(0);
                        } else {
                            let fail = [b'F'];
                            let _ = write(4, fail.as_ptr() as *const c_void, 1);
                            _exit(1);
                        }
                    }
                }
            }
            // Worker must not hold `done_wr` open (only guardian owns it).
            close(done_wr);
            Ok(())
        });
    }

    let spawn_res = cmd.spawn();
    unsafe {
        close(life_rd);
        close(done_wr);
    }
    let child = spawn_res?;
    Ok(LinuxSupervisedChild {
        child,
        root_reaped: false,
        pgid_cleaned: false,
        cached_exit_code: None,
        lifetime_pipe_wr: Some(life_wr),
        guardian: GuardianState::Active {
            fd: done_rd,
            saw_kill_ack: false,
        },
    })
}

pub(crate) fn spawn_parent_eof_watchdog_from_env() -> anyhow::Result<()> {
    let Ok(val) = std::env::var("ACCORD_LIFETIME_FD") else {
        return Ok(());
    };
    let fd: c_int = val.parse()?;
    if unsafe { fcntl(fd, F_SETFD, FD_CLOEXEC) } != 0 {
        return Err(io::Error::last_os_error().into());
    }
    std::thread::Builder::new()
        .name("accord-parent-eof".into())
        .spawn(move || {
            let mut byte = [0u8; 1];
            loop {
                let n = unsafe { read(fd, byte.as_mut_ptr() as *mut c_void, 1) };
                if n == 0 {
                    // Exit worker immediately; the in-group guardian handles `kill(-pgid, SIGKILL)`.
                    unsafe {
                        _exit(1);
                    }
                }
                if n < 0 {
                    let err = io::Error::last_os_error().raw_os_error();
                    if err == Some(EINTR) {
                        continue;
                    }
                    unsafe {
                        _exit(1);
                    }
                }
            }
        })?;
    Ok(())
}
