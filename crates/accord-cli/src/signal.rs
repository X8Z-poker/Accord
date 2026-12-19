//! Process-wide lock-free OS signal handler (`Ctrl+C` / `SIGTERM`) for graceful shutdown.
//!
//! Role: translates OS console/signal interrupts into cooperative shutdown flags so active
//! `GatewayServer`, `ManagedAgentServer`, and `LiveWorkerFleet` drops can terminate child
//! processes and send remote `StopWorker` RPCs cleanly.
//! Inputs: OS `SetConsoleCtrlHandler` events (Windows) or `SIGINT`/`SIGTERM` (Unix).
//! Outputs: `is_interrupted()` / `ensure_not_interrupted()` queries for main loops.
//! Invariants: handler body uses only lock-free atomics and async-signal-safe termination;
//! 1st signal sets the interrupted flag, 2nd signal forces immediate exit with status `130`.

use anyhow::{Result, bail};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[cfg_attr(target_os = "ios", allow(dead_code))]
const FORCE_EXIT_CODE: i32 = 130;

/// Lock-free interrupt state shared between the OS signal handler and cooperative loops.
struct SignalState {
    interrupted: AtomicBool,
    count: AtomicUsize,
}

impl SignalState {
    const fn new() -> Self {
        Self {
            interrupted: AtomicBool::new(false),
            count: AtomicUsize::new(0),
        }
    }

    /// Record a signal arrival; returns `true` when this is a repeat signal requiring force exit.
    #[cfg_attr(target_os = "ios", allow(dead_code))]
    fn record_signal(&self) -> bool {
        let prev = self.count.fetch_add(1, Ordering::SeqCst);
        self.interrupted.store(true, Ordering::SeqCst);
        prev >= 1
    }

    fn is_interrupted(&self) -> bool {
        self.interrupted.load(Ordering::SeqCst)
    }

    fn count(&self) -> usize {
        self.count.load(Ordering::SeqCst)
    }

    #[cfg(test)]
    fn reset(&self) {
        self.interrupted.store(false, Ordering::SeqCst);
        self.count.store(0, Ordering::SeqCst);
    }
}

static GLOBAL_SIGNAL: SignalState = SignalState::new();
static INSTALL_GUARD: Mutex<bool> = Mutex::new(false);

#[cfg_attr(target_os = "ios", allow(dead_code))]
fn handle_signal_event() {
    if GLOBAL_SIGNAL.record_signal() {
        platform::force_exit(FORCE_EXIT_CODE);
    }
}

/// Install process-wide OS signal handlers idempotently.
#[allow(dead_code)]
pub fn install_signal_handlers() -> Result<()> {
    let mut installed = INSTALL_GUARD.lock().unwrap_or_else(|e| e.into_inner());
    if *installed {
        return Ok(());
    }
    platform::install()?;
    *installed = true;
    Ok(())
}

/// Returns `true` after the first interrupt signal (or cooperative interrupt request).
pub fn is_interrupted() -> bool {
    GLOBAL_SIGNAL.is_interrupted()
}

/// Returns the number of interrupt signals observed so far.
#[allow(dead_code)]
pub fn signal_count() -> usize {
    GLOBAL_SIGNAL.count()
}

/// Returns `Err` if an interrupt signal has been received, otherwise `Ok(())`.
#[allow(dead_code)]
pub fn ensure_not_interrupted() -> Result<()> {
    if is_interrupted() {
        bail!("interrupted by signal (Ctrl+C / SIGTERM)");
    }
    Ok(())
}

/// Reset global interrupt state for isolated unit tests.
#[cfg(test)]
#[allow(dead_code)]
pub fn reset_for_test() {
    GLOBAL_SIGNAL.reset();
}

#[cfg(windows)]
mod platform {
    use super::handle_signal_event;
    use anyhow::{Result, bail};

    const CTRL_C_EVENT: u32 = 0;
    const CTRL_BREAK_EVENT: u32 = 1;
    const CTRL_CLOSE_EVENT: u32 = 2;

    type HandlerRoutine = unsafe extern "system" fn(u32) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<HandlerRoutine>, add: i32) -> i32;
        fn ExitProcess(exit_code: u32) -> !;
    }

    unsafe extern "system" fn console_ctrl_handler(ctrl_type: u32) -> i32 {
        match ctrl_type {
            CTRL_C_EVENT | CTRL_BREAK_EVENT | CTRL_CLOSE_EVENT => {
                handle_signal_event();
                1
            }
            _ => 0,
        }
    }

    pub fn install() -> Result<()> {
        let ok = unsafe { SetConsoleCtrlHandler(Some(console_ctrl_handler), 1) };
        if ok == 0 {
            bail!(
                "SetConsoleCtrlHandler failed: {}",
                std::io::Error::last_os_error()
            );
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn force_exit(code: i32) -> ! {
        unsafe { ExitProcess(code as u32) }
    }
}

#[cfg(all(unix, not(target_os = "ios")))]
mod platform {
    use super::handle_signal_event;
    use anyhow::{Result, bail};

    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    const SIG_ERR: usize = usize::MAX;

    type SigHandler = unsafe extern "C" fn(i32);

    unsafe extern "C" {
        fn signal(sig: i32, handler: SigHandler) -> usize;
        fn _exit(status: i32) -> !;
    }

    unsafe extern "C" fn unix_signal_handler(_sig: i32) {
        handle_signal_event();
    }

    pub fn install() -> Result<()> {
        unsafe {
            if signal(SIGINT, unix_signal_handler) == SIG_ERR {
                bail!("failed to install SIGINT handler");
            }
            if signal(SIGTERM, unix_signal_handler) == SIG_ERR {
                bail!("failed to install SIGTERM handler");
            }
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub fn force_exit(code: i32) -> ! {
        unsafe { _exit(code) }
    }
}

#[cfg(not(any(windows, all(unix, not(target_os = "ios")))))]
mod platform {
    use anyhow::Result;

    pub fn install() -> Result<()> {
        Ok(())
    }

    #[allow(dead_code)]
    pub fn force_exit(code: i32) -> ! {
        std::process::exit(code)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signal_state_first_sets_interrupted_second_triggers_force_exit() {
        let state = SignalState::new();
        assert!(!state.is_interrupted());
        assert_eq!(state.count(), 0);

        // First signal: cooperative graceful shutdown (no force exit).
        let force_1 = state.record_signal();
        assert!(!force_1);
        assert!(state.is_interrupted());
        assert_eq!(state.count(), 1);

        // Second signal: requests immediate forced exit (code 130).
        let force_2 = state.record_signal();
        assert!(force_2);
        assert!(state.is_interrupted());
        assert_eq!(state.count(), 2);

        // Reset restores clean initial state.
        state.reset();
        assert!(!state.is_interrupted());
        assert_eq!(state.count(), 0);
    }

    #[test]
    fn install_signal_handlers_is_idempotent_and_initially_uninterrupted() {
        install_signal_handlers().expect("first install succeeds");
        install_signal_handlers().expect("second install is idempotent");
        assert!(!is_interrupted());
        ensure_not_interrupted().expect("initially uninterrupted");
    }
}
