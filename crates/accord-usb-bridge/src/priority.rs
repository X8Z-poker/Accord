//! Best-effort Windows process and thread priority elevation for `accord-usb-bridge`.
//!
//! Input: none (operates on the calling process or thread).
//! Output: elevates bridge I/O threads (`usb-tx`, `usb-rx`, `tcp-rx`, `tcp-tx`) and the bridge
//! process so USB bulk forwarding is not preempted by saturated host CPU MoE threads.
//! Invariants: strictly best-effort (never fails startup if OS policy declines elevation),
//! zero external crates, and compiles to no-ops on non-Windows targets.

#[cfg(windows)]
mod imp {
    use core::ffi::c_void;

    const HIGH_PRIORITY_CLASS: u32 = 0x0000_0080;
    const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;
    const THREAD_PRIORITY_HIGHEST: i32 = 2;

    // SAFETY: Standard `kernel32.dll` Win32 exports with documented `extern "system"` ABIs.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn SetPriorityClass(h_process: *mut c_void, dw_priority_class: u32) -> i32;
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadPriority(h_thread: *mut c_void, n_priority: i32) -> i32;
    }

    pub(crate) fn boost_process() -> bool {
        // SAFETY: `GetCurrentProcess` returns a valid pseudo-handle for the current process,
        // and `SetPriorityClass` accepts `HIGH_PRIORITY_CLASS` without requiring handle close.
        unsafe { SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) != 0 }
    }

    pub(crate) fn boost_usb_io() -> bool {
        // SAFETY: `GetCurrentThread` returns a valid pseudo-handle for the calling thread,
        // and `SetThreadPriority` accepts `THREAD_PRIORITY_HIGHEST` (2).
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) != 0 }
    }

    pub(crate) fn boost_tcp_io() -> bool {
        // SAFETY: `GetCurrentThread` returns a valid pseudo-handle for the calling thread,
        // and `SetThreadPriority` accepts `THREAD_PRIORITY_ABOVE_NORMAL` (1).
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) != 0 }
    }
}

/// Elevate the `accord-usb-bridge` process priority class on Windows (best-effort).
pub fn boost_bridge_process_priority() -> bool {
    #[cfg(windows)]
    {
        imp::boost_process()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Elevate a dedicated USB bulk I/O thread (`usb-tx` / `usb-rx`) to `THREAD_PRIORITY_HIGHEST`.
pub(crate) fn boost_usb_io_thread() -> bool {
    #[cfg(windows)]
    {
        imp::boost_usb_io()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Elevate a local loopback TCP bridge thread (`tcp-rx` / `tcp-tx`) to `THREAD_PRIORITY_ABOVE_NORMAL`.
pub(crate) fn boost_tcp_io_thread() -> bool {
    #[cfg(windows)]
    {
        imp::boost_tcp_io()
    }
    #[cfg(not(windows))]
    {
        false
    }
}
