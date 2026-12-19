//! OS-native shared memory backing (`CreateFileMappingW` with owner-only DACL on Windows;
//! `shm_open(O_CREAT | O_EXCL, 0o600)` + `ftruncate` + `mmap` + `shm_unlink` on Unix).
//!
//! - **Inputs**: shared memory object name, positive byte length, and open timeout.
//! - **Outputs**: [`OsShmRegion`] raw memory mapping handle with exclusive creation and
//!   automatic OS resource cleanup on drop.
//! - **Invariants**: Windows and Unix FFI implementations live in [`win`] and [`unix`] with
//!   explicit `// SAFETY:` contracts and zero third-party crate dependencies.

#[cfg(windows)]
#[allow(non_camel_case_types)]
mod win;
#[cfg(windows)]
pub(crate) use win::OsShmRegion;

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub(crate) use unix::OsShmRegion;
