//! Independent MIT-licensed Windows WinUSB AOA raw bulk <-> local TCP bridge crate for Accord.
//!
//! Input: AOA USB bulk endpoints (via dynamic Windows WinUSB/SetupAPI FFI) and local TCP clients.
//! Output: multiplexed TCP <-> USB tunneling (`CH_AGENT`, `CH_STAGE`, `CH_EP`), AOA device
//! switching (`51/52/53`), USB device enumeration, and USB bulk RTT/throughput benchmarks.
//! Invariants: zero new external crates beyond Accord's approved workspace dependencies and
//! zero coupling to `accord-wire` or `accord-wire-c`.

pub mod bench;
pub mod bridge;
mod bridge_tx;
mod channel_writer;
pub mod device;
pub mod priority;
pub mod protocol;
mod recovery;
pub mod tcp_tune;
pub mod transport;
pub mod winusb_aoa;
pub mod winusb_enum;
#[cfg(windows)]
pub mod winusb_ffi;
pub mod winusb_io;
#[cfg(windows)]
mod winusb_pipe_setup;
#[cfg(windows)]
mod winusb_ring;
#[cfg(windows)]
pub mod winusb_setup_ffi;

#[cfg(test)]
mod bridge_tests;
