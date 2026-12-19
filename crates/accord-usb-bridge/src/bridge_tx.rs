//! Dedicated USB bulk OUT (`usb-tx`) loop with non-blocking frame coalescing and pipe recovery.
//!
//! Input: epoch-tagged `QueuedFrame`s from local TCP readers, keepalives, and recovery closes.
//! Output: coalesced bulk OUT transfers up to `MAX_TX_WIRE_LEN` (`16_383 B`) with zero extra
//! latency on single frames, priority post-recovery close ordering, and idle `flush_out()` reaping.
//! Invariants: a frame that does not fit the current batch is stored in `deferred` and emitted
//! immediately on the next iteration (never dropped or stranded in memory); stale-epoch frames
//! are discarded without touching the USB transport.

use crate::channel_writer::ChannelTable;
use crate::priority::boost_usb_io_thread;
use crate::protocol::{
    CH_AGENT, CH_EP, CH_STAGE, FLAG_CLOSE, FLAG_DATA, FLAG_OPEN, HEADER_LEN, MAX_TX_WIRE_LEN,
    MAX_USB_CHUNK, append_short_packet_pad_if_needed, encode_frame_into,
};
use crate::recovery::{QueuedFrame, RecoveryCoordinator};
use crate::transport::UsbBulkTransport;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[inline]
fn channel_slot_index(channel: u8) -> Option<usize> {
    match channel {
        CH_AGENT => Some(0),
        CH_STAGE => Some(1),
        CH_EP => Some(2),
        _ => None,
    }
}

/// Returns `false` when an outbound `FLAG_DATA` frame belongs to a closed or superseded stream.
pub(crate) fn should_send_outbound(open_stream_ids: &[Option<u32>; 3], qf: &QueuedFrame) -> bool {
    if qf.frame.flags != FLAG_DATA {
        return true;
    }
    let Some(idx) = channel_slot_index(qf.frame.channel) else {
        return true;
    };
    qf.stream_id.is_some() && open_stream_ids[idx] == qf.stream_id
}

/// Update per-channel active outbound `stream_id` tracking right before encoding a frame.
pub(crate) fn record_outbound_frame(open_stream_ids: &mut [Option<u32>; 3], qf: &QueuedFrame) {
    let Some(idx) = channel_slot_index(qf.frame.channel) else {
        return;
    };
    match qf.frame.flags {
        FLAG_OPEN => {
            if let Some(sid) = qf.frame.stream_id_le() {
                open_stream_ids[idx] = Some(sid);
            }
        }
        FLAG_CLOSE => match qf.frame.stream_id_le() {
            Some(sid) => {
                if open_stream_ids[idx] == Some(sid) {
                    open_stream_ids[idx] = None;
                }
            }
            None => open_stream_ids[idx] = None,
        },
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_usb_tx_loop(
    transport: Arc<dyn UsbBulkTransport>,
    table: Arc<ChannelTable>,
    recovery: Arc<RecoveryCoordinator>,
    tx_rx: mpsc::Receiver<QueuedFrame>,
    tx_sender: SyncSender<QueuedFrame>,
    shutdown: Arc<AtomicBool>,
    fatal: Arc<Mutex<Option<String>>>,
    epoch: Instant,
    last_activity_ms: Arc<AtomicU64>,
    keepalive_enabled: bool,
) {
    boost_usb_io_thread();
    let mut wire_buf = Vec::with_capacity(MAX_USB_CHUNK);
    let mut deferred: Option<QueuedFrame> = None;
    let mut seen_epoch = recovery.tx_epoch();
    let mut open_stream_ids: [Option<u32>; 3] = [None, None, None];

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let first = if let Some(qf) = deferred.take() {
            qf
        } else if let Some(close_qf) = recovery.pop_pending_close() {
            close_qf
        } else {
            match tx_rx.recv_timeout(Duration::from_millis(100)) {
                Ok(qf) => qf,
                Err(RecvTimeoutError::Timeout) => {
                    let cur_epoch = recovery.tx_epoch();
                    if let Err(err) = transport.flush_out()
                        && handle_tx_error(
                            &transport,
                            &table,
                            &recovery,
                            &tx_sender,
                            &shutdown,
                            &fatal,
                            cur_epoch,
                            err,
                        )
                    {
                        break;
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        };

        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let batch_epoch = recovery.tx_epoch();
        if batch_epoch != seen_epoch {
            open_stream_ids = [None, None, None];
            seen_epoch = batch_epoch;
        }
        if first.epoch != batch_epoch || !should_send_outbound(&open_stream_ids, &first) {
            continue;
        }

        wire_buf.clear();
        record_outbound_frame(&mut open_stream_ids, &first);
        let f = &first.frame;
        if encode_frame_into(f.channel, f.flags, &f.payload, &mut wire_buf).is_err() {
            continue;
        }

        // Coalesce immediately-available queued frames into the same USB transfer up to
        // `MAX_TX_WIRE_LEN` (16_383 B) without blocking so single frames add zero latency.
        while wire_buf.len() < MAX_TX_WIRE_LEN {
            if let Some(next_close) = recovery.pop_pending_close() {
                if next_close.epoch != batch_epoch
                    || !should_send_outbound(&open_stream_ids, &next_close)
                {
                    continue;
                }
                let next_wire_len = HEADER_LEN + next_close.frame.payload.len();
                if wire_buf.len() + next_wire_len > MAX_TX_WIRE_LEN {
                    deferred = Some(next_close);
                    break;
                }
                record_outbound_frame(&mut open_stream_ids, &next_close);
                let _ = encode_frame_into(
                    next_close.frame.channel,
                    next_close.frame.flags,
                    &next_close.frame.payload,
                    &mut wire_buf,
                );
                continue;
            }
            match tx_rx.try_recv() {
                Ok(next_qf) => {
                    if next_qf.epoch != batch_epoch
                        || !should_send_outbound(&open_stream_ids, &next_qf)
                    {
                        continue;
                    }
                    let next_wire_len = HEADER_LEN + next_qf.frame.payload.len();
                    if wire_buf.len() + next_wire_len > MAX_TX_WIRE_LEN {
                        deferred = Some(next_qf);
                        break;
                    }
                    record_outbound_frame(&mut open_stream_ids, &next_qf);
                    let _ = encode_frame_into(
                        next_qf.frame.channel,
                        next_qf.frame.flags,
                        &next_qf.frame.payload,
                        &mut wire_buf,
                    );
                }
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }

        // Guarantee bulk OUT never lands on a 512 B USB packet multiple (avoids spurious ZLPs
        // and short-packet stalls; largest multiple <= 16,383 is 15,872, +8 = 15,880 <= 16,383).
        append_short_packet_pad_if_needed(&mut wire_buf);

        match transport.write_bulk(&wire_buf) {
            Ok(()) => {
                if keepalive_enabled {
                    last_activity_ms.store(epoch.elapsed().as_millis() as u64, Ordering::Release);
                }
            }
            Err(err) => {
                if handle_tx_error(
                    &transport,
                    &table,
                    &recovery,
                    &tx_sender,
                    &shutdown,
                    &fatal,
                    batch_epoch,
                    err,
                ) {
                    break;
                }
            }
        }
    }
}

/// Handle a bulk OUT or `flush_out()` error. Returns `true` when the TX loop must exit.
#[allow(clippy::too_many_arguments)]
fn handle_tx_error(
    transport: &Arc<dyn UsbBulkTransport>,
    table: &Arc<ChannelTable>,
    recovery: &Arc<RecoveryCoordinator>,
    tx_sender: &SyncSender<QueuedFrame>,
    shutdown: &Arc<AtomicBool>,
    fatal: &Arc<Mutex<Option<String>>>,
    observed_epoch: u64,
    err: anyhow::Error,
) -> bool {
    if shutdown.load(Ordering::Acquire) {
        return true;
    }
    if transport.is_transient_tx_error(&err) {
        thread::sleep(Duration::from_millis(5));
        return false;
    }
    if transport.is_recoverable_tx_error(&err) {
        if let Err(fatal_err) = recovery.try_recover(
            transport,
            table,
            tx_sender,
            shutdown,
            "TX",
            observed_epoch,
            &err,
        ) {
            record_fatal(fatal, fatal_err.to_string());
            shutdown.store(true, Ordering::Release);
            transport.abort();
            return true;
        }
        return false;
    }
    record_fatal(fatal, format!("USB TX error: {err}"));
    shutdown.store(true, Ordering::Release);
    transport.abort();
    true
}

fn record_fatal(slot: &Mutex<Option<String>>, msg: String) {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(msg);
    }
}
