//! Per-channel active TCP stream table, accept loops, and non-blocking bounded writer threads.
//!
//! Input: accepted local `TcpStream` connections and inbound USB `FLAG_DATA` payloads.
//! Output: dedicated `tcp-tx-chXX-sN` writer threads fed by bounded `SyncSender<Vec<u8>>` queues
//! and epoch-tagged `tcp-rx-chXX-sN` reader threads coordinated with USB pipe reset recovery.
//! Invariants: `enqueue_to_channel()` strictly uses `try_send()`; `shutdown_all()` shuts down
//! both active and detached gracefully-draining sockets so `RunningBridge::stop()` never stalls.

use crate::priority::boost_tcp_io_thread;
use crate::protocol::{CH_AGENT, CH_EP, CH_STAGE, MAX_TX_PAYLOAD_LEN, TunnelFrame};
use crate::recovery::{QueuedFrame, RecoveryCoordinator};
use crate::tcp_tune::tune_low_latency;
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Bounded per-stream outbound TCP queue depth (256 * 16 KiB ~= 4 MiB max per channel).
pub(crate) const TCP_WRITER_QUEUE_CAPACITY: usize = 256;
/// Max bytes coalesced into a single `tcp-tx` `write()` syscall (64 KiB).
const TCP_TX_COALESCE_BYTES: usize = 65_536;
/// Burst read buffer size for `tcp-rx` (4 full TX payloads = 65,500 B in one `read()`).
const TCP_RX_BURST_BUF_BYTES: usize = MAX_TX_PAYLOAD_LEN * 4;

#[inline]
fn channel_slot_index(channel: u8) -> Option<usize> {
    match channel {
        CH_AGENT => Some(0),
        CH_STAGE => Some(1),
        CH_EP => Some(2),
        _ => None,
    }
}

struct ActiveStream {
    channel: u8,
    stream_id: u32,
    writer: Arc<TcpStream>,
    abort_flag: Arc<AtomicBool>,
    is_active: Arc<AtomicBool>,
    tx: SyncSender<Vec<u8>>,
}

#[derive(Default)]
pub(crate) struct ChannelTable {
    slots: Mutex<[Option<ActiveStream>; 3]>,
    generation: AtomicU64,
    writer_handles: Mutex<Vec<(JoinHandle<()>, Arc<TcpStream>, Arc<AtomicBool>)>>,
    next_stream_id: AtomicU32,
    pub(crate) pongs_received: AtomicU64,
    pub(crate) sink_bytes_discarded: AtomicU64,
}

/// Thread-local lock-free channel sender cache owned exclusively by `usb-rx`.
pub(crate) struct RxChannelCache {
    observed_gen: u64,
    senders: [Option<(u32, SyncSender<Vec<u8>>)>; 3],
}

impl RxChannelCache {
    pub(crate) fn new() -> Self {
        Self {
            observed_gen: u64::MAX,
            senders: [None, None, None],
        }
    }

    /// Enqueue `payload` onto `channel` with zero mutex acquisition when the active stream table
    /// has not changed since the previous frame.
    pub(crate) fn enqueue(
        &mut self,
        table: &ChannelTable,
        channel: u8,
        payload: Vec<u8>,
    ) -> Option<u32> {
        let idx = channel_slot_index(channel)?;
        let cur_gen = table.generation();
        if self.observed_gen != cur_gen {
            self.senders = table.snapshot_senders();
            self.observed_gen = cur_gen;
        }
        let (stream_id, tx) = self.senders[idx].as_ref()?;
        let sid = *stream_id;
        match tx.try_send(payload) {
            Ok(()) => None,
            Err(_) => {
                self.senders[idx] = None;
                self.observed_gen = u64::MAX;
                table.close_stream_force(channel, Some(sid))
            }
        }
    }

    pub(crate) fn invalidate_channel(&mut self, channel: u8, expected_id: Option<u32>) {
        let Some(idx) = channel_slot_index(channel) else { return };
        if self.senders[idx].as_ref().is_some_and(|(sid, _)| expected_id.is_none_or(|id| *sid == id)) {
            self.senders[idx] = None;
            self.observed_gen = u64::MAX;
        }
    }

    pub(crate) fn clear_all(&mut self) {
        self.senders = [None, None, None];
        self.observed_gen = u64::MAX;
    }
}

impl ChannelTable {
    /// Register a newly accepted TCP socket on `channel` with a dedicated bounded writer thread.
    /// Returns `(new_stream_id, replaced_old_stream_id, is_active_flag)`.
    pub(crate) fn open_stream(
        self: &Arc<Self>,
        channel: u8,
        stream_epoch: u64,
        writer: TcpStream,
        usb_tx: SyncSender<QueuedFrame>,
        shutdown: Arc<AtomicBool>,
    ) -> (u32, Option<u32>, Arc<AtomicBool>) {
        let _ = writer.set_write_timeout(Some(Duration::from_millis(150)));
        let new_id = self.next_stream_id.fetch_add(1, Ordering::Relaxed) + 1;
        let writer = Arc::new(writer);
        let abort_flag = Arc::new(AtomicBool::new(false));
        let is_active = Arc::new(AtomicBool::new(true));
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(TCP_WRITER_QUEUE_CAPACITY);

        let w_stream = Arc::clone(&writer);
        let w_abort = Arc::clone(&abort_flag);
        let w_table = Arc::clone(self);
        let w_shutdown = Arc::clone(&shutdown);
        if let Ok(handle) = thread::Builder::new()
            .name(format!("tcp-tx-ch{channel:02x}-s{new_id}"))
            .spawn(move || {
                boost_tcp_io_thread();
                let mut coalesce_buf = Vec::with_capacity(TCP_TX_COALESCE_BYTES);
                let mut pending: Option<Vec<u8>> = None;
                while !w_shutdown.load(Ordering::Acquire) && !w_abort.load(Ordering::Acquire) {
                    let first = match pending.take() {
                        Some(p) => p,
                        None => match rx.recv() {
                            Ok(c) => c,
                            Err(_) => break,
                        },
                    };
                    let ok = match rx.try_recv() {
                        Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => {
                            write_chunk_interruptible(&w_stream, &first, &w_shutdown, &w_abort)
                        }
                        Ok(second) => {
                            if first.len() + second.len() > TCP_TX_COALESCE_BYTES {
                                pending = Some(second);
                                write_chunk_interruptible(&w_stream, &first, &w_shutdown, &w_abort)
                            } else {
                                coalesce_buf.clear();
                                coalesce_buf.extend_from_slice(&first);
                                coalesce_buf.extend_from_slice(&second);
                                while coalesce_buf.len() < TCP_TX_COALESCE_BYTES {
                                    match rx.try_recv() {
                                        Ok(next) => {
                                            if coalesce_buf.len() + next.len()
                                                > TCP_TX_COALESCE_BYTES
                                            {
                                                pending = Some(next);
                                                break;
                                            }
                                            coalesce_buf.extend_from_slice(&next);
                                        }
                                        Err(TryRecvError::Empty)
                                        | Err(TryRecvError::Disconnected) => break,
                                    }
                                }
                                write_chunk_interruptible(
                                    &w_stream,
                                    &coalesce_buf,
                                    &w_shutdown,
                                    &w_abort,
                                )
                            }
                        }
                    };
                    if !ok {
                        if let Some(dead_id) = w_table.close_stream_force(channel, Some(new_id)) {
                            let _ = usb_tx.try_send(QueuedFrame::control(
                                stream_epoch,
                                TunnelFrame::close(channel, Some(dead_id)),
                            ));
                        }
                        break;
                    }
                }
                let _ = w_stream.shutdown(Shutdown::Both);
            })
        {
            let mut handles = self.writer_handles.lock().unwrap_or_else(|e| e.into_inner());
            handles.retain(|(h, _, _)| !h.is_finished());
            handles.push((handle, Arc::clone(&writer), Arc::clone(&abort_flag)));
        }

        let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let replaced = if let Some(idx) = channel_slot_index(channel) {
            guard[idx].replace(ActiveStream {
                channel,
                stream_id: new_id,
                writer,
                abort_flag,
                is_active: Arc::clone(&is_active),
                tx,
            })
        } else {
            None
        };
        self.generation.fetch_add(1, Ordering::AcqRel);
        let old_id = replaced.map(|old| {
            old.is_active.store(false, Ordering::Release);
            old.abort_flag.store(true, Ordering::Release);
            let _ = old.writer.shutdown(Shutdown::Both);
            old.stream_id
        });
        (new_id, old_id, is_active)
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub(crate) fn snapshot_senders(&self) -> [Option<(u32, SyncSender<Vec<u8>>)>; 3] {
        let guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        std::array::from_fn(|i| {
            guard[i]
                .as_ref()
                .map(|active| (active.stream_id, active.tx.clone()))
        })
    }

    /// Gracefully detach a channel stream on remote `FLAG_CLOSE`, allowing the per-stream writer
    /// thread to flush already-queued chunks before shutting down the TCP socket.
    pub(crate) fn close_stream_graceful(
        &self,
        channel: u8,
        expected_id: Option<u32>,
    ) -> Option<u32> {
        self.remove_slot(channel, expected_id)
            .map(|old| old.stream_id)
    }

    /// Force-close a channel stream immediately (queue overflow, local error, replacement, or reset).
    pub(crate) fn close_stream_force(&self, channel: u8, expected_id: Option<u32>) -> Option<u32> {
        self.remove_slot(channel, expected_id).map(|old| {
            old.abort_flag.store(true, Ordering::Release);
            let _ = old.writer.shutdown(Shutdown::Both);
            old.stream_id
        })
    }

    /// Force-close every active and detached-draining TCP stream immediately (bridge shutdown or
    /// bounded USB pipe reset recovery). Returns the `(channel, stream_id)` pairs that were active.
    pub(crate) fn shutdown_all(&self) -> Vec<(u8, u32)> {
        let mut closed = Vec::new();
        {
            let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
            let mut changed = false;
            for slot in guard.iter_mut() {
                if let Some(active) = slot.take() {
                    changed = true;
                    closed.push((active.channel, active.stream_id));
                    active.is_active.store(false, Ordering::Release);
                    active.abort_flag.store(true, Ordering::Release);
                    let _ = active.writer.shutdown(Shutdown::Both);
                }
            }
            if changed {
                self.generation.fetch_add(1, Ordering::AcqRel);
            }
        }
        // Also signal and shut down sockets belonging to detached gracefully-draining writers.
        let handles = self.writer_handles.lock().unwrap_or_else(|e| e.into_inner());
        for (h, stream, abort_flag) in handles.iter() {
            if !h.is_finished() {
                abort_flag.store(true, Ordering::Release);
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
        closed
    }

    /// Join all spawned per-stream TCP writer threads during bridge teardown.
    pub(crate) fn join_writers(&self) {
        let handles: Vec<(JoinHandle<()>, Arc<TcpStream>, Arc<AtomicBool>)> = {
            let mut guard = self.writer_handles.lock().unwrap_or_else(|e| e.into_inner());
            guard.drain(..).collect()
        };
        for (h, stream, abort_flag) in handles {
            abort_flag.store(true, Ordering::Release);
            let _ = stream.shutdown(Shutdown::Both);
            let _ = h.join();
        }
    }

    fn remove_slot(&self, channel: u8, expected_id: Option<u32>) -> Option<ActiveStream> {
        let idx = channel_slot_index(channel)?;
        let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let should_remove = match (guard[idx].as_ref(), expected_id) {
            (Some(active), Some(id)) => active.stream_id == id,
            (Some(_), None) => true,
            (None, _) => false,
        };
        if should_remove {
            let removed = guard[idx].take();
            if let Some(ref old) = removed {
                old.is_active.store(false, Ordering::Release);
            }
            self.generation.fetch_add(1, Ordering::AcqRel);
            removed
        } else {
            None
        }
    }
}

/// Accept local TCP connections for one multiplexed channel and spawn per-stream reader/writer threads.
pub(crate) fn run_accept_loop(
    channel: u8,
    listener: TcpListener,
    table: Arc<ChannelTable>,
    tx: SyncSender<QueuedFrame>,
    recovery: Arc<RecoveryCoordinator>,
    shutdown: Arc<AtomicBool>,
) {
    let mut reader_handles: Vec<JoinHandle<()>> = Vec::new();
    let mut last_stream_id: Option<u32> = None;
    while !shutdown.load(Ordering::Acquire) {
        if recovery.is_recovering() {
            thread::sleep(Duration::from_millis(10));
            continue;
        }
        match listener.accept() {
            Ok((stream, _peer)) => {
                let stream_epoch = recovery.tx_epoch();
                if recovery.is_recovering() || recovery.tx_epoch() != stream_epoch {
                    let _ = stream.shutdown(Shutdown::Both);
                    continue;
                }
                let _ = stream.set_nonblocking(false);
                let _ = tune_low_latency(&stream);
                let _ = stream.set_read_timeout(Some(Duration::from_millis(150)));
                let Ok(writer) = stream.try_clone() else {
                    continue;
                };
                let ok_drain = recovery.drain_channel_before_open(
                    channel, last_stream_id, stream_epoch, &table, &tx, &shutdown,
                );
                if !ok_drain || recovery.is_recovering() || recovery.tx_epoch() != stream_epoch {
                    let _ = stream.shutdown(Shutdown::Both);
                    continue;
                }
                let (stream_id, _, is_active) = table.open_stream(
                    channel, stream_epoch, writer, tx.clone(), Arc::clone(&shutdown),
                );
                last_stream_id = Some(stream_id);
                if tx.send(QueuedFrame::control(stream_epoch, TunnelFrame::open(channel, stream_id))).is_err() {
                    break;
                }

                let r_table = Arc::clone(&table);
                let r_tx = tx.clone();
                let r_recovery = Arc::clone(&recovery);
                let r_shutdown = Arc::clone(&shutdown);
                if let Ok(h) = thread::Builder::new()
                    .name(format!("tcp-rx-ch{channel:02x}-s{stream_id}"))
                    .spawn(move || {
                        run_tcp_reader(
                            channel,
                            stream_id,
                            stream_epoch,
                            is_active,
                            stream,
                            r_table,
                            r_tx,
                            r_recovery,
                            r_shutdown,
                        );
                    })
                {
                    reader_handles.push(h);
                }
                reader_handles.retain(|h| !h.is_finished());
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(20));
            }
            Err(_) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
        }
    }
    for h in reader_handles {
        let _ = h.join();
    }
}

#[allow(clippy::too_many_arguments)]
fn run_tcp_reader(
    channel: u8,
    stream_id: u32,
    stream_epoch: u64,
    is_active: Arc<AtomicBool>,
    mut stream: TcpStream,
    table: Arc<ChannelTable>,
    tx: SyncSender<QueuedFrame>,
    recovery: Arc<RecoveryCoordinator>,
    shutdown: Arc<AtomicBool>,
) {
    boost_tcp_io_thread();
    let mut buf = vec![0u8; TCP_RX_BURST_BUF_BYTES];
    while !shutdown.load(Ordering::Acquire)
        && is_active.load(Ordering::Acquire)
        && recovery.tx_epoch() == stream_epoch
    {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if !is_active.load(Ordering::Acquire) || recovery.tx_epoch() != stream_epoch {
                    break;
                }
                let mut closed = false;
                for piece in buf[..n].chunks(MAX_TX_PAYLOAD_LEN) {
                    if tx
                        .send(QueuedFrame::data(
                            stream_epoch,
                            stream_id,
                            TunnelFrame::data(channel, piece.to_vec()),
                        ))
                        .is_err()
                    {
                        closed = true;
                        break;
                    }
                }
                if closed {
                    break;
                }
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                continue;
            }
            Err(_) => break,
        }
    }
    // Only remove and emit FLAG_CLOSE if this connection is still the active stream_id.
    if let Some(closed_id) = table.close_stream_force(channel, Some(stream_id)) {
        let _ = tx.send(QueuedFrame::control(
            stream_epoch,
            TunnelFrame::close(channel, Some(closed_id)),
        ));
    }
}

fn write_chunk_interruptible(
    stream: &TcpStream,
    mut remaining: &[u8],
    shutdown: &AtomicBool,
    abort_flag: &AtomicBool,
) -> bool {
    let mut stall_deadline: Option<Instant> = None;
    while !remaining.is_empty() {
        if shutdown.load(Ordering::Acquire) || abort_flag.load(Ordering::Acquire) {
            return false;
        }
        match (&*stream).write(remaining) {
            Ok(0) => return false,
            Ok(n) => {
                remaining = &remaining[n..];
                stall_deadline = None;
            }
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                let deadline =
                    *stall_deadline.get_or_insert_with(|| Instant::now() + Duration::from_secs(5));
                if Instant::now() >= deadline {
                    return false;
                }
            }
            Err(_) => return false,
        }
    }
    true
}
