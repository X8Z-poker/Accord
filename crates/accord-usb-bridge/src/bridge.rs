//! Multiplexed local TCP <-> AOA USB bulk bridge (`serve` runtime) with bounded pipe reset recovery.
//!
//! Input: an open `UsbBulkTransport`, `BridgeConfig` channel port bindings, and a shutdown flag.
//! Output: dedicated 1 USB RX thread + 1 USB TX thread forwarding `CH_AGENT` (`0x01`),
//! `CH_STAGE` (`0x02`), and `CH_EP` (`0x03`) TCP streams plus `CH_CONTROL` (`0xFE`) keepalives.
//! Invariants: `usb-rx` never blocks on TCP writes or USB TX queues; transient WinUSB error 31
//! faults on RX or TX trigger coordinated bounded pipe reset recovery (max 3/10s) with epoch-based
//! stale frame draining; fatal exits immediately abort the USB transport so all threads unwind.

use crate::bridge_tx::run_usb_tx_loop;
use crate::channel_writer::{ChannelTable, RxChannelCache, run_accept_loop};
use crate::priority::boost_usb_io_thread;
use crate::protocol::{
    CH_AGENT, CH_CONTROL, CH_EP, CH_STAGE, FLAG_CLOSE, FLAG_DATA, FLAG_PING, FLAG_PONG, FLAG_SINK,
    MAX_RX_USB_TRANSFER, StreamDecoder, TunnelFrame,
};
use crate::recovery::{QueuedFrame, RecoveryCoordinator, parse_barrier_pong};
use crate::tcp_tune::tune_listener_buffers;
use crate::transport::UsbBulkTransport;
use anyhow::{Context, Result};
use std::net::{SocketAddr, TcpListener};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const TX_QUEUE_CAPACITY: usize = 256;

/// Configuration for local TCP channel listeners and USB keepalive pings.
#[derive(Clone, Debug)]
pub struct BridgeConfig {
    pub bind_ip: String,
    /// `None` disables the channel; `Some(0)` lets the OS assign an ephemeral port (tests).
    pub agent_port: Option<u16>,
    pub stage_port: Option<u16>,
    pub ep_port: Option<u16>,
    /// Keepalive `FLAG_PING` interval on `CH_CONTROL`; `None` disables periodic pings.
    pub keepalive_interval: Option<Duration>,
}

/// Active TCP listener addresses actually bound by the bridge.
#[derive(Clone, Debug)]
pub struct BoundChannels {
    pub agent: Option<SocketAddr>,
    pub stage: Option<SocketAddr>,
    pub ep: Option<SocketAddr>,
}

/// Running bridge handle owning the USB RX/TX threads and TCP listener threads.
pub struct RunningBridge {
    pub bound: BoundChannels,
    transport: Arc<dyn UsbBulkTransport>,
    table: Arc<ChannelTable>,
    recovery: Arc<RecoveryCoordinator>,
    shutdown: Arc<AtomicBool>,
    fatal_error: Arc<Mutex<Option<String>>>,
    tx_sender: Option<SyncSender<QueuedFrame>>,
    handles: Vec<JoinHandle<()>>,
}

impl RunningBridge {
    /// Block until `shutdown` is requested or the USB transport disconnects.
    pub fn wait(mut self) -> Result<()> {
        while !self.shutdown.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(50));
        }
        self.stop_inner()
    }

    /// Trigger graceful shutdown, abort USB pipes, and join all worker threads.
    pub fn stop(mut self) -> Result<()> {
        self.shutdown.store(true, Ordering::Release);
        self.stop_inner()
    }

    /// Snapshot of `FLAG_PONG` frames observed on `CH_CONTROL` (useful for tests/diagnostics).
    pub fn pongs_received(&self) -> u64 {
        self.table.pongs_received.load(Ordering::Relaxed)
    }

    fn stop_inner(&mut self) -> Result<()> {
        self.shutdown.store(true, Ordering::Release);
        self.recovery.cancel_all_barriers();
        self.transport.abort();
        let _ = self.table.shutdown_all();
        if let Some(tx) = self.tx_sender.take() {
            // Wake `usb-tx` immediately if it is parked inside `recv_timeout`.
            let _ = tx.try_send(QueuedFrame::control(
                u64::MAX,
                TunnelFrame::close(CH_CONTROL, None),
            ));
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        let _ = self.table.shutdown_all();
        self.table.join_writers();
        if let Some(msg) = self.fatal_error.lock().unwrap_or_else(|e| e.into_inner()).take() {
            anyhow::bail!("{msg}");
        }
        Ok(())
    }
}

impl Drop for RunningBridge {
    fn drop(&mut self) {
        let _ = self.stop_inner();
    }
}

/// Start the multiplexed USB <-> TCP bridge and return a handle with bound listener addresses.
pub fn start_bridge(
    transport: Arc<dyn UsbBulkTransport>,
    config: BridgeConfig,
    shutdown: Arc<AtomicBool>,
) -> Result<RunningBridge> {
    let mut listeners: Vec<(u8, TcpListener)> = Vec::new();
    let mut bound = BoundChannels {
        agent: None,
        stage: None,
        ep: None,
    };

    for (ch, port_opt) in [
        (CH_AGENT, config.agent_port),
        (CH_STAGE, config.stage_port),
        (CH_EP, config.ep_port),
    ] {
        let Some(port) = port_opt else {
            continue;
        };
        let addr_str = format!("{}:{port}", config.bind_ip);
        let listener = TcpListener::bind(&addr_str)
            .with_context(|| format!("failed to bind TCP listener on {addr_str}"))?;
        tune_listener_buffers(&listener);
        listener
            .set_nonblocking(true)
            .context("failed to set TCP listener nonblocking")?;
        let local = listener.local_addr()?;
        match ch {
            CH_AGENT => bound.agent = Some(local),
            CH_STAGE => bound.stage = Some(local),
            CH_EP => bound.ep = Some(local),
            _ => {}
        }
        listeners.push((ch, listener));
    }

    let table = Arc::new(ChannelTable::default());
    let recovery = Arc::new(RecoveryCoordinator::default());
    let fatal_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let (tx_sender, tx_rx) = mpsc::sync_channel::<QueuedFrame>(TX_QUEUE_CAPACITY);
    let epoch = Instant::now();
    let keepalive_enabled = config.keepalive_interval.is_some();
    let last_usb_activity_ms = Arc::new(AtomicU64::new(0));
    let mut handles = Vec::new();

    // 1. Dedicated USB TX thread (epoch-filtered + coordinated bounded pipe reset recovery).
    {
        let tx_transport = Arc::clone(&transport);
        let tx_table = Arc::clone(&table);
        let tx_recovery = Arc::clone(&recovery);
        let tx_self_sender = tx_sender.clone();
        let tx_shutdown = Arc::clone(&shutdown);
        let tx_fatal = Arc::clone(&fatal_error);
        let tx_activity = Arc::clone(&last_usb_activity_ms);
        handles.push(
            thread::Builder::new()
                .name("usb-tx".to_string())
                .spawn(move || {
                    run_usb_tx_loop(
                        tx_transport,
                        tx_table,
                        tx_recovery,
                        tx_rx,
                        tx_self_sender,
                        tx_shutdown,
                        tx_fatal,
                        epoch,
                        tx_activity,
                        keepalive_enabled,
                    );
                })
                .context("failed to spawn usb-tx thread")?,
        );
    }

    // 2. Dedicated USB RX thread (strictly non-blocking + coordinated bounded pipe reset recovery).
    {
        let rx_transport = Arc::clone(&transport);
        let rx_table = Arc::clone(&table);
        let rx_recovery = Arc::clone(&recovery);
        let rx_tx = tx_sender.clone();
        let rx_shutdown = Arc::clone(&shutdown);
        let rx_fatal = Arc::clone(&fatal_error);
        let rx_activity = Arc::clone(&last_usb_activity_ms);
        handles.push(
            thread::Builder::new()
                .name("usb-rx".to_string())
                .spawn(move || {
                    run_usb_rx_loop(
                        rx_transport,
                        rx_table,
                        rx_recovery,
                        rx_tx,
                        rx_shutdown,
                        rx_fatal,
                        epoch,
                        rx_activity,
                        keepalive_enabled,
                    );
                })
                .context("failed to spawn usb-rx thread")?,
        );
    }

    // 3. Per-channel TCP accept threads.
    for (ch, listener) in listeners {
        let ch_table = Arc::clone(&table);
        let ch_tx = tx_sender.clone();
        let ch_recovery = Arc::clone(&recovery);
        let ch_shutdown = Arc::clone(&shutdown);
        handles.push(
            thread::Builder::new()
                .name(format!("tcp-accept-ch{ch:02x}"))
                .spawn(move || {
                    run_accept_loop(ch, listener, ch_table, ch_tx, ch_recovery, ch_shutdown);
                })
                .context("failed to spawn TCP accept thread")?,
        );
    }

    // 4. Optional idle-aware non-blocking keepalive ping thread on CH_CONTROL (0xFE).
    if let Some(interval) = config.keepalive_interval {
        let ka_tx = tx_sender.clone();
        let ka_recovery = Arc::clone(&recovery);
        let ka_shutdown = Arc::clone(&shutdown);
        let ka_activity = Arc::clone(&last_usb_activity_ms);
        handles.push(
            thread::Builder::new()
                .name("usb-keepalive".to_string())
                .spawn(move || {
                    run_keepalive_loop(interval, epoch, ka_activity, ka_recovery, ka_tx, ka_shutdown);
                })
                .context("failed to spawn keepalive thread")?,
        );
    }

    Ok(RunningBridge {
        bound,
        transport,
        table,
        recovery,
        shutdown,
        fatal_error,
        tx_sender: Some(tx_sender),
        handles,
    })
}

#[allow(clippy::too_many_arguments)]
fn run_usb_rx_loop(
    transport: Arc<dyn UsbBulkTransport>,
    table: Arc<ChannelTable>,
    recovery: Arc<RecoveryCoordinator>,
    tx: SyncSender<QueuedFrame>,
    shutdown: Arc<AtomicBool>,
    fatal: Arc<Mutex<Option<String>>>,
    epoch: Instant,
    last_activity_ms: Arc<AtomicU64>,
    keepalive_enabled: bool,
) {
    boost_usb_io_thread();
    let mut raw = vec![0u8; MAX_RX_USB_TRANSFER];
    let mut decoder = StreamDecoder::new();
    let mut rx_cache = RxChannelCache::new();
    let mut seen_rx_epoch = recovery.rx_reset_epoch();

    while !shutdown.load(Ordering::Acquire) {
        let cur_rx_epoch = recovery.rx_reset_epoch();
        if cur_rx_epoch != seen_rx_epoch {
            decoder = StreamDecoder::new();
            rx_cache.clear_all();
            seen_rx_epoch = cur_rx_epoch;
        }
        let read_epoch = recovery.tx_epoch();
        match transport.read_bulk(&mut raw) {
            Ok(0) => {
                if !shutdown.load(Ordering::Acquire) {
                    shutdown.store(true, Ordering::Release);
                }
                transport.abort();
                break;
            }
            Ok(n) => {
                let latest_rx_epoch = recovery.rx_reset_epoch();
                if latest_rx_epoch != seen_rx_epoch {
                    decoder = StreamDecoder::new();
                    rx_cache.clear_all();
                    seen_rx_epoch = latest_rx_epoch;
                    continue;
                }
                if keepalive_enabled {
                    last_activity_ms.store(epoch.elapsed().as_millis() as u64, Ordering::Release);
                }
                decoder.feed_with(&raw[..n], |channel, flags, payload| {
                    handle_inbound_frame(
                        channel,
                        flags,
                        payload,
                        &table,
                        &mut rx_cache,
                        &recovery,
                        &tx,
                    );
                });
            }
            Err(err) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                if transport.is_transient_rx_error(&err) {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                }
                if transport.is_recoverable_rx_error(&err) {
                    if let Err(fatal_err) = recovery.try_recover(
                        &transport,
                        &table,
                        &tx,
                        &shutdown,
                        "RX",
                        read_epoch,
                        &err,
                    ) {
                        record_fatal(&fatal, fatal_err.to_string());
                        shutdown.store(true, Ordering::Release);
                        transport.abort();
                        break;
                    }
                    decoder = StreamDecoder::new();
                    rx_cache.clear_all();
                    seen_rx_epoch = recovery.rx_reset_epoch();
                    continue;
                }
                record_fatal(&fatal, format!("USB RX error: {err}"));
                shutdown.store(true, Ordering::Release);
                transport.abort();
                break;
            }
        }
    }
}

fn run_keepalive_loop(
    interval: Duration,
    epoch: Instant,
    last_activity_ms: Arc<AtomicU64>,
    recovery: Arc<RecoveryCoordinator>,
    tx: SyncSender<QueuedFrame>,
    shutdown: Arc<AtomicBool>,
) {
    let mut seq: u32 = 1;
    let interval_ms = interval.as_millis().max(1) as u64;
    let step = (interval / 2).clamp(Duration::from_millis(10), Duration::from_millis(100));
    let mut last_ping = Instant::now();

    while !shutdown.load(Ordering::Acquire) {
        thread::sleep(step);
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        if last_ping.elapsed() < interval || recovery.is_recovering() {
            continue;
        }
        let now_ms = epoch.elapsed().as_millis() as u64;
        let last_ms = last_activity_ms.load(Ordering::Acquire);
        if now_ms.saturating_sub(last_ms) < interval_ms {
            continue;
        }
        last_ping = Instant::now();
        let payload = seq.to_le_bytes().to_vec();
        seq = seq.wrapping_add(1);
        match tx.try_send(QueuedFrame::control(
            recovery.tx_epoch(),
            TunnelFrame::ping(payload),
        )) {
            Ok(()) | Err(TrySendError::Full(_)) => {}
            Err(TrySendError::Disconnected(_)) => break,
        }
    }
}

fn handle_inbound_frame(
    channel: u8,
    flags: u8,
    payload: &[u8],
    table: &ChannelTable,
    rx_cache: &mut RxChannelCache,
    recovery: &RecoveryCoordinator,
    tx: &SyncSender<QueuedFrame>,
) {
    if channel == CH_CONTROL {
        match flags {
            FLAG_PING => {
                let _ = tx.try_send(QueuedFrame::control(
                    recovery.tx_epoch(),
                    TunnelFrame::pong(payload.to_vec()),
                ));
            }
            FLAG_PONG => {
                if let Some(token) = parse_barrier_pong(payload) {
                    recovery.complete_barrier(token);
                } else {
                    table.pongs_received.fetch_add(1, Ordering::Relaxed);
                }
            }
            FLAG_SINK => {
                table
                    .sink_bytes_discarded
                    .fetch_add(payload.len() as u64, Ordering::Relaxed);
            }
            _ => {}
        }
        return;
    }

    match flags {
        FLAG_DATA => {
            if let Some(dead_id) = rx_cache.enqueue(table, channel, payload.to_vec()) {
                let _ = tx.try_send(QueuedFrame::control(
                    recovery.tx_epoch(),
                    TunnelFrame::close(channel, Some(dead_id)),
                ));
            }
        }
        FLAG_CLOSE => {
            let expected_id = if payload.len() == 4 {
                Some(u32::from_le_bytes([
                    payload[0],
                    payload[1],
                    payload[2],
                    payload[3],
                ]))
            } else {
                None
            };
            let _ = table.close_stream_graceful(channel, expected_id);
            rx_cache.invalidate_channel(channel, expected_id);
        }
        _ => {}
    }
}

fn record_fatal(slot: &Mutex<Option<String>>, msg: String) {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Some(msg);
    }
}
