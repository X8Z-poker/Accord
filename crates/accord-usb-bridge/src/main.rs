//! Command-line entrypoint for `accord-usb-bridge` (`list`, `switch`, `serve`, `bench`).
//!
//! Input: CLI subcommands and optional VID/PID, device path, port, and benchmark flags.
//! Output: USB device listings, AOA mode switching, live TCP <-> AOA bulk bridging with clean
//! Ctrl-C teardown, and USB RTT/throughput benchmark reports.
//! Invariants: zero new external crates; Ctrl-C cleanly triggers `WinUsb_AbortPipe` so handles
//! are never leaked on exit.

use accord_usb_bridge::bench::{format_bench_report, run_benchmarks};
use accord_usb_bridge::bridge::{BridgeConfig, start_bridge};
use accord_usb_bridge::device::{is_known_android_vid, parse_hex_u16};
use accord_usb_bridge::priority::boost_bridge_process_priority;
use accord_usb_bridge::protocol::{DEFAULT_AGENT_PORT, DEFAULT_EP_PORT, DEFAULT_STAGE_PORT};
use accord_usb_bridge::transport::UsbBulkTransport;
use accord_usb_bridge::winusb_aoa::switch_to_aoa;
use accord_usb_bridge::winusb_enum::list_usb_devices;
use accord_usb_bridge::winusb_io::open_aoa_transport;
use anyhow::Result;
use clap::{Parser, Subcommand};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

#[derive(Parser)]
#[command(
    name = "accord-usb-bridge",
    version,
    about = "Windows WinUSB AOA raw bulk <-> local TCP bridge and benchmark tool for Accord"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// List detected USB / Android / AOA devices and WinUSB readiness.
    List {
        /// Show all USB devices instead of filtering to Android/AOA/WinUSB entries.
        #[arg(long)]
        all: bool,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
    /// Send AOA control transfers (51/52/53) to switch a connected Android device into AOA mode.
    Switch {
        /// Optional hex Vendor ID filter (e.g. 18D1 or 0x04E8).
        #[arg(long)]
        vid: Option<String>,
        /// Optional hex Product ID filter (e.g. 4EE7).
        #[arg(long)]
        pid: Option<String>,
        /// Optional USB serial/instance substring filter (matched case-insensitively against the instance segment).
        #[arg(long)]
        serial: Option<String>,
        /// Seconds to wait for AOA re-enumeration (0x18D1:0x2D00/2D01 MI_00).
        #[arg(long, default_value_t = 5)]
        wait_secs: u64,
    },
    /// Bridge local TCP listeners (agent/stage/ep) to the AOA USB bulk tunnel.
    Serve {
        /// Local TCP port for EP worker channel 0x03 (0 disables).
        #[arg(long, default_value_t = DEFAULT_EP_PORT)]
        ep_port: u16,
        /// Local TCP port for Stage worker channel 0x02 (0 disables).
        #[arg(long, default_value_t = DEFAULT_STAGE_PORT)]
        stage_port: u16,
        /// Local TCP port for Agent RPC channel 0x01 (0 disables).
        #[arg(long, default_value_t = DEFAULT_AGENT_PORT)]
        agent_port: u16,
        /// Local IP address to bind TCP listeners on.
        #[arg(long, default_value = "127.0.0.1")]
        bind: String,
        /// Automatically send AOA switch transfers if no AOA WinUSB device is present.
        #[arg(long)]
        auto_switch: bool,
        /// Explicit Windows WinUSB device interface path override.
        #[arg(long)]
        device_path: Option<String>,
        /// Keepalive FLAG_PING interval in seconds (0 disables).
        #[arg(long, default_value_t = 5)]
        keepalive_secs: u64,
        /// Wait seconds after auto-switch for AOA re-enumeration.
        #[arg(long, default_value_t = 5)]
        wait_secs: u64,
    },
    /// Run 4 real USB bulk RTT and throughput benchmarks over the AOA tunnel.
    Bench {
        /// Iterations for each PING RTT benchmark (64B, 8192B, 32768B 2-chunk).
        #[arg(long, default_value_t = 200)]
        iters: usize,
        /// Unidirectional SINK volume in MiB for the throughput benchmark.
        #[arg(long, default_value_t = 16)]
        load_mib: usize,
        /// Automatically send AOA switch transfers if no AOA WinUSB device is present.
        #[arg(long)]
        auto_switch: bool,
        /// Explicit Windows WinUSB device interface path override.
        #[arg(long)]
        device_path: Option<String>,
        /// Wait seconds after auto-switch for AOA re-enumeration.
        #[arg(long, default_value_t = 5)]
        wait_secs: u64,
        /// Output machine-readable JSON.
        #[arg(long)]
        json: bool,
    },
}

struct CtrlCState {
    shutdown: Arc<AtomicBool>,
    active_transport: Mutex<Option<Arc<dyn UsbBulkTransport>>>,
}

static CTRL_C_STATE: OnceLock<CtrlCState> = OnceLock::new();

fn ctrl_c_state() -> &'static CtrlCState {
    CTRL_C_STATE.get_or_init(|| CtrlCState {
        shutdown: Arc::new(AtomicBool::new(false)),
        active_transport: Mutex::new(None),
    })
}

fn install_ctrl_c_handler(transport: Arc<dyn UsbBulkTransport>) -> Arc<AtomicBool> {
    let state = ctrl_c_state();
    state.shutdown.store(false, Ordering::Release);
    *state.active_transport.lock().unwrap_or_else(|e| e.into_inner()) = Some(transport);

    #[cfg(windows)]
    {
        use accord_usb_bridge::winusb_ffi::SetConsoleCtrlHandler;

        unsafe extern "system" fn handler(_ctrl_type: u32) -> i32 {
            let st = ctrl_c_state();
            st.shutdown.store(true, Ordering::Release);
            if let Ok(guard) = st.active_transport.lock()
                && let Some(t) = guard.as_ref()
            {
                t.abort();
            }
            1
        }

        // SAFETY: `handler` is a valid process-lifetime `extern "system"` callback matching
        // `PHANDLER_ROUTINE`.
        unsafe {
            let _ = SetConsoleCtrlHandler(Some(handler), 1);
        }
    }

    Arc::clone(&state.shutdown)
}

fn clear_ctrl_c_transport() {
    if let Some(st) = CTRL_C_STATE.get() {
        *st.active_transport.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::List { all, json } => cmd_list(all, json),
        Command::Switch {
            vid,
            pid,
            serial,
            wait_secs,
        } => cmd_switch(vid, pid, serial, wait_secs),
        Command::Serve {
            ep_port,
            stage_port,
            agent_port,
            bind,
            auto_switch,
            device_path,
            keepalive_secs,
            wait_secs,
        } => cmd_serve(
            bind,
            agent_port,
            stage_port,
            ep_port,
            auto_switch,
            device_path,
            keepalive_secs,
            wait_secs,
        ),
        Command::Bench {
            iters,
            load_mib,
            auto_switch,
            device_path,
            wait_secs,
            json,
        } => cmd_bench(iters, load_mib, auto_switch, device_path, wait_secs, json),
    }
}

fn cmd_list(all: bool, json: bool) -> Result<()> {
    let devices = list_usb_devices()?;
    let filtered: Vec<_> = if all {
        devices
    } else {
        devices
            .into_iter()
            .filter(|d| d.is_aoa || d.winusb_ready || is_known_android_vid(d.vid))
            .collect()
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&filtered)?);
        return Ok(());
    }

    if filtered.is_empty() {
        println!("No Android, AOA, or WinUSB devices detected (pass --all to show every USB device).");
        return Ok(());
    }

    let mut seen_display = std::collections::HashSet::new();
    println!(
        "{:<8} {:<8} {:<7} {:<10} {:<12} {}",
        "VID", "PID", "IFACE", "DRIVER", "WINUSB_READY", "DESCRIPTION"
    );
    for dev in filtered {
        let key = (
            dev.vid,
            dev.pid,
            dev.interface,
            dev.service.to_ascii_lowercase(),
            dev.winusb_ready,
        );
        if !seen_display.insert(key) {
            continue;
        }
        let iface = dev
            .interface
            .map(|m| format!("MI_{m:02X}"))
            .unwrap_or_else(|| "-".to_string());
        let drv = if dev.service.is_empty() {
            "unbound"
        } else {
            dev.service.as_str()
        };
        let tag = if dev.is_aoa_bulk_interface {
            " [AOA-BULK]"
        } else if dev.is_aoa {
            " [AOA]"
        } else {
            ""
        };
        println!(
            "{:<8} {:<8} {:<7} {:<10} {:<12} {}{}",
            dev.vid_hex, dev.pid_hex, iface, drv, dev.winusb_ready, dev.description, tag
        );
    }
    Ok(())
}

fn cmd_switch(
    vid: Option<String>,
    pid: Option<String>,
    serial: Option<String>,
    wait_secs: u64,
) -> Result<()> {
    let vid_u16 = vid.as_deref().map(parse_hex_u16).transpose()?;
    let pid_u16 = pid.as_deref().map(parse_hex_u16).transpose()?;
    let aoa = switch_to_aoa(vid_u16, pid_u16, serial.as_deref(), wait_secs)?;
    let iface = aoa
        .interface
        .map(|m| format!("MI_{m:02X}"))
        .unwrap_or_else(|| "single".to_string());
    println!(
        "AOA ready: {}:{} ({}) driver={} path={}",
        aoa.vid_hex,
        aoa.pid_hex,
        iface,
        aoa.service,
        aoa.device_path.as_deref().unwrap_or("<none>")
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_serve(
    bind: String,
    agent_port: u16,
    stage_port: u16,
    ep_port: u16,
    auto_switch: bool,
    device_path: Option<String>,
    keepalive_secs: u64,
    wait_secs: u64,
) -> Result<()> {
    let _ = boost_bridge_process_priority();
    let transport = open_aoa_transport(device_path.as_deref(), auto_switch, wait_secs)?;
    let shutdown = install_ctrl_c_handler(Arc::clone(&transport));

    let cfg = BridgeConfig {
        bind_ip: bind,
        agent_port: (agent_port != 0).then_some(agent_port),
        stage_port: (stage_port != 0).then_some(stage_port),
        ep_port: (ep_port != 0).then_some(ep_port),
        keepalive_interval: (keepalive_secs != 0).then(|| Duration::from_secs(keepalive_secs)),
    };

    let running = start_bridge(Arc::clone(&transport), cfg, shutdown)?;
    println!("accord-usb-bridge serving over {}", transport.label());
    if let Some(a) = running.bound.agent {
        println!("  CH_AGENT (0x01) -> tcp://{a}");
    }
    if let Some(a) = running.bound.stage {
        println!("  CH_STAGE (0x02) -> tcp://{a}");
    }
    if let Some(a) = running.bound.ep {
        println!("  CH_EP    (0x03) -> tcp://{a}");
    }
    println!("Press Ctrl-C to stop cleanly.");

    let res = running.wait();
    clear_ctrl_c_transport();
    res
}

fn cmd_bench(
    iters: usize,
    load_mib: usize,
    auto_switch: bool,
    device_path: Option<String>,
    wait_secs: u64,
    json: bool,
) -> Result<()> {
    let _ = boost_bridge_process_priority();
    let transport = open_aoa_transport(device_path.as_deref(), auto_switch, wait_secs)?;
    let _shutdown = install_ctrl_c_handler(Arc::clone(&transport));
    let report = run_benchmarks(transport, iters, load_mib)?;
    clear_ctrl_c_transport();
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_bench_report(&report));
    }
    Ok(())
}
