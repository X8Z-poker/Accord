# accord-usb-bridge

Windows WinUSB Android Open Accessory (AOA) raw bulk to local TCP bridge and benchmark CLI for Accord.

For the full wire protocol, AOA handshake details, OS kernel constraints, and measured results, see:
- [USB AOA Raw Bulk Bridge Specification](../../docs/USB_AOA_BRIDGE_SPEC.md)
- [日本語仕様書 (USB_AOA_BRIDGE_SPEC.ja.md)](../../docs/USB_AOA_BRIDGE_SPEC.ja.md)

## Overview

`accord-usb-bridge` multiplexes local loopback TCP connections (`127.0.0.1`) over a single AOA USB bulk endpoint pair using 8-byte `"AU"` tunnel frames (up to `16,384` bytes per USB bulk transfer).

- Zero changes to `ACRD` (`op 1..=27`) or `accord-wire-c` C-ABI v4.
- End-to-end `ACRD` `HMAC-SHA256` authentication stays intact; the bridge holds no secret keys.
- Zero external USB crates: loads Windows `winusb.dll`, `setupapi.dll`, and `advapi32.dll` directly from System32.

Default multiplexed channels:

| Channel | Name | Default Local Port |
| :--- | :--- | :--- |
| `0x01` | `CH_AGENT` | `127.0.0.1:30550` |
| `0x02` | `CH_STAGE` | `127.0.0.1:30551` |
| `0x03` | `CH_EP` | `127.0.0.1:30552` |
| `0xFE` | `CH_CONTROL` | Control and benchmarks (`PING`, `PONG`, `SINK`) |

## Build

```powershell
cargo build --release -p accord-usb-bridge
```

## Quick Start (Windows 11 + Android APK)

1. Connect the Android device over USB and install the Accord Android APK.
2. Check detected USB devices:
   ```powershell
   accord-usb-bridge list
   ```
3. Switch the phone into AOA mode (if `adb.exe` holds the pre-switch device with Win32 error `5`, run `adb kill-server` first):
   ```powershell
   accord-usb-bridge switch
   ```
4. **One-time WinUSB driver setup (Zadig)**:
   - Open Zadig, enable **Options -> List All Devices**.
   - If the device re-enumerates as `0x18D1:0x2D01` (Accessory + ADB), select **Interface 0 (`MI_00`)** only and install `WinUSB`. Leave **Interface 1 (`MI_01`, ADB)** untouched so `adb` keeps working.
   - If the device re-enumerates as `0x18D1:0x2D00` (Accessory only), select `0x18D1:0x2D00` and install `WinUSB`.
5. Grant USB accessory permission on the phone when prompted so the Android app opens the AOA bridge.
6. Verify the link with the built-in benchmark:
   ```powershell
   accord-usb-bridge bench --iters 200 --load-mib 16
   ```
7. Start the live TCP-to-USB bridge:
   ```powershell
   accord-usb-bridge serve --auto-switch
   ```

Press `Ctrl-C` to stop cleanly (`WinUsb_AbortPipe` + `CancelIoEx`).

## CLI Reference

### `list`

List detected Android, AOA, and WinUSB devices.

```powershell
accord-usb-bridge list [--all] [--json]
```

- `--all`: Show all USB devices instead of filtering to Android, AOA, and WinUSB entries.
- `--json`: Output machine-readable JSON.

### `switch`

Send AOA control requests (`51` / `52` / `53`) and wait for re-enumeration (`0x18D1:0x2D00` or `0x18D1:0x2D01 MI_00`).

```powershell
accord-usb-bridge switch [--vid <HEX>] [--pid <HEX>] [--wait-secs 5]
```

- `--vid <HEX>`: Optional hex Vendor ID filter (for example `18D1` or `0x04E8`).
- `--pid <HEX>`: Optional hex Product ID filter (for example `4EE7`).
- `--wait-secs <N>`: Seconds to wait for AOA re-enumeration (default `5`).

### `serve`

Bridge local TCP listeners to the AOA USB bulk tunnel.

```powershell
accord-usb-bridge serve [--bind 127.0.0.1] [--agent-port 30550] [--stage-port 30551] [--ep-port 30552] [--auto-switch] [--device-path <PATH>] [--keepalive-secs 5] [--wait-secs 5]
```

- `--ep-port <PORT>`: Local TCP port for `CH_EP` (`0x03`, default `30552`, `0` disables).
- `--stage-port <PORT>`: Local TCP port for `CH_STAGE` (`0x02`, default `30551`, `0` disables).
- `--agent-port <PORT>`: Local TCP port for `CH_AGENT` (`0x01`, default `30550`, `0` disables).
- `--bind <IP>`: Local bind IP address (default `127.0.0.1`).
- `--auto-switch`: Automatically switch a connected Android device into AOA mode if no AOA WinUSB device is present.
- `--device-path <PATH>`: Explicit Windows WinUSB device interface path override.
- `--keepalive-secs <N>`: Keepalive `FLAG_PING` interval in seconds on `CH_CONTROL` (default `5`, `0` disables).
- `--wait-secs <N>`: Wait seconds after `--auto-switch` for AOA re-enumeration (default `5`).

### `bench`

Run 4 USB bulk latency and throughput benchmarks (`64 B`, `8,192 B`, `32,768 B` 2-chunk `FLAG_PING` RTT, plus unidirectional `FLAG_SINK` + `FLAG_PING` barrier).

```powershell
accord-usb-bridge bench [--iters 200] [--load-mib 16] [--auto-switch] [--device-path <PATH>] [--wait-secs 5] [--json]
```

- `--iters <N>`: Iterations per RTT benchmark (default `200`).
- `--load-mib <N>`: Unidirectional `FLAG_SINK` payload size in MiB (default `16`).
- `--auto-switch`: Automatically switch a connected Android device into AOA mode if no AOA WinUSB device is present.
- `--device-path <PATH>`: Explicit Windows WinUSB device interface path override.
- `--wait-secs <N>`: Wait seconds after `--auto-switch` for AOA re-enumeration (default `5`).
- `--json`: Output machine-readable JSON.

## Tip for Large Expert Sets on USB 2.0

USB 2.0 bulk write throughput is roughly `14 MB/s`. Pair `accord-usb-bridge` with a worker-side local storage cache (`--cache-dir`, or the local SSD expert cache toggle in the Android app) so restarts restore multi-GiB expert weights locally in seconds with `0.00 GiB` over USB.
