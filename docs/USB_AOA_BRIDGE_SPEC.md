# Accord USB AOA Raw Bulk Bridge Specification

[日本語仕様書 (USB_AOA_BRIDGE_SPEC.ja.md)](USB_AOA_BRIDGE_SPEC.ja.md)

- **Transport Name**: Accord USB AOA Raw Bulk Tunnel (`"AU"`)
- **Wire Magic**: `"AU"` (`0x41 0x55`)
- **Header Size**: `8` bytes (little-endian)
- **Max USB Bulk Transfer**: `16,384` bytes (`16 KiB` = `8` B header + up to `16,376` B payload)
- **Reference Implementation**:
  - Host CLI & WinUSB transport: `crates/accord-usb-bridge`
  - Android APK bridge: `mobile/android/app/src/main/java/com/pokanymous/accord/{UsbTunnelProtocol,UsbAccessoryBridge}.kt`
- **License**: MIT (engine-neutral, OS-neutral wire specification)

---

## 1. Scope and Layering

The Accord USB AOA Raw Bulk Bridge is a byte-stream transport layer that sits strictly below `ACRD`. It multiplexes local loopback TCP connections (`127.0.0.1`) over a single Android Open Accessory (AOA) USB bulk endpoint pair.

```text
Host Orchestrator / Engine                  Android Worker / Agent
  (all ACRD frames, HMAC)                    (all ACRD frames, HMAC)
               |                                          |
         TCP 127.0.0.1                              TCP 127.0.0.1
               |                                          |
      accord-usb-bridge  <=== USB Bulk ===>      UsbAccessoryBridge (APK)
        ("AU" 8B frames)     (<= 16 KiB)           ("AU" 8B frames)
```

Key architectural invariants:

1. **Zero `ACRD` Wire Impact**: All `ACRD` frames (including `AgentRpc` and `ErrorRsp`), frame headers, and the 9-symbol `accord-wire-c` C-ABI v4 contract remain completely unchanged. Inference engines require no USB-specific code.
2. **End-to-End Authentication Preserved**: Every `ACRD` frame passes through the tunnel as opaque TCP bytes. End-to-end mutual `HMAC-SHA256` authentication, sequence numbers (`frame_seq`), and replay protection remain enforced between host and worker.
3. **Zero Key Material in the Bridge**: Neither `accord-usb-bridge` nor `UsbAccessoryBridge` stores or inspects `ACRD` shared secrets.
4. **Low-Latency Loopback Sockets**: Both endpoints enable `TCP_NODELAY` on bridged loopback sockets. On Windows, `accord-usb-bridge` also requests best-effort delayed-ACK suppression (`SIO_TCP_SET_ACK_FREQUENCY = 1`; `TCP_QUICKACK = 1` on Linux/Android builds) without altering system-wide registry settings.

---

## 2. AOA 2.0 Handshake Contract

To switch a connected Android device into Accessory mode, the host sends standard Android Open Accessory control transfers over USB endpoint 0.

### 2.1 Control Transfer Sequence

| Step | Request Name | `bmRequestType` | `bRequest` | `wValue` | `wIndex` | `wLength` | Direction & Payload |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `AOA_GET_PROTOCOL` | `0xC0` | `51` | `0` | `0` | `2` | Device -> Host: 2-byte LE `u16` protocol version (MUST be `>= 1`; `0` means unsupported) |
| 2 | `AOA_SEND_STRING` | `0x40` | `52` | `0` | `0..=5` | `len + 1` | Host -> Device: NUL-terminated UTF-8 identification string |
| 3 | `AOA_START` | `0x40` | `53` | `0` | `0` | `0` | Host -> Device: empty data stage; triggers gadget re-enumeration |

The reference host uses a `3,000 ms` timeout per control transfer.

### 2.2 Frozen Identification Strings (`AOA_SEND_STRING`)

Every string MUST be sent as UTF-8 with a trailing NUL byte (`0x00`).

| `wIndex` | Field | Value | Wire Length (incl. NUL) |
| :--- | :--- | :--- | :--- |
| `0` | Manufacturer | `Accord` | `7` B |
| `1` | Model | `AccordWorker` | `13` B |
| `2` | Description | `Accord USB Bulk Worker Bridge` | `30` B |
| `3` | Version | `1.0` | `4` B |
| `4` | URI | `https://accord.local` | `21` B |
| `5` | Serial | `0001` | `5` B |

The Android APK matches this identity via `mobile/android/app/src/main/res/xml/accessory_filter.xml`:

```xml
<resources>
    <usb-accessory manufacturer="Accord" model="AccordWorker" version="1.0" />
</resources>
```

At runtime, `UsbAccessoryBridge` verifies `manufacturer == "Accord"` and `model == "AccordWorker"` before opening the accessory.

### 2.3 Target USB IDs and Interface Selection

After `AOA_START (53)`, Android re-enumerates under Google Vendor ID `0x18D1`:

| VID:PID | Mode | Eligible AOA Bulk Interface | Excluded Interfaces |
| :--- | :--- | :--- | :--- |
| `0x18D1:0x2D00` | Accessory only | Single interface (`None` or `MI_00`) | None |
| `0x18D1:0x2D01` | Accessory + ADB composite | `MI_00` only | `MI_01` (ADB) and composite parent |

When scanning pre-switch devices without `--vid` or `--pid`, `accord-usb-bridge switch` restricts candidates to WinUSB-ready devices matching known Android OEM or USB chipset VIDs so unrelated WinUSB peripherals never receive vendor control requests. Explicit `--vid` and `--pid` flags override this filter.

### 2.4 Mandatory Post-Switch Rule

- The host **MUST NOT** call `reset_device` or issue a USB port reset after `AOA_START (53)`. Resetting the bus can abort or drop Android's gadget re-enumeration.
- Immediately after `AOA_START (53)` completes, the host **MUST** close the pre-switch WinUSB handle (`WinUsb_Free`) and OS device handle (`CloseHandle`).
- The host then polls USB device enumeration (every `120 ms` in the reference implementation, up to `--wait-secs`, default `5 s`) until `0x18D1:0x2D00` or `0x18D1:0x2D01 MI_00` appears with WinUSB ready.

---

## 3. 8-Byte `"AU"` Tunnel Framing and Stream Multiplexing

All multi-byte integer fields are encoded in **little-endian (LE)** byte order.

### 3.1 Frame Byte Layout

| Offset | Size | Field | Type | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | `2 B` | `magic` | `[u8; 2]` | Fixed ASCII `"AU"` (`0x41`, `0x55`) |
| `2` | `1 B` | `channel` | `u8` | Logical channel identifier |
| `3` | `1 B` | `flags` | `u8` | Frame type bitmask (`0x01..=0x20`) |
| `4..8` | `4 B` | `payload_len` | `u32` LE | Payload length in bytes (`0..=16376`) |
| `8..` | `payload_len` B | `payload` | `[u8]` | Frame payload bytes |

### 3.2 Exact Size Bounds

| Constant | Value | Meaning |
| :--- | :--- | :--- |
| `HEADER_LEN` | `8` B | Fixed tunnel frame header size |
| `MAX_USB_CHUNK` | `16,384` B | Maximum single USB bulk transfer (`header + payload`) |
| `MAX_PAYLOAD_LEN` | `16,376` B | Maximum wire/decoder payload per frame (`MAX_USB_CHUNK - HEADER_LEN`) |
| `MAX_TX_PAYLOAD_LEN` | `16,375` B | Recommended single-frame transmit payload cap (`MAX_TX_WIRE_LEN = 16,383` B) used by reference senders for `FLAG_DATA` / benchmarks so individual bulk writes avoid the exact `16,384` B ZLP boundary |

Encoders MUST reject payloads larger than `16,376` bytes. Decoders MUST reject headers with `payload_len > 16376`. Reference senders cap outbound `FLAG_DATA` and benchmark payloads to `MAX_TX_PAYLOAD_LEN = 16,375` B (`16,383` B wire) to avoid trailing-ZLP stalls on `android_f_accessory.c`, while an incoming `16,376` B `FLAG_PING` is echoed verbatim as a `16,376` B `FLAG_PONG` (`16,384` B wire) followed by an `8`-byte `CH_CONTROL / FLAG_SINK` short-packet padding frame.

### 3.3 Channel Table

| Channel ID | Constant | Role | Default Local TCP Port |
| :--- | :--- | :--- | :--- |
| `0x01` | `CH_AGENT` | Agent RPC service | `30550` |
| `0x02` | `CH_STAGE` | Stage worker service | `30551` |
| `0x03` | `CH_EP` | Expert Parallel worker service | `30552` |
| `0xFE` | `CH_CONTROL` | Control and benchmark frames (`PING`, `PONG`, `SINK`) | N/A |

*(Note: Standalone plugins default to `--listen` port `30552`, so standalone Stage PP launches must pass `--listen 127.0.0.1:30551` when routing over `CH_STAGE=30551`.)*

### 3.4 Flag Table and `stream_id` Semantics

`KNOWN_FLAGS_MASK = 0x3F` (`0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x20`).

| Flag | Constant | Channels | Payload | Behavior |
| :--- | :--- | :--- | :--- | :--- |
| `0x01` | `FLAG_OPEN` | `0x01..=0x03` | `4 B` `stream_id` (`u32` LE) | Opens a new logical TCP stream on `channel`. Replaces any prior active stream on that channel. |
| `0x02` | `FLAG_DATA` | `0x01..=0x03` | `1..=16376 B` raw stream bytes | Forwards raw TCP bytes to the currently active stream on `channel`. |
| `0x04` | `FLAG_CLOSE` | `0x01..=0x03` | `4 B` `stream_id` (`u32` LE) or `0 B` | Closes the active stream on `channel` if `stream_id` matches, or unconditionally if payload length is `0`. |
| `0x08` | `FLAG_PING` | `0xFE` | `0..=16376 B` arbitrary bytes | Echo request. Receiver MUST reply with `FLAG_PONG` carrying identical payload bytes (including at `16,376 B`, relying on short-packet padding on `512 B` multiples). |
| `0x10` | `FLAG_PONG` | `0xFE` | `0..=16376 B` echoed bytes | Echo reply matching a prior `FLAG_PING`. |
| `0x20` | `FLAG_SINK` | `0xFE` | `0..=16376 B` arbitrary bytes | Unidirectional throughput sink. Receiver discards the payload immediately. |

#### Stale-Close Isolation (`stream_id`)

Each data channel supports one active TCP stream at a time. Rapid reconnects can leave an older `FLAG_CLOSE` frame in flight while a new connection is already open.

To prevent stale closes from tearing down a new connection:

1. On accepting a new TCP client on a data channel, the host assigns a monotonically increasing `u32` `stream_id` (`1, 2, ...`).
2. If an older stream was active on that channel, the host shuts down the old local socket and queues `FLAG_CLOSE(old_stream_id)` before `FLAG_OPEN(new_stream_id)`.
3. On receiving `FLAG_OPEN(stream_id)`, Android closes any previous socket on that channel and connects to `127.0.0.1:<port>` (`2,000 ms` timeout). If the connect fails, Android sends `FLAG_CLOSE(stream_id)`.
4. On receiving `FLAG_CLOSE` with a 4-byte `stream_id`, both sides compare it against the currently active `stream_id` for that channel. If the IDs do not match, the frame MUST be ignored.
5. A `FLAG_CLOSE` with a 0-byte payload acts as a wildcard close for the channel.

#### Stale-Data Isolation on Reconnect (No Wire-Format Change)

`FLAG_DATA` frames do not carry a `stream_id` field, keeping per-frame framing fixed at `8` bytes (`0` bytes of extra overhead per data frame). To prevent queued or in-flight `FLAG_DATA` from an older TCP connection from bleeding into a replacement connection on the same channel:

1. **In-Memory Outbound Filtering (Both Sides)**: Both the host (`accord-usb-bridge`) and Android (`UsbAccessoryBridge`) tag queued outbound `FLAG_DATA` frames in memory with `(channel, stream_id)`. Before writing a frame to USB, the TX loop verifies that its `stream_id` still matches the channel's active stream ID and drops stale frames immediately.
2. **Host Reconnect Drain Barrier**: Before opening a replacement stream on a channel that previously carried a stream, the host detaches the prior local stream (so `usb-rx` drops any inbound `FLAG_DATA` on that channel), sends `FLAG_CLOSE(prev_stream_id)` followed by a 12-byte `CH_CONTROL / FLAG_PING` barrier frame (`"AUBARR01"` + 4-byte LE token), and waits for the echoed `FLAG_PONG` (up to `1,000 ms`, failing closed on timeout, shutdown, or pipe recovery). Only after the matching `FLAG_PONG` arrives does the host register the new stream and send `FLAG_OPEN(new_stream_id)`.
3. **Priority Control Reply on Android**: When Android's bounded TX queue is full, `FLAG_PONG` and `FLAG_CLOSE` frames are placed on a side control queue with a zero-byte wake sentinel so a saturated data queue cannot drop a barrier reply. The TX loop finishes any in-progress transfer and drains that control queue before sending subsequent queued `FLAG_DATA` frames.

Both sides buffer outbound frames in a bounded queue (`256` frames in the reference implementations). On `serve`, the host can optionally send periodic keepalive `FLAG_PING` frames on `CH_CONTROL` (default every `5` seconds). Barrier `FLAG_PONG` replies are handled separately and do not increment keepalive counters.

### 3.5 Stream Framing and Resynchronization Rule

USB bulk transfers can split a single `"AU"` frame across multiple reads or coalesce multiple frames into a single read. Decoders MUST maintain a streaming receive buffer.

When decoding buffered bytes:

1. If the first two bytes are not `[0x41, 0x55]`, scan forward for `[0x41, 0x55]` and discard preceding bytes. If no match is found and the final buffered byte is `0x41`, keep that single byte in case `0x55` begins the next read.
2. Wait until at least `8` bytes are available.
3. Validate the candidate header:
   - `magic == [0x41, 0x55]`
   - `channel` is a known channel ID (`is_valid_channel(channel)`: `0x01`, `0x02`, `0x03`, or `0xFE`)
   - `flags` has exactly one known flag bit set (`flags.count_ones() == 1 && (flags & !0x3F) == 0`, i.e. one of `0x01`, `0x02`, `0x04`, `0x08`, `0x10`, `0x20`)
   - `payload_len <= 16376`
4. If validation fails (false magic inside trailing noise), advance the read position by `1` byte and continue scanning.
5. Wait until `8 + payload_len` bytes are available, then emit the complete frame and advance by `8 + payload_len`.

---

## 4. OS Kernel and Driver Constraints (Android and Windows 11)

### 4.1 Android Non-Root Access Model

On non-root Android devices, `/dev/usb_accessory` is typically owned by `root:usb` (`0660`) and protected by SELinux. Standalone native binaries cannot open it directly.

The Accord Android APK acquires a `ParcelFileDescriptor` via `UsbManager.openAccessory(accessory)` after user permission (or automatic launch via `accessory_filter.xml`) and runs the bridge inside a foreground service.

### 4.2 `android_f_accessory.c` Kernel Constraints

The Android Linux kernel accessory gadget driver (`android_f_accessory.c`) enforces two strict I/O rules:

1. **Exact 16,384-Byte Reads**: `acc_read()` expects user space to supply a `16,384`-byte buffer (`MAX_USB_CHUNK`). Android MUST always call `read(fd, buf, 16384)`.
2. **No `.poll()` Support**: `/dev/usb_accessory` does not implement `.poll()`, `select()`, or `epoll()`. Therefore the bridge MUST run two dedicated blocking threads for full-duplex operation:
   - One RX thread continuously calling `read(fd, rxBuf, 16384)`.
   - One TX thread draining the bounded outbound frame queue via `write(fd, frame, frame.size)` where `frame.size <= 16384`.

Because `android_f_accessory.c` uses a single receive request slot (`rx_req[0]`), session restarts MUST close the previous `ParcelFileDescriptor` and join the prior RX thread briefly before starting a new RX loop.

### 4.3 ZLP (Zero-Length Packet) Asymmetry

Bulk transfers whose lengths are exact multiples of the USB endpoint `wMaxPacketSize` (`512` B on USB 2.0 High-Speed, `1,024` B on USB 3.x SuperSpeed) behave asymmetrically across the host and Android sides:

- **Host -> Android (`OUT` pipe)**:
  - The Windows host **MUST** set WinUSB pipe policy `SHORT_PACKET_TERMINATE = 1` (`0x01`) on the bulk OUT pipe via `WinUsb_SetPipePolicy`.
  - Without this policy, a write shorter than `16,384` B that happens to be an exact multiple of `512` or `1,024` B will not send a terminating ZLP. Android's `acc_read()` will then block waiting for the rest of its `16,384`-byte read buffer, hanging the tunnel.
  - `accord-usb-bridge` fails closed if `SHORT_PACKET_TERMINATE = 1` cannot be applied.
- **Android -> Host (`IN` pipe)**:
  - Android's `acc_write()` appends a trailing ZLP whenever a write is an exact multiple of `wMaxPacketSize` (`512` / `1,024` B) or `16,384` B.
  - On Windows, `WinUsb_ReadPipe` returns that ZLP as a successful `0`-byte completion (`transferred == 0`).
  - Therefore, host `read_bulk()` **MUST** treat `transferred == 0 && !aborted` as a benign ZLP and immediately re-issue the read. It MUST only return `0` (EOF) after explicit abort or shutdown.

### 4.4 Windows 11 Power, Teardown, and WinUSB Driver Binding

- **Disable Selective Suspend & High-Throughput Overlapped Rings**: `accord-usb-bridge` sets `WinUsb_SetPowerPolicy(AUTO_SUSPEND = 0)` (`0x81`), configures `RESET_PIPE_ON_RESUME = 1`, enables best-effort `RAW_IO = 1` on Bulk IN (when transfer alignment and `MAXIMUM_TRANSFER_SIZE` permit), and drives a 4-slot Overlapped ring on Bulk IN/OUT with bounded pipe recovery (`WinUsb_ResetPipe` / `FlushPipe`, up to 3 recoveries / 10 s) so brief USB stalls recover cleanly without deadlocking.
- **Clean Overlapped Teardown**: Bulk IN/OUT transfers use `FILE_FLAG_OVERLAPPED` with dedicated manual-reset events and a shared cancel event. On Ctrl-C or shutdown, the host signals the cancel event, calls `WinUsb_AbortPipe` on both pipes, invokes `CancelIoEx` on any pending overlapped operation, and drains `WinUsb_GetOverlappedResult(..., TRUE)` before dropping stack buffers or closing `WinUsb_Free` / `CloseHandle`.
- **One-Time Zadig WinUSB Binding**: Android AOA gadgets do not emit Microsoft OS Descriptors, so Windows does not automatically bind `WinUSB` to the accessory interface. Bind `WinUSB` once using Zadig (`Options` -> `List All Devices`):
  - For `0x18D1:0x2D01` (Accessory + ADB): select **Interface 0 (`MI_00`)** only and install `WinUSB`. Leave **Interface 1 (`MI_01`, ADB Interface)** untouched so `adb` continues working simultaneously.
  - For `0x18D1:0x2D00` (Accessory only): select `0x18D1:0x2D00` and install `WinUSB`.
- **Exclusive Handle Conflicts (`ERROR_ACCESS_DENIED`, Win32 error `5`)**: When running `switch` against a pre-switch ADB device, `adb.exe` may hold an exclusive WinUSB handle. Run `adb kill-server`, run `accord-usb-bridge switch`, and restart `adb` afterward if needed on `MI_01`.
- **Dynamic System32 Loading**: `accord-usb-bridge` loads `winusb.dll`, `setupapi.dll`, and `advapi32.dll` directly from System32 (`LOAD_LIBRARY_SEARCH_SYSTEM32`) and enumerates both standard Android/WinUSB GUIDs and custom Zadig `DeviceInterfaceGUIDs` registry entries with zero external USB crates.

---

## 5. CLI Usage (`accord-usb-bridge`)

### 5.1 `list`

List detected Android, AOA, and WinUSB devices and check WinUSB readiness.

```text
accord-usb-bridge list [--all] [--json]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--all` | `false` | Show all USB devices instead of filtering to Android, AOA, and WinUSB entries |
| `--json` | `false` | Emit machine-readable JSON |

### 5.2 `switch`

Send AOA `51` / `52` / `53` control transfers and wait for AOA re-enumeration.

```text
accord-usb-bridge switch [--vid <HEX>] [--pid <HEX>] [--serial <SUBSTR>] [--wait-secs 5]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--vid <HEX>` | none | Optional hex Vendor ID filter (for example `18D1` or `0x04E8`) |
| `--pid <HEX>` | none | Optional hex Product ID filter (for example `4EE7`) |
| `--serial <SUBSTR>` | none | Optional case-insensitive USB serial/instance substring filter (useful when multiple Android phones are attached) |
| `--wait-secs <N>` | `5` | Seconds to wait for `0x18D1:0x2D00` or `0x18D1:0x2D01 MI_00` re-enumeration |

### 5.3 `serve`

Bridge local loopback TCP listeners to the AOA USB bulk tunnel until Ctrl-C.

```text
accord-usb-bridge serve [--bind 127.0.0.1] [--agent-port 30550] [--stage-port 30551] [--ep-port 30552] [--auto-switch] [--device-path <PATH>] [--keepalive-secs 5] [--wait-secs 5]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--ep-port <PORT>` | `30552` | Local TCP port for `CH_EP` (`0x03`); `0` disables |
| `--stage-port <PORT>` | `30551` | Local TCP port for `CH_STAGE` (`0x02`); `0` disables (standalone Stage PP launches must pass `--listen 127.0.0.1:30551` since standalone plugins default to `30552`) |
| `--agent-port <PORT>` | `30550` | Local TCP port for `CH_AGENT` (`0x01`); `0` disables |
| `--bind <IP>` | `127.0.0.1` | Local IP address for TCP listeners |
| `--auto-switch` | `false` | Automatically run AOA switch if no AOA WinUSB device is present |
| `--device-path <PATH>` | none | Explicit Windows WinUSB device interface path override |
| `--keepalive-secs <N>` | `5` | Keepalive `FLAG_PING` interval in seconds on `CH_CONTROL`; `0` disables |
| `--wait-secs <N>` | `5` | Seconds to wait after `--auto-switch` for AOA re-enumeration |

### 5.4 `bench`

Run 4 real USB bulk latency and throughput benchmarks over `CH_CONTROL` (`0xFE`), validating byte-for-byte `FLAG_PONG` echo integrity on every RTT sample.

```text
accord-usb-bridge bench [--iters 200] [--load-mib 16] [--auto-switch] [--device-path <PATH>] [--wait-secs 5] [--json]
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--iters <N>` | `200` | Iterations for each `FLAG_PING` RTT test (`64 B`, `8,192 B`, `32,766 B` wire / `32,750 B` payload 2-chunk) |
| `--load-mib <N>` | `16` | Unidirectional `FLAG_SINK` volume in MiB followed by a `FLAG_PING` barrier |
| `--auto-switch` | `false` | Automatically run AOA switch if no AOA WinUSB device is present |
| `--device-path <PATH>` | none | Explicit Windows WinUSB device interface path override |
| `--wait-secs <N>` | `5` | Seconds to wait after `--auto-switch` for AOA re-enumeration |
| `--json` | `false` | Emit machine-readable JSON |

---

## 6. Measured Reference Results

All numbers below were measured on the same physical setup:

- **Android Device**: POCO F7 (Android 16, 12 GB RAM, USB 2.0 link, `0x18D1:0x2D01` with `MI_00` bound to WinUSB and `MI_01` kept on ADB for simultaneous `adb` coexistence).
- **Host PC**: Windows 11 desktop with RTX 4070 Ti SUPER 16 GB.

### 6.1 Raw USB AOA Bridge Benchmark

Command: `accord-usb-bridge bench --iters 200 --load-mib 16`

| Benchmark | Conditions | Result |
| :--- | :--- | :--- |
| `64 B` `FLAG_PING` RTT | `200` iters, `1` chunk | `min = 0.251 ms`, `p50 = 0.500 ms`, `p95 = 0.963 ms` |
| `8,192 B` `FLAG_PING` RTT (decode `ExpertEval` proxy) | `200` iters, `1` chunk | `min = 0.618 ms`, `p50 = 1.009 ms`, `p95 = 2.065 ms` |
| `32,766 B` wire / 2-chunk `FLAG_PING` RTT (`32,750 B` payload, `16,375 B × 2`) | `200` iters, `2` chunks | `min = 2.329 ms`, `p50 = 3.368 ms` |
| `16 MiB` unidirectional `FLAG_SINK` + `FLAG_PING` barrier | `16 MiB` payload | `14.22 MB/s` (`1,179.46 ms`) baseline; **`19.42 MB/s`** after 4-slot ring + `RAW_IO=1` + `16,375 B` TX cap (`64 B` `p50 = 0.428 ms`, `32,766 B` `p50 = 2.799 ms`). |

- **Reference (Separate Device — Nothing Phone (3), Android 17, USB 2.0)**: `64 B` `p50 = 0.278 ms`, `8 KB` `p50 = 0.738 ms`, `32,766 B` `p50 = 2.196 ms`, `SINK = 25.7–27.3 MB/s` (0 errors).

### 6.2 End-to-End MoE Expert Offload A/B Comparison

Measurement conditions:

- **Model**: `Qwen4-35B-A3B-UD-Q4_K_XL` (`40/40` layers)
- **Offload**: `25%` of experts (`2,560` experts, `4.98 GiB`) on the Android phone CPU (`6` threads)
- **Inference Settings**: `quant = q8_0`, `ctx = 4096`, `kv = q8`, `--no-draft`
- **Workload & Verification**: Greedy decoding across 3 prompts (4 arms × 3 prompts, `12/12` SHA-256 output parity across all runs)

| Transport | Run Details | Decode Throughput | Relative vs `adb forward` |
| :--- | :--- | :--- | :--- |
| `adb forward` | First run | `9.41 tok/s` | baseline |
| `adb forward` | Repeat run | `9.86 tok/s` | baseline |
| USB AOA bridge | RAM reuse (`0.05 s`) | `12.16 tok/s` | `+23.3%` vs repeat (`+29.2%` vs first) |
| USB AOA bridge | After cold worker restart; local UFS storage cache restored `4.98 GiB` in `6.55 s` (`0.00 GiB` over USB) | `12.24 tok/s` | `+24.1%` vs repeat (`+30.1%` vs first) |

### 6.3 Practical Note on Multi-GiB Expert Uploads over USB 2.0

USB 2.0 bulk write throughput on this device is `14–19 MB/s` (`14 MB/s` initial baseline, `~19 MB/s` after optimization). That is fast enough for low-latency decode-step activations (`8 KiB` round-trip around `1 ms`), but slow for uploading multiple gigabytes of expert weights from scratch.

For multi-GiB expert sets, pairing the USB AOA bridge with a worker-side local storage cache (`--cache-dir`, or the local SSD / UFS expert cache setting in the Android app) is strongly recommended. Once cached on the phone's UFS storage, cold worker restarts restore `4.98 GiB` locally in `6.55 s` with `0.00 GiB` transferred over USB.
