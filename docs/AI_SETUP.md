# Accord Setup Guide (Humans and AI Agents)

Instead of hidden auto-tuning, Accord is configured and tuned through explicit config files, `--dry-run` checks, `--json` output, and `--trace` logs. See [GLOSSARY.md](GLOSSARY.md) for term definitions.

> [!IMPORTANT]
> **Accord never changes OS settings automatically.** It does not touch the Windows registry, QuickEdit, power plans, firewall rules, or VPN settings. Always apply OS changes explicitly yourself.

---

## 1. AI Agent Permission Levels and Safety Rules

When working with an AI coding agent, decide which permission level it runs under first.

| Level | Environment | What it can do |
| :--- | :--- | :--- |
| **Level 1: Chat only** | No shell (such as browser chat) | Ask the user to paste output from `accord status --json` or `accord doctor --json`, then prepare a draft `cluster.toml` and commands to run. |
| **Level 2: Local CLI (default)** | Coding agent on the Host PC | Run read-only commands (`status`, `doctor`, `model inspect`, `up --dry-run`), edit configs with diffs, and run benchmarks. Confirm first before operating on remote devices, fetching models, or changing OS settings. |
| **Level 3: Multi-host access** | Explicit access to multiple machines (such as SSH) | Check or start `accord link` on both Host and Worker machines, collect `accord logs --all`, and iterate on tuning. Confirm first before installing packages, fetching large GGUF files, or changing firewall rules. |

Shared safety rules:

1. **Confirm before downloading GGUF files or plugins.** Show the source, file name, size, and destination path, and get approval before running the download.
2. **Do not delete or overwrite existing GGUF files.** `accord cache prune` applies only to cached slices under `<ACCORD_HOME>/cache/`; confirm before running it with `--all`.
3. **Never pass raw secrets as command arguments.** Accord rejects `--secret`, `--api-key`, and `--token`. Use `accord link` for device pairing, and `--api-key-from file:./key.txt`, `--api-key-from env:ACCORD_API_KEY`, `--api-key-from stdin`, or `ACCORD_API_KEY` for non-loopback gateway authentication.
4. **Redact private details when sharing externally.** Your live `cluster.toml` may contain local addresses, but replace them with RFC 5737 `TEST-NET` addresses (`192.0.2.x`, `198.51.100.x`, `203.0.113.x`) or `127.0.0.1` and remove personal home paths before sharing issues or logs.
5. **Test without modifying your primary config.** Keep `ACCORD_HOME` at its default (Windows: `%LOCALAPPDATA%\Accord`, Linux/macOS: `$XDG_DATA_HOME/accord` or `~/.local/share/accord`) to preserve `host_keystore.json`, and pass `-c <temp-file.toml>` for experiments.
6. **Leave free RAM and VRAM for the OS and other apps.** Check idle VRAM first, then reserve headroom for desktop GPUs (for example, `--vram-reserve 1728` on a 16 GiB Windows 11 system with other apps open) and for system RAM (`--ram-keep`).

---

## 2. Step 1: Check Single-Machine Performance First

Before splitting a model across machines, verify whether one machine already runs it well enough.

1. Check the Host PC hardware:
   ```bash
   accord status -u --json
   ```
2. Look up single-machine baseline speeds for your target model and quantization:
   - **Strata**: `docs/COMMUNITY_BENCHMARKS.md` in `Niko1221/Strata`
   - **llama.cpp**: GitHub Discussions in `ggml-org/llama.cpp`
   - **Aggregator**: `llamabench.ai`
3. If the model fits in one GPU's VRAM or reaches an acceptable speed in one machine's RAM, run it on a single machine (`accord up --local` or the engine directly) rather than splitting it.

---

## 3. Step 2: Check Platform Notes and Choose Plugins

**Platform & Network Essentials** (device-agnostic; browse and share hardware-specific reports in GitHub Discussions or [`X8Z-poker/accord-bench`](https://github.com/X8Z-poker/accord-bench)):

- **Unified Memory devices (APUs, Apple Silicon, mobile SoCs)**: Do not add VRAM and RAM together; both share one physical memory pool. Leave headroom for the OS and compute scratch buffers.
- **Windows**: Reserve VRAM headroom for WDDM (`--vram-reserve`, e.g. `1728` on a 16 GiB desktop GPU with desktop apps open) and RAM headroom (`--ram-keep`). Avoid legacy console QuickEdit stalls and disable AC sleep during long runs.
- **Linux**: Ensure file descriptor limit `ulimit -n >= 4096`, run `accord link` inside `tmux`/`screen` or a user `systemd` service, and allow only the needed TCP ports (`30550`, `30551`, and fixed worker ports if used) strictly on your trusted LAN or VPN interface.
- **Networking**: Prefer wired Ethernet or USB over Wi-Fi for stable latency and reproducible benchmarks; use WireGuard or Tailscale (direct peer-to-peer) across untrusted networks.

Accord `v0.6.0` uses three MIT-licensed external engine plugins:

| Plugin | Best-fit role | Highlights |
| :--- | :--- | :--- |
| **`accord-engine-llamacpp`** | Standard cross-OS Stage PP / EP worker (`--accord-expert-worker`) | Zero diff against upstream `llama.cpp` `ggml/`. One binary switches between Host, Stage PP, and EP worker modes, supporting CUDA, Vulkan, Metal, HIP, Hexagon NPU, and CPU depending on OS and build. Pick this as the default EP worker and baseline engine when unsure. |
| **`accord-engine-strata`** | Fast CUDA / HIP Stage PP / EP host | Based on `Niko1221/Strata`. Strong at pinned-RAM offload and `DFlash2` / MTP draft decoding for large MoE models (such as `Qwen3.8-Flash-Next` and `Qwen3.6-35B-A3B`). |
| **`accord-engine-experimental-mobile`** | Experimental Android Hexagon NPU worker (best-effort) | `llama.cpp` fork with targeted `ggml-hexagon` fixes (for example, a 1-tile FP16 HMX probe on INT8-only HMX chips such as `SM8735`). |

Note: If multiple installed plugins can run the same model, `engine = "auto"` prioritizes `virtual_slice: true` plugins first and intentionally stops with an error (fail-closed) only when multiple candidates remain after filtering. Specify `engine = "..."` explicitly in `local.toml`, `cluster.toml`, or with `--engine`.

For multi-EP setups with two or more remote EP workers (`N >= 2`), verify that the Host engine declares `max_remote_experts >= N` in `accord plugin ls --json`.

---

## 4. Step 3: Check Ports and Pair Devices

Run Accord only inside a **trusted private LAN** or an **encrypted overlay VPN** (WireGuard / Tailscale). Every frame is authenticated with `HMAC-SHA256` and a monotonically increasing `frame_seq`, but payloads remain plaintext for low latency.

| Component | Default port | Default bind | Purpose |
| :--- | :--- | :--- | :--- |
| HTTP gateway and chat UI (`accord up`) | `8080` | `127.0.0.1:8080` | `GET /`, `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/responses`. Requires `--api-key-from` or `ACCORD_API_KEY` on non-loopback binds. |
| Standby agent (`accord link`) | `30550` | `0.0.0.0:30550` | Authenticated `AgentRpc` and 4 MiB `SliceChunk` transfers. |
| Pairing listener (`accord link open`) | `30551` | `0.0.0.0:30551` | Distributes a unique 256-bit key to each device with an 8-character pair code (`XXXX-XXXX`). |
| Stage edge (`tcp://`) | Dynamic (or `--stage-port`) | Auto | Ephemeral per-stage 256-bit key. |
| EP worker (`tcp://`) | Dynamic (or `--expert-port`, e.g. `30552`) | Auto | Handles `op = 24..=27` (`role = "expert"`). |

Note: The Host pairing listener (`30551`, used only during `accord link open`) and the mobile worker's default fixed Stage port (`30551`) run on different devices and phases, so they do not conflict.

### Pairing Steps (RFC 5737 Example Addresses)

```bash
# 1. Initialize each device
accord setup

# 2. Open pairing on the Host PC (192.0.2.20)
accord link open -b 192.0.2.20:30551

# 3. Join from the Worker PC (192.0.2.30) and enter standby
accord link into 192.0.2.20:30551 K9W2-7R4M -b 192.0.2.30:30550
# Quote the code if it contains a space:
# accord link into 192.0.2.20:30551 "K9W2 7R4M" -b 192.0.2.30:30550

# 4. After rebooting the Worker PC, resume standby with the same bind address
accord link -b 192.0.2.30:30550
```

- **Hyphens, spaces, and letter case are ignored** when entering the pair code (`K9W2-7R4M` and `k9w27r4m` are equivalent; quote codes containing spaces on the CLI, e.g. `accord link into 192.0.2.20:30551 "K9W2 7R4M"`).
- To restrict remote arguments and model paths on a shared Worker, add this to `local.toml` on the Worker:
  ```toml
  [local]
  accept_remote_engine_args = false
  allowed_model_dirs = ["/path/to/models"]
  ```

### Connecting Android and iOS / iPadOS Workers

See [mobile/android/README.md](../mobile/android/README.md) and [mobile/ios/README.md](../mobile/ios/README.md) for building, signing, and installing the worker apps.

- **First-time pairing**: On the Host run `accord link open -b <HOST_IP>:30551`. In the mobile app tap **Pair Host…**, enter `<HOST_IP>:30551` and the 8-character join code, then tap **Pair & Start** to pair and enter Standby automatically.
- **Connection transports (3 options)**:
  1. **LAN / Wi-Fi / USB-C Ethernet**: Put the device's IP and agent port (`<device-ip>:30550`) in `cluster.toml`.
  2. **Android USB AOA (Windows host, no ADB/root required)**: Keep **Auto-connect USB AOA** enabled in the Android app with non-zero fixed ports (`30550` / `30551` / `30552` by default), run `accord-usb-bridge serve --auto-switch` on the Windows host, and set `address = "127.0.0.1:30550"` in `cluster.toml`. On Windows, first-time setup requires binding `WinUSB` with Zadig (select Interface 0 `MI_00` only for `0x18D1:0x2D01`) and running `adb kill-server` if `adb.exe` holds the USB handle (see [USB_AOA_BRIDGE_SPEC.md](USB_AOA_BRIDGE_SPEC.md)).
  3. **iOS / iPadOS USB-C**: Forward matching ports with `usbmuxd` / `iproxy` (for example, `30550:30550`, `30551:30551`, `30552:30552`) and use `address = "127.0.0.1:30550"`, or use USB CDC-NCM with its interface IP (on Windows 11, [`X8Z-poker/ios-usb-ncm`](https://github.com/X8Z-poker/ios-usb-ncm) is an optional, experimental helper that requires Admin setup and a physical USB replug after `release` to return control to iTunes / AltStore).
- **Important loopback-tunnel rule**: Because `accord up` connects to the worker's reported Stage/EP port on the peer IP (`127.0.0.1`), host-side forwarded ports and device-side fixed ports **must use the same port numbers**. If connecting Android AOA and iOS `usbmuxd` over loopback at the same time, change one app's ports in **Advanced Settings** (for example, `30560` / `30561` / `30562`) and forward the same matching numbers.

Example mobile EP island snippet for `cluster.toml` (set `budget` from your device's free memory, or check **Memory Diagnostics** in the iOS app):

```toml
[islands.mobile_worker]
address = "127.0.0.1:30550"   # or <device-ip>:30550 on LAN / USB-C Ethernet
role    = "expert"
engine  = "accord-engine-llamacpp"
backend = "metal"             # or "cpu" / "opencl" / "hexagon" on Android
[islands.mobile_worker.units]
sys_ram = { use = true, budget = "<device-free-budget>", by = "metal" }  # on Android (even when backend = "hexagon" or "opencl"), set by to "cpu", "igpu", or "auto" (not "hexagon" or "opencl")
[islands.mobile_worker.tune]
# threads = "<N>"             # optional for CPU backend; leave cores free for OS/I/O
```

---

## 5. Step 4: Create a Config and Run `--dry-run`

> [!TIP]
> **Check reference setups before writing `cluster.toml` from scratch.** Both humans and AI coding agents should first check [`X8Z-poker/accord-bench`](https://github.com/X8Z-poker/accord-bench) (`report/` directories, `entry.json`, and sanitized `cluster.toml` files) for a similar hardware topology, OS/accelerator mix, or model. Check reference `cluster.toml` layouts (PP vs. EP), memory budgets, `engine`/`backend` choices, and hardware-specific notes or quirks recorded by other contributors, then adapt the closest reference to your own hardware and verify with `accord up --dry-run`.

1. Inspect your topology, environment, plugins, and model first:
   ```bash
   accord status -uvs --json
   accord doctor --json
   accord plugin ls --json
   accord model inspect /path/to/model.gguf --json
   ```
2. Copy the closest reference `cluster.toml` from `accord-bench` or [examples/cluster.toml](../examples/cluster.toml) to a temporary file (for example, `/tmp/candidate.toml`), replace the example `192.0.2.x` IP addresses and placeholder `/models/...` paths with your actual LAN/VPN addresses and model paths, and explicitly set `engine`, `backend`, and `wire_quant = "q8_0"`. *(The example uses `engine = "accord-engine-strata"` on the host; change it to `accord-engine-llamacpp` if only `accord-engine-llamacpp` is installed.)* See the decision table in [TUNING_PLAYBOOK.md](TUNING_PLAYBOOK.md) for choosing between PP and EP.
3. Run `--dry-run` to review the layer split and any warnings:
   ```bash
   accord up qwen38 -c /tmp/candidate.toml --ctx 32768 --kv q8 --dry-run
   ```
   Check the reported layer ranges, `output_owner`, `wire_quant`, and any `disk_spill` warnings. *(`--dry-run` is strictly offline with no network probes; it honors `--ctx`, `--kv`, `--vram-reserve`, `--ram-keep`, `--ram-budget`, `[local.tune]`, `--output-owner`, `--drafter`, `--no-draft`, `--stage-layers`, `--max-chunk`, and island selection (`--local` / `--only` / `--exclude`). It always emits `budget_breakdown` for the host island; multi-island configs and `--stage-layers` runs return `stages: null` (`mode: "manual_pinned_offline"` when pinned), and `--output-owner auto` stays `"auto"` in offline output until live stage topology is probed.)*

---

## 6. Step 5: First Launch and Verification

Start the cluster in the foreground with `--trace`:

```bash
accord up qwen38 -c /tmp/candidate.toml --ctx 32768 --kv q8 --vram-reserve 1728 --ram-keep 8192 --trace
```

Run the monitoring commands below in a separate terminal to verify status and logs:

```bash
accord status -t --json
accord logs --all --tail 100
```

> **USB-AOA note**: While a USB-AOA Android island is active, `accord status` and `accord logs` replace the single `CH_AGENT` stream on `accord-usb-bridge` and stop the worker. Use zero-network `accord ps` instead (see [ROADMAP.md](ROADMAP.md)).

If everything starts cleanly with no garbled output or errors, continue to [TUNING_PLAYBOOK.md](TUNING_PLAYBOOK.md) to measure and tune one variable at a time. Once verified with `tools/accord_bench.py`, you (or your AI agent following `accord-bench`'s `AGENTS.md` / `CLAUDE.md`) can optionally share your sanitized report via a pull request to [`X8Z-poker/accord-bench`](https://github.com/X8Z-poker/accord-bench).
