<div align="center">

# Accord

**Connected compute.**
*Pool the PCs, tablets, and phones you already own to run one model.*
*Not tied to one hardware vendor, OS, or inference engine.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Protocol: ACRD 0.6.0](https://img.shields.io/badge/Protocol-ACRD%200.6.0-00b894.svg)](docs/rfcs/ACRD_0_6_0_SPEC.md)
[![Version: v0.6.0](https://img.shields.io/badge/Version-v0.6.0-6c5ce7.svg)](Cargo.toml)

**English** · [日本語](README.ja.md)

[FAQ](#faq) · [Measured Results](#measured-results) · [Current Status](#current-status) · [How It Works & Repos](#how-it-works-and-public-repositories) · [Quick Start](#quick-start) · [Limitations & Disclaimer](#limitations-and-disclaimer) · [Roadmap](docs/ROADMAP.md) · [Security](SECURITY.md)

</div>

---

Accord is not an inference engine, but a coordinator that links existing engines such as `llama.cpp` and `Strata` as separate processes (except iOS / iPadOS, which links statically in-process). It pools PCs, tablets, and phones over LAN, VPN, or USB to run a single LLM.

- Extend single-machine `Strata` across multiple hosts.
- Mix different operating systems, GPUs, and inference engines in one inference run.
- Cap how much RAM the host PC uses and place only the overflow in another device's RAM or VRAM, leaving free RAM for the OS and other apps such as browsers and IDEs.

The four core/engine repositories and the companion benchmark repository use the MIT License ([list](#public-repositories)). Dependencies and GPU runtimes follow their own licenses.

> **Experimental project — before you use Accord**: Accord is an experimental project tested on a limited set of home hardware. All code and documentation in this repository were written through AI coding agents and have not been reviewed or audited by a human (provided AS IS, without warranty).
> Read the [Disclaimer](#disclaimer) and [SECURITY.md](SECURITY.md) first, and run Accord only inside a trusted private LAN or VPN.

---

## FAQ

**Q1. What does Accord do?**
It extends where `llama.cpp` and `Strata` can offload model weights: instead of spilling only to your own PC's RAM or SSD, you can move them to **the RAM and VRAM of other machines or separate processes**. That lets you run models too large for one machine, or keep free RAM on your main PC while running them.

**Q2. Why hasn't borrowing memory from another machine been common?**
Single-machine engines cannot directly address memory on another host. Tools that split one model across machines usually expect the same engine, the same OS, the same class of GPU, and a fast link such as 10GbE or Thunderbolt. That makes them hard to use with mixed home hardware over ordinary LAN.

**Q3. Why does Accord work over ordinary LAN with mixed hardware?**
Each machine runs its own engine as-is on its assigned layers or experts. Weights and slices are loaded initially, and restarts reuse local caches. During steady-state inference, devices exchange only **stage-boundary activations or per-layer expert inputs and outputs** rather than model weights. Because transfer volume is a few KB to tens of KB per decode step (or larger per chunk when reading long prompts), devices with different OSes, GPUs, and engines can connect over standard 1GbE LAN or USB.

**Q4. Does exchanging intermediate results or mixing engines hurt output quality?**
The difference is not zero. With the default `q8_0` quantization (about 1/3.8 the transfer size of `f32`, roughly 73% smaller), the error for default layer splitting (PP) was `8.60e-4` Mean KLD. That is about 1/28 of the difference from switching the same single-machine `llama.cpp` instance between CUDA and CPU (`2.43e-2`). Across 40-layer expert parallelism (EP), the error is in the same range (`2.09e-2`, with a `batch` setting difference). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for details, including mixed-engine parity checks.

**Q5. How is this different from running directly on one PC?**
If a model fits in one GPU's VRAM, running a single-machine engine directly avoids network latency and is faster. Use Accord when you want weights that exceed one machine's VRAM or RAM to live in another device's RAM or VRAM instead of on SSD, or when you want to reserve free RAM on your main PC for the OS and other apps.

---

## Measured Results

Measured on a Windows 11 main PC (RTX 4070 Ti SUPER 16 GiB / 64 GiB RAM), an Ubuntu 24.04 mini-PC (Ryzen 7 5825U CPU 8T / 32 GiB RAM), and wired mobile devices over 1GbE LAN or USB. Prompt caching is disabled; `pp` = prefill, `tg` = token generation, and `MTP` = Multi-Token Prediction. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full flags and methodology.

| Test | Setup | Key Measurements |
| :--- | :--- | :--- |
| Same-engine comparison vs. `ggml-rpc` | `Qwen3.6-35B-A3B` (`Q4_K_M`, 25+15 layers, 1GbE) | Same-drafter (`none`): PP 22.95 (1.51×) / EP 27.00 (1.78×) vs. ggml-rpc 15.21 tok/s. Accord PP+MTP reaches 33.70 tok/s. Cold load 78.2 s (PP) / 96.6 s (EP) vs. 83.6 s; warm restart 8.3 s (PP) / 12.9 s (EP, 5.87 GiB cache test) vs. 83.6 s (39.0 s with -c). |
| Mixed `Strata` + `llama.cpp` pipeline | `Qwen4-35B-A3B` (`UD-Q4_K_XL`), PC `Strata` + mini-PC `llamacpp` (PP, 1GbE) | 49.4 tok/s (pp8192 219 tok/s), keeping 28.5 GiB host RAM free (sanity 6/6; 1/12 T=0 repetition loop). Single-host Strata control reaches 112.5 tok/s: 0/24 garbled (T=0 & T=0.7), sanity 5/6 (see BENCHMARKS.md). |
| Wire quantization accuracy (`q8_0`) | `Qwen4-35B-A3B` (934 tok), `q8_0` (~1/3.8 of `f32`, ~73% smaller) | PP Mean KLD 8.60e-4 (~1/28 of single-host CUDA vs. CPU drift 2.43e-2); EP 2.09e-2 (ΔPPL +0.85%; 35B only). |
| Running 125B while keeping host RAM free | `Qwen3.8-Flash-Next` 125B (`UD-IQ4_XS`), PC `Strata` 30 GiB + mini-PC `llamacpp` 22 GiB (EP, 1GbE) | 43.7 tok/s real decode with EMA profile (pp8192 1,002; 31.1 without profile), keeping 14.1 GiB host RAM free — 2.26× faster than official Strata (v0.2.32 / engine 0.1.81) at the same 30 GiB cap (19.4 tok/s, 17.5 GiB free; single-host Accord at 30 GiB reaches 41.5 tok/s, 2.14×) and matching unbounded official Strata defaults (43.6 tok/s, 0.33 GiB free). Official Strata leads short-prompt TTFT. |
| 4-OS × 4-accelerator heterogeneous cluster | `Qwen3.8-Flash-Next` 125B (`UD-IQ4_XS` + `DFlash2`: Win11 CUDA + Linux CPU + iPad Metal + Android Hexagon NPU) | 4-OS EP reaches 30.4 tok/s (pp8192 925 tok/s, 19.5 GiB host RAM free), beating 4-OS PP with the same drafter (14.7 tok/s, pp8192 65 tok/s, 14.3 GiB free) by 2.07× on decode and 14.1× on long prefill, with 0 garbled outputs (sanity 6/6). |

If a model fits in one GPU's VRAM or in spare host RAM on a single PC, running without splitting is faster. For example, single-machine runs reached 61.2 tok/s on Qwen3.6-35B-A3B Q4_K_M (llama.cpp), 112.5 tok/s on Qwen4-35B-A3B UD-Q4_K_XL (Strata), and 51.1 tok/s on 125B with Accord single-host (accord-engine-strata, 57 GiB free at launch, 1.98 GiB min OS_free) vs. 43.6 tok/s with official Strata (v0.2.32 / engine 0.1.81) direct. Full conditions, cold (no-profile) baselines, CV%, memory breakdowns, and caveats are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Current Status

### Implemented and Verified

- Multi-device single inference: pool PCs, tablets, and phones to run models that do not fit in one device's memory.
- Small and mixed hardware: add phone NPUs (Snapdragon 8s Gen 4 / Hexagon HTP v73), 8 GiB tablets (iPad Air M3), and GPU-less mini-PCs (Ryzen 7 5825U) as workers (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).
- Cross-OS connections: connect Windows, Linux, iPadOS, and Android with the same workflow wherever `ACRD` traffic can pass. macOS is build-supported, but unverified on maintainer hardware.

### Implemented, Unmeasured on Maintainer Hardware

These setups are supported by the design and implementation of `Accord` and the separately distributed MIT plugins, but have not been measured because the maintainer does not own the hardware. Behavior and performance are not guaranteed, though test reports are welcome in [`X8Z-poker/accord-bench`](https://github.com/X8Z-poker/accord-bench).

- Setups where a second machine also has enough VRAM or fast memory to cut down offloading to system RAM.
- Splitting roles between high-capacity, moderate-bandwidth machines (such as DGX Spark, Strix Halo, or high-memory Macs) and smaller-memory, high-bandwidth GPU PCs (such as NVIDIA GPU desktops).
- Combining GPUs from different vendors or generations (such as NVIDIA CUDA with AMD Vulkan / ROCm, or older GPUs like Tesla P40 / V100 isolated in separate containers) and high-RAM Xeon machines, either across separate machines or as separate worker processes on the same host.

**Not recommended**: Android devices with 6 GB RAM or less, iOS / iPadOS devices with 4 GB RAM or less, Raspberry Pi 4 or older (or any SBC with 4 GB RAM or less), and similar devices such as older low-power Celeron / Atom NAS units are not recommended due to OS out-of-memory kills and low bandwidth. See [docs/AI_SETUP.md](docs/AI_SETUP.md) for OS and setup essentials.

### Extensions Requiring Additional Plugins

These setups fit the `ACRD` / C-ABI v4 contract, but require a dedicated plugin or adapter.

- New engines: Accord core contains no model-architecture code, so implementing C-ABI v4 for a new inference engine lets you use it without changing core.
- Existing cluster engines: with an adapter that passes boundary activations, existing engines that use InfiniBand, NVLink, or RDMA (such as `vLLM` or `SGLang`) can join as a single stage or worker while keeping their internal communication path intact. Today, the separately distributed plugins cover `llama.cpp`-based engines and `Strata`.

---

## How It Works and Public Repositories

```text
  Client / Harness / Built-in Chat UI (/v1/chat/completions, /v1/responses)
                                      │
                                      ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │                Accord Core · Host Coordinator (MIT, v0.6.0)          │
  │     CLI (setup / link / up / down / pause / status / plugin ...)     │
  │     Gateway · ACRD 0.6.0 (HMAC-SHA256) · C-ABI v4 (accord-wire-c)    │
  └───────────────▲──────────────────────────────────────▲───────────────┘
                  │ intermediate tensors                 │ intermediate tensors
                  ▼ (ACRD 0.6.0, relayed via Core)       ▼ (ACRD 0.6.0)
  ┌────────────────────────────────┐    ┌────────────────────────────────┐
  │ Host plugin (front layers)     │    │ Worker plugin (rear layers)    │
  │ e.g. accord-engine-strata      │    │ e.g. accord-engine-llamacpp    │
  │      / -llamacpp (CUDA, etc.)  │    │      (CPU / Metal / Vulkan)    │
  └────────────────────────────────┘    └────────────────────────────────┘
```

**Splitting modes (default layer splitting PP, and conditional expert parallelism EP)**
By default, `accord up` splits the model into contiguous layers (PP). It sends one round trip across each stage boundary per step, or per speculative window (one round trip total for two stages). PP tolerates link latency well and works for both Dense and MoE models.
Separately, expert parallelism (EP: `role = "expert"`) moves only low-frequency MoE experts to remote devices. EP is intended for setups that meet all four conditions: an MoE model, a low-latency wired link under roughly 0.4 ms, enough combined host and remote memory to avoid SSD spill, and tuned routing-frequency profiles. Details are in [docs/TUNING_PLAYBOOK.md](docs/TUNING_PLAYBOOK.md).

- Initial load vs. steady-state transfer: PP transfers only missing slices on initial load and exchanges only stage-boundary activations during inference (reusing worker-side caches on restart). EP loads assigned experts onto workers once and sends only per-layer expert inputs and outputs during decode (retaining them across restarts via `KEEP_EXISTING` and local caches).
- Explicit memory caps: set VRAM and RAM limits with `--vram-reserve`, `--ram-keep`, or `free:<N>%` in `cluster.toml`. For example, `free:65%` uses only 65% of currently free RAM, leaving the rest for the OS and other apps.
- Authenticated transport: an 8-character pairing code establishes a 1:1 key, and every frame is checked with `HMAC-SHA256` and a monotonic `frame_seq`. Passing long-lived private keys or API keys directly in CLI `argv` is rejected.
- OpenAI-compatible API and built-in Chat UI: exposes `POST /v1/chat/completions`, `POST /v1/responses`, and a browser Chat UI on `127.0.0.1:8080`.
- No external runtime required: no Python, Docker, Node.js, Ray, MPI, NCCL, RDMA, `sudo`, or cloud relay.

### Public Repositories

All four core/engine repositories and the companion benchmark repository use the MIT License. Dependencies and GPU runtimes follow their own licenses.

| Repository | Role | License |
| :--- | :--- | :--- |
| [`X8Z-poker/Accord`](https://github.com/X8Z-poker/Accord) | CLI, `ACRD` protocol, C-ABI v4 (`accord-wire-c`), OpenAI-compatible gateway, Chat UI, mobile worker apps | MIT |
| [`X8Z-poker/accord-engine-llamacpp`](https://github.com/X8Z-poker/accord-engine-llamacpp) | Upstream `ggml-org/llama.cpp` fork (zero diff under `ggml/`). Single binary supporting both PP and `--accord-expert-worker` (EP host / worker) | MIT |
| [`X8Z-poker/accord-engine-strata`](https://github.com/X8Z-poker/accord-engine-strata) | Upstream `Niko1221/Strata` fork (upstream kernels unmodified). Supports PP and EP host orchestration for CUDA / HIP | MIT |
| [`X8Z-poker/accord-engine-experimental-mobile`](https://github.com/X8Z-poker/accord-engine-experimental-mobile) | Mobile-oriented `llama.cpp` fork with targeted Qualcomm Hexagon DSP fixes and mobile UMA tuning (best-effort) | MIT |
| [`X8Z-poker/accord-bench`](https://github.com/X8Z-poker/accord-bench) | Companion community hardware & benchmark report repository (`entry.json` and reference `cluster.toml` setups; welcomes reports from unmeasured hardware such as Mac, Strix Halo, DGX Spark, NVIDIA+AMD, multi-GPU, and Xeon) | MIT |

- Custom plugins: implement [`accord-wire-c`](crates/accord-wire-c/include/accord_wire.h) (C-ABI v4, 9 symbols) to connect any engine from C, C++, Rust, Python, Swift, Go, or other languages ([docs/PLUGIN_DEV_GUIDE.md](docs/PLUGIN_DEV_GUIDE.md)).
- Multiple plugins: `engine = "auto"` prioritizes `virtual_slice: true` plugins first and fails closed only when multiple candidates remain after filtering. In that case, pick one explicitly with `--engine` or in your config file.
- Build and release targets:
  - Automated release artifacts (GitHub Releases): Windows (`x86_64`), Linux (`x86_64`)
  - Manual workflow / source build: Android (`arm64`), iOS / iPadOS (unsigned builds), Windows (`arm64`), Linux (`aarch64`), macOS (`arm64` / `x86_64`)

---

## Quick Start

Download `accord` and an engine plugin (`accord-engine-llamacpp` for general use) from each repository's GitHub Releases and extract them into any folder. Place the plugin next to `accord`, or register it into `plugins/` inside the data directory with `accord plugin add` below.

If the binary is not on your `PATH`, replace `accord` with `./accord` on Linux / macOS or `.\accord.exe` in Windows PowerShell. On Windows, plugin binaries also end in `.exe` (for example, `.\accord-engine-llamacpp.exe`). Example IPs below use RFC 5737 `192.0.2.0/24`.

```bash
# 1. Register the plugin and run initial setup on each device (skip plugin add if placed next to accord)
accord plugin add ./accord-engine-llamacpp
accord setup

# 2. Pair devices (generate an 8-character code on the host, then connect from the worker)
accord link open                              # Host (192.0.2.20)
accord link into 192.0.2.20:30551 K9W2-7R4M   # Worker (192.0.2.30)

# 3. Launch a model on the host (Chat UI and OpenAI-compatible API at http://127.0.0.1:8080)
accord up /path/to/model.gguf
```

During pairing, confirm Enter and `[y/N]` on the host while keeping `link into` running in standby on the worker. You can omit the pair code argument to enter it interactively. Run `accord up` on the host in a separate terminal or after exiting `link open`.

This starts with safe defaults (layer splitting, PP). Because `accord link open` (`0.0.0.0:30551`) and the standby agent `accord link` (`0.0.0.0:30550`) listen on all interfaces by default, run them only inside a trusted LAN or VPN. Use `-b <ip>:<port>` to restrict the bind address.

- Data directory (`<ACCORD_HOME>`): by default, config files (`local.toml` and `groups/default.toml` created by `accord setup`, plus optional override `cluster.toml`), pairing keys, registered `plugins/`, and `cache/` (slices, etc.) are all stored in a single folder. The default location is `%LOCALAPPDATA%\Accord` on Windows, and `$XDG_DATA_HOME/accord` or `~/.local/share/accord` on Linux / macOS. You can override the directory with `ACCORD_HOME` and place the cache externally via `cache_dir`. Accord does not touch system directories or the Windows registry.
- CPU-only workers (0 GPUs): right after pairing, a CPU-only worker is written with `sys_ram = { use = false, budget = "0B", by = "none" }`; enable `use = true`, set a `budget`, and set `by = "cpu"` (plus `role = "expert"` for EP) in `groups/default.toml` or `cluster.toml` before launching.
- Tuning (no auto-optimizer): the default `accord up` split is only a safe starting point; Accord does not search for an optimal layout automatically. To improve speed or free RAM, have a coding agent read [docs/AI_SETUP.md](docs/AI_SETUP.md) and [docs/TUNING_PLAYBOOK.md](docs/TUNING_PLAYBOOK.md) and adjust settings from live `--json` / `--trace` measurements, or tune manually using [docs/TUNING_PLAYBOOK.md](docs/TUNING_PLAYBOOK.md) and [docs/COMMANDS.md](docs/COMMANDS.md).

---

## Limitations and Disclaimer

### When Not to Use Accord

- Your model fits in one GPU's VRAM: running a single-machine engine directly avoids network latency and is faster. It is usually faster on one machine even when the model fits in RAM.
- You want peak speed without tuning: there is no automatic optimizer. Accord expects an AI agent or the user to tune it.
- High-concurrency multi-user serving: `v0.6.0` processes one active request at a time (wait queue limit: 8; no continuous batching). For aggregate throughput across many simultaneous requests, `vLLM` or `SGLang` is a better fit.
- Unattended high availability: mid-inference node disconnects fail the active request rather than failing over automatically.
- Untrusted networks without a VPN: `ACRD` authenticates frames (`HMAC-SHA256`), but does not encrypt payloads to keep latency low. Always run inside a trusted LAN or an encrypted tunnel such as WireGuard or Tailscale.

For `v0.6.0` known limitations, workarounds, and the `v0.6.1` / `v0.7+` plan, see [docs/ROADMAP.md](docs/ROADMAP.md).

### Disclaimer

- AI-authored code and no human audit: the maintainer sets direction, requirements, and runs hardware checks, while all code and documentation in this repository were written through AI coding agents. The maintainer does not manually read or write the code, and no human has reviewed or audited it for code quality, memory safety, concurrency, cryptography, or network security. This notice applies to `Accord` core only; prior art, upstream OSS projects, and inference engines are credited below.
- Limited testing scope: runtime checks cover only the maintainer's own hardware (a few devices). There is no guarantee of matching behavior on other systems.
- No warranty and no maintenance guarantee: this software is released AS IS without warranty under the MIT License. The maintainer is not liable for defects or damages arising from its use, and does not guarantee bug fixes, ongoing maintenance, or support.
- Threat model: a paired Host is allowed to launch trusted plugins on the worker with arbitrary engine arguments. Pair only between devices you trust equally. On shared workers, you can restrict this with `accept_remote_engine_args = false` and `allowed_model_dirs` in the worker's `local.toml`. Returning `BUSY` to another Host prevents resource contention on a single worker slot; it is not a security boundary between Hosts. See [SECURITY.md](SECURITY.md) for details.

---

## Detailed Reference

<details>
<summary><strong>Example cluster configuration (<code>examples/cluster.toml</code>)</strong></summary>

Each machine is defined under `islands.<name>` with its GPU, RAM, and cache `units` underneath (example IPs use RFC 5737 `192.0.2.0/24`). Islands default to layer splitting (PP); add `role = "expert"` to an `islands.<name>` entry to run it as an expert-parallelism (EP) worker.

```toml
# Example Accord heterogeneous cluster configuration (.toml)
# Uses RFC 5737 TEST-NET-1 (192.0.2.0/24) example addresses.
# Replace these addresses and model paths with your own trusted LAN or VPN values.
# Example paths below use POSIX style; adjust for Windows paths on Windows hosts.

[cluster]
host          = "rtx_box"
leader        = "rtx_box.gpu1"
wire_quant    = "q8_0"          # "q8_0" | "bf16" | "f16" | "f32"
default_model = "qwen38"

[local]
engine  = "auto"                # "auto" | "accord-engine-llamacpp" | "accord-engine-strata" | "accord-engine-experimental-mobile"
backend = "auto"                # "auto" | "cuda" | "metal" | "vulkan" | "hip" | "opencl" | "hexagon" | "cpu"

[models.qwen38]
path  = "/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"
draft = "/models/Qwen3.8-Flash-Next-DFlash2.gguf"

[islands.rtx_box]
address = "192.0.2.20:30550"
engine  = "accord-engine-strata"
[islands.rtx_box.units]
gpu1_vram = { use = true,  budget = "-1728MiB" }                        # Leave desktop VRAM headroom
sys_ram   = { use = true,  budget = "free:65%", by = "gpu1" }           # Keep free RAM for OS and other apps (set "0" for VRAM-only)
nvme_c    = { use = true,  cache_dir = "/path/to/accord/cache", max = "80GiB", by = "gpu1" }  # Optional override; defaults to <ACCORD_HOME>/cache

[islands.edge_minipc]
address = "192.0.2.30:30550"
tier    = 2
engine  = "accord-engine-llamacpp"                                      # Standard MIT zero-diff ggml plugin (Stage PP or Expert Fabric)
backend = "cpu"
[islands.edge_minipc.units]
sys_ram = { use = true, budget = "free:50%", by = "cpu" }  # Single physical memory pool (no double-counting)
```

- The gateway listens on `127.0.0.1:8080` by default. Binding to a non-loopback address requires `--api-key-from file:./key.txt`, `--api-key-from env:ACCORD_API_KEY`, `--api-key-from stdin`, or `ACCORD_API_KEY`.
- Accord does not modify OS settings or firewall rules automatically.
- See [docs/GLOSSARY.md](docs/GLOSSARY.md) for definitions of `leader`, `tier`, `unit` naming (`<compute>_vram` / `by`), `free:<N>%` budgets, cache unit keys (`cache_dir`, `max`), and other configuration keys.

</details>

<details>
<summary><strong>Building from source, workspace layout, and documentation index</strong></summary>

To build from source into `./dist/`, run `.\bootstrap.bat` (Windows) or `./scripts/bootstrap.sh` (Linux / macOS). See [CONTRIBUTING.md](CONTRIBUTING.md) for PR conventions and verification checks, [CHANGELOG.md](CHANGELOG.md) for release history, and [SECURITY.md](SECURITY.md) for the threat model and vulnerability reporting.

```text
Accord/
├── SECURITY.md            # Threat model, gateway auth scope, vulnerability reporting
├── CHANGELOG.md           # Release history
├── CONTRIBUTING.md        # PR conventions and verification checks
├── crates/
│   ├── accord-config/     # [cluster]/[local]/[models]/[islands] TOML/JSON parser & validator
│   ├── accord-gguf/       # Low-RAM GGUF inspector, source protection, virtual/contiguous slicer
│   ├── accord-probe/      # OS hardware probe, --accord-probe integration, plugin discovery
│   ├── accord-planner/    # Multi-tier planner with physical RAM peak tracking
│   ├── accord-wire/       # ACRD 0.6.0 framing, directional HMAC-SHA256, Q8_0/BF16/F16/F32, EP
│   ├── accord-wire-c/     # MIT C-ABI v4 library (accord_wire.h)
│   ├── accord-engine/     # Subprocess supervision, coordinator, PP/EP drivers
│   ├── accord-cli/        # `accord` CLI (setup, link, group, up, down, pause/resume, status, ps, logs, cache, plugin, doctor, model)
│   ├── accord-ios-agent/  # iOS / iPadOS worker agent
│   └── accord-usb-bridge/ # USB transport bridge (Android AOA, etc.)
├── mobile/                # Engine-neutral single-screen worker apps (android / ios)
├── docs/
│   ├── BENCHMARKS.md                 # Benchmark results and methodology
│   ├── COMMANDS.md                   # CLI command reference (Japanese: COMMANDS.ja.md)
│   ├── AI_SETUP.md                   # AI-agent setup guide
│   ├── TUNING_PLAYBOOK.md            # Tuning playbook
│   ├── FAQ.md                        # Frequently asked questions
│   ├── GLOSSARY.md                   # Terminology and config key definitions
│   ├── ROADMAP.md                    # Known limitations, workarounds, and roadmap
│   ├── PLUGIN_DEV_GUIDE.md           # Plugin developer guide (Japanese: PLUGIN_DEV_GUIDE.ja.md)
│   ├── ACRD_WIRE_SPEC.md             # ACRD wire specification (Japanese: ACRD_WIRE_SPEC.ja.md)
│   ├── USB_AOA_BRIDGE_SPEC.md        # USB AOA bridge specification (Japanese: USB_AOA_BRIDGE_SPEC.ja.md)
│   └── rfcs/ACRD_0_6_0_SPEC.md       # ACRD 0.6.0 RFC specification (Japanese: ACRD_0_6_0_SPEC.ja.md)
└── examples/
    └── cluster.toml                  # RFC 5737 example cluster configuration
```

</details>

---

## Credits and License

Accord core is released under the MIT License ([LICENSE](LICENSE)); external inference engine plugins are maintained in separate repositories. See [CHANGELOG.md](CHANGELOG.md) for release history and [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines.

### Prior Art and Acknowledgments

Accord's stage splitting and distributed design draw on public implementations, pull requests, and measured benchmarks from the local-inference community (none of the authors below are affiliated with or endorse Accord).

- `lask3802` (`lask3802/Strata-Link`, `Niko1221/Strata` PR `#1748` / `#1887`): early work on single-round-trip contiguous layer splitting, `BF16` boundary transfer, distributed KV checkpoint reuse, and inter-window GPU clock-drop mitigation over consumer LANs.
- `Arinko Inc.` (`Arinko-inc/Strata`, `YukihiroHemmi` & `minami`, `Niko1221/Strata` PR `#2240`, [`strata-mesh-q4ks`](https://arinko.jp/strata-mesh-q4ks/)): multi-PC 125B MoE runs across mixed GPUs (CUDA + HIP + SYCL) over 2.5GbE LAN, chunked prefill pipelining, and KL parity checks.
- `dexmac221` (`dexmac221/strata-cluster`): measured 1GbE LAN stage-split benchmarks for removing single-PC RAM and SSD spill.
- `milpster` (`milpster/strata-dflash2-gfx906-mixed-rocm-cuda`): analysis of single-socket head-of-line blocking and drafter placement on mixed GPUs.
- `petria` (`Niko1221/Strata` Issue `#5298`): coordinator/worker layout and cross-layer compressed KV boundary discussion.

### Related Projects and Upstream Acknowledgments

This project builds on work from the open-weight model and local-inference community, including Qwen, ISTA-DASLab, Unsloth, UkisAI, `Niko1221/Strata`, and `ggml-org/llama.cpp`.

---

<sub>If Accord is useful to you, consider supporting the project on [GitHub Sponsors](https://github.com/sponsors/X8Z-poker). Sponsorship is optional and helps cover hardware testing and cross-platform maintenance across the MIT repositories.</sub>
