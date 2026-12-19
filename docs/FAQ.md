# Accord `v0.6.0` Frequently Asked Questions (FAQ)

## 1. Licensing & Repositories

### Why is Accord split into four MIT repositories?
Accord keeps the orchestrator and wire protocol completely separate from inference engines. Splitting them keeps upstream engine forks (`llama.cpp` and `Strata`) easy to rebase, allows each plugin to ship on its own release cadence, and keeps the core `Accord` repository strictly engine-neutral and dependency-light. All four initial `v0.6.0` repositories are **MIT-licensed**:
- `X8Z-poker/Accord`
- `X8Z-poker/accord-engine-llamacpp`
- `X8Z-poker/accord-engine-strata`
- `X8Z-poker/accord-engine-experimental-mobile`

### Can I write a plugin for another engine (like MLX, vLLM, or SGLang)?
Yes. `accord-wire-c` exports a small, unified **9-symbol C-ABI v4** (`ACRD_CABI_VERSION = 4`) via a single header (`accord_wire.h`). Your engine does not need to re-implement `HMAC-SHA256` auth, `frame_seq`, bounds checks, or `Q8_0` quantization. See [`PLUGIN_DEV_GUIDE.md`](PLUGIN_DEV_GUIDE.md).

---

## 2. Security & Authentication

For the full threat model, HTTP gateway authentication scope, and vulnerability reporting, see [SECURITY.md](../SECURITY.md).

### Does `ACRD` encrypt activation tensors and tokens?
**No.** Like PCIe, NVLink, and `NCCL`, `ACRD v1` (`SecurityProfile::TrustedBus = 0`) is designed as a low-latency compute bus for trusted private LANs or encrypted VPN overlays.

Every frame **is** authenticated with a 32-byte directional `HMAC-SHA256` tag and a monotonic `frame_seq` counter after a 1-RTT mutual handshake, preventing unauthorized peers from calling workers or tampering with frames. If you cross an untrusted network (public Wi-Fi, shared cloud VPC, or the Internet), wrap Accord inside **WireGuard** or **Tailscale**. (Bit `0x80` and `SecurityProfile` `1..=255` are reserved for a future opt-in encrypted mode.)

### How does `accord link` pairing work?
`accord link open` displays a session-fixed 8-character pairing code (`XXXX-XXXX`, using a 31-character unambiguous alphabet excluding `0/O/1/I/L`). When a worker runs `accord link into`, both sides stretch the code with 65,536 rounds of `HMAC-SHA256` and exchange a unique random 256-bit `island_secret`, stored in local keystores (`host_keystore.json` and `agent_state.json`, `0600` permissions on Unix; Windows relies on `%LOCALAPPDATA%` defaults without explicit ACLs, so do not place `ACCORD_HOME` in a shared folder).

Note: This is **not** a zero-knowledge PAKE (like SPAKE2). A 500 ms backoff and 5-attempt session lockout limit online guessing attempts per session and prevent accidental misconnections, but it does not defend against offline brute-force of a recorded LAN capture. Always run `accord link` on a trusted private LAN or inside WireGuard/Tailscale.

### Why does `accord` reject `--api-key` or `--secret` on the command line?
Command-line arguments (`argv`) are visible in process lists (`ps`, Task Manager) and shell history. Pass gateway bearer keys via `--api-key-from file:<path>`, `env:<VAR>`, `stdin`, or `ACCORD_API_KEY`.

### What permissions does a paired Host have on a Worker?
By default, a paired Host can start trusted `accord-engine-*` binaries on the Worker with engine arguments. Pair only with Hosts you trust. On shared workers, restrict remote arguments and model paths in `local.toml`:
```toml
[local]
accept_remote_engine_args = false
allowed_model_dirs = ["/path/to/models"]
```

---

## 3. Comparisons

### How is Accord different from `llama.cpp`'s built-in `ggml-rpc`?
- **Coarse-grained vs. per-operator RPC**: `ggml-rpc` executes fine-grained tensor operations over the network. Accord transfers weights/slices only during initial load (cached on workers for restarts); during steady-state inference, it exchanges an entire hidden-state window once per stage boundary (PP) or per-layer activations/outputs for cold-tail MoE experts in parallel with host compute—never weights during decode (EP).
- **Speed & restart time**: In our 1GbE comparison on identical `llama.cpp 5dbb1917` kernels (`Qwen3.6-35B-A3B Q4_K_M`, 25+15L, same `none` drafter), Accord PP was `1.51×` faster across 4 EN/JA/code prompts (`22.95` vs `15.21 tok/s`), `1.43×` faster on greedy `tg128` (`24.10` vs `16.80 tok/s`), cold-loaded in `78.19 s` vs `83.64 s`, and warm-restarted in `8.32 s` (`0 B` transfer) vs `83.64 s` (`39.04 s` with `rpc-server -c`). Accord EP (`40%` remote, `none` drafter) was `1.78×` faster (`27.00` vs `15.21 tok/s`) with a `96.63 s` cold load; in a separate `5.87 GiB` `--cache-dir` test (cold `76.69 s`), EP warm-restarted in `12.91 s` (`reused 3,560/3,560`).
- **Authentication**: `ggml-rpc` uses unauthenticated plaintext TCP. `ACRD` requires mutual `HMAC-SHA256` authentication and per-frame MACs.
- **Engine neutrality**: `ggml-rpc` is `llama.cpp`-only. Accord lets you mix `Strata` CUDA and `llama.cpp` CPU/Metal/Hexagon in one cluster.

### How is Accord different from cloud WAN GPU networks (like `Pluralis Lampas`)?
WAN distributed inference tools such as Pluralis Lampas primarily target rented, homogeneous cloud GPU fleets billed per hour. Accord targets existing heterogeneous hardware you already own (desktop PC, mini-PC, laptop, iPad, Android phone) connected over a local LAN, VPN, or USB cable, while letting you cap host RAM usage so free RAM remains available for the OS and other apps.

---

## 4. Development & Support

### Was Accord written with AI?
Yes. Architecture direction, requirements, and hardware verification are handled by the maintainer, while all code in this repository was written through AI coding agents. It has not received human code review or a security audit, and is provided "AS IS" under the MIT License with no warranty or guarantee of ongoing maintenance. See the [README disclaimer](../README.md#disclaimer) and [SECURITY.md](../SECURITY.md) for details.

---

## 5. Models, Modes & Compatibility

### When should I use PP vs. EP?
- **Use PP (default layer stage split)** first for most setups. It supports both Dense and MoE models and makes only one round trip per step (or per speculative window) across each stage boundary, so it tolerates ordinary network latency well and delivers practical speed without fragile tuning.
- **Use EP (`role = "expert"`)** only when strict prerequisites are all met: an MoE model, a sub-millisecond low-latency wired link (`< 0.4 ms` target such as persistent wired LAN TCP, USB 3.2 CDC-NCM, or Android USB AOA Raw Bulk — Wi-Fi, standard USB RNDIS tethering, and `adb forward` add too much latency), combined host VRAM + host RAM + remote RAM budgets that cover experts with zero SSD spill, and tuned routing-frequency profiles (see [`TUNING_PLAYBOOK.md`](TUNING_PLAYBOOK.md)).

### What is the difference between `TailOutput` and `HeadOutput`?
In multi-stage PP, one stage must own the final output head (`output_norm`, `output.weight`, sampling) and any speculative drafter:
- **`TailOutput` (`--output-owner tail`)**: The last stage (`N - 1`) owns the output head. Best when your strongest GPU holds the last layers.
- **`HeadOutput` (`--output-owner head`)**: Stage 0 owns both embeddings and the output head inside the same process (`head_output: true`), while remote stages run as pure transformer layers (`--role stage`). Best when your strongest GPU is Stage 0 and a slower CPU/mobile peer holds the final layers.
- **`--output-owner auto` (default)** picks `head` automatically when Stage 0 is on the Host with `head_output: true` and the final stage is remote.

### Which `wire_quant` values are supported?
`q8_0` (default), `bf16`, `f16`, and `f32`. `q8_0` cuts activation payload size by `3.76×` compared to `f32` (roughly `1.88×` compared to `bf16` / `f16`); see [`BENCHMARKS.md`](BENCHMARKS.md) §7.1 for measured KLD and `ΔPPL`.

### What if `engine = "auto"` reports an error?
When two or more installed plugins support the same model (for example, both `accord-engine-llamacpp` and `accord-engine-strata`), `engine = "auto"` prioritizes `virtual_slice: true` plugins first, failing closed instead of guessing only when multiple candidates remain after filtering. Pass `--engine <name>` or set `engine = "..."` in `local.toml` / `cluster.toml`.

### Can I run 300B+ models on a 64 GB PC + 32 GB Mini-PC?
If the quantized model exceeds your combined available RAM pool (excluding the OS and other apps), disk spill and active-parameter compute dominate. On a 64 GB PC + 32 GB Mini-PC, the practical sweet spot is roughly 50–72 GiB (4-bit ~125B MoE). 4-bit 300B+ models generally require `~150 GB+` of combined memory (such as `64 GB × 3` or lower-bit quantization) simply to fit the weights in memory; actual throughput depends on active parameters and memory bandwidth (unmeasured on maintainer hardware).

### Which local AI coding harnesses work with Accord?
Accord serves both `POST /v1/chat/completions` and stateless `POST /v1/responses` with streaming, `tools` / `tool_calls`, `reasoning_content` / `reasoning` handling, array-form `messages[].content`, and `stream_options.include_usage`. Tools using standard OpenAI-compatible APIs (such as OpenCode, `pi`, and DeepSeek Harness) can connect directly to `http://127.0.0.1:8080/v1`.
