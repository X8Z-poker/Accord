# Accord `v0.6.0` Known Limitations and Roadmap

This document tracks known limitations and workarounds in the `Accord` core (`v0.6.0`) and planned improvements for `v0.6.1` and `v0.7+`.

For security boundaries and threat model details, see [SECURITY.md](../SECURITY.md). For engine-specific behavior, refer to each external engine plugin repository.

---

## Known Limitations & Workarounds (`v0.6.0`)

### 1. USB AOA Single Control Stream (`accord-usb-bridge`)

On `accord-usb-bridge`, the agent control channel (`CH_AGENT`, `127.0.0.1:30550`) forwards a single active stream per bridged Android device. If a second CLI process runs `accord status` or `accord logs` against that bridged Android island while `accord up` is running, the new connection replaces the active control stream and causes the host to stop the stage or expert worker cleanly.

- **Workaround**: Avoid running separate control CLI commands (`accord status`, `accord logs`) against a USB-AOA Android island while an `accord up` session is active.

### 2. OpenAI-Compatible Gateway Optional Fields

The HTTP/SSE gateway in `v0.6.0` supports `POST /v1/chat/completions`, `POST /v1/responses`, `/v1/models`, `/health`, and `stream_options.include_usage`. It does not emit `usage.prompt_tokens_details.cached_tokens` or engine-specific `timings` objects. Unrecognized optional request fields such as `cache_prompt` or `ignore_eos` are safely ignored.

- **Mid-prefill cancellation and SSE keep-alives**: Long synchronous prefill runs to completion before processing a mid-prefill client abort or emitting further SSE keep-alive comments (no hang; subsequent turns recover cleanly).
- **Tool calling and Responses state**: Tool calling uses prompt-guided `tool_choice` (no grammar constraints), expects JSON or XML (`<function=...>`) `<tool_call>` payloads, merges consecutive `role: "tool"` messages without emitting `tool_call_id`, and `/v1/responses` is stateless (`previous_response_id` is not supported).

- **Workaround**: Rely on standard OpenAI usage fields (`usage.prompt_tokens`, `usage.completion_tokens`, `usage.total_tokens`) and Accord's CLI diagnostic output (`--json` / `--trace`) for detailed step timings.

### 3. Transport Encryption (`SecurityProfile`)

`ACRD v1` (`v0.6.0`) implements `SecurityProfile::TrustedBus = 0`, which provides a 1-RTT mutual `HMAC-SHA256` handshake and per-frame directional MAC integrity checks. Tensor payloads themselves are sent unencrypted to preserve low-latency, zero-copy LAN throughput.

- **Workaround**: Run Accord only over a trusted private LAN, a direct USB link, or an encrypted VPN overlay (such as WireGuard or Tailscale) when crossing untrusted networks.

### 4. Experimental Local Shared-Memory Transport (`shm://`)

`tcp://` (including loopback TCP over USB bridges) is the primary supported transport in `v0.6.0`. Local shared-memory transport (`shm://`) remains experimental.

- **Workaround**: Use `tcp://` (or bridged loopback `127.0.0.1` over `accord-usb-bridge`) for production-style multi-stage and expert setups.

### 5. Mobile App Distribution

The companion iOS / iPadOS and Android worker apps (`mobile/ios` and `mobile/android`) are currently built from source or sideloaded rather than distributed through app stores.

- **Workaround**: Follow the build and sideload instructions in [mobile/android/README.md](../mobile/android/README.md) and [mobile/ios/README.md](../mobile/ios/README.md) (or use manual workflow release artifacts where available).

---

## Roadmap

### `v0.6.1`

- **USB AOA `CH_AGENT` concurrency safety**: Multiplex or fail-closed reject concurrent CLI connections on `accord-usb-bridge` `CH_AGENT` so `accord status` and `accord logs` never interrupt an active `accord up` session.
- **Gateway observability**: Expand OpenAI-compatible gateway observability and optional usage and cache telemetry fields.
- **Mid-prefill responsiveness**: Mid-prefill client disconnect cancellation and periodic SSE keep-alive during long prefills.
- **Faster `--dry-run` planning**: Faster `accord up -c <file> --dry-run` (avoiding full-shard SHA-256 hashing during planning dry-runs).
- **Cross-platform polish**: Improve CI automation, release packaging, and diagnostic ergonomics across Windows, Linux, macOS, Android, and iOS / iPadOS.

### `v0.7+`

- **Opt-in encrypted transport (`SecurityProfile >= 1`)**: Add an opt-in encrypted wire profile for untrusted-network tensor links.
- **Multi-session concurrency & prefix caching**: Support multi-slot concurrent inference requests alongside prefix-cache improvements.
- **Prebuilt binaries & mobile distribution**: Expand prebuilt release coverage and streamline mobile companion app distribution.
- **Engine plugin ecosystem**: Broaden community engine-plugin support built on the stable `ACRD v1` and unified 9-symbol `accord-wire-c` C-ABI v4 contract.
