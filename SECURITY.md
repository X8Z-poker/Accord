# Security Policy

## Supported Versions

| Version | Status | Notes |
| --- | --- | --- |
| `0.6.x` (`0.6.0`) | Supported (best-effort) | Current `ACRD v1 (0.6 profile)` release; no SLA or maintenance guarantee. |

This policy applies to [`https://github.com/X8Z-poker/Accord`](https://github.com/X8Z-poker/Accord) and the companion MIT-licensed engine plugins (`accord-engine-llamacpp`, `accord-engine-strata`, and `accord-engine-experimental-mobile`), as well as workspace helper binaries (`accord-usb-bridge`), mobile apps, and published release binaries.

## Reporting a Vulnerability

Please report suspected security vulnerabilities privately via **GitHub Security Advisories (Private Vulnerability Reporting)**:

- [`https://github.com/X8Z-poker/Accord/security/advisories/new`](https://github.com/X8Z-poker/Accord/security/advisories/new)

Do **not** disclose vulnerability details, exploit payloads, or credentials in public Issues or Pull Requests.

## AI Implementation & Audit Disclaimer

All code in this repository was written through AI coding agents. No human manual code review or formal low-level security audit has been performed.

The software is provided under the [MIT License](LICENSE), **"AS IS", without warranty of any kind**. There is no guaranteed response SLA, patch timeline, or commitment to ongoing maintenance.

## Security Model & Scope

### 1. Wire Transport (`SecurityProfile::TrustedBus = 0`)

- `ACRD v1` currently defines `SecurityProfile::TrustedBus = 0` for use inside a **trusted private LAN** or an **encrypted overlay VPN** (such as WireGuard or Tailscale).
- To preserve zero-copy and SIMD tensor throughput, `ACRD v1` payloads are **intentionally unencrypted (plaintext)**.
- **Requirement**: Never expose raw `ACRD` ports directly to untrusted networks (such as public Wi-Fi, shared cloud networks, or the public internet); an encrypted tunnel (WireGuard, Tailscale, or equivalent) is **mandatory** whenever traversing untrusted networks.

### 2. Wire Authentication, Framing & Authorization

- **Mutual handshake**: 1-RTT `HMAC-SHA256` (`AuthInit` / `AuthReply`) using constant-time tag comparison, nonce replay protection (`ReplayGuard`), and immediate connection close on authentication failure without sending pre-auth error replies.
- **Per-frame integrity**: Directional 256-bit session keys (`k_c2s`, `k_s2c`) and strictly monotonic `frame_seq` counters (exhausting `u64::MAX` terminates the session without wrapping).
- **Pre-allocation bounds & RBAC**: `FrameBounds` validates opcode, direction, flags, and payload length before heap allocation (with a hard `256 MiB` frame ceiling via `MAX_FRAME_PAYLOAD_BYTES`), alongside role-based opcode authorization (`StageRole`).

### 3. Pairing (`XXXX-XXXX`), Default Binds & Key Rotation

- `accord link open` / `accord link into` uses a short-lived, session-fixed 8-character pair code drawn from a 31-character unambiguous alphanumeric alphabet (excluding `0/O/1/I/L`; `XXXX-XXXX`; hyphens, spaces, and letter case are ignored on input), stretched with `65,536` rounds of `HMAC-SHA256`, protected by a 5-attempt lockout, 500 ms failure backoff, and a default 5-minute (`300 s`) window.
- **Pair codes vs. long-lived keys**: The short-lived `XXXX-XXXX` pair code only authenticates the initial `PairInit` / `PairAccept` exchange so the Host can provision a fresh 256-bit long-lived island secret into local `0600` keystores (`host_keystore.json` / `agent_state.json`). Long-lived secrets are never accepted as raw CLI `argv` flags (`--secret`, `--api-key`, `--token` are rejected).
- **Pairing hardening**: `accord link open` enforces a 5-second per-connection timeout without resetting the lockout counter on reconnect, rejects silent overwrites of existing paired islands under `-y`, and does not accept the deprecated legacy `PairInit` path.
- **Default all-interface listeners**: `accord link` (and `accord link into`) standby agents default to `0.0.0.0:30550`, and `accord link open` defaults to `0.0.0.0:30551` (all interfaces). Pass `-b <ip>:<port>` (for example, `-b <tunnel-ip>:30551`) to bind only a specific interface.
- **Limitation & transport requirement**: The pair-code stretch mitigates online brute-force attempts and accidental misconnection, **not** offline brute-force against a captured pairing exchange (formal zero-knowledge PAKE such as SPAKE2 or CPace is not implemented). Run pairing only inside a **trusted private LAN** or an **encrypted overlay VPN** (WireGuard / Tailscale); on untrusted networks, use an encrypted tunnel or pre-provision `0600` keystores out of band (and run runtime traffic over an encrypted tunnel).
- **Revocation and re-pairing**: `accord link rm <island|#slot|--all>` (Host) and `accord link out [host_id|--all]` (Worker) only modify local keystores and config without sending remote RPC. To revoke a peer completely and rotate its secret, run `accord link rm <island>` (or `accord link rm --all`) on the Host and `accord link out <host_id>` (or `accord link out` when linked to a single Host) on the Worker, then re-pair via `accord link open` / `accord link into`.

### 4. Host Privilege & Trust Boundary

- A paired Host can launch trusted engine plugins on a paired worker and pass engine arguments. Only pair devices that share the same trust level.
- On shared workers, `accept_remote_engine_args = false` blocks raw remote `engine_args`, and `allowed_model_dirs` restricts allowed model directories (`allowed_model_dirs` is unrestricted by default unless explicitly configured in `local.toml` under `[local]`, and by itself does not block engine-specific path flags passed via `engine_args`, so pair it with `accept_remote_engine_args = false`).
- Worker `BUSY` locking is a single-slot resource mutex for coordination, not a security isolation boundary between mutually untrusted Hosts. The standby daemon bounds concurrent post-auth connections and isolates `GetLogs` / `GetTelemetry` to the active worker's `owner_host` when multiple Hosts are paired.

### 5. HTTP Gateway & Secret Handling

- The OpenAI-compatible HTTP/SSE gateway defaults to `127.0.0.1:8080`.
- Binding to any non-loopback address requires Bearer authentication via `--api-key-from` (`file:<path>`, `env:<VAR>`, or `stdin`, or `ACCORD_API_KEY`). Raw secret flags on `argv` (`--secret`, `--api-key`, `--token`) are rejected.
- **Per-endpoint authentication & loopback guards**:
  - In unauthenticated loopback mode (loopback bind with no API keys configured), the gateway enforces DNS-rebinding and CSRF checks on `Host` and `Origin` headers (requiring `localhost`, `127.0.0.1`, or `[::1]`, returning `403 Forbidden` otherwise).
  - `GET /`: serves the static built-in Chat UI HTML (containing no secrets or model metadata) without Bearer authentication so browser users can open the page and enter an API key.
  - `OPTIONS` (`/v1/chat/completions`, `/v1/responses`, `/v1/models`, `/health`): serves `204 No Content` CORS preflight responses without Bearer authentication (subject to the loopback `Host`/`Origin` guard when in unauthenticated loopback mode).
  - `GET /health` and `GET /v1/models`: unauthenticated only in unauthenticated loopback mode; require valid Bearer authentication (`401 Unauthorized` otherwise) whenever API keys are configured or on non-loopback binds.
  - `POST /v1/chat/completions` and `POST /v1/responses`: unauthenticated only in unauthenticated loopback mode (subject to the loopback `Host`/`Origin` guard); require valid Bearer authentication (`401 Unauthorized` otherwise) whenever API keys are configured (including all non-loopback binds).
- Accord does not terminate TLS. When exposing the gateway beyond loopback, run it on a trusted private LAN, inside an encrypted overlay VPN, or behind a TLS-terminating reverse proxy. In all authenticated modes (including loopback with API keys configured), the gateway reflects the request `Origin` header (or `*` when `Origin` is absent, without `Access-Control-Allow-Credentials`) and does not rate-limit invalid Bearer tokens.
- Local runtime and credential files (`run/up.json`, `run/agent.json`, `host_keystore.json`, and `agent_state.json`) are written with fail-closed `0600` permissions on Unix. On Windows, explicit ACLs are not applied to keystore or temporary secret files, so do not place `ACCORD_HOME` in a shared folder. Temporary handoff secret files (`HandoffSecretFile`) are removed on normal drop but may remain in the temp directory after an abnormal termination such as `SIGKILL`.

## CI & Pull Request Boundaries

- Pull request CI (`.github/workflows/ci.yml`) runs with `permissions: contents: read` and zero secrets.
- As stated in [`CONTRIBUTING.md`](CONTRIBUTING.md), PRs that modify authentication/cryptography, release/distribution pipelines, or license boundaries are held for explicit review before merging.
