# Accord Command Reference (`accord`)

> Complete CLI reference for `accord` (human operators and coding agents).
> Japanese version: [COMMANDS.ja.md](COMMANDS.ja.md)

## Quick Overview

| Command | Aliases | What it does |
| :--- | :--- | :--- |
| `accord setup` | — | Create `<ACCORD_HOME>/local.toml` and initial `groups/default.toml` (`groups/<group>.toml` with `-g`; skipped on CPU-only machines). |
| `accord link` | — | Pair machines 1:1 (`open` / `into`), run worker standby, list (`ls`), leave (`out`), or remove (`rm`). |
| `accord group` | — | Manage named island groups in `cluster.toml` (`ls`, `set`, `use`, `rm`). |
| `accord up` | `start` | Select islands, plan stages, prepare weights, spawn workers, and serve HTTP/SSE + Chat UI. |
| `accord down` | `stop` | Stop local `accord up` and release remote workers (`--all` also stops standby agents). |
| `accord pause` | — | Unload local and remote workers to free VRAM and RAM while keeping the gateway open. |
| `accord resume` | — | Respawn workers and resume serving on a paused gateway. |
| `accord status` | — | Show cluster reachability, active `up` summary, groups, and optional `-u` / `-v` / `-s` / `-t` / `-a` / `-w` details. |
| `accord ps` | — | Instant zero-network view of the active model, stage layer split, idle TTL, and standby agent. |
| `accord logs` | — | Pull or follow bounded agent and worker logs from one paired island or `--all` islands. |
| `accord plugin` | — | List, install, or remove `accord-engine-*` binaries in `<ACCORD_HOME>/plugins/`. |
| `accord model` | — | Register, remove, list, inspect, plan, or slice GGUF models. |
| `accord cache` | — | List or prune cached stage slices and temp files inside `<ACCORD_HOME>/cache/`. |
| `accord doctor` | — | Check `local.toml`, cluster config, plugins, OS settings, and cache safety. |

All example IP addresses below use RFC 5737 `TEST-NET-1` (`192.0.2.0/24`) or `127.0.0.1`.

### Data Directory (`<ACCORD_HOME>`)

Accord stores state under `ACCORD_HOME` when set, otherwise:
- Windows: `%LOCALAPPDATA%\Accord`
- Linux / macOS: `$XDG_DATA_HOME/accord` or `~/.local/share/accord`

Key files and directories:
- `local.toml`: per-machine defaults (`[local]`), model aliases (`[models.<alias>]`), and optional `default_model`.
- `groups/default.toml` & `cluster.toml`: `accord setup` creates `groups/default.toml` (`groups/<group>.toml` with `-g`), while `cluster.toml` is an optional override for Host cluster layout, per-island unit budgets, `[groups.<name>]` lineups, and optional `[cluster].active_group` (when `cluster.toml` exists, it takes precedence over `groups/default.toml`). `[local]` and `[models.<alias>]` / `default_model` may also appear in `cluster.toml`; `local.toml` wins for `[local]` (except `engine_args` are concatenated and `accept_remote_engine_args` takes the stricter `false`), while `cluster.toml` wins for `[models.*]` and `default_model`.
- `plugins/`: trusted `accord-engine-*` plugin binaries.
- `cache/`: cached stage GGUF slices (`<sha256>.gguf`), `.sha256` sidecars, and temp upload files.
- `run/`: `0600` runtime files (`up.json`, `agent.json`) for active local processes.
- `host_keystore.json`: `0600` Host store mapping each paired island ID to its 1:1 secret.
- `agent_state.json`: `0600` Worker store mapping each linked Host ID to its 1:1 secret.

### Security Rules

- Raw secrets on `argv` (`--secret`, `--api-key`, `--token`) are rejected.
- Pass gateway bearer keys only via `--api-key-from file:<path>`, `env:<VAR>`, `stdin`, or the `ACCORD_API_KEY` environment variable.
- Binding `accord up -b` to a non-loopback address requires `--api-key-from` or the `ACCORD_API_KEY` environment variable. Because Accord does not terminate TLS itself, run non-loopback gateways only inside a trusted LAN, WireGuard/Tailscale tunnel, or behind a TLS reverse proxy (a startup warning is emitted).
- **ACRD transport security**: Worker and inter-stage ACRD traffic is authenticated with HMAC-SHA256 but transmitted in plaintext (not encrypted); run clusters over a trusted LAN or an encrypted tunnel (WireGuard / Tailscale).
- **Threat model (Host privilege)**: A paired Host can launch trusted engine plugins on the worker with arbitrary engine arguments. Pair only with Hosts you trust at the same privilege level as the worker account. On shared multi-host workers, you can restrict remote inputs in the worker's `local.toml` `[local]` via `accept_remote_engine_args = false` and `allowed_model_dirs = ["/path/to/models"]` (both default to `true` / allowed).
- **Single-slot exclusion (`BUSY`)**: Each Island Agent owns a single active worker slot. A `BUSY` error returned to another paired Host prevents VRAM/RAM collisions and accidental teardown; it is an operational resource lock, not a security isolation boundary between Hosts.
- Press `Ctrl+C` once for graceful shutdown (stops local and remote workers). Press `Ctrl+C` a second time to force immediate exit.

---

## 1. Setup & Plugins

### `accord setup`

Initialize `local.toml` and `<ACCORD_HOME>/groups/default.toml` (`groups/<group>.toml` with `-g`, skipped on CPU-only machines with 0 GPUs/APUs; `cluster.toml` is an optional override).

```sh
accord setup
```

To skip prompts and overwrite an existing cluster configuration file:

```sh
accord setup --non-interactive --force
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-g, --group <GROUP>` | `default` | Group config name to create/overwrite (`<ACCORD_HOME>/groups/<group>.toml`; skipped when 0 GPUs/APUs are detected). |
| `--non-interactive` | `false` | Skip prompts and write detected defaults. |
| `--force` | `false` | Overwrite existing `local.toml` and `groups/<group>.toml`. |

### `accord plugin ls | add | rm`

Manage external `accord-engine-*` binaries inside `<ACCORD_HOME>/plugins/`.

```sh
accord plugin ls --json
accord plugin add ./accord-engine-llamacpp
accord plugin add ./accord-engine-strata
accord plugin add ./my-engine --name accord-engine-custom --force
accord plugin rm accord-engine-custom
```

| Subcommand | Aliases & flags | Description |
| :--- | :--- | :--- |
| `accord plugin ls` | `list`, `--json` | List trusted plugin directories, detected binaries, and `--accord-capabilities`. |
| `accord plugin add <PATH>` | `-n, --name <NAME>`, `-f, --force` | Copy a binary atomically into `<ACCORD_HOME>/plugins/` and probe capabilities. |
| `accord plugin rm <NAME>` | `remove` | Remove an installed plugin from `<ACCORD_HOME>/plugins/` only. |

---

## 2. Pairing & Worker Standby (`accord link`)

Pairing creates a 1:1 cryptographic trust relationship between a Host and an Island. Groups are managed separately on the Host with `accord group`, so you do not need `-g` when pairing.

### `accord link` (bare)

Start the worker standby daemon for all linked Hosts if already paired, or open the interactive menu if unpaired.

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-o, --open` | `false` | Shorthand for `accord link open`. |
| `-i, --into <TARGET>` | — | Shorthand for `accord link into <TARGET>` (accepts `IP` or `IP:PORT`, default port `30551`). |
| `-y, --yes` | `false` | Auto-accept matching Pair Code requests when used with `-o`. |
| `-b, --bind <ADDR>` | `0.0.0.0:30550` | Standby agent listen address. |
| `--stage-port <PORT>` | ephemeral | Fixed TCP port (`1..=65535`) for spawned stage workers (useful for USB `adb forward` or SSH port forwarding; also configurable via `[local].stage_port` in `local.toml`). |
| `--expert-port <PORT>` | ephemeral | Fixed TCP port (`1..=65535`) for spawned Expert Fabric workers (also configurable via `[local].expert_port` in `local.toml`). |
| `--cache-dir <DIR>` | `<ACCORD_HOME>/cache` | Local directory for cached stage slices. |
| `--engine <PATH>` | auto | Override local engine plugin binary with an existing file path (does not resolve bare plugin names). |
| `--non-interactive` | `false` | Fail instead of opening the menu when unpaired. |

### `accord link open`

Open a pairing receiver on the Host.

- Always prints a security reminder first and waits for Enter before listening unless `-y` is passed (never inspects your network).
- Pairing and ACRD traffic are plaintext (authenticated, not encrypted), so use a trusted LAN or encrypted tunnel; passing `--timeout 0` keeps the pairing session open indefinitely without expiration (until `Ctrl+C`).
- Generates one fresh 8-character Pair Code (`XXXX-XXXX`, 31-character alphabet excluding `0/O/1/I/L`) per `link open` session (hyphens, spaces, and letter case are ignored on input) and keeps that code valid for the whole session so you can pair multiple workers without re-copying. Each peer still receives a unique secret and replay nonces are rejected.
- If a previously paired machine reconnects (matching island ID or address), Accord prompts to re-link in place: it keeps the existing island ID and `#slot`, rotates its secret, and replaces `[islands.<id>]` in `cluster.toml` atomically without duplicates.

```sh
accord link open
accord link open -y -b 192.0.2.20:30551
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-y, --yes` | `false` | Auto-accept new pairing requests with a matching Pair Code (rejects in-place re-links of existing islands; omit `-y` for interactive confirmation). |
| `-b, --bind <ADDR>` | `0.0.0.0:30551` | Pairing listener bind address. |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml` (falls back to `groups/default.toml` if present; does not check `./cluster.toml`) | Explicit cluster `.toml` override. |
| `--timeout <SECS>` | `300` | Pairing window timeout (`0` disables timeout). |

### `accord link into <TARGET> [PAIRCODE]`

Alias: `accord link join`. Connect to an open Host, pair 1:1, save the Host credential keyed by `host_id`, and enter worker standby mode. If a local standby agent is already running on the same bind port, Accord stops it cleanly before starting the refreshed standby process.

```sh
accord link into 192.0.2.20:30551 K9W2-7R4M
accord link into 192.0.2.20:30551 K9W2-7R4M --island mini_pc
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--island <ID>` | auto | Custom island ID. |
| `-b, --bind <ADDR>` | `0.0.0.0:30550` | Local standby agent bind address. |
| `--stage-port <PORT>` | ephemeral | Fixed TCP port (`1..=65535`) for spawned stage workers (e.g. for USB `adb forward`; also configurable via `[local].stage_port` in `local.toml`). |
| `--expert-port <PORT>` | ephemeral | Fixed TCP port (`1..=65535`) for spawned Expert Fabric workers (also configurable via `[local].expert_port` in `local.toml`). |
| `--cache-dir <DIR>` | `<ACCORD_HOME>/cache` | Local slice cache directory. |
| `--engine <PATH>` | auto | Override local engine plugin binary with an existing file path (does not resolve bare plugin names). |
| `--retry-secs <SECS>` | `180` | Maximum seconds to retry waiting for Host. |

### `accord link out [HOST]`

Alias: `accord link leave`. **Worker self-leave only.**

Removes the local Host credential from `agent_state.json`, cleans `.part.*` temp files inside its cache directory (without touching `.gguf` files or symlinks), and stops the local standby agent if no linked Hosts remain. Never sends remote RPC and never modifies `host_keystore.json`. If you are on a Host removing a worker, use `accord link rm` instead.

```sh
accord link out
accord link out host_main
```

Warning: `--all` removes all linked Host credentials and deletes `agent_state.json`:

```sh
accord link out --all
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `[HOST]` | sole linked Host | Specific `host_id` to leave (required if linked to multiple Hosts without `--all`). |
| `--all` | `false` | Leave all linked Hosts and remove `agent_state.json`. |
| `--json` | `false` | Emit JSON output. |

### `accord link rm <ISLAND|#SLOT>`

Alias: `accord link remove`. **Host local roster removal only.**

Removes the target island from `host_keystore.json` and `cluster.toml`, and strips it from any `[groups.<name>]` island lists. Works identically whether the worker is online or offline because it never sends remote RPC. Never removes the host island itself (`[cluster].host`).

```sh
accord link rm mini_pc
accord link rm '#1'
```

Warning: `--all` removes every paired remote island from the Host roster and `[groups.*]`:

```sh
accord link rm --all
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `<ISLAND\|#SLOT>` | — | Island ID or `#slot` number to remove (required unless `--all` is set). |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml` (falls back to `groups/default.toml`, then `./cluster.toml`) | Explicit cluster `.toml` override. |
| `--all` | `false` | Remove all paired remote islands from the Host roster. |
| `--json` | `false` | Emit JSON output. |

### `accord link ls`

Alias: `accord link list`. Show paired Host islands (`#slot`, ID, hostname, address, group memberships) and local Worker linked Hosts (`host_id`, `island_id`, `cache_dir`).

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml` (falls back to `groups/default.toml`, then `./cluster.toml`) | Explicit cluster `.toml` override. |
| `--json` | `false` | Emit JSON output. |

---

## 3. Groups (`accord group`)

Groups define named island lineups inside `[groups.<name>]` of `cluster.toml`. You can switch between single-PC, 2-PC, or full-cluster lineups without re-pairing machines.

```sh
accord group
accord group ls --json
accord group set duo mini_pc
accord group set solo local
accord group set lab '#1' '#2'
accord group use duo
accord group use all
accord group rm lab
```

| Subcommand | Aliases & flags | Description |
| :--- | :--- | :--- |
| `accord group` / `accord group ls` | `list`, `-c`, `--json` | List configured groups and mark the active default (`all` when unset). |
| `accord group set <NAME> <ISLANDS...>` | `-c`, `--json` | Create or update `[groups.<NAME>]` using island IDs, `#slot` selectors, or `local` (Host-only). Rejects reserved name `all`. |
| `accord group use <NAME\|all>` | `-c`, `--json` | Set `[cluster].active_group` to `<NAME>`, or pass `all` to use all paired islands by default. |
| `accord group rm <NAME>` | `remove`, `-c`, `--json` | Delete `[groups.<NAME>]` and clear `active_group` if it pointed to `<NAME>`. |

---

## 4. Running, Pausing, and Stopping

### `accord up [MODEL]`

Alias: `accord start`. Launch the cluster coordinator, workers, OpenAI HTTP/SSE gateway, and built-in Chat UI.

Island selection precedence: `--local` > `-i / --only` > `-g / --group` > `[cluster].active_group` > all paired islands, then subtract `--exclude`. Unselected islands are never dialed.

Plugins declaring `virtual_slice: true` automatically load their assigned layer range directly from the source GGUF with zero disk duplication. Adjacent GPUs on the same host sharing an engine and backend are automatically coalesced into a single worker process when the plugin advertises that backend in `multi_device_backends`, and compute units in `cluster.toml` can override `engine` / `backend` individually. When `engine = "auto"` finds multiple compatible plugins installed for the selected model, Accord prioritizes `virtual_slice: true` plugins first, and fails closed only when more than one candidate remains after filtering, asking you to disambiguate with `--engine` or config (`[local].engine` / `[islands.<id>].engine`).

```sh
accord up
accord up qwen38 --local
accord up qwen38 -i '#1' --ctx 32768 --kv q8 --idle-unload 15m
accord up qwen38 -g duo --strict
accord up qwen38 --exclude backup_box
accord up qwen38 --stage-layers rtx_box.gpu1=0..40 --stage-layers edge_minipc.cpu=40..48
accord up qwen38 -- --custom-engine-flag 1
```

#### Model Flags
| Flag | Default | Description |
| :--- | :--- | :--- |
| `[MODEL]` / `-m, --model <MODEL>` | `default_model` | Registered alias or `.gguf` path. |
| `-d, --draft-model <PATH>` | auto | Companion draft model `.gguf` (DFlash2 or external MTP). |
| `--drafter <MODE>` | `auto` | Speculative drafter mode (`auto`, `dflash2`, `mtp`, or `none`). |
| `--no-draft` | `false` | Disable speculative drafting across all stages (alias for `--drafter none`). |

#### Island Selection & Cluster Flags
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--local` | `false` | Run on the Host machine only without contacting remote islands. |
| `-i, --only <ISLANDS>` | — | Run only on Host plus the listed islands (IDs or `#slot`, comma-separated or repeatable). |
| `--exclude <ISLANDS>` | — | Exclude specific remote islands from this run (comma-separated or repeatable). |
| `-g, --group <NAME>` | `[cluster].active_group` / `all` | Use a named group from `[groups.<NAME>]`, or `all` to override `active_group`. |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml` (falls back to `groups/default.toml`, then `./cluster.toml`) | Explicit cluster `.toml` / `.json` config. |
| `--stage-layers <SPEC>` | auto | Pin layers `<island>.<compute>=<start>..<end>` (repeatable). Unused remotes are skipped. |
| `--output-owner <MODE>` | `auto` | Output head and drafter owner for multi-stage runs (`auto`, `tail`, `head`; also configurable via `output_owner` in `[local.tune]`). `auto` picks `head` (same-process `HeadOutput`) when `N >= 2`, Stage 0 runs on Host with `head_output: true`, and the final stage is remote; otherwise `tail` (`TailOutput`). |
| `--strict` | `false` | Fail closed if any selected remote island is offline (default skips unpinned offline peers with a warning). |

#### Engine & Resource Box Flags
| Flag | Default | Description |
| :--- | :--- | :--- |
| `--ctx <TOKENS>` | `4096` | Context window length (unless set in `[gateway]`, `max_context_tokens = ctx`, `max_prompt_tokens = max(ctx - 256, ctx / 2, 1)` [`3840` at default `4096`], and `max_output_tokens = min(4096, ctx)`; other `[gateway]` keys: `max_body_bytes`, `max_queue`, `max_queue_bytes`, `sse_write_timeout_ms`). |
| `--kv <FORMAT>` | engine default | KV cache quantization (`f16`, `q8`, `q4`, `turbo4`, where `turbo4` is a 4-bit KV format modeled as 1/4 of `f16` and passed verbatim to the engine). (Inter-stage `wire_quant` in `cluster.toml` accepts `q8_0`, `bf16`, `f16`, and `f32`; default `q8_0`.) |
| `--vram-reserve <MIB>` | config / engine | Minimum free VRAM headroom reserved for desktop apps on Host (applied to both planner and runtime). |
| `--ram-keep <MIB>` | config / engine | Minimum free host RAM headroom reserved for OS and apps on Host (applied to both planner and runtime). |
| `--ram-budget <BYTES>` | config / engine | Host RAM cap for local stages, e.g. `24GiB` or `0` to forbid RAM caching (applied to both planner and runtime). |
| `--cpu-cores <SPEC>` | config / engine | CPU core budget or affinity (e.g. `8`, `0-17`, `0,2,4,6`). |
| `--max-chunk <ROWS>` | engine default | Prefill chunk ceiling override. |
| `--engine <NAME\|PATH>` | `[local].engine` | Local Host engine plugin override. |
| `--backend <BACKEND>` | `[local].backend` | Local Host backend (e.g., `auto`, `cuda`, `metal`, `vulkan`, `hip`, `opencl`, `hexagon`, `cpu`). |
| `-- <ENGINE_ARGS...>` | — | Forward raw flags verbatim to the local Host engine wrapper. |
| `--trace` | `false` | Print per-window and per-stage millisecond traces. |
| `--trace-stage-log <PATH>` | — | Path for engine-internal stage logs (compatibility no-op in `v0.6.0` `accord-engine-llamacpp` and `accord-engine-strata`). |

#### Gateway Flags
| Flag | Default | Description |
| :--- | :--- | :--- |
| `-b, --bind <ADDR>` | `127.0.0.1:8080` | Gateway HTTP bind address. Non-loopback requires `--api-key-from` or the `ACCORD_API_KEY` environment variable. |
| `--api-key-from <SOURCE>` | — | Bearer auth source (`file:<path>`, `env:<VAR>`, `stdin`; falls back to `ACCORD_API_KEY` when omitted). |
| `--idle-unload <DURATION>` | off | Auto-pause and release all workers after inactivity (e.g. `10m`, `300s`, `1h30m`; `0` or `off` disables auto-unload). |
| `--dry-run` | `false` | Validate config, auth, and hardware probe without starting HTTP serving. Emits JSON including host `budget_breakdown` (honoring `--vram-reserve`, `--ram-keep`, `--ram-budget`, and `[local.tune]`). |

#### Gateway Endpoints
- `GET /`: Built-in Chat UI.
- `GET /health`: Gateway health and wait-queue status.
- `GET /v1/models`: Active model list.
- `POST /v1/chat/completions`: OpenAI-compatible Chat Completions API (buffered and SSE streaming).
- `POST /v1/responses`: OpenAI-compatible Responses API (buffered and SSE streaming; `previous_response_id` is not supported and returns HTTP `400`).

OpenAI compatibility details:
- Accepts array-form `messages[].content`, `null` content, the `developer` role, historical `reasoning_content` or `reasoning` fields, unknown OpenAI fields, `stop` sequences, and `min_p`, `top_k`, and `repeat_penalty`.
- Supports `tools` and emits structured `tool_calls` (or `function_call` items on `/v1/responses`), and separates `<think>...</think>` output into `reasoning_content`.
- Supports `stream_options.include_usage` (separate final usage chunk before `[DONE]`), SSE keep-alive comments (`: keep-alive`), `Transfer-Encoding: chunked` request bodies, and CORS `OPTIONS` preflight responses.

### `accord pause` / `accord resume`

Unload workers without stopping the gateway, then respawn workers on demand.

```sh
accord pause
accord resume
accord pause --json
```

- While paused, `/v1/chat/completions` and `/v1/responses` return HTTP `503` with a hint to run `accord resume`.
- Local worker processes exit completely (freeing the VRAM held by those worker processes) and remote workers receive `StopWorker`.

### `accord down`

Alias: `accord stop`. Gracefully stop local `accord up` and send `StopWorker` to paired remote islands. Never deletes cached slices — use `accord cache prune` for cache cleanup.

```sh
accord down
accord down --all
accord down --local --json
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-g, --group <GROUP>` | running group / active stages (paired islands if stopped) | Target group for remote worker cleanup. |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml` (falls back to `groups/default.toml`, then `./cluster.toml`) | Explicit cluster `.toml` override. |
| `--all` (`--agents`) | `false` | Also stop local and remote `accord link` standby agents (`ShutdownAgent`). |
| `--local` | `false` | Stop local processes only without contacting remote islands. |
| `--timeout-ms <MS>` | `3000` | Per-peer RPC timeout. |
| `--json` | `false` | Emit JSON output. |

---

## 5. Monitoring & Diagnostics

### `accord status`

Inspect local hardware, paired peers, configured groups, unit budgets, protocol/plugin versions, and local service state. Short flags compose freely (`-uvs`, `-aw`, `-uvsa`).

- When `accord up` is running or paused, standard `accord status` prints a compact 1-line `Active:` summary near the top and reminds you to run `accord ps` for the full stage split.
- When `[groups]` are defined in `cluster.toml`, `accord status` prints the configured groups and current `Active group`.
- If a paired remote peer rejects probe authentication (for example after the worker ran `accord link out`), `accord status` prints an actionable hint on that peer row: `auth failed (worker may have left — run 'accord link rm <id>' or re-link)`.

```sh
accord status
accord status -uvs
accord status -t
accord status -t --json
accord status -aw --interval-ms 2000
accord status -a --json
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml` (falls back to `groups/default.toml`, then `./cluster.toml`) | Explicit cluster config override. |
| `-g, --group <GROUP>` | — | Target cluster group override. |
| `--local` | `false` | Show local machine only (skip remote TCP checks). |
| `-u, --units` | `false` | Expand per-island VRAM / RAM / cache unit budgets and live free memory. |
| `-v, --versions` | `false` | Probe paired online peers and verify ACRD protocol, CLI, and plugin compatibility (`[INCOMPATIBLE]` vs `[WARN]`). |
| `-s, --service` | `false` | Show full local `up` and `link` service state, stage layer splits, idle TTL, and keystore count. |
| `-t, --telemetry` | `false` | Fetch on-demand local and remote island telemetry (CPU/GPU clocks, thermal state, battery, memory, swap, worker RSS) in parallel. |
| `-a, --all` | `false` | Implies `-u`, `-v`, and `-s`. |
| `-w, --watch` | `false` | Refresh continuously until `Ctrl+C` (`--json` emits one JSON object per line). |
| `--interval-ms <MS>` | `2000` | Refresh interval for `--watch`. |
| `--timeout-ms <MS>` | `2000` | Peer TCP/RPC timeout. |
| `--json` | `false` | Emit structured JSON on stdout. |

### `accord ps`

Instant zero-network summary of the running `accord up` model, per-island stage split, VRAM/RAM usage, remaining `--idle-unload` TTL, and local standby agent.

```sh
accord ps
accord ps --json
```

### `accord logs`

Pull bounded agent and worker logs from one paired island (by island ID or `#slot`) or from all paired remote islands in parallel via authenticated `agent-rpc`.

```sh
accord logs mini_pc
accord logs '#1' --role stage --tail 200
accord logs --all --role expert --out ./run_logs
accord logs mini_pc --follow
accord logs --all --json --out ./run_logs
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `<ISLAND>` | — | Paired island ID or `#slot` to query (required unless `--all` is set; cannot be combined with `--all`). |
| `--all` | `false` | Collect logs from all paired remote islands in parallel, sorted by `(#slot, island_id)`. |
| `--role <ROLE>` | `all` | Filter log stream by role (`all`, `agent`, `stage`, `expert`). |
| `--tail <N>` | `100` | Maximum trailing lines per island (capped at `500`). |
| `-f, --follow` | `false` | Poll for new log lines every `500 ms` until `Ctrl+C` (warns if lines were truncated). |
| `-o, --out <DIR>` | — | Create `<DIR>` if needed and save each island to `<DIR>/<island>.log` (`<DIR>/<island>.json` with `--json`, or NDJSON `<DIR>/<island>.jsonl` with `--follow --json`). |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml` (falls back to `groups/default.toml`, then `./cluster.toml`) | Explicit cluster config override for address resolution. |
| `--timeout-ms <MS>` | `2000` | Per-peer RPC timeout in milliseconds. |
| `--json` | `false` | Emit structured JSON on stdout (or NDJSON updates with `--follow`). |

### `accord doctor`

Check `local.toml`, cluster config, installed plugins, model paths, Windows performance settings, and cache-directory safety.

```sh
accord doctor
accord doctor --json
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml` (falls back to `groups/default.toml`, then `./cluster.toml`) | Explicit cluster config override. |
| `-g, --group <GROUP>` | — | Target cluster group override. |
| `--json` | `false` | Emit structured JSON diagnostics. |

---

## 6. Models & Cache

### `accord model`

Register, manage, inspect, plan, and slice GGUF models.

```sh
accord model add qwen38 /models/Qwen3.8-00001-of-00004.gguf --draft /models/DFlash2.gguf --default
accord model ls --json
accord model default qwen38
accord model inspect /models/model.gguf --sha256
accord model plan -m /models/model.gguf
accord model slice -m /models/model.gguf --first-layer 40 --end-layer 48 --role tail -o tail.gguf
```

Remove a registered alias from `local.toml` (GGUF files on disk are kept):

```sh
accord model rm qwen38
```

| Subcommand | Aliases & key flags | Description |
| :--- | :--- | :--- |
| `accord model ls` | `list`, `-c`, `-g`, `--json` | List `[models.<alias>]` entries with architecture, layer count, and compatible plugins. |
| `accord model add <ALIAS> <PATH>` | `-d, --draft`, `--mmproj`, `--default`, `-f, --force`, `--json` | Validate complete GGUF and register alias in `<ACCORD_HOME>/local.toml`. |
| `accord model rm <ALIAS>` | `remove`, `--json` | Remove alias from `local.toml` (never deletes GGUF weight files on disk). |
| `accord model default <ALIAS>` | `--json` | Set `default_model` in `local.toml`. |
| `accord model inspect <PATH>` | `--sha256`, `--expect-sha256 <HEX>`, `--json` | Inspect GGUF architecture, layers, sizes, and optional SHA-256 verification. |
| `accord model plan -m <PATH>` | `-c`, `-g`, `--kv-per-layer`, `--scratch-bytes`, `--json` | Estimate offline contiguous layer splits across islands. |
| `accord model slice -m <PATH>` | `--first-layer`, `--end-layer`, `--role <head\|stage\|tail\|tail-output>`, `-o <OUT>`, `--overwrite` | Slice a contiguous layer range into a standalone GGUF v3 file (`tail` and `tail-output` are identical aliases). |

- Note: `accord model add`, `rm`, and `default` update `local.toml` and emit a `stderr` warning if `cluster.toml` shadows the same alias or `default_model`.

### `accord cache ls | prune`

Inspect or clean cached stage slices strictly inside `<ACCORD_HOME>/cache/`. Never follows symlinks, never recurses, and refuses to delete files overlapping registered model directories.

```sh
accord cache ls
accord cache prune --older-than 24h --dry-run
accord cache prune --older-than 24h
```

Warning: `--all` deletes every cached `.gguf` slice, `.sha256` sidecar, and temp file inside `<ACCORD_HOME>/cache/`:

```sh
accord cache prune --all --json
```

| Subcommand | Aliases & key flags | Description |
| :--- | :--- | :--- |
| `accord cache ls` | `list`, `--json` | List cached `.gguf` slices, `.sha256` sidecars, and temp leftovers with sizes and ages. |
| `accord cache prune` | `--older-than <DUR>` (default `7d`), `--all`, `--dry-run`, `--json` | Delete temp leftovers and expired (or all) cached slices inside `<ACCORD_HOME>/cache/`. |

---

## 7. Common Recipes

**Single PC quick start:**
```sh
accord setup --non-interactive
accord plugin add ./accord-engine-llamacpp
accord model add qwen38 /models/Qwen3.8.gguf --default
accord up --local --ctx 32768 --kv q8 --idle-unload 15m
```

**Two-PC LAN setup and reusable groups:**

Prerequisite: install an `accord-engine-*` plugin on both machines (`accord plugin add ...`), and register `qwen38` on the Host (`accord model add qwen38 ...`) or pass a `.gguf` path directly to `accord up`. Run steps 3–4 in a separate terminal on the Host PC while `accord link open` is active (or after exiting it).

```sh
# 1. Host PC: open pairing (press Enter at the security notice)
accord link open

# 2. Worker PC: paste the 1-line command shown by Host
accord link into 192.0.2.20:30551 K9W2-7R4M

# 3. Host PC: define optional groups and verify peers
accord group set duo '#1'
accord group use duo
accord status -uvs

# 4. Launch (or override for one run with --local / -i / --exclude)
accord up qwen38 --ctx 65536 --kv q8
```

Note: A CPU-only worker (0 GPUs) is written with `sys_ram = { use = false, budget = "0B", by = "none" }` right after pairing; enable `use = true`, set `budget`, and set `by = "cpu"` (plus `role = "expert"` for EP) in `groups/default.toml` or `cluster.toml` before running `accord up`.

**Check live placement, pause, stop, and clean old cache:**
```sh
accord ps
accord pause
accord resume
accord down
accord cache prune --older-than 7d
```
