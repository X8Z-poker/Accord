# Accord Engine Plugin Developer Guide (`ACRD v1`, `0.6` Profile)

[日本語ガイド (PLUGIN_DEV_GUIDE.ja.md)](PLUGIN_DEV_GUIDE.ja.md) · [Canonical ACRD Wire Spec (ACRD_WIRE_SPEC.md)](ACRD_WIRE_SPEC.md) · [ACRD 0.6 Profile RFC](rfcs/ACRD_0_6_0_SPEC.md)

Accord separates cluster orchestration (the MIT core) from inference execution (external stage plugins running in separate processes, except on iOS where engines link statically in-process). You can wrap any inference engine in C++, Rust, Python, or another language under its own license without modifying Accord core.

- **C and C++ engines**: `crates/accord-wire-c` provides a ready-to-link 9-symbol library (`accord_wire.h`, C-ABI v4) that handles HMAC authentication, framing, bounds checks, and `Q8_0`/`BF16`/`F16`/`F32` conversion. Register your stage callbacks and call `acrd_serve_stage_tcp` (or `acrd_serve_expert_tcp` for Expert Fabric workers) to run an `ACRD v1 (0.6 profile)` worker (see §5).
- **Middle and non-output Tail workers**: Implementing stage forward and state ops (`PrefillChunk`, `ForwardWindow`, `FinalizeTurn`, `SaveState`, `RestoreState`, `ResetSession`, `Shutdown`) for layers `[first_layer..end_layer)` is enough to interoperate with another engine in the same pipeline (a `TailOutput`-owning Tail also requires `StageOutputStep`, and a stage declaring tokenizer capability also requires `LeaderChatPrepare`).
- **TailOutput (recommended in `ACRD v1`, `0.6` profile)**: The final stage owns the tokenizer, LM output head, and optional drafter. Implementing `StageOutputStep` (`op = 23`) keeps sampling and speculative drafting inside the final stage (plus `LeaderChatPrepare` (`op = 16`) when declaring tokenizer capability).

---

## 1. Binary Naming and Automatic Selection

### 1.1 Naming and Trusted Directories
1. Name your binary `accord-engine-<name>` (or `accord-engine-<name>.exe` on Windows). Allowed characters are ASCII alphanumerics plus `_`, `.`, and `-`, up to 64 characters for the full filename (including the `accord-engine-` prefix and `.exe` on Windows), with no path separators.
2. Place the binary in one of the trusted directories:
   - Next to the `accord` executable, or
   - Inside `<ACCORD_HOME>/plugins/` (defaults to `%LOCALAPPDATA%\Accord\plugins` on Windows and `$XDG_DATA_HOME/accord/plugins` or `~/.local/share/accord/plugins` on Linux/macOS).
3. `accord status`, `accord doctor`, and automatic selection only scan `accord-engine-*` binaries in those trusted directories (except for the compatibility fallback when no capability-declared plugin exists). Config files and remote RPC cannot invoke arbitrary `PATH` executables.

### 1.2 Selection Precedence
Accord resolves a stage engine in this order:

1. Explicit CLI flag (`accord up --engine <name|path>`)
2. Per-island cluster config (`[islands.<id>] engine = "accord-engine-<name>"`)
3. Per-machine config (`local.toml` `[local] engine = "accord-engine-<name>"`)
4. Automatic selection (`engine = "auto"` or omitted)

Under automatic selection, Accord queries `--accord-capabilities` on every `accord-engine-*` binary in the trusted directories and filters to plugins advertising a non-empty `architectures` list that matches the model architecture and requested backend. If any matching plugin declares `virtual_slice: true`, Accord narrows the candidates to that tier. Accord selects a plugin automatically **only when exactly one candidate remains**; if multiple compatible plugins remain in the same tier, Accord fails closed (`Ambiguous`) rather than breaking ties alphabetically, listing the matching plugins and instructing the operator to pass `--engine <name>` or set `engine = "<name>"` in `[local]` or `[islands.<id>]`. If an explicitly selected engine does not support the model architecture, Accord fails before launch and suggests any compatible installed plugin.

---

## 2. CLI Contract (`--accord-capabilities`, `--accord-probe`, `accord-worker`)

### 2.1 Capability Declaration (`--accord-capabilities`, Recommended)
Accord runs `<plugin> --accord-capabilities` with a 2-second timeout and reads one JSON object from `stdout`. Do not initialize GPUs on this path.

```json
{
  "plugin": "accord-engine-example",
  "protocol": "acrd-0.6",
  "backends": ["cuda", "cpu"],
  "multi_device_backends": ["cuda"],
  "roles": ["head", "stage", "tail", "expert"],
  "architectures": ["qwen4exp", "qwen35moe"],
  "drafters": ["none", "dflash2", "mtp"],
  "modalities": ["text"],
  "virtual_slice": true,
  "head_output": false,
  "max_verify_rows": 16
}
```

- Setting `virtual_slice: true` tells Accord to skip writing sliced GGUF copies on the host island and instead pass the original GGUF path (`--model <path.gguf>`) together with shard 0's 64-character lowercase hex SHA-256 in `--slice-sha256`.
- Setting `head_output: true` (optional, default `false`) declares that the plugin supports same-process `HeadOutput` (`--head-output` on Stage 0, returning final-stage hidden states to Stage 0 to run `StageOutputStep`).
- Advertising `"expert"` in `roles` tells Accord that the same plugin binary also supports standalone Expert Fabric worker mode (`--accord-expert-worker`, serving `ACRD op = 24..=27` via `acrd_serve_expert_tcp`, spawned by `AgentRpc` `start_expert_worker`).
- Listing a backend in `multi_device_backends` (optional, e.g. `["cuda"]`) tells Accord that this plugin can coalesce multiple same-host GPUs into a single worker process via `--devices`, `--device-vram-budgets`, and `--device-splits`.
- Auto-discovered companion draft models whose drafter kind is absent from `drafters` are skipped automatically (explicit `--draft-model` fails clearly).
- Declaring `max_verify_rows` (optional) lets Accord clamp `--max-window` to your backend ceiling instead of failing at load time.

### 2.2 Hardware Probe (`--accord-probe`, Optional)
Implement `<plugin> --accord-probe` (5-second timeout, 1 MiB `stdout` limit) to report GPU VRAM and bandwidth telemetry to the planner using `schema_version: 1` JSON (see `crates/accord-probe/src/types/mod.rs`). Return `devices: []` with exit code 0 on CPU-only machines.

### 2.3 Worker Invocation (3-Group Structure)
Accord launches stage workers with three distinct argument groups:

```text
<plugin> accord-worker \
  [Group A: ACRD boundary and auth flags] \
  [Group B: Outer ResourceBox flags (omitted when unset)] \
  -- \
  [Group C: Raw engine-specific args (engine_args)]
```

#### Group A: ACRD Boundary and Shared Settings
```text
--listen tcp://127.0.0.1:<port>   (alias: --bind)
--worker-id <island>.stage_<id>   (--island as fallback when unset)
--edge-kind <host-to-worker|stage-to-stage-tcp|stage-to-stage-shm> (optional / standalone)
--allowed-initiator-id <id>       (optional / standalone)
--allowed-initiator-roles <csv>   (optional / standalone)
--model <path.gguf>               (alias: --slice)
--stage-id <u16>
--role <head|stage|tail>
--first-layer <u32>
--end-layer <u32>
--manifest-id <64-hex>
--slice-sha256 <64-hex>           (shard 0's 64-hex SHA-256 even when virtual_slice: true)
--plan-epoch <u64>
--backend <auto|cuda|metal|vulkan|hip|opencl|hexagon|cpu>
--device <usize>
--devices <csv>                   (optional: 2+ coalesced same-host device indices)
--device-vram-budgets <csv>       (optional: per-device VRAM caps in bytes, aligned 1:1 with --devices)
--device-splits <csv>             (optional: internal layer split boundaries, len = devices.len() - 1)
--wire-quant <q8_0|bf16|f16|f32>
--ctx <usize>
--head-output                     (optional: same-process HeadOutput on Stage 0; requires --role head and --first-layer 0)
--kv <format>                     (optional)
--tap-layers <csv>                (optional)
--drafter <none|dflash2|mtp>      (optional)
--draft-model <path>              (optional)
--draft-sha256 <64-hex>           (optional)
--trace-stage / --trace-stage-log <path> (optional)
--io-timeout-secs <u64>
```

Edge secrets are never placed on `argv`. Accord writes the secret to a `0600` temporary file and passes its path in `ACCORD_EDGE_SECRET_FILE`, with `ACCORD_CLUSTER_SECRET` supported as a fallback environment variable (matching `accord-wire-c`).

#### Group B: Outer `ResourceBox` (All Optional)
Accord derives these outer resource limits from `[islands.<id>.units]` and common CLI flags. Omitted fields are not passed on `argv`; leave your engine's native `auto` behavior intact when a field is omitted.

| Flag | Meaning | Expected wrapper behavior |
|---|---|---|
| `--vram-reserve-mib <u64>` | Minimum VRAM headroom kept for OS and desktop apps (MiB) | Map to VRAM margin / reserve |
| `--vram-budget-bytes <u64>` | Maximum VRAM bytes allowed for this stage | Convert from total GPU VRAM (`ceil((total - budget) / 1MiB)`) and apply the stricter bound with `vram_reserve_mib` |
| `--ram-budget-bytes <u64>` | Maximum host RAM bytes allowed for this stage | Treat explicit `0` as pure VRAM (zero RAM expert cache), distinct from unset |
| `--ram-keep-mib <u64>` | Minimum free host RAM headroom kept for OS and apps (MiB) | Subtract from live available RAM (`GlobalMemoryStatusEx` on Windows, `/proc/meminfo` `MemAvailable` on Linux) |
| `--spill-budget-bytes <u64>` | Maximum storage spill bytes | Treat `0` as forbidding SSD spill |
| `--cpu-cores <spec>` | Core count or affinity spec (e.g. `8`, `0-17`, `0,2,4,6`) | Translate to thread count or core affinity |
| `--max-chunk <u32>` | Maximum prefill rows per frame | Keep engine default chunk size when omitted |
| `--max-window <u32>` | Maximum speculative verify rows per frame | Passed when drafting is active or explicitly configured |

#### Group C: Raw Engine Args (`-- <engine_args...>`)
Accord concatenates `engine_args` from config and CLI without interpreting them and forwards them verbatim after `--`. All engine-specific tuning knobs live here.

---

## 3. Three-Step Wrapper Resolution Contract

To resolve conflicts between Accord settings and raw `engine_args` cleanly, every wrapper implements three steps at startup:

1. **Step 1 (Reject forbidden boundary flags)**
   Reject any flag after `--` that controls ACRD routing, layer geometry, multi-device coalescing, or authentication (including `--flag=value` forms):
   `--listen`, `--bind`, `--worker-id`, `--island`, `--edge-kind`, `--allowed-initiator-id`, `--allowed-initiator-roles`, `--stage-id`, `--role`, `--head-output`, `--first-layer`, `--end-layer`, `--model`, `--slice`, `--manifest-id`, `--slice-sha256`, `--virtual-slice`, `--plan-epoch`, `--wire-quant`, `--tap-layers`, `--draft-sha256`, `--devices`, `--device-vram-budgets`, `--device-splits`.
2. **Step 2 (Translate `ResourceBox` into engine options)**
   Apply Group A and Group B to your engine's option struct while tracking which fields were set by Accord.
3. **Step 3 (Apply raw `engine_args` last-wins with override logs)**
   Parse Group C in order using your engine's own flags. Later occurrences win over earlier ones instead of failing on duplicate flags.
   - Reject unknown flags after `--` to catch typos immediately.
   - Whenever a raw arg changes a value that came from Accord in Step 2, print one line to `stderr`:
     ```text
     [accord-wrapper:<name>] override: <field> (accord=<old> -> engine_args=<new>)
     ```
     Append `; Gateway --ctx may differ` when `--ctx` is overridden.
   - Print and flush one startup summary line to `stderr`:
     ```text
     [accord-wrapper:<name>] box=(...) overrides=N -> effective=(...)
     ```

Accord captures child `stderr`. On premature exit, Accord prints the last 20 lines under `worker stderr:`. On successful launch, Accord echoes `[accord-wrapper:...]` lines to the user.

---

## 4. Consistency Details and Common Pitfalls

- **Stop early-exit scans at `--`**: Stop scanning for `--accord-capabilities`, `--accord-probe`, and `--help` when encountering `--`, so `-- --help` does not exit with code 0.
- **Validate `--kv` strictly**: Do not silently fall back to `fp16` or `int8` when an unsupported `--kv` format is requested. Return a clear error listing supported formats.
- **Synthesize RAM budget and keep headroom once**: Keep explicit RAM cap and `ram_keep_mib` separate during parsing, then combine them once after Group C so loosening `--ram-keep-mib` in raw `engine_args` works as expected.
- **Bind `--slice-sha256` accurately under `virtual_slice: true`**: Accord always passes a 64-character lowercase hex SHA-256 to `--slice-sha256` — for `virtual_slice: true` on the host island, this is shard 0's SHA-256 (not the literal string `"virtual"`). Hex-decode that 64-character string into 32 raw bytes (do not pass 64 ASCII bytes) and return them verbatim in `ReadyAck::slice_sha256` (standalone manual runs may additionally accept `--virtual-slice` if you want a convenience flag).
- **Align default `<think>` handling**: In `LeaderChatPrepare` (`op = 16`) JSON, `enable_thinking` is an optional boolean field (omitted or `null` when unset). For `<|im_start|>` templates whose vocabulary contains `<think>` and `</think>`, append `<think>\n\n</think>\n\n` when unset or `false` and `<think>\n` when `true` (when mapped to a tristate integer in C/C++ — `-1` unset, `0` off, `1` on — treat `<= 0` as disabled and `== 1` as on). This keeps `<think>` tags out of default replies across engines.
- **Windows debug stack size**: Windows defaults to a 1 MiB main-thread stack. Large CLI parsers in unoptimized debug builds can overflow it; running CLI parsing on an 8 MiB stack avoids this cleanly.

---

## 5. Unified 9-Symbol C-ABI v4 Library (`accord-wire-c`)

Non-Rust plugins (C, C++, Python `ctypes`, Zig, Swift) can include the single header `crates/accord-wire-c/include/accord_wire.h` and link the `accord-wire-c` library (`crates/accord-wire-c`, `crate-type = ["rlib", "staticlib", "cdylib"]`) instead of reimplementing wire authentication, bounds checks, 64-byte alignment, and `Q8_0`/`BF16`/`F16`/`F32` codecs.

### 5.1 ABI Versioning and Struct Stamping (`ACRD_CABI_VERSION = 4`)
- **Version constant and runtime check**: `ACRD_CABI_VERSION` is `4u`. Call `acrd_cabi_version()` to verify the linked library matches your compiled header.
- **Exact 9 exported symbols**:
  1. `acrd_cabi_version`
  2. `acrd_serve_stage_tcp(srv_cfg, stage_cfg, cbs, stop_flag)`
  3. `acrd_serve_expert_tcp(srv_cfg, cbs, stop_flag)`
  4. `acrd_expert_client_connect(cfg, out_hello, err_buf, err_cap)`
  5. `acrd_expert_client_destroy(client)`
  6. `acrd_expert_client_assign(client, req, out_rsp, err_buf, err_cap)`
  7. `acrd_expert_client_load(client, req, out_rsp, err_buf, err_cap)`
  8. `acrd_expert_client_eval_begin(client, req, err_buf, err_cap)`
  9. `acrd_expert_client_eval_finish(client, out_f32, expected_active_tokens, out_compute_us, out_wall_us, err_buf, err_cap)`
- **Mandatory extensible struct headers**: Every config, callback, request, and response struct begins with `uint32_t abi_version` and `uint32_t struct_size`. Zero-initialize structs and stamp them with the inline `*_stamp_abi` helpers before calling `acrd_serve_stage_tcp`:
  ```c
  acrd_server_config_t srv_cfg = {0};
  acrd_server_config_stamp_abi(&srv_cfg);

  acrd_stage_config_t stage_cfg = {0};
  acrd_stage_config_stamp_abi(&stage_cfg);

  acrd_stage_callbacks_t cb = {0};
  acrd_stage_callbacks_stamp_abi(&cb);
  ```
- **Return codes and cooperative stop**: `acrd_serve_stage_tcp` and `acrd_serve_expert_tcp` accept an optional `const volatile uint8_t* stop_flag` (`NULL` = blocking; `accord-wire-c` reads it with `AtomicU8` `Acquire` loads, so update it atomically from other threads). Both return `0` on clean `Shutdown (op = 13)` or cooperative stop, `-1` on ABI/size mismatch, startup failure, or fatal I/O error, and `-2` if an internal Rust panic is caught at the FFI boundary. `acrd_expert_client_*` functions also return `ACRD_ERR_TRANSPORT (-3)` on transport-level disconnects, timeouts, or unexpected EOF (poisoning the client for reconnect, distinct from `-1` general/protocol errors).
- **Unified secret loading**: In `acrd_server_config_t` and `acrd_expert_client_config_t`, either pass raw bytes `(secret, secret_len)` (`32..=128` bytes), or leave `secret = NULL` (`secret_len = 0`) so `accord-wire-c` loads a strict 64-char hex secret from `secret_file_path` (Unix `0600` checked), else `ACCORD_EDGE_SECRET_FILE`, else `ACCORD_CLUSTER_SECRET`.

### 5.2 Stage Callbacks (`acrd_stage_callbacks_t`, up to 9 hooks)
Only `on_forward` is always required; the other 8 callbacks are optional or role-gated. `acrd_serve_stage_tcp` defers `NULL` callback checks for `on_forward`, `on_stage_output_step`, and `on_chat_prepare_json` from startup to frame-receive time (returning a `ProtocolViolation` response), and automatically sets `ACRD_CAP_STAGE_OUTPUT_STEP | ACRD_CAP_OUTPUT_HEAD` when `StageRole::Head` registers `on_stage_output_step != NULL`:

| Callback | Requirement | Purpose and Buffer Notes |
|---|---|---|
| `on_forward` | **Required** | Executes `PrefillChunk` and `ForwardWindow`. Receives `out_hidden_cap` (capacity of `out_hidden_f32` in `float` elements, `>= out_rows_init * row_width`, where `out_rows_init` is `1` when `OP_FLAG_TAIL_REDUCE` is set and `n_tokens` otherwise; passes `out_hidden_f32 = NULL` and `out_hidden_cap = 0` when `OP_FLAG_NO_HIDDEN_OUT` is set). |
| `on_listening` | Optional | Fallback when `srv_cfg.on_listening` is `NULL`; called once right after TCP bind succeeds with `bound_port`. |
| `on_stage_output_step` | Required if `ACRD_CAP_STAGE_OUTPUT_STEP` is set (checked on frame receipt) | Executes `StageOutputStep (op = 23)` for `TailOutput` / `HeadOutput` / single-stage 1-shot completion (`StageRole::Head` auto-enables `ACRD_CAP_STAGE_OUTPUT_STEP \| ACRD_CAP_OUTPUT_HEAD` when non-`NULL`). |
| `on_finalize_turn` | Optional (`flushed = 0` if `NULL`) | Executes `FinalizeTurn (op = 7)`. Passes `out_hidden_f32 = NULL` and `out_hidden_cap = 0` when `flush_pending_token == NO_PENDING_TOKEN` (no flush); when flushing a pending token, `out_hidden_cap >= row_width` (in `float` elements). |
| `on_reset` | Optional | Executes `ResetSession (op = 12)` (`slot_id == ACRD_RESET_ALL_SLOTS` / `0xFFFF` resets all slots). |
| `on_save_state` | Optional (`saved = 0` if `NULL`) | Executes `SaveState (op = 8)`. |
| `on_restore_state` | Optional (`restored = 0` if `NULL`) | Executes `RestoreState (op = 9)`. |
| `on_chat_prepare_json` | Required if `ACRD_CAP_TOKENIZER` is set (checked on frame receipt) | Executes `LeaderChatPrepare (op = 16)` UTF-8 JSON passthrough; writes output length to `out_rsp_len`. |
| `on_collect_taps` | Optional | Called after `on_forward` when `n_owned_taps > 0` to emit engine-owned `acrd_tap_out_t` blocks. |

### 5.3 Post-Return Lifetime Contract for `acrd_output_step_result_t` and `on_collect_taps`
In `on_stage_output_step`, all engine-owned output pointers inside `acrd_output_step_result_t` — specifically `emitted`, every `emitted[i].piece_utf8`, and `next_window_tokens` — **must remain valid after `on_stage_output_step` returns** until the next callback invocation on the same `user_ctx` (or until `acrd_serve_stage_tcp` exits). Likewise, in `on_collect_taps`, `*out_taps` and every `acrd_tap_out_t::data_f32` buffer must remain valid until the next callback on `user_ctx` (or `acrd_serve_stage_tcp` exit). Store these backing arrays in your engine context (never point to callback stack locals). `accord-wire-c` copies all bytes immediately upon callback return.

### 5.4 Expert Fabric Server Callbacks (`acrd_expert_server_callbacks_t`, 4 hooks)
Plugins advertising `"expert"` in `--accord-capabilities` run `acrd_serve_expert_tcp(srv_cfg, cbs, stop_flag)` with all 4 callbacks registered in `acrd_expert_server_callbacks_t` (stamped via `acrd_expert_server_callbacks_stamp_abi`):

| Callback | Requirement | Purpose |
|---|---|---|
| `on_hello` | **Required** | Fills `acrd_expert_hello_t` (`capabilities` must set `ACRD_CAP_EXPERT_FABRIC`; optionally `ACRD_CAP_EXPERT_SWIGLU_CLAMP` for binary16 SwiGLU clamp support in `ExpertLayerSpec::flags[31:16]`, plus supported GGML `format_ids` and `max_ram_bytes`). |
| `on_assign` | **Required** | Validates `layer_specs` (`act_type` and optional SwiGLU clamp limit) and allocates/reuses expert slots (`ACRD_ASSIGN_FLAG_KEEP_EXISTING` returns `out_reused_count` and `out_missing_bitmap`). |
| `on_load` | **Required** | Loads raw `gate` / `up` / `down` (and optional `extra`) quantized tensors for missing experts. |
| `on_eval` | **Required** | Computes the unified weighted-reduce MoE sum for `(pairs, weights_f32, x_f32)` into pre-zeroed `out_f32` (`[n_active_tokens * n_embd]`) and optionally reports `out_compute_us`. |

---

## 6. Minimal `ACRD v1` (`0.6` Profile) Wire Lifecycle

See [ACRD_WIRE_SPEC.md](ACRD_WIRE_SPEC.md) and [ACRD_0_6_0_SPEC.md](rfcs/ACRD_0_6_0_SPEC.md) for byte layouts and golden vectors.

1. **Auth and readiness**: Every frame has a 24-byte header, payload, and 32-byte HMAC-SHA256 trailer. Complete `AuthInit` (`op = 2`) -> `AuthReply` (`op = 3`) to derive directional MAC keys, then echo `Ping` (`op = 1`) to signal ready.
2. **Stage initialization**: Receive `HelloReady` (`op = 4`, empty 0-byte request payload) and reply with `ReadyAck` carrying `manifest_id`, `slice_sha256`, and your `capabilities` bitmask (`CAP_VIRTUAL_SLICE`, `CAP_NO_HIDDEN_OUT`, `CAP_OUTPUT_HEAD`, `CAP_STAGE_OUTPUT_STEP`, `CAP_TOKENIZER`, `CAP_NATIVE_DRAFT`, etc.), which the Host verifies against the expected slice.
3. **Inference and state ops**:
   - `PrefillChunk` (`op = 5`): decode 64B-aligned activations and run owned layers; omit output rows (`out_rows = 0, dtype = None`) when `OP_FLAG_NO_HIDDEN_OUT` is set.
   - `ForwardWindow` (`op = 6`): when `rollback_tokens > 0`, roll back KV cache and recurrent states (GDN / SSM) before running `n_tokens` rows.
   - `StageOutputStep` (`op = 23`, `TailOutput` / `HeadOutput` / single-stage): run sampling, EOS checks, and optional drafting inside the output-owning stage (`Tail` for `TailOutput`, `Stage 0` for `HeadOutput` or single-stage).
   - `FinalizeTurn` (`op = 7`), `SaveState` (`op = 8`), `RestoreState` (`op = 9`), `ResetSession` (`op = 12`), `Shutdown` (`op = 13`).

---

## 7. Verification Checklist

After placing your binary in `<ACCORD_HOME>/plugins/`:

1. **Capabilities and probe**:
   ```text
   ./accord-engine-example --accord-capabilities
   ./accord-engine-example --accord-probe
   accord status --local
   accord doctor
   ```
   Verify valid JSON with `protocol: "acrd-0.6"`, `architectures`, and (when declared) `max_verify_rows`; run `--accord-probe` only if implemented.
2. **Wrapper contract checks**:
   - Forbidden boundary flags after `--` (such as `-- --first-layer 1`) exit non-zero.
   - Unknown flags after `--` (such as `-- --unknown-typo 1`) exit non-zero and `-- --help` does not exit 0.
   - Conflicting raw args emit `[accord-wrapper:<name>] override:` and the startup summary to `stderr`.
3. **Wire parity**:
   ```text
   cargo test --offline -p accord-wire
   cargo test --offline -p accord-wire-c
   ```
4. **Live model E2E**:
   Run `accord up ./model.gguf`, send a `/v1/chat/completions` request, and confirm HTTP 200 output along with `engine = "auto"` selection and `-- <engine_args...>` overrides.
