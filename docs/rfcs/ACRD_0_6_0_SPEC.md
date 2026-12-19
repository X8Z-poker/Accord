# ACRD v1 (0.6 Extension Profile) Specification: Position/Capability Separation, `StageOutputStep`, and `accord-wire-c` C-ABI

[日本語版 (ACRD_0_6_0_SPEC.ja.md)](ACRD_0_6_0_SPEC.ja.md)

This document defines the `0.6` extension profile of `ACRD v1` (wire version `version = 1`), and uses `ACRD 0.6.0` synonymously as shorthand.

- **Status**: Implemented extension specification (wire version `ACRD v1` / `ACRD_VERSION = 1`, introduced in `Accord v0.6.0`, verified across multiple engines)
- **Versioning**:
  - **Base wire version (fixed)**: `ACRD v1` (`FrameHeader` `version = 1`). The lower wire substrate (framing, mutual authentication, base opcodes, and related rules) is inherited unchanged from `ACRD v1`. Extensions within the `0.6` profile are negotiated via `ReadyAck::capabilities` and `OpHeader::op_flags`.
  - **`0.6` extension profile (this document / `ACRD 0.6.0`)**: Defines position/capability separation, `StageOutputStep (op = 23)`, Expert Fabric (`op = 24..=27`), and the unified 9-symbol `accord-wire-c` C-ABI v4 (`ACRD_CABI_VERSION = 4`).
  - **Three-layer logical separation**:
    1. **ACRD v1 core profile**: `Ping (1)`, `AuthInit (2)`, `AuthReply (3)`, `HelloReady (4)`, `PrefillChunk (5)`, `ForwardWindow (6)`, `FinalizeTurn (7)`, `SaveState (8)`, `RestoreState (9)`, `ResetSession (12)`, `Shutdown (13)`, `ErrorRsp (255)`, plus `StageOutputStep (23)` for the `0.6` extension profile, `LeaderChatPrepare (16)` when `CAP_TOKENIZER` is declared, and Expert Fabric (`ExpertHello (24)`, `ExpertAssign (25)`, `ExpertLoad (26)`, `ExpertEval (27)`) when `CAP_EXPERT_FABRIC` is declared. Provided by `accord-wire` (`--no-default-features`) and `accord-wire-c`.
    2. **Optional inference extensions**: `AuxBlock` (including optional tag `6`, `AUX_KIND_REMOTE_TAP_TAG`) and `TapBlock`. (`op = 17..=22` are reserved and unassigned.)
    3. **Accord management extensions (`op = 32..35`)**: The pure ACRD core reserves `op = 32..=63` for higher-level orchestrator extensions. In `accord-wire`, all identifiers, bounds, pairing send/receive helpers, and `agent_ops` payload types for `op = 32..=35` are isolated behind `feature = "agent-rpc"`.
- **Target repositories**: `Accord` (MIT core: `crates/accord-wire`, `crates/accord-wire-c`, `crates/accord-engine`, `crates/accord-cli`), the public MIT external engine plugins (`accord-engine-llamacpp`, `accord-engine-strata`, `accord-engine-experimental-mobile`), and future external plugins such as `vLLM` / `SGLang`.
- **Prerequisites**: [docs/ACRD_WIRE_SPEC.md](../ACRD_WIRE_SPEC.md) (`ACRD v1` specification)
- **Related**: [docs/rfcs/ACRD_V2_DRAFT.md](ACRD_V2_DRAFT.md) (unimplemented future transport-separation RFC)
- **License**: MIT (vendor-neutral, inference-engine-agnostic)

---

## 1. Background and Design Goals

The `ACRD v1` base wire layer established a virtual tensor bus with 24-byte frame headers, 1-RTT mutual HMAC-SHA256 authentication (`TrustedBus`), pre-allocation bounds checking (`FrameBounds`), 64-byte alignment, a `ggml`-compatible `Q8_0` codec, deferred `rollback_tokens`, `TapBlock` / `AuxBlock`, and multi-slot `slot_id`.

To support heterogeneous multi-stage pipelines cleanly across external inference engines, the `0.6` extension profile addresses three architectural requirements:

1. **Alignment with native external engine layouts**:
   Major external inference engines such as `Strata` (`accord-engine-strata`), `llama.cpp` (`accord-engine-llamacpp`), `vLLM`, and `SGLang` assume a linear pipeline with **`Embed` on the first stage and `Output Head + Native Drafter (MTP / Draft Block)` on the final stage (`Tail`)**. Coupling `Output` and `Drafter` exclusively to `Stage 0` (`Head`) would require splitting the upstream engine's core verify/accept/draft loop in two, making upstream tracking brittle. Separating pipeline position from capability allows each stage to declare its actual role and boundary capabilities.
2. **Avoiding return hops and load concentration in multi-stage (`N >= 3`) pipelines**:
   When final hidden states must be sent back from `Stage N-1` to `Stage 0`, ingress and egress traffic concentrates on the same node. Executing output sampling and drafting on the final stage eliminates that return hop.
3. **Lowering the barrier to entry for non-Rust engines**:
   Without a shared C-ABI layer, every C++, Python, or Zig engine joining as an `ACRD` worker would have to re-implement mutual HMAC authentication, `frame_seq`, `FrameBounds`, 64B zero padding, and `Q8_0` quantization.

**`ACRD 0.6.0` (the `0.6` extension profile of `ACRD v1`)** builds on the `ACRD v1` base wire substrate (`FrameHeader` `version = 1`, framing, authentication, base opcodes, §2–§6, §7.1, §7.2, §7.4) **without changing a single byte**, and defines three additions:

1. **Full separation of position (`StageRole`) and capability (`ReadyAck::capabilities`)**
2. **Single-shot final-stage GPU opcode `StageOutputStep` (`op = 23`)**
3. **Thin Rust-backed C-ABI library `accord-wire-c` (single header `accord_wire.h`)**

---

## 2. Position and Capability Separation (`StageRole` × `ReadyAck::capabilities`)

### 2.1 Redefinition of `StageRole` (Pipeline Position Only)

The numeric values of `StageRole` (`u8`) remain `0..=3` as in `ACRD v1`, and represent **logical pipeline position** only:

| Value | Identifier | Meaning |
|---:|---|---|
| `0` | `Host` | Cluster coordinator orchestrator and OpenAI HTTP/SSE gateway |
| `1` | `Head` | First pipeline stage (`stage_id == 0`, `first_layer == 0`) |
| `2` | `Stage` | Intermediate pipeline stage (`0 < stage_id < N - 1`), or final stage (`stage_id == N - 1`) in `HeadOutput` mode |
| `3` | `Tail` | Final pipeline stage (`stage_id == N - 1`, `end_layer == n_layers`; launches as `Stage` under `HeadOutput`) |

*(For a single-stage pipeline `N == 1`, `stage_id == 0` stays `Head` and declares capabilities such as `CAP_IN_PLACE_HEAD_EMBED | CAP_OUTPUT_HEAD` together.)*

### 2.2 `ReadyAck::capabilities: u64` Extended Bit Allocation

`capabilities: u64` defined by `ACRD v1` (§6.2, bits `3..63` unassigned prior to `0.6`, unknown bits ignored) is allocated as follows:

| Bit | Constant | Meaning |
|---:|---|---|
| `0` | *(Reserved)* | Reserved/unassigned (`0`; formerly `CAP_FUSED_DRAFT_STEP`) |
| `1` | `CAP_IN_PLACE_HEAD_EMBED` | *(Existing `ACRD v1`)* Supports in-place embedding via `WireDType::None + FLAG_HAS_TOKEN_IDS` |
| `2` | `CAP_MULTI_SLOT` | *(Existing `ACRD v1`)* Supports multi-slot multiplexing (`max_slots > 1`) |
| **`3`** | **`CAP_TOKENIZER`** | Supports `LeaderChatPrepare` (`op = 16`) and UTF-8 detokenization of output tokens |
| **`4`** | **`CAP_OUTPUT_HEAD`** | Supports logit computation and sampling via `output_norm` + `output.weight` |
| **`5`** | **`CAP_NATIVE_DRAFT`** | Supports speculative drafting, verification, and local `keep` via built-in MTP / draft block / bundled draft model |
| **`6`** | **`CAP_STAGE_OUTPUT_STEP`** | Supports **`WireOp::StageOutputStep` (`op = 23`)** (single-shot final-stage execution in GPU) |
| **`7`** | **`CAP_VIRTUAL_SLICE`** | Loads `[first_layer, end_layer)` directly from a full GGUF without physical slice files |
| **`8`** | **`CAP_NO_HIDDEN_OUT`** | Accepts `OP_FLAG_NO_HIDDEN_OUT (0x10)` on `PrefillChunk` requests and returns `out_rows = 0` |
| **`9`** | **`CAP_EXPERT_FABRIC`** | Supports Expert Fabric (`op = 24..=27`: `ExpertHello` / `ExpertAssign` / `ExpertLoad` / `ExpertEval`) |
| **`10`** | **`CAP_EXPERT_SWIGLU_CLAMP`** | Supports the IEEE-754 binary16 SwiGLU clamp ceiling in `ExpertLayerSpec::flags[31:16]` |
| `11..63` | *(Reserved)* | Reserved for future extensions (such as `LocalZeroCopy` / `DirectRing`) |

### 2.3 `StageOutputStep` Output Paths (`TailOutput` and Same-Process `HeadOutput`) and Tokenizer Routing

`ClusterCoordinator` inspects `ReadyAck::capabilities` across connected stages and `head_output` from `--accord-capabilities`, supporting both `TailOutput` and `HeadOutput` placements with the same `StageOutputStep` (`op = 23`) opcode.

- **`TailOutput` (`--output-owner tail`)**: The standard linear path where the final stage `stages[N-1]` declares `CAP_STAGE_OUTPUT_STEP` (common to single-stage `N == 1` and multi-stage `N >= 2`).
- **Same-process `HeadOutput` (`--output-owner head`)**: For `N >= 2`, Stage 0 declares `"head_output": true` in `--accord-capabilities` and `CAP_STAGE_OUTPUT_STEP` in `ReadyAck`, while downstream stages `stages[1..N]` run as pure transform layers (`--role stage`). The coordinator returns the final hidden states to Stage 0 and runs `StageOutputStep` (`op = 23`) in the same Stage 0 process. The CLI default `--output-owner auto` selects `head` when Stage 0 is a local host with `head_output: true` and the final stage is remote, and selects `tail` otherwise.

- `LeaderChatPrepare (op = 16)` is routed to a **stage declaring `CAP_TOKENIZER`** (if multiple declare it, the local stage closest to `Host`; by default `stages[N-1]` for `TailOutput` and `stages[0]` for `HeadOutput`).
- In plugin capability JSON (`--accord-capabilities`), `"protocol": "acrd-0.6"` is recommended as metadata (`"acrd-v1"` is also accepted as plugin capability metadata). By contrast, `protocol_version` checks on `Probe` responses between the Host and an Island Agent strictly require a `major.minor` match (`0.6.x`), and reject any version outside `0.6.x` fail-closed.

---

## 3. New Opcode `StageOutputStep` (`op = 23`) and Flag Extensions

### 3.1 `OpHeader::op_flags` Extensions (`bits 4..5`; `6..7` reserved)

| Bit | Constant | Target Op | Meaning |
|---:|---|---|---|
| `0x10` | `OP_FLAG_NO_HIDDEN_OUT` | `PrefillChunk (5)`, `StageOutputStep (23)` | On `PrefillChunk`, omits hidden-state output in `ActivationRsp` (`out_rows = 0, hidden_len = 0, hdr.dtype = None`). On `StageOutputStep`, marks an intermediate prefill chunk (mutually exclusive with `OP_FLAG_PREFILL_FINAL` / `OP_FLAG_TAIL_REDUCE`) whose response requires `accepted_count == 0`, `emitted_count == 0`, `next_window_len == 0`, and `upstream_rollback_tokens == 0`. |
| `0x20` | `OP_FLAG_PREFILL_FINAL` | `StageOutputStep (23)` | Runs the final prefill chunk, samples the last row, and proposes initial draft tokens (may combine with `OP_FLAG_TAIL_REDUCE (0x01)` for 1-row `hidden_encoded` input when `dtype != None`). When unset (without `OP_FLAG_NO_HIDDEN_OUT`), runs the decode speculative verification window mode. |

*(Only `PrefillChunk` responses with `OP_FLAG_NO_HIDDEN_OUT` set may legitimately return `ActivationRsp` with `hdr.dtype == WireDType::None`, `out_rows == 0`, and `hidden_len == 0`. When forwarding upstream `TapBlock` entries to the final stage on intermediate `PrefillChunkReq` messages in `TailOutput` mode, wrap them in the optional `AuxBlock` tag `AUX_KIND_REMOTE_TAP_TAG = 6` (`AUX_FLAG_OPTIONAL = 0x0001`) so workers that do not support it safely ignore it.)*

### 3.2 `TailOutput` Communication Sequence (2 Stages = 2 RPCs / 1 LAN RTT when Stage 0 is local and Tail is remote)

```mermaid
sequenceDiagram
    participant H as Host (Coordinator)
    participant S0 as Stage 0 (Head: embed + 0..K)
    participant SN as Stage N-1 (Tail: K..N + output + draft)

    Note over H,SN: === Prefill (Chunk 0..M-2: Pipeline Overlapped) ===
    H->>S0: PrefillChunk (op=5, dtype=None, token_ids=chunk_c)
    S0-->>H: ActivationRsp (64B-aligned opaque hidden_mid, taps)
    H->>SN: PrefillChunk (op=5, op_flags=NO_HIDDEN_OUT, hidden_mid)
    SN-->>H: ActivationRsp (out_rows=0, 0 B hidden!)

    Note over H,SN: === Prefill Final Chunk (Chunk M-1) ===
    H->>S0: PrefillChunk (op=5, dtype=None, token_ids=chunk_last)
    S0-->>H: ActivationRsp (hidden_mid, taps)
    H->>SN: StageOutputStep (op=23, op_flags=PREFILL_FINAL, token_ids, hidden_mid, sampling, max_draft=B)
    Note right of SN: Run K..N -> output(last_row) -> sample t0 -> draft [d1..dB] in GPU!
    SN-->>H: emitted=[t0], next_window=[t0, d1..dB], upstream_rb=0 (tens of bytes!)

    Note over H,SN: === Decode Speculative Window (1 LAN RTT when Stage 0 is local and Tail is remote, 2 RPCs total!) ===
    H->>S0: ForwardWindow (op=6, pos=P, rollback=upstream_rb, dtype=None, token_ids=[t0, d1..dB])
    Note right of S0: Rewind upstream_rb -> embed + run 0..K
    S0-->>H: ActivationRsp (64B-aligned opaque hidden_mid, taps, aux)
    H->>SN: StageOutputStep (op=23, pos=P, rollback=0, token_ids=[t0, d1..dB], hidden_mid, taps, aux, sampling, max_draft=B)
    Note right of SN: Run K..N -> output + verify (accept k) -> local keep(1+k) -> draft next [bonus, d1'..dB']!
    SN-->>H: accepted=k, emitted[1+k], next_window=[bonus, d1'..dB'], upstream_rb=n_tokens-1-k (tens of bytes!)
    Note over H: Next cycle: pos' = P + 1 + k, send next_window & upstream_rb to Stage 0
```

**Key benefits of this sequence**:

1. **Preserves the upstream engine's core loop without splitting**: In external engines such as `Strata` and `llama.cpp`, `Stage N-1` runs "accept upstream hidden states -> advance window -> verify acceptance -> keep committed tokens (`1 + k`) -> generate next draft" inside a single `StageOutputStep` call, in the same order as the upstream single-node loop.
2. **Zero rollback traffic to the final stage**: `Stage N-1` completes `keep(1 + k)` locally while holding the received `hidden_mid`, so `rollback_tokens` sent to `Stage N-1` on the next cycle is `0` during normal speculative verification (non-zero only on an explicit rollback; only upstream `Stage 0..N-2` apply `upstream_rollback_tokens = n_tokens - (1 + k)`, piggybacked on the next window). When generation stops on EOS/stop (`next_window_len == 0`) with `upstream_rollback_tokens > 0`, no wire-format change is needed: end-of-turn `FinalizeTurn(hdr.position = new_committed_pos, flush_pending_token = NO_PENDING_TOKEN)` trims upstream stages (`0..N-2` in `TailOutput`, `1..N-1` in `HeadOutput`) to `new_committed_pos` (and if `FinalizeTurn` is skipped, the coordinator refuses live prefix reuse and issues `ResetSession` or `RestoreState` on the next turn, or piggybacks `upstream_rollback_tokens` on the next `ForwardWindow` if decoding continues).
3. **Zero hidden-state return from the final stage**: The response contains only committed tokens and the next draft sequence (tens of bytes).
4. **Unified single-stage (`N == 1`) path**: When `Stage 0 == Stage N-1`, `Host` sends `StageOutputStep` directly with `dtype = None + FLAG_HAS_TOKEN_IDS` and finishes in **1 RPC**.
5. **External drafters (such as `DFlash2`) use the same opcode**: Upstream `TapBlock` entries travel forward in `ForwardWindow` responses and arrive at the final stage in `StageOutputStepReq::remote_taps`.

### 3.3 `StageOutputStepReq` (`op = 23`, Request) Binary Layout

- **Allowed role**: `StageRole::Host`
- **`FrameHeader::flags`**:
  - `dtype = flags & 0x0F` (`0 = None` only for `N == 1` in-place embedding; `1..=4` for hidden-state input from upstream)
  - `FLAG_HAS_TOKEN_IDS (0x20)`: **MUST** be `1` (token IDs for the target window or final prefill chunk)
  - `FLAG_HAS_ROLLBACK (0x10)`: equivalent to `rollback_tokens > 0` (normally `0` in `TailOutput`; non-zero only on explicit rollback)
  - `FLAG_HAS_AUX (0x40)`: equivalent to `!aux.is_empty()`

| Order | Size | Field | Type | Description |
|---:|---|---|---|
| 1 | `32 B` | `hdr` | `OpHeader` | `position = pos`, `dtype = flags & 0x0F`, `op_flags` (`0`, `OP_FLAG_NO_HIDDEN_OUT`, `OP_FLAG_PREFILL_FINAL`, or `OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE`; `NO_HIDDEN_OUT` is mutually exclusive with `PREFILL_FINAL`/`TAIL_REDUCE`, and `PREFILL_FINAL | TAIL_REDUCE` carries 1-row `hidden_encoded` with `dtype != None`) |
| 2 | `4 B` | `rollback_tokens` | `u32` | Tokens to rewind before execution (normally `0`) |
| 3 | `4 B` | `n_tokens` | `u32` | Input token count (`1..=max_chunk` for `PREFILL_FINAL`, `1..=max_window` for decode) |
| 4 | `4 B` | `row_width` | `u32` | Row width (`row_width % hidden_dim == 0`) |
| 5 | `4 B` | `max_draft_tokens` | `u32` | Maximum draft count `B` requested for the next window (`0` disables drafting, 1 token at a time) |
| 6 | `4 B` | `temperature` | `f32` | Sampling temperature (`>= 0.0`, finite required) |
| 7 | `4 B` | `top_p` | `f32` | Nucleus sampling (`(0.0, 1.0]`) |
| 8 | `4 B` | `min_p` | `f32` | Min-P (`[0.0, 1.0]`) |
| 9 | `4 B` | `top_k` | `u32` | Top-K (`0` = unlimited) |
| 10 | `4 B` | `repeat_penalty` | `f32` | Repetition penalty (`> 0.0`, finite required; `0.0` / `-0.0` rejected) |
| 11 | `8 B` | `seed` | `u64` | Deterministic RNG seed |
| 12 | `1 B` | `top_logprobs` | `u8` | Requested top logprobs count (`0..=16`; defined on wire, not yet exposed in `v0.6.0` C-ABI v4 or HTTP gateway) |
| 13 | `3 B` | `reserved` | `[u8; 3]` | **MUST** be `[0, 0, 0]` |
| 14 | `4 B` | `n_recent` | `u32` | Repetition penalty history length (`0..=4096`) |
| 15 | `4 * n_recent B` | `recent_tokens` | `u32[n_recent]` | Recently generated token IDs |
| 16 | `4 * n_tokens B` | `token_ids` | `u32[n_tokens]` | Input token IDs (every element `!= NO_PENDING_TOKEN`) |
| 17 | `4 B + var` | `remote_taps` | `u32 + TapBlock[]` | `n_taps: u32 (0..=64)` + contiguous `TapBlock` entries (`n_taps = 0` is `4 B` for MTP-only) |
| 18 | *(if `dtype != None`)* `4 B + pad` | `hidden_len` + `pad_64` | `u32 + [0u8; P]` | Zero padding so `hidden_encoded` begins at **`offset % 64 == 0`** (non-zero padding rejected) |
| 19 | *(if `dtype != None`)* `hidden_len B` | `hidden_encoded` | `[u8; hidden_len]` | 64B-aligned `[n_tokens, row_width]` input hidden states |
| 20 | *(opt, `FLAG_HAS_AUX`)* `4 B + var` | `aux` | `u32 + AuxBlock[]` | `n_aux: u32 (1..=32)` + contiguous `AuxBlock` entries |

*Fixed header size: `84 B` (offsets `0..84`).*

### 3.4 `StageOutputStepRsp` (`op = 23`, Response) Binary Layout

- **`FrameHeader::flags`**: `0` (only `FLAG_HAS_AUX` is optional; all other bits are `0`).

| Order | Size | Field | Type | Description |
|---:|---|---|---|
| 1 | `32 B` | `hdr` | `OpHeader` | `position = new_committed_pos`, `dtype = None (0)` |
| 2 | `4 B` | `accepted_count` | `u32` | Accepted draft count `k` (`0` for `PREFILL_FINAL` or `NO_HIDDEN_OUT`, `0..=n_tokens - 1` for decode) |
| 3 | `4 B` | `emitted_count` | `u32` | Committed output token count (`0` for `NO_HIDDEN_OUT`, `1` for `PREFILL_FINAL`, `1 + accepted_count` within `1..=max_window` for decode) |
| 4 | `4 B` | `next_window_len` | `u32` | Next window candidate length (`0` for `NO_HIDDEN_OUT` or EOS/stop; `0..=max_window` with leading `bonus_token` + drafts otherwise) |
| 5 | `4 B` | `upstream_rollback_tokens` | `u32` | Uncommitted tokens upstream stages must rewind (`0` for `PREFILL_FINAL` or `NO_HIDDEN_OUT`, `n_tokens - (1 + accepted_count)` for decode; carried on the next `ForwardWindow`, trimmed by `FinalizeTurn(new_committed_pos, NO_PENDING_TOKEN)` on EOS/stop when `next_window_len == 0`, or cleared by `ResetSession`/`RestoreState` if a new turn skips `FinalizeTurn`) |
| 6 | *(var)* | `emitted` | `LeaderDraftTokenOut[emitted_count]` | Byte-identical representation to `LeaderDraftTokenOut` in `ACRD v1` |
| 7 | `4 * next_window_len B` | `next_window_tokens` | `u32[next_window_len]` | Token sequence fed to `Stage 0` on the next cycle |
| 8 | *(opt, `FLAG_HAS_AUX`)* `4 B + var` | `aux_out` | `u32 + AuxBlock[]` | Optional response sideband |

### 3.5 `FrameBounds` Pre-Allocation Limits (`op = 23`)

Strictly validated before buffer allocation (final bound is `min(raw, MAX_FRAME_PAYLOAD_BYTES = 256 MiB)`):

- **Request**:
  - `T = max(max_chunk, max_window)` (to include `PREFILL_FINAL`)
  - `taps_total = min(MAX_OWNED_TAPS * (20 + T * max_tap_width * 4), MAX_FRAME_PAYLOAD_BYTES)` (`MAX_OWNED_TAPS = 64`; `Tail` receives upstream `remote_taps` even when its own `owned_tap_layers.len() == 0`, so it uses `MAX_OWNED_TAPS` instead of `max_owned_taps` and saturates at `MAX_FRAME_PAYLOAD_BYTES`)
  - `M = 84 + 4 * MAX_LEADER_RECENT_TOKENS + 4 * T + 4 + taps_total`
  - `H = (dtype == None) ? 0 : (align_up_64(M + 4) - M + encoded_bytes(dtype, T, row_width))`
  - `A = (flags & FLAG_HAS_AUX != 0) ? MAX_AUX_SECTION_BYTES : 0`
  - `bound = M + H + A`
- **Response**:
  - `48 + max_window * (12 + MAX_LEADER_PIECE_BYTES + MAX_TOP_LOGPROBS * 8) + 4 * max_window + A`

---

## 4. C-ABI Library Specification: `accord-wire-c` (`accord_wire.h`)

### 4.1 Design Policy

- Place `crates/accord-wire-c` (`crate-type = ["rlib", "staticlib", "cdylib"]`) in the `Accord` workspace and ship a single C99 header `include/accord_wire.h`.
- **Non-Rust engines (C++ / Python ctypes / Zig / Swift) write zero lines of HMAC authentication, `frame_seq`, `FrameBounds`, 64B alignment, `Q8_0`/`BF16`/`F16`/`F32` conversion, secret-file loading, or TCP loop logic.**
- Rust `accord-wire` executes all wire processing and passes only **decoded `float*` buffers (or opaque byte slices) and plain C structs** into callbacks.

### 4.2 Unified 9-Symbol C-ABI v4 Surface (`accord_wire.h` Overview)

`crates/accord-wire-c/include/accord_wire.h` unifies the Stage server, Expert server, and async Expert client into **9 symbols** at **`ACRD_CABI_VERSION = 4u`**. Every configuration, callback, request, and response struct starts with `(uint32_t abi_version, uint32_t struct_size)` and is initialized with its matching `*_stamp_abi()` inline helper.

```c
#define ACRD_CABI_VERSION           4u
#define ACRD_EXPERT_MAX_FORMATS     256u
#define ACRD_CAP_EXPERT_FABRIC      (1ull << 9)
#define ACRD_CAP_EXPERT_SWIGLU_CLAMP (1ull << 10)

/* 1. ABI version query */
uint32_t acrd_cabi_version(void);

/* 2. Unified Stage server (blocks when stop_flag == NULL) */
int32_t acrd_serve_stage_tcp(
    const acrd_server_config_t* srv_cfg,
    const acrd_stage_config_t* stage_cfg,
    const acrd_stage_callbacks_t* cbs,
    const volatile uint8_t* stop_flag);

/* 3. Unified Expert server (op = 24..=27, weighted-reduce evaluation) */
int32_t acrd_serve_expert_tcp(
    const acrd_server_config_t* srv_cfg,
    const acrd_expert_server_callbacks_t* cbs,
    const volatile uint8_t* stop_flag);

/* 4-9. Unified Expert client */
acrd_expert_client_t* acrd_expert_client_connect(
    const acrd_expert_client_config_t* cfg, acrd_expert_hello_t* out_hello,
    char* err_buf, size_t err_cap);
void acrd_expert_client_destroy(acrd_expert_client_t* client);
int32_t acrd_expert_client_assign(
    acrd_expert_client_t* client, const acrd_expert_assign_req_t* req,
    acrd_expert_assign_rsp_t* out_rsp, char* err_buf, size_t err_cap);
int32_t acrd_expert_client_load(
    acrd_expert_client_t* client, const acrd_expert_load_req_t* req,
    acrd_expert_load_rsp_t* out_rsp, char* err_buf, size_t err_cap);
int32_t acrd_expert_client_eval_begin(
    acrd_expert_client_t* client, const acrd_expert_eval_req_t* req,
    char* err_buf, size_t err_cap);
int32_t acrd_expert_client_eval_finish(
    acrd_expert_client_t* client, float* out_f32, uint16_t expected_active_tokens,
    uint32_t* out_compute_us, uint32_t* out_wall_us, char* err_buf, size_t err_cap);
```

Shared secrets are loaded uniformly from `(secret, secret_len)` on `acrd_server_config_t` / `acrd_expert_client_config_t` (`32..=128 B` raw bytes) or via `secret_file_path` / `ACCORD_EDGE_SECRET_FILE` / `ACCORD_CLUSTER_SECRET` (strictly 64 hex characters decoded to 32 B, with Unix `0600` permission check). [crates/accord-wire-c/include/accord_wire.h](../../crates/accord-wire-c/include/accord_wire.h) is the canonical reference for exact struct layouts.

---

## 5. Component Implementation Structure

### 5.1 `Accord` (MIT Core)

1. **`crates/accord-wire`**:
   - `header.rs`: Defines `CAP_TOKENIZER` through `CAP_EXPERT_SWIGLU_CLAMP` (`bits 3..=10`) and `OP_FLAG_NO_HIDDEN_OUT` / `OP_FLAG_PREFILL_FINAL`.
   - `aux_tap.rs`: Defines remote tap transport for intermediate prefill chunks via `AUX_KIND_REMOTE_TAP_TAG = 6` (`AUX_FLAG_OPTIONAL`).
   - `frame/mod.rs` / `bounds/mod.rs` / `bounds/validate.rs`: Implements `WireOp::StageOutputStep = 23`, Expert Fabric (`op = 24..=27`), pre-allocation bounds formulas, flag discipline, and rejection of reserved (unassigned) `op = 17..=22`.
   - `stage_output_step.rs` / `expert/{mod,assign,eval,eval_rsp}.rs`: Implements encoding/decoding and unit/bounds tests for `StageOutputStepReq` / `StageOutputStepRsp` and Expert Fabric envelopes.
2. **`crates/accord-wire-c`**:
   - Wraps `accord-wire` (`default-features = false`) and exports the 9 symbols of `include/accord_wire.h` (`ACRD_CABI_VERSION = 4`): `acrd_cabi_version`, `acrd_serve_stage_tcp`, `acrd_serve_expert_tcp`, and `acrd_expert_client_{connect,destroy,assign,load,eval_begin,eval_finish}`.
   - Provides a 2-stage `TailOutput` loopback E2E test between the Rust `ClusterCoordinator` and a C-ABI mock worker.
3. **`crates/accord-engine`**:
   - `tail_output.rs`: Provides the shared `StageOutputStep` execution module (`prefill_tail_output` / `step_tail_output`, used for both `TailOutput` and `HeadOutput`) as the single standard output path of `ClusterCoordinator`.
   - Routes `LeaderChatPrepare` automatically to a stage declaring `CAP_TOKENIZER`.
4. **`crates/accord-cli`**:
   - `auto_up/mod.rs` / `manual_plan.rs`: Verifies `ReadyAck::capabilities` after connection (`CAP_STAGE_OUTPUT_STEP`, `CAP_TOKENIZER`, `CAP_EXPERT_FABRIC`, etc.) and configures/launches `TailOutput` stages and Expert Fabric workers.

### 5.2 Generic External `TailOutput` Plugin Reference Structure (MIT Plugins)

The public MIT external plugins (`accord-engine-llamacpp`, `accord-engine-strata`, `accord-engine-experimental-mobile`) and future C++ plugins implement `TailOutput` workers with a two-layer structure:

1. **Thin stage-split hook (engine side)**:
   - Adds a virtual-slice configuration that loads and runs only the assigned layer range `[first_layer, end_layer)`.
   - Accepts upstream hidden states on non-head stages (`first_layer > 0`) and outputs intermediate hidden states on non-tail stages (`end_layer < n_layers`).
   - Calls the upstream engine's forward, verify/accept, keep, draft, and state save/restore routines without splitting them.
2. **ACRD worker layer (`accord-wire-c` link side)**:
   - Includes `accord_wire.h` and links `accord-wire-c` (`ACRD_CABI_VERSION = 4`), and provides `--accord-capabilities` (`"protocol": "acrd-0.6"` recommended), `--accord-probe`, and a worker launch mode.
   - Registers callbacks with `acrd_serve_stage_tcp`, using `on_forward` for head/intermediate stages (`end_layer < n_layers`) and `on_stage_output_step` for the final stage (`end_layer == n_layers`) so execution finishes in a single RPC.

---

## 6. Verification Milestones (Quality Gates)

1. **Gate 1 (Standalone build and smoke check)**: Build a target public MIT plugin (`accord-engine-llamacpp`, `accord-engine-strata`, `accord-engine-experimental-mobile`, etc.) for its target backend, and verify `--accord-capabilities`, `--accord-probe`, and standalone startup/behavior on a local model.
2. **Gate 2 (Wire and C-ABI compatibility)**: Run `cargo test -p accord-wire -p accord-wire-c` and pass all golden vectors, bounds checks, and the C-ABI 2-stage mock E2E test.
3. **Gate 3 (Homogeneous `TailOutput` parity)**: Run a 2-stage pipeline using the same public MIT plugin (`Stage 0 -> ACRD 0.6.0 -> Stage 1 (Tail)`, e.g. `accord-engine-llamacpp` to `accord-engine-llamacpp`, or `accord-engine-strata` to `accord-engine-strata`) over localhost loopback, and verify greedy token parity against standalone execution.
4. **Gate 4 (Heterogeneous engine parity)**: Combine different MIT engines (e.g. `accord-engine-strata` CUDA and `accord-engine-llamacpp` CPU) in an `ACRD 0.6.0` pipeline and Expert Fabric, and verify greedy parity and quantitative error against a single-node baseline.
5. **Gate 5 (Reserved opcode rejection and single output path)**: Verify that reserved (unassigned) opcodes (`17..=22`) are rejected by the `accord-wire` decoder, that remote probes reject mismatched `protocol_version` values (outside `0.6.x`) fail-closed, and that all stages execute on the single standard `StageOutputStep` (`op = 23`) path.
