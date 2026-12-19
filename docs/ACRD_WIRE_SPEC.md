# ACRD v1 Wire Protocol Specification

[日本語仕様書 (ACRD_WIRE_SPEC.ja.md)](ACRD_WIRE_SPEC.ja.md)

- **Protocol Name**: Accord Stage Wire Protocol (`ACRD`)
- **Wire Magic**: Request `"ACRD"` (`0x41 0x43 0x52 0x44`) / Response `"ACRR"` (`0x41 0x43 0x52 0x52`)
- **Wire Protocol Version**: `ACRD v1` (`ACRD_VERSION = 1`, `AUTH_PROTOCOL_VERSION = 1`) — includes the backward-compatible `0.6` profile extensions introduced in Accord `v0.6.0` (`StageOutputStep`, `TailOutput`, Expert Fabric `op = 24..=27`, `OP_FLAG_NO_HIDDEN_OUT`, `OP_FLAG_PREFILL_FINAL`, and `ReadyAck::capabilities` bits `3..=10`)
- **Three-Layer Architecture**:
  1. **ACRD v1 Core Profile**: Minimal required engine-neutral inference protocol — `Ping (1)`, `AuthInit (2)`, `AuthReply (3)`, `HelloReady (4)`, `PrefillChunk (5)`, `ForwardWindow (6)`, `FinalizeTurn (7)`, `ResetSession (12)`, `Shutdown (13)`, `ErrorRsp (255)`, optional state snapshots (`SaveState (8)`, `RestoreState (9)`), plus the `0.6` `TailOutput` step (`StageOutputStep (23)`), `LeaderChatPrepare (16)` when `CAP_TOKENIZER` is advertised, and Expert Fabric (`ExpertHello (24)`, `ExpertAssign (25)`, `ExpertLoad (26)`, `ExpertEval (27)`) when `CAP_EXPERT_FABRIC` is advertised. Provided by `accord-wire` (`default-features = false`) and `accord-wire-c`. External inference engines only implement this layer.
  2. **Optional Inference Extensions**: Model- and strategy-specific inference sidebands — `AuxBlock` sidebands (including optional tag `6` `AUX_KIND_REMOTE_TAP_TAG`) and `TapBlock` feature taps. (Opcodes `17..=22` are reserved and unassigned.)
  3. **Accord Control Extension (`op = 32..35`)**: Optional cluster lifecycle, pairing, and slice-transfer layer (`AgentRpc`, `SliceChunk`, `PairInit`, `PairAccept`). In pure ACRD core framing, `op = 32..=63` is reserved for higher-level orchestrator extensions; in `accord-wire`, `op = 32..=35` discriminants, bounds, pairing frame helpers, and `agent_ops` payloads are completely gated behind the Cargo feature `agent-rpc` (enabled by default for `accord-cli` and disabled with `default-features = false` by `accord-wire-c`).
- **Status**: v1.0 Specification (reference implementation: Accord `v0.6.0`)
- **License**: MIT (100% Vendor-Neutral & Engine-Neutral)

---

## 1. Overview & Design Rationale

**`ACRD v1`** is an authenticated binary virtual tensor interconnect protocol with deterministic protocol state transitions for executing large sequence models—including Dense Transformers, Mixture-of-Experts (MoE), Gated DeltaNet (GDN) / State-Space Model (SSM) hybrids, multi-stream residual / Hyper-Connection architectures (`hc_n > 1`), Per-Layer Embeddings (PLE), and Multimodal Vision-Language Models—across heterogeneous compute devices connected over commodity TCP (`1GbE`, `2.5GbE`, `10GbE`, `Thunderbolt IP`, WireGuard/Tailscale) or same-host shared memory (`shm://`). *(Floating-point kernel arithmetic within each stage follows the underlying accelerator backend; `ACRD v1` guarantees deterministic framing, cursor/slot state transitions, rollback semantics, and byte-exact opaque tensor relay.)*

> [!NOTE]
> **Security Scope & Virtual Tensor Bus Model**:
> Like PCIe, NVLink, RDMA, and `NCCL`, `ACRD v1.0` is designed as a low-latency compute bus for **trusted private LANs or encrypted network overlays (e.g., WireGuard / Tailscale)**. `ACRD v1.0` mandates 1-RTT mutual `HMAC-SHA256` authentication, role-based opcode authorization, replay protection, pre-allocation bounds checks, and per-frame MAC integrity (`SecurityProfile::TrustedBus = 0`) on stream-framed connections (`TCP` / `AF_UNIX`, whereas experimental same-host `shm://` slots omit `FrameHeader` and the 32 B MAC trailer; see §2.3 & §5.4), which blocks unauthorized connections and frame tampering via verification while intentionally omitting CPU-side payload encryption so `HOST_VISIBLE` / zero-copy DMA paths are never bottlenecked. `SecurityProfile` IDs `1..=255` and `FrameHeader` flag bit `0x80` (`FLAG_RESERVED_SECURE`) are reserved cleanly for future opt-in Secure Mode extensions.
>
> **Why no bespoke transport encryption or PAKE in `ACRD v1`**: Implementing bespoke transport encryption (X25519/AEAD) or elliptic-curve PAKE in a small zero-dependency codebase introduces far greater cryptographic risk than delegating confidentiality to audited tunnels. `ACRD v1` therefore deliberately scopes its wire cryptography to standard `HMAC-SHA256` authentication and integrity, relying on WireGuard, Tailscale, or a trusted private LAN for confidentiality and forward secrecy.
>
> **Model-Specific Extensibility Rule**: To prevent wire protocol bloat as model architectures evolve, architecture-specific metadata (e.g., PLE/Engram tables, VLM DeepStack features, tree-speculation parent arrays, or future recurrent adapters) **MUST** be isolated inside `AuxBlock` (using `AUX_FLAG_OPTIONAL` for optional/extensible tags) / `TapBlock` sidebands (using `ReadyAck::capabilities` only where capability bits are defined, rather than per-architecture capability bits) instead of expanding the fixed `24 B` `FrameHeader`, `32 B` `OpHeader`, or adding model-specific core opcodes.

Existing distributed inference approaches split into two extremes:

1. **Fine-grained tensor/kernel RPCs** (e.g., per-operator remote execution): invoke hundreds of network round-trips (RTTs) per generated token, causing consumer Ethernet latency (`0.2–1.5 ms` per hop) to dominate execution time.
2. **Homogeneous collective communication** (e.g., RDMA/NVLink tensor parallelism): require identical GPU architectures, vendor-locked collective libraries, and ultra-wide interconnects, preventing mixed-vendor or mixed-engine collaboration (`CUDA` + `Vulkan` + `Metal/MLX` + `CPU`).

`ACRD v1` bridges this gap through five core architectural principles:

### 1.1 Coarse-Grained 1-Window 1-RTT Stage Pipeline with Lazy Rollback
A model is partitioned into contiguous layer intervals `[first_layer, end_layer)` assigned to ordered stages (`Head`, zero or more middle `Stage` workers, and `Tail`). During prefill or speculative verification, an entire window of `[n_tokens, row_width]` activations crosses each stage boundary **once**. When speculative draft tokens are rejected during verification, `ACRD v1` never issues a separate rollback RPC; instead, the `Host` piggybacks `rollback_tokens` onto the next `ForwardWindow` request (`FLAG_HAS_ROLLBACK`), rewinding KV caches and recurrent GDN/SSM states immediately prior to computing the new window in a single GPU burst.

### 1.2 Zero-Copy Opaque `Host` Relay (Zero Intermediate `F32` Re-Quantization)
The `Host` orchestrator is 100% model- and engine-agnostic: it requires no tokenizer, chat template engine, GGUF tensor loader, or floating-point conversion kernels. Encoded hidden states (`hidden_encoded`), intermediate drafter feature taps (`TapBlock`), and sideband tensors (`AuxBlock`) are routed through the `Host` as **opaque byte slices**. Eliminating intermediate `Q8_0 -> F32 -> Q8_0` host decoding removes tens of megabytes of per-chunk heap allocation, eliminates host CPU SIMD overhead, and guarantees **zero multi-hop re-quantization drift** across 3+ stage pipelines.

### 1.3 Dual-Path In-Place `Head` Embedding & Straight-Through `TailOutput` (`StageOutputStep`)
Model-specific boundary logic—chat templating, tokenization, token embedding, output-head sampling, and speculative drafting—is delegated to capability-advertising stage workers rather than implemented in `Host`:
- **In-Place `Head` Embedding (`WireDType::None` + `FLAG_HAS_TOKEN_IDS`, and `FinalizeTurn`)**: For text `PrefillChunk` and `ForwardWindow` on `Head`, the `Host` sends compact `u32` token IDs with `dtype = None (0)`, `FLAG_HAS_TOKEN_IDS`, and `0` bytes of activation payload. For turn finalization (`FinalizeTurn`, `op = 7`), `Head` embeds `flush_pending_token != NO_PENDING_TOKEN` directly with `dtype = None (0)` and `FLAG_HAS_TOKEN_IDS = 0` (§2.5). `Head` embeds tokens directly on its accelerator and immediately executes layers `[0, L1)`, eliminating hundreds of megabytes of `Head -> Host -> Head` embedding round-trips while still permitting external continuous embeddings (`dtype = F32 | Bf16 | F16 | Q8_0`) for multimodal or latent-reasoning inputs.
- **Straight-Through `TailOutput` and Same-Process `HeadOutput` via `StageOutputStep` (`op = 23`, `0.6` profile)**:
  - **`TailOutput`**: The final stage (`N - 1`) advertises `CAP_STAGE_OUTPUT_STEP` and runs straight through from `Head` (`Embed` + layers `[0, L1)`) to `Tail` (layers `[Lm, N)` + `Output Head` + optional native drafter). `StageOutputStep` executes the final layers, output-head sampling, speculative verification, local `keep(1 + k)`, and next draft proposal inside the final stage in one call—returning only compact emitted tokens, `next_window_tokens`, and `upstream_rollback_tokens` (and skipping intermediate prefill hidden responses with `OP_FLAG_NO_HIDDEN_OUT`).
  - **Same-Process `HeadOutput` (`--output-owner head`)**: When Stage 0 advertises `"head_output": true` in `--accord-capabilities` and `CAP_STAGE_OUTPUT_STEP` in `ReadyAck` while downstream stages `1..N-1` run as pure transformer layers (`StageRole::Stage`), the coordinator routes `StageOutputStep` (`op = 23`) back to **Stage 0** after receiving the final layer's hidden state, reusing the exact same `op = 23` framing.

### 1.4 Capability-Preserving Extensibility (`AuxBlock`, Dynamic `max_window`, `top_logprobs`)
Optimization never restricts model architecture expressiveness:
- **Extensible `AuxBlock` Sideband (`FLAG_HAS_AUX`)**: Carries typed per-layer or global auxiliary tensors (`0` wire bytes when unused), natively supporting Per-Layer Embeddings (`Ple`), external memory lookups (`Engram`), multi-dimensional rotary coordinates such as 3D `M-RoPE` (`PositionNd`), multi-layer vision injections (`VisualDeepstack`), and tree-attention speculative masks (`DraftTreeParents`).
- **Dynamic `max_window`**: Speculative window sizes are governed dynamically by the `max_window` bound negotiated in `ReadyAck` rather than any small hardcoded constant, scaling cleanly to wide block-diffusion drafters and parallel decoding.
- **Opt-In `top_logprobs`**: `StageOutputStep` (`op = 23`) defines candidate log-probabilities on demand (`0` bytes when `top_logprobs == 0`). In `v0.6.0`, this field is not yet exposed by the C-ABI v4 (`accord-wire-c`) or the HTTP gateway.

### 1.5 Native `slot_id: u16` Multi-Slot Multiplexing & 64-Byte Cacheline Alignment
Every stateful pipeline, control, and `StageOutputStep` binary envelope (`op = 5..=9, 12, 13, 23`) starts with a universal 32-byte `OpHeader` carrying `slot_id: u16` (`LeaderChatPrepare (16)` uses UTF-8 JSON without `OpHeader`, and Expert Fabric `op = 24..=27` use dedicated binary headers without `OpHeader`). Multiple independent KV/GDN conversation slots can share one set of resident model weights and interleave across pipeline stages without wire protocol changes. Furthermore, activation payloads pad variable metadata to **64-byte boundaries** (`align_up_64`), aligning tensor buffers directly with `shm://` (`SHM_HEADER_BYTES = 64`), CPU SIMD (`AVX-512` / `AVX2` / `NEON`), and GPU `HOST_VISIBLE` mapped memory.

```mermaid
flowchart LR
    Host["Host Coordinator (role=0, Zero-Copy Opaque Router)"]
    Agent["Island Agent (Accord Control Ext., op=32..35)"]
    Head["Head Stage (role=1, layers 0..L1, In-Place Embed)"]
    Stage["Middle Stage(s) (role=2, layers L1..L2, Contiguous Trunk + Taps)"]
    Tail["Tail Stage (role=3, layers L2..N, Trunk + TailOutput StageOutputStep)"]

    Host <-->|"PairInit/Accept, AgentRpc, SliceChunk"| Agent
    Host <-->|"Prefill/Forward (op 5,6), optional LeaderChatPrepare (op 16)"| Head
    Host <-->|"Opaque Prefill/Forward (op 5,6)"| Stage
    Host <-->|"Opaque Prefill/Forward (op 5,6), StageOutputStep (op 23)"| Tail
    Head -.->|"Optional Direct Edge (tcp:// or shm://)"| Stage
    Stage -.->|"Optional Direct Edge (tcp:// or shm://)"| Tail
```

---

## 2. Conventions, Transport & 24-Byte Authenticated Framing

### 2.1 Normative Conventions & Primitive Encodings

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHOULD**, and **MAY** in this specification are to be interpreted as described in RFC 2119.

- **Byte Order**: All multi-byte integer scalars (`u16`, `u32`, `u64`, `i16`) and floating-point scalars (`f16`, `bf16`, `f32`) **MUST** be encoded in **Little-Endian (LE)** two's-complement / IEEE format, except internal SHA-256 bit-length padding as mandated by FIPS 180-4.
- **Floating-Point Numbers**:
  - `f32`: IEEE 754 binary32 (`4` bytes LE).
  - `f16`: IEEE 754 binary16 (`2` bytes LE: `1` sign bit, `5` exponent bits, `10` mantissa bits; `FP16_MAX_FINITE = 65504.0`).
  - `bf16`: Brain Floating Point (`2` bytes LE: `1` sign bit, `8` exponent bits, `7` mantissa bits; upper 16 bits of IEEE 754 binary32 with round-to-nearest-even).
  - Any `NaN`, `+Inf`, or `-Inf` in activation tensors or sampling scalars **MUST** be rejected by both encoders and decoders (`WireErrorCode::NonFiniteData`).
- **Booleans (`bool`)**: Encoded as a single `u8` where `0x00 = false` and `0x01 = true`. Decoders **MUST** reject `0x02..=0xFF` as a protocol violation.
- **Strings & JSON**: Length-prefixed strings carry raw UTF-8 bytes without NUL terminators. JSON control payloads (`LeaderChatPrepare`, `AgentRpc`, `PairInit`, `PairAccept`) **MUST** be valid UTF-8 JSON objects.
- **Transports**: `ACRD v1` runs over any reliable, ordered, bidirectional byte stream (`TCP`, `AF_UNIX` `SOCK_STREAM`) or framed shared-memory slot (`shm://`). TCP implementations **SHOULD** set `TCP_NODELAY = 1` to prevent Nagle coalescing delays.

### 2.2 Canonical Protocol Constants

| Constant | Value | Description |
| :--- | :--- | :--- |
| `ACRD_REQ_MAGIC` | `"ACRD"` (`0x41 0x43 0x52 0x44`) | Initiator -> Responder request magic |
| `ACRD_RSP_MAGIC` | `"ACRR"` (`0x41 0x43 0x52 0x52`) | Responder -> Initiator response magic |
| `ACRD_VERSION` | `1` (`u16`) | Wire framing protocol version |
| `AUTH_PROTOCOL_VERSION` | `1` (`u16`) | Mutual authentication handshake version |
| `HEADER_BYTES` | `24` | Fixed `FrameHeader` byte size |
| `MAC_BYTES` | `32` | Fixed trailing authentication tag byte size |
| `OP_HEADER_BYTES` | `32` | Universal `OpHeader` byte size |
| `TAP_DESC_BYTES` | `16` | Fixed `TapDescriptor` byte size |
| `NO_PENDING_TOKEN` | `0xFFFF_FFFF` (`u32::MAX`) | Sentinel indicating no pending token |
| `RESET_ALL_SLOTS` | `0xFFFF` (`u16::MAX`) | Sentinel `slot_id` resetting all slots in `ResetSession` |
| `MAX_PEER_ID_BYTES` | `128` | Maximum UTF-8 byte length of peer identifiers |
| `MAX_OWNED_TAPS` | `64` | Maximum tap descriptors/blocks per stage or frame |
| `MAX_AUX_BLOCKS` | `32` | Maximum `AuxBlock` entries per frame |
| `MAX_ERROR_MSG_BYTES` | `4,096` | Maximum UTF-8 byte length in `ErrorRsp` |
| `MAX_LEADER_CHAT_BYTES` | `2,097,152` (`2 MiB`) | Maximum `LeaderChatPrepare` JSON payload |
| `MAX_LEADER_RECENT_TOKENS` | `4,096` | Maximum repetition-penalty token history length |
| `MAX_LEADER_PIECE_BYTES` | `4,096` | Maximum detokenized byte piece per emitted token |
| `MAX_TOP_LOGPROBS` | `16` | Maximum top-K log-probability entries per emitted token |
| `EXPERT_PROTOCOL_VERSION` | `1` (`u32`) | Expert Fabric payload protocol version (`ExpertHelloReq/Rsp`) |
| `MAX_EXPERT_HELLO_FORMATS` | `256` | Maximum format IDs advertised in `ExpertHelloRsp` |
| `MAX_EXPERT_LAYERS` | `4,096` | Maximum model layers accepted in `ExpertAssignReq` |
| `MAX_EXPERT_ASSIGNMENTS_PER_FRAME` | `65,536` | Maximum `(layer_id, expert_id)` entries per `ExpertAssignReq` frame |
| `MAX_EXPERT_LOAD_ITEMS_PER_FRAME` | `4,096` | Maximum expert weight items per `ExpertLoadReq` frame |
| `MAX_EXPERT_LOAD_FRAME_BYTES` | `67,108,864` (`64 MiB`) | Maximum `ExpertLoadReq` payload bytes |
| `MAX_EXPERT_EVAL_ACTIVE_TOKENS` | `1,024` (`u16`) | Maximum deduplicated active tokens per `ExpertEvalReq` (and `n_out_rows` in `ExpertEvalRsp`) |
| `MAX_EXPERT_EVAL_PAIRS` | `8,192` (`u16`) | Maximum `(active_tok_idx, expert_id)` evaluation pairs per `ExpertEvalReq` |
| `MAX_EXPERT_N_EMBD` | `65,536` (`u32`) | Maximum embedding dimension supported by Expert Fabric frames |
| `MAX_AGENT_RPC_BYTES` | `1,048,576` (`1 MiB`) | Maximum `AgentRpc` JSON payload |
| `SLICE_CHUNK_HEADER_BYTES` | `8` | Fixed `offset: u64` header size in `SliceChunk` |
| `MAX_SLICE_CHUNK_BYTES` | `4,194,304` (`4 MiB`) | Maximum slice data bytes per `SliceChunk` (+ `8 B` offset) |
| `MAX_PAIR_FRAME_BYTES` | `16,384` (`16 KiB`) | Maximum `PairInit` / `PairAccept` JSON payload |
| `MAX_AUX_TOTAL_BYTES` | `16,777,216` (`16 MiB`) | Maximum aggregate `AuxBlock` `data` bytes per frame |
| `MAX_FRAME_PAYLOAD_BYTES` | `268,435,456` (`256 MiB`) | Hard `u32`-safe ceiling on any single `ACRD v1` frame payload |

### 2.3 Signed Wire Frame Envelope & Strict Stream EOF Rules

Every stream-framed `ACRD v1` message (TCP / `AF_UNIX`, including pre-authentication handshake and pairing frames) consists of three contiguous segments (experimental same-host `shm://` slots transfer raw payloads directly behind `ShmSlotHeader` without `FrameHeader` or the 32 B MAC trailer; see §5.4):

```text
+-----------------------+------------------------------------+------------------------------+
|  FrameHeader (24 B)   |  Payload (N Bytes)                 |  Auth Trailer (32 B MAC)     |
+-----------------------+------------------------------------+------------------------------+
 0                    24 24                              24+N 24+N                     56+N
```

- The minimum valid wire frame (`payload_len = 0`) is `56` bytes (`24 + 0 + 32`).
- **Strict Stream EOF Semantics**:
  1. **Clean EOF**: An underlying stream returning `0` bytes at **byte offset `0`** of a new `FrameHeader` indicates an orderly connection close.
  2. **Truncated Frame Error (`UnexpectedEof`)**: If EOF occurs after reading `1..=23` bytes of `FrameHeader`, anywhere inside `payload_len` bytes of payload, or anywhere inside the `32`-byte trailing tag, the receiver **MUST** fail with `UnexpectedEof` and discard the partial frame.

### 2.4 `FrameHeader` Layout (`24` Bytes LE)

| Byte Offset | Size | Field | Type | Normative Requirement |
| :--- | :--- | :--- | :--- | :--- |
| `0..4` | `4 B` | `magic` | `[u8; 4]` | `"ACRD"` for Initiator -> Responder requests; `"ACRR"` for Responder -> Initiator responses. Any mismatch **MUST** abort the connection. |
| `4..6` | `2 B` | `version` | `u16` | **MUST** equal `1` (`ACRD_VERSION`). |
| `6..8` | `2 B` | `op` | `u16` | `WireOp` discriminant (§4). Unknown values **MUST** be rejected prior to allocation. |
| `8..12` | `4 B` | `flags` | `u32` | Frame bitflags (§2.5). Under `SecurityProfile::TrustedBus (0)`, `(flags & !0x0000_007F)` **MUST** equal `0`. |
| `12..16` | `4 B` | `payload_len` | `u32` | Byte length of the payload body (excludes `24 B` header and `32 B` trailer). Validated against `FrameBounds` (`<= MAX_FRAME_PAYLOAD_BYTES`) **before** buffer allocation (§2.6). |
| `16..24` | `8 B` | `frame_seq` | `u64` | **MUST** be `0` on pre-auth frames (`AuthInit`, `AuthReply`, `PairInit`, `PairAccept`, and pairing `ErrorRsp`). Starts at `0` in each direction after authentication and increments by `+1` per frame. |

### 2.5 `FrameHeader::flags` Layout (`ALLOWED_WIRE_FLAGS = 0x0000_007F`)

`ACRD v1` unifies wire data-type signaling into the low nibble (`bits 0..3`) of `FrameHeader::flags`, assigns `bits 4..6` to structural modifiers, and reserves `bit 7` (`0x80`) for future opt-in Secure Mode:

| Bits / Mask | Constant | Description |
| :--- | :--- | :--- |
| `bits 0..3` (`0x0000_000F`) | `DTYPE_FLAG_MASK` | Encodes `WireDType` as an integer `0..=4`:<br/>`0 = None`, `1 = F32`, `2 = Bf16`, `3 = F16`, `4 = Q8_0`.<br/>Values `5..=15` are reserved and **MUST** be rejected in `v1.0`. |
| `bit 4` (`0x0000_0010`) | `FLAG_HAS_ROLLBACK` | `ForwardWindow` / `StageOutputStep` request carries `rollback_tokens > 0` (forbidden on all other ops and all responses). |
| `bit 5` (`0x0000_0020`) | `FLAG_HAS_TOKEN_IDS` | `PrefillChunk` / `ForwardWindow` / `StageOutputStep` request carries `token_ids: u32[n_tokens]` (required on `StageOutputStep` requests; forbidden on responses and other ops, including `FinalizeTurn` which uses `flush_pending_token`). |
| `bit 6` (`0x0000_0040`) | `FLAG_HAS_AUX` | Frame carries non-empty `AuxBlock` list (`PrefillChunk` / `ForwardWindow` / `StageOutputStep` requests & responses). |
| `bit 7` (`0x0000_0080`) | `FLAG_RESERVED_SECURE` | **MUST** be `0` in `ACRD v1.0` (`SecurityProfile::TrustedBus = 0`). Reserved for future opt-in encrypted transport profiles (`SecurityProfile >= 1`). |
| `bits 8..31` (`0xFFFF_FF00`) | *(Reserved)* | **MUST** be `0` (`(flags & !0x0000_007F) != 0` **MUST** fail closed in `v1.0`). |

**Per-Opcode Flag Discipline**:
1. **`PrefillChunk (5)` & `ForwardWindow (6)` Requests**: `dtype = flags & 0x0F` **MUST** be a valid `WireDType` (`0..=4`). If `dtype == None (0)`, `FLAG_HAS_TOKEN_IDS (0x20)` **MUST** be set (in-place `Head` embedding). `FLAG_HAS_ROLLBACK (0x10)` is permitted **only** on `ForwardWindow` requests (`rollback_tokens > 0` iff `FLAG_HAS_ROLLBACK` is set). `FLAG_HAS_AUX (0x40)` is optional.
2. **`PrefillChunk (5)` & `ForwardWindow (6)` Responses (`ActivationRsp`)**: `FLAG_HAS_ROLLBACK` and `FLAG_HAS_TOKEN_IDS` **MUST** be `0`; `FLAG_HAS_AUX` is optional. On `ForwardWindow (6)` responses, `dtype = flags & 0x0F` **MUST** be non-`None` (`1..=4`). On `PrefillChunk (5)` responses, `dtype` **MUST** be `1..=4` unless `OP_FLAG_NO_HIDDEN_OUT (0x10)` is set in `OpHeader::op_flags`, in which case `dtype` **MUST** be `None (0)` with `out_rows == 0` and `hidden_len == 0`.
3. **`FinalizeTurn (7)` Requests & Responses**: `FLAG_HAS_ROLLBACK | FLAG_HAS_TOKEN_IDS | FLAG_HAS_AUX` **MUST** be `0`. `dtype = flags & 0x0F` is `None (0)` when no encoded activation row is carried (unflushed turn or `Head` in-place flush via `flush_pending_token != NO_PENDING_TOKEN`, never `FLAG_HAS_TOKEN_IDS`) and `1..=4` when carrying a `[1, row_width]` activation row.
4. **`StageOutputStep (23)`**: Request **MUST** set `FLAG_HAS_TOKEN_IDS (0x20)` and a valid `dtype = flags & 0x0F` (`0 = None` for single-stage `N == 1` in-place embedding, or `1..=4` for upstream hidden input), plus optional `FLAG_HAS_ROLLBACK` (`rollback_tokens > 0`) and `FLAG_HAS_AUX` (`!aux.is_empty()`). Response **MUST** satisfy `(flags & !FLAG_HAS_AUX) == 0` (`dtype == None (0)`, `FLAG_HAS_ROLLBACK | FLAG_HAS_TOKEN_IDS == 0`, and `FLAG_HAS_AUX` set iff `!aux_out.is_empty()`).
5. **`ExpertEval (27)` Requests & Responses**: `(flags & !DTYPE_FLAG_MASK) == 0` (`FLAG_HAS_ROLLBACK | FLAG_HAS_TOKEN_IDS | FLAG_HAS_AUX` **MUST** be `0`), and `dtype = flags & 0x0F` **MUST** be non-`None` (`1..=4`).
6. **All Other Control / Handshake / Pairing / Expert Setup Opcodes**: `ExpertHello (24)`, `ExpertAssign (25)`, `ExpertLoad (26)`, and all remaining control, handshake, and pairing opcodes **MUST** set `flags == 0`. (Reserved opcodes `17..=22` **MUST** be rejected as unknown opcodes.)

### 2.6 Pre-Allocation Payload Bounds (`FrameBounds`)

To prevent memory-exhaustion Denial-of-Service from malformed or malicious `payload_len` fields, every receiver **MUST** validate `hdr.payload_len <= max_payload_bytes(op, is_request, flags)` immediately after decoding the 24-byte `FrameHeader` and **strictly before** resizing or allocating any payload buffer.

Let `hidden_dim >= 1`, `hc_n >= 1`, `row_width = max(1, hc_n) * hidden_dim`, `max_tap_width = row_width`, `max_chunk >= 1`, `max_window >= 1`, and `max_owned_taps <= 64`. Every computed bound is clamped to **`min(raw_bound, MAX_FRAME_PAYLOAD_BYTES)` (`256 MiB`)**, guaranteeing `u32` safety without wraparound. Prior to `HelloReady`, channels initialize with `FrameBounds::handshake_only()` (`hidden_dim = 32, hc_n = 1, max_chunk = 1, max_window = 1, max_owned_taps = 0`). Standalone Expert Fabric workers (`op = 24..=27`) use `FrameBounds::expert_worker()`, which aliases `FrameBounds::handshake_only()`:

| Opcode | Pre-Allocation `max_payload_bytes` Upper Bound (before `min(..., 256 MiB)`) |
| :--- | :--- |
| `Ping (1)` | `256` B |
| `AuthInit (2)` / `AuthReply (3)` | `1,024` B |
| `HelloReady (4)` | Req `0` B / Rsp `114 + 64 * 4 = 370` B |
| `PrefillChunk (5)` | Let `T = max_chunk`, `q = dtype(flags)`, `M = 32 + 12 + max_owned_taps * 16 + ((flags & FLAG_HAS_TOKEN_IDS != 0) ? 4 * T : 0)`, `A = (flags & FLAG_HAS_AUX != 0) ? MAX_AUX_SECTION_BYTES : 0` (`16,777,860` B).<br/>**Req (`q == None`)**: `M + A`<br/>**Req (`q != None`)**: `align_up_64(M + 4) + encoded_bytes(q, T, row_width) + A`<br/>**Rsp**: `64 + ((q == None) ? 0 : encoded_bytes(q, T, row_width)) + max_owned_taps * (20 + T * max_tap_width * 4) + A` |
| `ForwardWindow (6)` | Identical to `PrefillChunk` with `T = max_window` and `+4` B in Request `M` (`rollback_tokens: u32`; Rsp requires `q != None`). |
| `FinalizeTurn (7)` | Fixed `44` B (Req) / `41` B (Rsp) `+ ((q == None) ? 0 : encoded_bytes(q, 1, row_width))` |
| `SaveState (8)` | Req `80` B / Rsp `81` B |
| `RestoreState (9)` | Req `72` B / Rsp `73` B |
| `ResetSession (12)` | Req `33` B / Rsp `34` B |
| `Shutdown (13)` | `32` B (`OP_HEADER_BYTES`) |
| `LeaderChatPrepare (16)` | `2,097,152` B (`2 MiB`) |
| `17..=22` *(Reserved)* | Rejected prior to allocation (unassigned reserved opcodes) |
| `StageOutputStep (23)` | Let `T = max(max_chunk, max_window)`, `q = dtype(flags)`, `A = (flags & FLAG_HAS_AUX != 0) ? MAX_AUX_SECTION_BYTES : 0`, `taps_total = min(MAX_OWNED_TAPS * (20 + T * max_tap_width * 4), MAX_FRAME_PAYLOAD_BYTES)` (`MAX_OWNED_TAPS = 64`), `M = 84 + 4096 * 4 + 4 * T + 4 + taps_total`.<br/>**Req (`q == None`)**: `M + A`<br/>**Req (`q != None`)**: `align_up_64(M + 4) + encoded_bytes(q, T, row_width) + A`<br/>**Rsp**: `48 + max_window * (12 + 4096 + 16 * 8) + 4 * max_window + A` |
| `ExpertHello (24)` | Req `8` B / Rsp `32 + 256 * 4 = 1,056` B |
| `ExpertAssign (25)` | Req `36 + 32 + 4096 * 16 + 65536 * 4 = 327,748` B / Rsp `24 + 8 + 8192 = 8,224` B |
| `ExpertLoad (26)` | Req `67,108,864` B (`64 MiB`, `MAX_EXPERT_LOAD_FRAME_BYTES`) / Rsp `24` B |
| `ExpertEval (27)` | Let `q = dtype(flags)` (`1..=4`). Req `align_up_64(24 + 8192 * 8) + encoded_bytes(q, 1024, 65536)` / Rsp `64 + encoded_bytes(q, 1024, 65536)` |
| `AgentRpc (32)` | `1,048,576` B (`1 MiB`) |
| `SliceChunk (33)` | `8 + 4,194,304 = 4,194,312` B (`8 B` `offset` + `4 MiB` data) |
| `PairInit (34)` / `PairAccept (35)` | `16,384` B (`16 KiB`) |
| `ErrorRsp (255)` | `30 + 4,096 = 4,126` B |

*(Note: `MAX_AUX_SECTION_BYTES = 4 + 32 * 20 + 16,777,216 = 16,777,860` B (`16 MiB + 644 B` total section size) enforces a strict `16 MiB` cap on aggregate `AuxBlock` `data` bytes per frame, and checked `usize` arithmetic rejects any overflow before clamping to `MAX_FRAME_PAYLOAD_BYTES = 256 MiB`.)*

---

## 3. Single-Pass Mutual Handshake, `SecurityProfile` & Pairing

### 3.1 Connection Enumerations (`EdgeKind`, `StageRole`, `SecurityProfile`)

| Enum | Value (`u8`) | Identifier | Semantics |
| :--- | :--- | :--- | :--- |
| `EdgeKind` | `1` | `HostToWorker` | Control/inference channel from `Host` to a Stage Worker or Island Agent |
| `EdgeKind` | `2` | `StageToStageTcp` | Direct upstream-to-downstream stage pipeline edge over TCP *(defined in `accord-wire`; `DirectRing` routing is not yet wired in `ClusterCoordinator`)* |
| `EdgeKind` | `3` | `StageToStageShm` | Direct upstream-to-downstream same-host shared-memory (`shm://`) edge *(defined in `accord-wire`; `DirectRing` routing is not yet wired in `ClusterCoordinator`)* |
| `StageRole` | `0` | `Host` | Cluster coordinator and HTTP/SSE gateway |
| `StageRole` | `1` | `Head` | Stage `0` (`[0, L1)`), holding input token embeddings (and output head / drafter in single-stage `N == 1`) |
| `StageRole` | `2` | `Stage` | Intermediate trunk stage (`[Lk, Lk+1)`), or final stage (`stage_id == N - 1`) in `HeadOutput` mode |
| `StageRole` | `3` | `Tail` | Final trunk stage (`[Lm, N)`), holding final normalization, output head, and optional native drafter (`TailOutput`) |
| `SecurityProfile` | `0` | `TrustedBus` | Canonical `v1.0` profile: 1-RTT mutual `HMAC-SHA256` authentication + directional 32B frame MAC over trusted LAN / VPN overlay (`FLAG_RESERVED_SECURE == 0`) |
| `SecurityProfile` | `1..=255` | *(Reserved)* | Reserved for future opt-in Secure Mode profiles (e.g., ECDHE + AEAD); **MUST** be rejected by `v1.0` decoders |

### 3.2 Single-Pass Mutual Handshake (`AuthInit` / `AuthReply`)

Before any authenticated operation may execute, Initiator and Responder possessing a non-empty pre-shared `shared_secret` (typically a 32-byte random edge secret) **MUST** complete a 1-RTT mutual challenge-response handshake. `ACRD v1` binds domain-separated tags directly over the 24-byte `FrameHeader`, payload, and transcript in a single pass.

```mermaid
sequenceDiagram
    participant I as Initiator (Host)
    participant R as Responder (Stage Worker)

    Note over I,R: Pre-Auth Handshake Phase (frame_seq = 0, flags = 0)
    I->>R: ACRD op=AuthInit(2) [AuthInit_payload] + Tag("ACRD-1.0-AUTH-INIT")
    Note right of R: Verify Outer HMAC first, then PeerCredentialPolicy & ReplayGuard (close TCP immediately on any failure)
    Note right of R: Generate CSPRNG nonce_r != nonce_i and derive 2 directional SessionKeys
    R->>I: ACRR op=AuthReply(3) [AuthInit_payload || nonce_r] + Tag("ACRD-1.0-AUTH-REPLY")
    Note left of I: Verify echoed fields, nonces, Outer HMAC, and derive 2 directional SessionKeys

    Note over I,R: Authenticated Phase (tx_seq / rx_seq = 0, 1, 2, ...)
    I->>R: ACRD op=HelloReady(4), seq=0 [0 B]
    R->>I: ACRR op=HelloReady(4), seq=0 [ReadyAck]
```

#### `AuthInit` (`op = 2`, Request, `flags = 0`, `frame_seq = 0`)

`AuthInit_payload` (`42 + len(initiator_id) + len(responder_id)` bytes):

| Offset | Size | Field | Type | Validation Rule |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | `2 B` | `protocol_ver` | `u16` | **MUST** equal `1` (`AUTH_PROTOCOL_VERSION`) |
| `2` | `1 B` | `edge_kind` | `u8` | Valid `EdgeKind` (`1..=3`) |
| `3` | `1 B` | `initiator_role` | `u8` | Valid `StageRole` (`0..=3`) |
| `4` | `1 B` | `responder_role` | `u8` | Valid `StageRole` (`0..=3`) |
| `5` | `1 B` | `security_profile` | `u8` | **MUST** equal `0` (`SecurityProfile::TrustedBus`) in `v1.0` (`1..=255` reserved) |
| `6..8` | `2 B` | `init_id_len` | `u16` | `1..=128` (`MAX_PEER_ID_BYTES`) |
| `8..8+I` | `I B` | `initiator_id` | `UTF-8` | Non-empty valid UTF-8 initiator identifier |
| `8+I..10+I` | `2 B` | `resp_id_len` | `u16` | `1..=128` (`MAX_PEER_ID_BYTES`) |
| `10+I..10+I+R` | `R B` | `responder_id` | `UTF-8` | Non-empty valid UTF-8 responder identifier |
| `10+I+R..42+I+R` | `32 B` | `nonce_i` | `[u8; 32]` | Initiator CSPRNG nonce; **MUST NOT** be all-zero `[0u8; 32]` |

- **Outer 32-Byte Frame Trailer**:
  ```text
  auth_init_tag = HMAC-SHA256(shared_secret, b"ACRD-1.0-AUTH-INIT" || header_24b || AuthInit_payload)
  ```
- **Responder Verification & Silent Fail-Closed Rule**:
  1. Verify `auth_init_tag` in constant time (`ct_eq_32`) **before** trusting untrusted payload fields.
  2. Decode `AuthInit_payload` and validate `PeerCredentialPolicy`:
     - `responder_id == policy.expected_responder_id`
     - `responder_role == policy.expected_responder_role`
     - `edge_kind == policy.expected_edge_kind`
     - `security_profile >= policy.min_security_profile`
     - If `policy.allowed_initiator_id` is set, `initiator_id` **MUST** match it.
     - `initiator_role` **MUST** be listed in `policy.allowed_initiator_roles`. *(With per-key role separation—distinct per-edge secrets whose policy excludes `StageRole::Host`—a compromised worker credential cannot authenticate as `Host`; if a leaked key itself permits `StageRole::Host`, role checks alone cannot block impersonation.)*
  3. Verify `(initiator_id, nonce_i)` against `ReplayGuard` (bounded FIFO/LRU cache, default capacity `4,096` entries; minimum `16`). Reject duplicate `(initiator_id, nonce_i)` pairs and record unseen pairs.
  4. **No Pre-Auth Handshake `ErrorRsp`**: On any `AuthInit` validation failure, the Responder **MUST** immediately close the transport connection without sending an `ErrorRsp` frame (since no session MAC key exists yet, avoiding unauthenticated error-oracle leakage).

#### Handshake Transcript & `AuthReply` (`op = 3`, Response, `flags = 0`, `frame_seq = 0`)

Responder generates a 32-byte CSPRNG `nonce_r` such that `nonce_r != [0u8; 32]` and `nonce_r != nonce_i`, then constructs the canonical handshake transcript:

```text
transcript        = b"ACRD-1.0-HANDSHAKE" || AuthInit_payload || nonce_r
AuthReply_payload = AuthInit_payload || nonce_r
auth_reply_tag    = HMAC-SHA256(shared_secret, b"ACRD-1.0-AUTH-REPLY" || header_24b || AuthReply_payload || transcript)
```

- **Initiator Verification Steps**:
  1. Verify `AuthReply_payload` length (`len(AuthInit_payload) + 32`), verify that the prefix `AuthReply_payload[0..len(AuthInit_payload)]` matches the transmitted `AuthInit_payload` byte-for-byte (including `security_profile` and `nonce_i`), and verify `nonce_r != [0u8; 32]` and `nonce_r != nonce_i`.
  2. Reconstruct `transcript` and verify `auth_reply_tag` in constant time (`ct_eq_32`).

### 3.3 Directional `SessionKeys` Derivation & Monotonic `frame_seq`

Both peers derive two independent directional 256-bit MAC keys from `shared_secret` and `transcript`:

```text
k_c2s = HMAC-SHA256(shared_secret, transcript || b"mac-c2s")   // Initiator -> Responder MAC key
k_s2c = HMAC-SHA256(shared_secret, transcript || b"mac-s2c")   // Responder -> Initiator MAC key
```

- Both directions start post-handshake framing at **`frame_seq = 0`** (`tx_seq = 0`, `rx_expected_seq = 0`) and increment independently by `+1` per frame.
- Any inbound frame with `hdr.frame_seq != rx_expected_seq` **MUST** be rejected immediately (preventing replay, drop, reorder, or reflection).
- If `tx_seq == u64::MAX` or `rx_expected_seq == u64::MAX`, the channel **MUST** fail closed rather than wrapping around to `0`, requiring a fresh handshake.
- Implementations **SHOULD** overwrite both 32-byte session keys with volatile zeroes upon channel drop.

### 3.4 Post-Auth Frame Protection (`TrustedBus`) & Future Opt-In Secure Mode Hook

1. **`SecurityProfile::TrustedBus (0)` (Canonical `ACRD v1.0`)**:
   - `FLAG_RESERVED_SECURE (0x80)` **MUST** be `0` on every frame (inbound frames with `(flags & 0x80) != 0` **MUST** be rejected).
   - Payloads travel unencrypted so GPU `HOST_VISIBLE` staging buffers and CPU SIMD codecs avoid unnecessary memory passes; every stream frame is authenticated by its 32-byte directional trailer:
     ```text
     trailer_32b = HMAC-SHA256(mac_key, header_24b || payload)
     ```
     where `mac_key` is `k_c2s` for `Initiator -> Responder` and `k_s2c` for `Responder -> Initiator`. Decoders **MUST** verify `trailer_32b` in constant time (`ct_eq_32`) before parsing payload contents. *(By contrast, experimental `shm://` slots via `ShmSlotChannel` omit per-frame HMAC trailers and rely on OS shared-memory permissions/DACL and `(plan_epoch, slot_use_seq)` CAS transitions; `StageTransport::Shm` is not yet wired into `ClusterCoordinator` activation routing.)*
   - **Confidentiality Boundary**: Operators traversing untrusted networks (public Internet, shared Wi-Fi, multi-tenant cloud VPCs) **MUST** run `ACRD` inside an encrypted network tunnel (such as WireGuard or Tailscale).
   - **Host Privilege & Single-Slot Exclusion**: Under the reference Accord Agent extension (`op = 32..35`), a paired `Host` has authority to launch trusted engine plugins on the worker (operators **MUST** pair only with trusted Hosts, or tighten shared workers via worker-local `accept_remote_engine_args = false` and `allowed_model_dirs`). A cross-Host `BUSY` error enforces single-slot VRAM/RAM exclusion and is not a security isolation boundary between Hosts.
2. **Future Opt-In Secure Mode Reservation (`SecurityProfile = 1..=255`, `FLAG_RESERVED_SECURE = 0x80`)**:
   - Byte offset `5` (6th byte) of `AuthInit`/`AuthReply` (`security_profile`), `PeerCredentialPolicy::min_security_profile`, `FrameHeader::flags` bit `0x80`, and `ReadyAck::capabilities` provide dedicated negotiation hooks so a future minor revision can introduce an opt-in full-encryption profile (e.g., ephemeral X25519 forward secrecy + full-frame AEAD) without altering any `ACRD v1` header or envelope layout.

### 3.5 Session-Scoped Pairing Protocol (`PairInit` / `PairAccept`)

Unpaired nodes on a trusted private LAN may establish a long-lived 256-bit `island_secret` using a **session-fixed 8-character pairing code** (`XXXX-XXXX`, drawn from the 31-character alphabet `23456789ABCDEFGHJKMNPQRSTUVWXYZ`, excluding the 5 visually ambiguous characters `0/O/1/I/L`, case-insensitive and hyphen-optional on input). One fresh code stays valid for the duration of an `accord link open` session so multiple peers can pair cleanly, while each accepted peer receives its own unique random 256-bit `island_secret` and fresh `server_nonce` (protected by a 5-attempt lockout, 500 ms failure backoff, `client_nonce` replay rejection, and a default 5-minute window timeout). For untrusted networks, operators **MUST** run `accord link` inside an encrypted tunnel (such as WireGuard/Tailscale) or pre-provision `0600` local keystores out of band. *(Security note: 8-char pairing code + 65,536-round HMAC defends against online brute-force and accidental misconnection, NOT offline brute-force of a recorded LAN capture, and formal zero-knowledge PAKE such as SPAKE2/CPace is not implemented — pairing MUST run on a trusted private LAN or an encrypted tunnel such as WireGuard/Tailscale.)* Pairing frames run over dedicated unauthenticated pairing connections (`op = 34`, `op = 35`, or pairing `ErrorRsp = 255` on failure; `frame_seq = 0`, `flags = 0`, hard pre-auth payload cap `16 KiB`). Pre-authentication `ErrorRsp (255)` is permitted **only** on pairing connections (signed with `b"ACRD-1.0-PAIR-WIRE"`).

1. **Outer Wire Integrity Tag**: Signed with fixed wire key `b"ACRD-1.0-PAIR-WIRE"`:
   `HMAC-SHA256(b"ACRD-1.0-PAIR-WIRE", header_24b || payload)`.
2. **Code Normalization (`normalize_pairing_code`)**: Strip all Unicode whitespace characters and ASCII hyphens `'-'`. If the resulting length is `<= 32` bytes, convert ASCII lowercase letters to uppercase; if `> 32` bytes (long enrollment token), preserve case.
3. **65,536-Round Key Stretching (`stretch_pairing_key`, `PAIR_KDF_ITERS = 65_536`)**:
   ```text
   key = HMAC-SHA256(code_norm_utf8, b"ACRD-1.0-PAIR-KDF" || client_nonce)
   for round in 0u32 .. 65536:
       key = HMAC-SHA256(key, client_nonce || round.to_le_bytes())
   ```
4. **Directional Secret Masking (`xor_mask_secret_32`)**:
   ```text
   pad = HMAC-SHA256(stretched_key, b"ACRD-1.0-PAIR-PAD" || client_nonce || server_nonce)
   masked_island_secret[i] = island_secret[i] ^ pad[i]   // for i in 0..32
   ```
5. **Length-Prefixed Binary HMAC Transcripts & Hex JSON Fields**:
   To prevent delimiter collisions (for example, Windows drive colons `C:\...` inside `cache_dir` or IPv6 addresses), all variable-length fields in the pairing MAC transcripts are prefixed with their `u32` Little-Endian byte length (`u32_lp(bytes) = (len as u32).to_le_bytes() || bytes`), and all 32-byte nonces, MACs, and masked secrets are serialized as **64-character lowercase hexadecimal strings** in JSON:
   - **`PairInitPayload` (`op = 34`, UTF-8 JSON `<= 16 KiB`)**:
     ```json
     {
       "host_id": "host_main",
       "desired_island_id": "edge_minipc",
       "agent_listen_port": 30550,
       "agent_hardware_json": "{...}",
       "client_nonce": "<64-char-hex>",
       "auth_mac": "<64-char-hex>"
     }
     ```
     *(Optional fields `desired_island_id`, `agent_listen_port`, and `agent_hardware_json` may be `null` or omitted; when absent, `desired_island_id` / `agent_hardware_json` hash as `u32_lp(b"")` and `agent_listen_port` hashes as `0u16.to_le_bytes()`.)*
     ```text
     auth_mac = HMAC-SHA256(
         stretched_key,
         b"ACRD-1.0-PAIR-INIT"
         || u32_lp(host_id_utf8)
         || u32_lp(desired_island_id_or_empty_utf8)
         || (agent_listen_port ?? 0u16).to_le_bytes()
         || u32_lp(agent_hardware_json_or_empty_utf8)
         || client_nonce_32b
     )
     ```
   - **`PairAcceptPayload` (`op = 35`, UTF-8 JSON `<= 16 KiB`)**:
     ```json
     {
       "host_id": "host_main",
       "island_id": "edge_minipc",
       "cache_dir": "/var/cache/accord",
       "hardware_json": "{...}",
       "server_nonce": "<64-char-hex>",
       "masked_island_secret": "<64-char-hex>",
       "confirm_mac": "<64-char-hex>"
     }
     ```
     ```text
     confirm_mac = HMAC-SHA256(
         stretched_key,
         b"ACRD-1.0-PAIR-ACCEPT"
         || u32_lp(host_id_utf8)
         || u32_lp(island_id_utf8)
         || u32_lp(cache_dir_utf8)
         || u32_lp(hardware_json_utf8)
         || client_nonce_32b
         || server_nonce_32b
         || island_secret_32b
     )
     ```

### 3.6 Deterministic Cryptographic Test Vector (`SecurityProfile::TrustedBus = 0`)

Implementations in other languages **SHOULD** verify exact bit-level parity against the golden handshake and framing vector below (verified in `accord-wire` unit tests):
- `shared_secret` = ASCII `"accord-golden-interop-secret-v1"` (`31` bytes; note: below the `32`-byte `accord-wire-c` C-ABI raw-secret minimum, so it cannot be passed directly through C-ABI)
- `protocol_ver = 1`, `edge_kind = 1` (`HostToWorker`), `initiator_role = 0` (`Host`), `responder_role = 3` (`Tail`), `security_profile = 0` (`TrustedBus`)
- `initiator_id` = `"host_0"`, `responder_id` = `"stage_2"`
- `nonce_i` = `[0x11; 32]`, `nonce_r` = `[0x22; 32]`

- `AuthInit_payload` (`55 B` hex):
  `0100010003000600686f73745f30070073746167655f321111111111111111111111111111111111111111111111111111111111111111`
- `AuthInit` `header_24b` (`hex`): `414352440100020000000000370000000000000000000000`
- `AuthInit` 32B Trailer (`hex`): `0f94478af4056e079832e27db44b8e832692a7950a5a22fd26316111c9cfd5a3`
- `AuthReply` `header_24b` (`hex`): `414352520100030000000000570000000000000000000000`
- `AuthReply` 32B Trailer (`hex`): `775e91cde7948b0e3e12ba43a0092ffe53f500bde2670b558c94a21859793d09`
- Derived `k_c2s` (`hex`): `a73afc0ceef3ec2225b9a14e104d4b5866306fe1efc2f01c4d37e806ef6c81ba`
- Derived `k_s2c` (`hex`): `34e0a39736442205a2671d78da5022b0e1f7ef22aa1f286c7de98c916f6e3394`
- Post-Auth `Ping (op=1, flags=0, seq=0)` with payload `"golden-frame"` (`12 B`):
  - `header_24b` (`hex`): `4143524401000100000000000c0000000000000000000000`
  - 32B MAC Trailer (`hex`): `055092a3639e5cd41df39dcc55a647da461d52da174afd98d6132a612c711a18`

---

## 4. Opcode Catalog & Role-Based Authorization Matrix

Pre-authentication connections are strictly partitioned by context:
- **Standard Handshake Connections**: **MUST** accept only `AuthInit (2)` as a request and `AuthReply (3)` as a response; any failure **MUST** drop the connection immediately without `ErrorRsp`.
- **Unauthenticated Pairing Connections**: **MUST** accept only `PairInit (34)` as a request and `PairAccept (35)` or `ErrorRsp (255)` as a response (all signed with `b"ACRD-1.0-PAIR-WIRE"`).
- **Post-Authentication Connections**: Handshake and pairing opcodes (`2, 3, 34, 35`) **MUST** be rejected. `ErrorRsp (255)` is strictly response-only (`"ACRR"`); receiving `op = 255` with request magic `"ACRD"` **MUST** fail closed.

*(Note: Opcode values `10` and `11` are intentionally unassigned in `ACRD v1`; stage parking and unparking are unified into `SaveState (8)` and `RestoreState (9)` via `OP_FLAG_PARK = 0x02`. Opcode range `32..=63` is reserved in pure ACRD core for higher-level orchestrator extensions; the Accord Control Extension occupies `32..=35`.)*

| `op` (`u16`) | Variant | Layer | Phase | Authorized Request Sender Roles | Summary |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1` | `Ping` | Core | Auth | `Host`, `Head`, `Stage`, `Tail` | Liveness probe & RTT echo (`<= 256 B`) |
| `2` | `AuthInit` | Core | Pre-Auth | *(Pre-Auth Initiator)* | Single-pass mutual handshake challenge |
| `3` | `AuthReply` | Core | Pre-Auth | *(Response Only)* | Single-pass mutual handshake reply |
| `4` | `HelloReady` | Core | Auth | `Host`, `Head` | Stage geometry, `capabilities`, `max_slots`, `max_window`, & SHA-256 slice binding |
| `5` | `PrefillChunk` | Core | Auth | `Host`, `Head`, `Stage` | Contiguous prompt chunk forward (`[n_tokens, row_width]`) |
| `6` | `ForwardWindow` | Core | Auth | `Host`, `Head`, `Stage` | Decode / speculative window forward with lazy `rollback_tokens` |
| `7` | `FinalizeTurn` | Core | Auth | `Host` | End-of-turn barrier & optional `pending_token` state flush |
| `8` | `SaveState` | Core (opt.) | Auth | `Host` | Save KV/GDN/SSM prefix snapshot (`OP_FLAG_PARK` hints stage park) |
| `9` | `RestoreState` | Core (opt.) | Auth | `Host` | Restore KV/GDN/SSM prefix snapshot (`OP_FLAG_PARK` unparks stage) |
| `12` | `ResetSession` | Core | Auth | `Host` | Clear slot/all-slot KV/GDN state & lift epoch taint quarantine |
| `13` | `Shutdown` | Core | Auth | `Host` | Orderly worker process termination |
| `16` | `LeaderChatPrepare` | Core (`CAP_TOKENIZER`) | Auth | `Host` | Model-native chat template expansion & BPE/SPM tokenization (JSON) |
| `17..=22` | *(Reserved)* | — | — | *(Rejected)* | Unassigned reserved opcodes (decoders **MUST** reject prior to allocation) |
| `23` | `StageOutputStep` | Core (`0.6` `TailOutput`) | Auth | `Host` | Final-stage 1-shot forward, sampling, verify, local `keep`, & next draft proposal |
| `24` | `ExpertHello` | Core (Expert Fabric) | Auth | `Host`, `Head`, `Stage`, `Tail` | Worker capability & variable `u32` `format_ids[]` negotiation |
| `25` | `ExpertAssign` | Core (Expert Fabric) | Auth | `Host`, `Head`, `Stage`, `Tail` | Expert placement plan, `ExpertLayerSpec` activation type, & `KEEP_EXISTING` delta bitmap |
| `26` | `ExpertLoad` | Core (Expert Fabric) | Auth | `Host`, `Head`, `Stage`, `Tail` | Stream quantized expert tensors (`gate`/`up`/`down` + optional `extra_bytes`) |
| `27` | `ExpertEval` | Core (Expert Fabric) | Auth | `Host`, `Head`, `Stage`, `Tail` | Unified weighted-reduce remote MoE expert evaluation (`64 B` aligned, `eval_flags = 0` fixed) |
| `32` | `AgentRpc` | Control Ext. | Auth | `Host` | Island Agent lifecycle & slice cache management (`{"op": ...}` JSON) |
| `33` | `SliceChunk` | Control Ext. | Auth | `Host` | Binary GGUF slice chunk (`offset: u64 LE \|\| data`, up to `4 MiB`) |
| `34` | `PairInit` | Control Ext. | Pre-Auth | *(Unpaired Initiator)* | Session-code pairing request (`<= 16 KiB` JSON) |
| `35` | `PairAccept` | Control Ext. | Pre-Auth | *(Response Only)* | Masked `island_secret` provisioning reply (`<= 16 KiB` JSON) |
| `255` | `ErrorRsp` | Core | Pre / Auth | *(Response Only)* | Structured error (`WireErrorCode`, epoch/req/seq/slot, UTF-8 message) |

---

## 5. Unified `WireDType`, Tensor Row Codecs & 64-Byte Alignment

### 5.1 Unified `WireDType` (`u8`) & Matrix Byte Lengths

`ACRD v1` uses a single `WireDType` enumeration everywhere (`FrameHeader::flags & 0x0F`, `OpHeader.dtype`, `TapDescriptor.dtype`, and `AuxBlock.dtype`). For backward compatibility in configuration schemas, `ActivationQuant` is a type alias for `WireDType`.

Given `hidden_dim > 0` and residual stream multiplier per token `hc_n >= 1` (`hc_n = 1` for standard dense and MoE models; `hc_n > 1` for multi-stream / Hyper-Connection architectures), the flattened row width is:

```text
row_width = max(1, hc_n) * hidden_dim
```

| `WireDType` (`u8`) | Canonical String (`parse` Aliases) | Encoded Matrix Byte Formula (`encoded_matrix_bytes(n_rows, row_width)`) |
| :--- | :--- | :--- |
| `0` (`None`) | `"none"` | `0` bytes (`MUST` reject in `encode_rows`/`decode_rows` if `n_rows * row_width > 0`; used for omitted payloads & raw integer `AuxBlock` tables) |
| `1` (`F32`) | `"f32"`, `"fp32"` | `n_rows * row_width * 4` bytes (IEEE 754 binary32 LE) |
| `2` (`Bf16`) | `"bf16"`, `"bfloat16"` | `n_rows * row_width * 2` bytes (bfloat16 LE; `f32 -> bf16` overflow to `±Inf` **MUST** fail) |
| `3` (`F16`) | `"f16"`, `"fp16"` | `n_rows * row_width * 2` bytes (IEEE 754 binary16 LE; `f32 -> f16` overflow `\|v\| > 65504.0` rounding to `±Inf` **MUST** fail) |
| `4` (`Q8_0`) | `"q8_0"`, `"q8"` | Requires `row_width % 32 == 0` (else **MUST** fail). `n_rows * (row_width / 32) * 34` bytes |

### 5.2 `ggml`-Compatible `Q8_0` 34-Byte Block Specification

Each contiguous 32-element slice `block[0..32]` (`f32`) within a row is quantized into **34 bytes**:

| Block Offset | Size | Field | Type | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | `2 B` | `scale_h` | `f16` (LE) | Block scale `f16::from_f32(amax / 127.0)`. Non-finite `f16` (`(bits & 0x7C00) == 0x7C00`) **MUST** fail. |
| `2..34` | `32 B` | `qs` | `[i8; 32]` | Signed two's-complement 8-bit integers (`-127..=127` on encode; `-128..=127` accepted on decode). |

**Normative `Q8_0` Encoding Procedure (`ggml quantize_row_q8_0_ref` Exact Parity)**:
1. Inspect all 32 elements `block[0..32]`. If any element is `NaN` or `±Inf`, **MUST** fail.
2. Compute `amax = max_{0 <= j < 32} |block[j]|`. If `amax == 0.0` (including `-0.0`), emit `34` zero bytes (`0x00`) and finish the block.
3. Compute `d = amax / 127.0f32` in IEEE 754 `f32`. If `!d.is_finite()` or `d > 65504.0f32` (`amax > 8,319,008.0f32`), **MUST** fail (FP16 scale overflow).
4. Convert `scale_h = f16::from_f32(d)` (IEEE 754 round-to-nearest-even) and verify `scale_h` is finite.
5. Compute reciprocal `id = 1.0f32 / d` **from the `f32` value `d`** (not from `scale_h.to_f32()`). If extreme subnormal `d` causes `id` to overflow `f32` (`!id.is_finite()`), emit `34` zero bytes (`0x00`) and finish the block. *(When `d` is small enough that `scale_h` rounds to `0x0000` while `id` remains finite—e.g. `d = 2^-26`—`qs` is still computed from `id`, matching `ggml` byte-for-byte.)*
6. Write `scale_h` in Little-Endian to `out[0..2]`. For `j in 0..32`, compute `qs[j] = clamp(round_ties_away(block[j] * id), -127.0, 127.0) as i8` using **round halfway cases away from zero** (`roundf` / Rust `f32::round`) and write to `out[2 + j]`.

**Normative `Q8_0` Decoding Procedure**:
1. Read `scale_bits = u16::from_le_bytes(src[0..2])`. If `(scale_bits & 0x7C00) == 0x7C00`, **MUST** fail.
2. Convert `scale = f16::from_bits(scale_bits).to_f32()` and for `k in 0..32` compute `dst[k] = (src[2 + k] as i8 as f32) * scale`.

### 5.3 Byte-Exact `Q8_0` Golden Test Vectors (`1` Block = `32` Elements = `34` Bytes)

- **Vector 1 — All Zeros (`+0.0` and `-0.0` mixed)**:
  - Input: `v[0..16] = +0.0f32`, `v[16..32] = -0.0f32`
  - Hex (`34 B`): `00000000000000000000000000000000000000000000000000000000000000000000`
- **Vector 2 — Signed Values & Exact `±0.5` Halfway Ties (`d = 0.25 -> scale_h = 0x3400` LE `00 34`)**:
  - Input `[f32; 32]`:
    `[31.75, -31.75, 0.125, -0.125, 0.375, -0.375, 0.625, -0.625, 0.875, -0.875, 0.25, -0.25, 0.0, -0.0, 1.0, -1.0, 2.5, -2.5, 10.0, -10.0, 15.875, -15.875, 31.5, -31.5, 0.5, -0.5, 3.125, -3.125, 7.375, -7.375, 12.625, -12.625]`
  - Hex (`34 B`): `00347f8101ff02fe03fd04fc01ff000004fc0af628d840c07e8202fe0df31ee233cd`
- **Vector 3 — Maximum Finite `f16` Scale Boundary (`amax = 8319008.0, d = 65504.0 -> scale_h = 0x7BFF` LE `ff 7b`)**:
  - Input: `v[0..8] = [8319008.0, -8319008.0, 65504.0, -65504.0, 32752.0, -32752.0, 98256.0, -98256.0]`, `v[8..32] = 0.0`
  - Hex (`34 B`): `ff7b7f8101ff01ff02fe000000000000000000000000000000000000000000000000`
  - *(Overflow Guard: `f32::from_bits(8319008.0f32.to_bits() + 1) == 8319008.5f32` **MUST** fail with scale overflow.)*
- **Vector 4 — `f16` Subnormal Underflow Boundary (`d = 2^-26, amax = 127 * 2^-26`)**:
  - Input: `v[0] = 127.0 * 2^-26`, `v[1] = -127.0 * 2^-26`, `v[2] = 2^-26`, `v[3..32] = 0.0`
  - Output: `out[0..2] = 00 00`, `out[2] = 0x7f (127)`, `out[3] = 0x81 (-127)`, `out[4] = 0x01 (1)`, `out[5..34] = 0x00`.

### 5.4 64-Byte Payload Alignment (`align_up_64`) & `shm://` Shared-Memory Transport

To enable zero-copy SIMD loads (`AVX-512` / `AVX2` / `NEON`) and direct GPU `HOST_VISIBLE` buffer mapping without unaligned `memcpy`, primary activation tensors inside `PrefillChunkReq`, `ForwardWindowReq`, `ActivationRsp`, `StageOutputStepReq` (when `dtype != None`), `ExpertEvalReq`, and `ExpertEvalRsp` start at an exact **64-byte payload offset** (`offset % 64 == 0`):

```text
align_up_64(off) = (off + 63) & !63
pad_bytes        = align_up_64(off) - off   // 0..=63 zero bytes (0x00)
```

- **Strict Zero-Pad Rule**: Senders **MUST** fill all `pad_bytes` with `0x00` (`pad_to_64`). Receivers **MUST** verify every padding byte equals `0x00` (`verify_zero_pad_64`) and reject non-zero padding bytes to prevent covert or uninitialized memory leaks.
- **Same-Host `shm://` Slot Alignment (`SHM_HEADER_BYTES = 64`)**:
  When transporting payloads over OS shared memory (`shm://<alphanumeric_underscore_hyphen_1..128>`), each slot begins with a 64-byte cacheline-aligned `ShmSlotHeader`:

  | Offset | Size | Field | Type | Description |
  | :--- | :--- | :--- | :--- | :--- |
  | `0..8` | `8 B` | `magic` | `[u8; 8]` | `"ACRDSHM1"` (`0x41 0x43 0x52 0x44 0x53 0x48 0x4D 0x31`) |
  | `8..16` | `8 B` | `plan_epoch` | `AtomicU64` | Bound plan epoch verified on every transition |
  | `16..24` | `8 B` | `slot_use_seq` | `AtomicU64` | Monotonic publish counter (`+1` per publish; saturates -> `Tainted`) |
  | `24..28` | `4 B` | `state` | `AtomicU32` | `0=Uninitialized, 1=Empty, 2=Writing, 3=Ready, 4=Reading, 5=Done, 6=Tainted, 7=Reclaiming` |
  | `28..32` | `4 B` | `byte_len` | `AtomicU32` | Active payload length (`<= payload_cap`) |
  | `32..36` | `4 B` | `payload_cap` | `u32` | Immutable slot payload capacity |
  | `36..64` | `28 B` | `_reserved` | `[u32; 7]` | Zero-initialized reserved space |

  Because the OS page mapping is `>= 4096`-byte aligned and `SHM_HEADER_BYTES == 64`, the raw operation payload region at `region_base + 64` (omitting both the 24-byte TCP `FrameHeader` and 32-byte MAC trailer, relying instead on OS IPC isolation and `(plan_epoch, slot_use_seq)` CAS transitions) is 64-byte aligned—and every `align_up_64` tensor inside that payload is likewise guaranteed to sit on an exact 64-byte physical address boundary (over TCP, `align_up_64` guarantees 64-byte payload-relative offset alignment into aligned staging buffers). (`Tainted = 6` is strictly terminal via `AcqRel` CAS on every producer/consumer boundary; note `StageTransport::Shm` is not yet wired into `ClusterCoordinator` activation routing.)

---

## 6. Universal `OpHeader`, `ReadyAck`, `TapBlock`, `AuxBlock` & Pipeline Envelopes

### 6.1 Universal `OpHeader` (`32` Bytes LE)

Every stateful pipeline, control, and `StageOutputStep` binary envelope (`op = 5..=9, 12, 13, 23`) begins at payload offset `0..32` with `OpHeader` (`manifest_id` is bound once during `HelloReady` rather than repeated on every frame; `LeaderChatPrepare (16)` uses UTF-8 JSON without `OpHeader`, and Expert Fabric `op = 24..=27` use dedicated binary headers without `OpHeader`):

| Offset | Size | Field | Type | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..8` | `8 B` | `plan_epoch` | `u64` | Active stage-plan epoch (`EpochMismatch = 4` if stale) |
| `8..16` | `8 B` | `req_id` | `u64` | Request correlation identifier |
| `16..24` | `8 B` | `op_seq` | `u64` | Logical operation sequence number within the session |
| `24..28` | `4 B` | `position` | `u32` | Sequence KV/state position (`pos` on Req, `new_forwarded_pos` / `new_committed_pos` on Rsp) |
| `28..30` | `2 B` | `slot_id` | `u16` | Multi-slot state index (`0 .. max_slots - 1`; `0xFFFF` = all slots in `ResetSession`) |
| `30` | `1 B` | `dtype` | `u8` | `WireDType` (`0 = None, 1 = F32, 2 = Bf16, 3 = F16, 4 = Q8_0`) |
| `31` | `1 B` | `op_flags` | `u8` | Operation modifier flags (`ALLOWED_OP_FLAGS = 0x3F`; unassigned bits `6..7` **MUST** be `0`):<br/>`0x01 = OP_FLAG_TAIL_REDUCE` (`PrefillChunk`/`ForwardWindow` = apply final norm / tail reduction; `StageOutputStep` with `OP_FLAG_PREFILL_FINAL` = 1-row `hidden_encoded` input)<br/>`0x02 = OP_FLAG_PARK` (`SaveState` = park stage; `RestoreState` = unpark stage)<br/>`0x04 = OP_FLAG_CLEAR_SNAPS` (`ResetSession` = purge saved snapshots)<br/>`0x08 = OP_FLAG_FLUSHED` (`FinalizeTurn` = pending token flushed)<br/>`0x10 = OP_FLAG_NO_HIDDEN_OUT` (`PrefillChunk` = omit output hidden rows in `ActivationRsp`, returning `out_rows = 0, dtype = None`; `StageOutputStep` = intermediate chunk returning zeroed counts and empty token arrays, mutually exclusive with `OP_FLAG_PREFILL_FINAL` and `OP_FLAG_TAIL_REDUCE`)<br/>`0x20 = OP_FLAG_PREFILL_FINAL` (`StageOutputStep` = final prefill chunk + initial sampling + first draft proposal; unset = decode verification window) |

### 6.2 `HelloReady` / `ReadyAck` (`op = 4`, Req `0` B / Rsp `114 + 4 * n_taps` Bytes LE)

Exchanged immediately after authentication (`Host` or `Head` sends an empty `0`-byte `HelloReady` request; Responder replies with `ReadyAck`—`Stage` and `Tail` are rejected by `authorize_request_role`) to bind model slice digests, capability negotiation bits, geometry, slot capacity, and `FrameBounds`:

| Offset | Size | Field | Type | Validation / Meaning |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | `2 B` | `stage_id` | `u16` | Stage ordinal (`0, 1, ...`) |
| `2` | `1 B` | `role` | `u8` | `StageRole` (`0..=3`) |
| `3` | `1 B` | `reserved` | `u8` | **MUST** be `0` |
| `4..6` | `2 B` | `max_slots` | `u16` | Supported concurrent KV/GDN state slots (**MUST** be `>= 1`) |
| `6..10` | `4 B` | `first_layer` | `u32` | Inclusive starting layer index |
| `10..14` | `4 B` | `end_layer` | `u32` | Exclusive ending layer index (`first_layer <= end_layer`) |
| `14..46` | `32 B` | `slice_sha256` | `[u8; 32]` | SHA-256 of loaded GGUF stage slice |
| `46..78` | `32 B` | `manifest_id` | `[u8; 32]` | SHA-256 of cluster stage manifest (`ManifestMismatch = 5` on mismatch) |
| `78..86` | `8 B` | `plan_epoch` | `u64` | Bound plan epoch |
| `86..94` | `8 B` | `capabilities` | `u64` | Feature negotiation bitmask:<br/>`bit 0` reserved (unassigned)<br/>`bit 1 = CAP_IN_PLACE_HEAD_EMBED` (`dtype = None + FLAG_HAS_TOKEN_IDS`)<br/>`bit 2 = CAP_MULTI_SLOT` (`max_slots > 1`)<br/>`bit 3 = CAP_TOKENIZER` (`LeaderChatPrepare` + UTF-8 detokenization)<br/>`bit 4 = CAP_OUTPUT_HEAD` (`output_norm` + `output.weight` + sampling)<br/>`bit 5 = CAP_NATIVE_DRAFT` (built-in MTP / draft block / companion drafter)<br/>`bit 6 = CAP_STAGE_OUTPUT_STEP` (`StageOutputStep`, `op = 23`)<br/>`bit 7 = CAP_VIRTUAL_SLICE` (direct `[first_layer, end_layer)` load from full GGUF)<br/>`bit 8 = CAP_NO_HIDDEN_OUT` (accepts `OP_FLAG_NO_HIDDEN_OUT` on `PrefillChunk`)<br/>`bit 9 = CAP_EXPERT_FABRIC` (supports Expert Fabric `op = 24..=27`)<br/>`bit 10 = CAP_EXPERT_SWIGLU_CLAMP` (supports IEEE-754 binary16 SwiGLU clamp in `ExpertLayerSpec::flags[31:16]`)<br/>`bits 11..63` reserved; unknown bits **MUST** be ignored unless required by an opt-in feature (no dedicated capability bits are assigned to `AuxBlock` kinds such as `Ple`/`Engram`/`VisualDeepstack`, which signal via `FLAG_HAS_AUX` and `AuxKind` tags). |
| `94..98` | `4 B` | `hidden_dim` | `u32` | Base model hidden dimension (**MUST** be `> 0`) |
| `98..102` | `4 B` | `hc_n` | `u32` | Residual stream multiplier per token (`1` for standard dense/MoE models; `> 1` for multi-stream / Hyper-Connection architectures; **MUST** be `>= 1`) |
| `102..106` | `4 B` | `max_chunk` | `u32` | Maximum `PrefillChunk` token count (**MUST** be `>= 1`) |
| `106..110` | `4 B` | `max_window` | `u32` | Maximum `ForwardWindow` / draft window token count (**MUST** be `>= 1`) |
| `110..114` | `4 B` | `n_taps` | `u32` | Count of owned tap layers (`0..=64`) |
| `114..114+4*n_taps` | `4 * n_taps B` | `owned_tap_layers` | `u32[n_taps]` | Global layer indices extractable as taps by this stage |

### 6.3 `TapDescriptor` (`16` Bytes LE) & Unified `TapBlock`

Used identically across `PrefillChunkReq`, `ForwardWindowReq`, `ActivationRsp`, and `StageOutputStepReq` (with `owner_stage_id: u16` matching `ReadyAck::stage_id: u16`):

| Offset | Size | Field | Type | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..4` | `4 B` | `layer_id` | `u32` | Global `0`-indexed model layer index |
| `4` | `1 B` | `tap_order` | `u8` | Drafter feature concatenation slot index (`0..=63`, `< MAX_OWNED_TAPS`) |
| `5` | `1 B` | `dtype` | `u8` | `WireDType` (`1 = F32, 2 = Bf16, 3 = F16, 4 = Q8_0`; independent of main hidden `dtype`) |
| `6..8` | `2 B` | `owner_stage_id` | `u16` | Owning stage ordinal (matches `ReadyAck::stage_id`) |
| `8..12` | `4 B` | `tap_width` | `u32` | Feature column width (**MUST** be `> 0`) |
| `12..16` | `4 B` | `n_rows` | `u32` | Token row count `T` (`expected_bytes = (n_rows == 0) ? 0 : encoded_matrix_bytes(dtype, n_rows, tap_width)`) |

**Unified `TapBlock` Wire Encoding (`20 + data_len` Bytes)**:
```text
desc: TapDescriptor (16 B) || data_len: u32 (4 B LE) || data: [u8; data_len]
```
Decoders **MUST** verify `data_len == desc.expected_bytes()`. All tap count fields (`n_taps`) across `ACRD v1` headers and lists are uniformly encoded as **`u32` (`0..=64`)**.

### 6.4 Capability-Preserving `AuxBlock` Sideband (`FLAG_HAS_AUX` & `AUX_FLAG_OPTIONAL`)

When `FLAG_HAS_AUX (0x40)` is set, an `AuxBlock` list is uniformly encoded as **`n_aux: u32` (`<= MAX_AUX_BLOCKS = 32`)** followed by `n_aux` entries (aggregate `data` across all blocks in a frame **MUST NOT** exceed `MAX_AUX_TOTAL_BYTES = 16 MiB`):

| Offset in `AuxBlock` | Size | Field | Type | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `1 B` | `kind` | `u8` (`AuxKind`) | `1 = Ple`, `2 = Engram`, `3 = PositionNd`, `4 = VisualDeepstack`, `5 = DraftTreeParents`, `6 = AUX_KIND_REMOTE_TAP_TAG` (optional; `7..=255` extensible; `0` invalid) |
| `1` | `1 B` | `dtype` | `u8` (`WireDType`) | `0 = None` (raw integer tables) or `1..=4` (`F32`, `Bf16`, `F16`, `Q8_0`) |
| `2..4` | `2 B` | `aux_flags` | `u16` | `0x0001 = AUX_FLAG_OPTIONAL` (`bits 1..15` **MUST** be `0`).<br/>- `0` (**Critical**, default): unrecognized `kind` **MUST** be rejected (`ProtocolViolation`).<br/>- `0x0001` (**Optional hint**): unrecognized `kind` (`7..=255`, or `6` on older implementations without `AUX_KIND_REMOTE_TAP_TAG`) **MUST** be preserved on opaque relay and **MAY** be ignored by terminal stages. |
| `4..8` | `4 B` | `target_layer` | `u32` | Target layer index, or `0xFFFF_FFFF` (`u32::MAX`) for global / all-layer sidebands |
| `8..12` | `4 B` | `dim0` | `u32` | Primary dimension (e.g., `n_rows` or `n_dims`) |
| `12..16` | `4 B` | `dim1` | `u32` | Secondary dimension (e.g., `hidden_dim`, `width`, or `n_tokens`) |
| `16..20` | `4 B` | `data_len` | `u32` | Byte length of `data` (if `dtype != None`, **MUST** equal `encoded_matrix_bytes(dtype, dim0, dim1)`) |
| `20..20+data_len` | `data_len B` | `data` | `[u8; data_len]` | Raw or row-quantized auxiliary payload |

**Canonical `AuxKind` Conventions**:
- `Ple (1)`: Per-Layer Embedding sideband (`dtype = 1..=4`, `target_layer = u32::MAX`, `dim0 = n_tokens`, `dim1 = hidden_dim`).
- `Engram (2)`: External memory / N-gram lookup embeddings (`dtype = 1..=4`, `dim0 = n_tokens`, `dim1 = width`).
- `PositionNd (3)`: Multi-dimensional RoPE coordinates such as 3D `M-RoPE` (`dtype = None`, `dim0 = ndims` e.g. `3`, `dim1 = n_tokens`, `data = u32 LE [dim0 * dim1]`, `data_len = 4 * dim0 * dim1`).
- `VisualDeepstack (4)`: Deep-injected vision features targeted at `target_layer` (`dtype = 1..=4`, `dim0 = n_patches`, `dim1 = width`).
- `DraftTreeParents (5)`: Tree-speculative parent indices (`dtype = None`, `dim0 = 1`, `dim1 = n_tokens`, `data = i16 LE [n_tokens]`, `data_len = 2 * n_tokens`; `-1` denotes root).
- `AUX_KIND_REMOTE_TAP_TAG (6)`: Optional sideband carrying an upstream `TapBlock` payload on intermediate `PrefillChunkReq` frames in `TailOutput` mode so the final stage's drafter receives upstream tap activations across all prompt chunks (not only the final `StageOutputStep` chunk). Always encoded with `AUX_FLAG_OPTIONAL (0x0001)` (`dtype = tap.desc.dtype`, `target_layer = tap.desc.layer_id`, `dim0 = tap.desc.n_rows`, `dim1 = tap.desc.tap_width`, `data = tap.data`), allowing older workers to decode and safely ignore it.

### 6.5 `PrefillChunkReq` (`op = 5`) & `ForwardWindowReq` (`op = 6`)

Both requests share the same 64-byte-aligned tensor layout, differing only by `rollback_tokens: u32` immediately after `OpHeader` in `ForwardWindowReq`:

| `PrefillChunkReq` | `ForwardWindowReq` | Size | Field | Type | Description |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0..32` | `0..32` | `32 B` | `hdr` | `OpHeader` | `hdr.position = pos`; `hdr.dtype = flags & 0x0F` |
| — | `32..36` | `4 B` | `rollback_tokens` | `u32` | Speculative tokens to rewind before `pos` (`> 0` iff `FLAG_HAS_ROLLBACK`) |
| `32..36` | `36..40` | `4 B` | `n_tokens` | `u32` | Window length (`1..=max_chunk` or `1..=max_window`) |
| `36..40` | `40..44` | `4 B` | `row_width` | `u32` | Row width (`row_width % hidden_dim == 0`) |
| `40..44` | `44..48` | `4 B` | `n_taps` | `u32` | Requested tap count (`0..=64`) |
| *(var)* | *(var)* | `16 * n_taps B` | `requested_taps` | `TapDescriptor[n_taps]` | Tap extraction descriptors |
| *(opt)* | *(opt)* | `4 * n_tokens B` | `token_ids` | `u32[n_tokens]` | Present **iff** `FLAG_HAS_TOKEN_IDS` is set; every element **MUST** be `!= NO_PENDING_TOKEN` |
| *(if `dtype != None`)* | *(if `dtype != None`)* | `4 B + pad` | `hidden_len` + `pad_64` | `u32` + `[0u8; P]` | `hidden_len == encoded_matrix_bytes(dtype, n_tokens, row_width)`, followed by `0..63` zero bytes so `hidden_encoded` starts at `offset % 64 == 0`! *(Omitted completely when `dtype == None`!)* |
| *(if `dtype != None`)* | *(if `dtype != None`)* | `hidden_len B` | `hidden_encoded` | `[u8; hidden_len]` | 64B-aligned `[n_tokens, row_width]` input activations (`0 B` when `dtype == None`) |
| *(opt)* | *(opt)* | `4 B + var` | `aux` | `u32` + `AuxBlock[]` | Present **iff** `FLAG_HAS_AUX` is set (`n_aux: u32` `1..=32` + `AuxBlock[n_aux]`) |

### 6.6 `ActivationRsp` (`op = 5` & `op = 6` Response)

Because `OpHeader (32 B)` + fixed response scalars (`16 B`) = `48 B`, `16` deterministic zero bytes pad `hidden_encoded` to **exact byte offset `64`**:

| Offset | Size | Field | Type | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..32` | `32 B` | `hdr` | `OpHeader` | `hdr.position = new_forwarded_pos`, `hdr.dtype = 1..=4` (or `0 = None` when `OP_FLAG_NO_HIDDEN_OUT` is set on `PrefillChunk`), `== flags & 0x0F` |
| `32..36` | `4 B` | `out_rows` | `u32` | Output token rows (**MUST** obey the `OP_FLAG_NO_HIDDEN_OUT` / `OP_FLAG_TAIL_REDUCE` rules below) |
| `36..40` | `4 B` | `row_width` | `u32` | Row width (`row_width % hidden_dim == 0`) |
| `40..44` | `4 B` | `hidden_len` | `u32` | `0` when `OP_FLAG_NO_HIDDEN_OUT` is set; otherwise `== encoded_matrix_bytes(hdr.dtype, out_rows, row_width)` |
| `44..48` | `4 B` | `n_taps` | `u32` | Returned tap block count (`0..=64`) |
| `48..64` | `16 B` | `zero_pad_64` | `[u8; 16]` | **MUST** be all `0x00` (`verify_zero_pad_64`) |
| `64..64+hidden_len` | `hidden_len B` | `hidden_encoded` | `[u8; hidden_len]` | **Exact offset `64`!** `[out_rows, row_width]` output activations (`0 B` when `OP_FLAG_NO_HIDDEN_OUT` is set) |
| *(var)* | *(var)* | `taps` | `TapBlock[n_taps]` | `n_taps` contiguous `TapBlock` entries (`16B desc \|\| u32 len \|\| data`) |
| *(opt)* | `4 B + var` | `aux` | `u32` + `AuxBlock[]` | Present **iff** `FLAG_HAS_AUX` is set (`n_aux: u32` `1..=32` + `AuxBlock[n_aux]`) |

**Normative `out_rows`, `OP_FLAG_NO_HIDDEN_OUT` & `OP_FLAG_TAIL_REDUCE` Contract**:
- `OP_FLAG_NO_HIDDEN_OUT (0x10)` and `OP_FLAG_TAIL_REDUCE (0x01)` are **mutually exclusive**; any `ActivationRsp` setting both **MUST** be rejected.
- When `(req.hdr.op_flags & OP_FLAG_NO_HIDDEN_OUT) != 0` (used on intermediate `PrefillChunk` requests to the final stage in `TailOutput` mode): the stage **MUST** echo `OP_FLAG_NO_HIDDEN_OUT` (with `OP_FLAG_TAIL_REDUCE = 0`) and return **`hdr.dtype = None (0)`**, **`rsp.out_rows == 0`**, and **`rsp.hidden_len == 0`**.
- When neither flag is set: the stage **MUST** leave both flags `0`, set `hdr.dtype = 1..=4`, and return all rows (`rsp.out_rows == req.n_tokens`).
- When `(req.hdr.op_flags & OP_FLAG_TAIL_REDUCE) != 0` (optional single-row reduction on a stage response when only the final token's hidden row is needed): the stage **MUST** set `OP_FLAG_TAIL_REDUCE` in `rsp.hdr.op_flags`, set `hdr.dtype = 1..=4`, and return **`rsp.out_rows == 1`** (the final token row `[1, row_width]`). Any `ActivationRsp` violating these rules **MUST** be rejected.

> [!IMPORTANT]
> **Stateful Recurrent / Hybrid Layer Invariant (`GDN` / `Mamba` / `Linear Attention`)**:
> While standard Attention KV caches rewind trivially by resetting their write cursor to `pos`, stages executing recurrent in-place state updates (such as Gated DeltaNet `S` matrices or SSM `conv_state`) **MUST** retain a pre-window state checkpoint (or token-level ring buffer) per active `slot_id` so receiving `rollback_tokens > 0` restores the exact mathematical state at `pos` before computing the new window. If an unrecoverable mid-op error or non-finite value occurs, the stage **MUST** taint that epoch (`WireErrorCode::EpochTainted = 3`) and refuse further data ops until `ResetSession`.

---

## 7. Control, Chat Preparation, `TailOutput`, Expert Fabric & `Agent` Envelopes

### 7.1 Session Control, Snapshot/Park & Error Envelopes (`op = 7..9, 12, 13, 255`)

1. **`FinalizeTurn` (`op = 7`)**:
   - **Request** (`44 + hidden_len` B):
     `hdr: OpHeader (32B, position = expected_forwarded_pos)` || `flush_pending_token: u32 (4B)` || `row_width: u32 (4B)` || `hidden_len: u32 (4B)` || `pending_hidden_encoded: [u8; hidden_len]` (`FLAG_HAS_TOKEN_IDS` **MUST** be `0`).
     - *Unflushed (`flush_pending_token == NO_PENDING_TOKEN`)*: `hdr.dtype = None (0)`, `(hdr.op_flags & OP_FLAG_FLUSHED) == 0`, `hidden_len = 0`. When `hdr.position < forwarded_pos` on a stage (e.g., upstream stages `0..N-2` in `TailOutput` or `1..N-1` in `HeadOutput` after an EOS/stop `StageOutputStep` returned `next_window_len = 0` with `upstream_rollback_tokens > 0`), the stage **MUST** truncate uncommitted speculative state back to `hdr.position` and return `final_forwarded_pos == hdr.position`.
     - *Flushed on `Head` in-place*: `flush_pending_token != NO_PENDING_TOKEN`, `hdr.op_flags |= OP_FLAG_FLUSHED (0x08)`, `hdr.dtype = None (0)` (`FrameHeader::flags == 0`, `hidden_len = 0`, `Head` embeds `flush_pending_token` directly on GPU without `FLAG_HAS_TOKEN_IDS`) **or** `hdr.dtype = 1..=4` (`hidden_len == encoded_matrix_bytes(dtype, 1, row_width)`).
     - *Flushed on downstream `Stage`/`Tail`*: `flush_pending_token != NO_PENDING_TOKEN`, `hdr.op_flags |= OP_FLAG_FLUSHED`, `hdr.dtype = 1..=4`, `pending_hidden_encoded` = upstream stage's `flushed_hidden_encoded`.
   - **Response** (`41 + hidden_len` B):
     `hdr: OpHeader (32B, position = final_forwarded_pos)` || `flushed: bool (1B)` || `row_width: u32 (4B)` || `hidden_len: u32 (4B)` || `flushed_hidden_encoded: [u8; hidden_len]`.
     *(When `flushed == true`, `hdr.op_flags` sets `OP_FLAG_FLUSHED`, `hdr.dtype = 1..=4`, and `hidden_len == encoded_matrix_bytes(dtype, 1, row_width)`; when `flushed == false`, `hdr.dtype = None` and `hidden_len == 0`.)*

2. **`SaveState` (`op = 8`; sets `OP_FLAG_PARK = 0x02` in `hdr.op_flags` for Park)**:
   - **Request** (`80` B fixed): `hdr: OpHeader (32B, position = expected_forwarded_pos)` || `snapshot_id: u64 (8B)` || `prefix_hash: [u8; 32]` || `ram_budget_bytes: u64 (8B)` (`ram_budget_bytes == 0` discards any partial/resident `snapshot_id` and returns `saved = false`).
   - **Response** (`81` B fixed): `hdr: OpHeader (32B, position = forwarded_pos)` || `snapshot_id: u64 (8B)` || `prefix_hash: [u8; 32]` || `saved: bool (1B)` || `used_ram_bytes: u64 (8B)`.

3. **`RestoreState` (`op = 9`; sets `OP_FLAG_PARK = 0x02` in `hdr.op_flags` for Unpark)**:
   - **Request** (`72` B fixed): `hdr: OpHeader (32B)` || `snapshot_id: u64 (8B)` || `expected_prefix_hash: [u8; 32]`.
   - **Response** (`73` B fixed): `hdr: OpHeader (32B, position = forwarded_pos)` || `snapshot_id: u64 (8B)` || `restored: bool (1B)` || `prefix_hash: [u8; 32]`.

4. **`ResetSession` (`op = 12`)**:
   - **Request** (`33` B fixed): `hdr: OpHeader (32B; OP_FLAG_CLEAR_SNAPS if clear_snapshots; slot_id = 0xFFFF resets all slots, else resets slot_id)` || `clear_snapshots: bool (1B)`. Advancing `plan_epoch` or lifting a `tainted` quarantine **MUST** set `slot_id == 0xFFFF` and a strictly newer `plan_epoch`.
   - **Response** (`34` B fixed): `hdr: OpHeader (32B)` || `cleared_snapshots: bool (1B)` || `quarantine_lifted: bool (1B)`.

5. **`Shutdown` (`op = 13`)**:
   - **Request / Response** (`32` B fixed): `hdr: OpHeader (32B)`.

6. **`ErrorRsp` (`op = 255`, Response Only, `30 + msg_len` Bytes)**:
   - Layout: `code: u16 (0..2)` || `slot_id: u16 (2..4)` || `plan_epoch: u64 (4..12)` || `req_id: u64 (12..20)` || `op_seq: u64 (20..28)` || `msg_len: u16 (28..30, <= 4096)` || `message: UTF-8 [msg_len B]`.
   - **`WireErrorCode` (`u16`)**:
     `1 = ProtocolViolation`, `2 = AuthFailed`, `3 = EpochTainted`, `4 = EpochMismatch`, `5 = ManifestMismatch`, `6 = BoundsExceeded`, `7 = NonFiniteData`, `8 = SnapshotMissing`, `9 = BudgetExhausted`, `10 = InternalError`.

### 7.2 Chat Preparation Envelope (`op = 16`)

1. **`LeaderChatPrepare` (`op = 16`, UTF-8 JSON `<= 2 MiB`)**:
   - **Request**: `{ "messages": [{ "role": "user", "content": "..." }], "enable_thinking": false }` (`enable_thinking` optional, defaults to `null`).
   - **Response**: `{ "prompt_ids": [1, 2], "generation_suffix_ids": [3], "eos_ids": [2], "vocab_size": 32000 }` (`u32` token ID arrays and `u32` `vocab_size`; `prompt_ids` **MUST** be non-empty).

*(Note: Opcodes `17..=22` are reserved and unassigned; decoders **MUST** reject them as unknown opcodes prior to allocation.)*

### 7.3 `StageOutputStep` (`op = 23`, `TailOutput` & Same-Process `HeadOutput`)

All sampling scalars in `StageOutputStep` **MUST** be finite and obey strict bounds: `temperature >= 0.0`, `top_p in (0.0, 1.0]`, `min_p in [0.0, 1.0]`, and `repeat_penalty > 0.0` (`0.0` and `-0.0` are rejected).

```mermaid
sequenceDiagram
    participant H as Host (Opaque Router)
    participant L as Head (Stage 0, In-Place Embed)
    participant T as Tail (Stage 1..N + Output Head + Optional Drafter)

    Note over H,T: Canonical ACRD 0.6 TailOutput Step (1 LAN RTT when Head is local; 2 RTTs if both stages are remote, 0 Host F32 Decode)
    H->>L: ForwardWindow (op=6, slot_id, pos=P, rollback=prev_rb, dtype=None, window_tokens)
    Note right of L: Rewind prev_rb, embed window_tokens in-place, run layers [0..L1)
    L-->>H: 64B-aligned opaque hidden_mid + upstream taps
    H->>T: StageOutputStep (op=23, slot_id, pos=P, rollback=0, window_tokens, hidden_mid, remote_taps)
    Note right of T: Run layers [L1..N), output head, sample/verify, local keep(1+k), propose next window
    T-->>H: accepted_count=k, emitted[k+1], next_window_tokens, upstream_rollback_tokens
    Note over H: Next step sets pos' = P + 1 + k, prev_rb' = upstream_rollback_tokens
```

1. **`StageOutputStep` (`op = 23`, `0.6` Profile `TailOutput` / Same-Process `HeadOutput` / Single-Stage 1-Shot Step)**:
   Executed on the output-owning stage declaring `CAP_STAGE_OUTPUT_STEP`: Stage `N - 1` in `TailOutput` mode, or Stage `0` in same-process `HeadOutput` mode (`--output-owner head`, when Stage 0 advertises `head_output: true` and Stage `1..N-1` run as pure `Stage` workers). See [ACRD_0_6_0_SPEC.md](rfcs/ACRD_0_6_0_SPEC.md) for the sequence diagram and C-ABI binding.
   - **Request** (`84 B` fixed prefix + variable arrays; `FLAG_HAS_TOKEN_IDS` **MUST** be set):
     `hdr: OpHeader (32B, position = pos, dtype = 0..=4, op_flags = 0, OP_FLAG_NO_HIDDEN_OUT, OP_FLAG_PREFILL_FINAL, or OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE)` || `rollback_tokens: u32` || `n_tokens: u32 (1..=max_chunk or 1..=max_window)` || `row_width: u32` || `max_draft_tokens: u32` || `temperature: f32 (>= 0.0)` || `top_p: f32 ((0.0, 1.0])` || `min_p: f32 ([0.0, 1.0])` || `top_k: u32` || `repeat_penalty: f32 (> 0.0)` || `seed: u64` || `top_logprobs: u8 (<= 16)` || `reserved: [u8; 3] (0)` || `n_recent: u32 (<= 4096)` || `recent_tokens: u32[n_recent]` || `token_ids: u32[n_tokens]` || `n_taps: u32 (<= 64)` || `remote_taps: TapBlock[n_taps]` || *(if `dtype != None`: `hidden_len: u32` || `zero_pad_to_64` || `hidden_encoded: [u8; hidden_len]` starting at `offset % 64 == 0`; 1 row when `OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE` is set)* || *(if `FLAG_HAS_AUX`: `n_aux: u32 (1..=32)` || `aux: AuxBlock[n_aux]`)*. (`OP_FLAG_NO_HIDDEN_OUT` marks an intermediate chunk and is mutually exclusive with `OP_FLAG_PREFILL_FINAL` and `OP_FLAG_TAIL_REDUCE`.)
   - **Response** (`48 B` fixed prefix + variable arrays; `hdr.dtype = None`, `(flags & !FLAG_HAS_AUX) == 0`):
     `hdr: OpHeader (32B, position = new_committed_pos, dtype = None)` || `accepted_count: u32` || `emitted_count: u32 (== 0 when OP_FLAG_NO_HIDDEN_OUT is set, else == accepted_count + 1, <= max_window)` || `next_window_len: u32 (<= max_window)` || `upstream_rollback_tokens: u32` || `emitted: LeaderDraftTokenOut[emitted_count]` || `next_window_tokens: u32[next_window_len]` || *(if `FLAG_HAS_AUX`: `n_aux: u32 (1..=32)` || `aux_out: AuxBlock[n_aux]`)*. (When `OP_FLAG_NO_HIDDEN_OUT` is set, the response requires `accepted_count == 0`, `emitted_count == 0`, `next_window_len == 0`, and `upstream_rollback_tokens == 0`.)
     - *EOS/stop rollback contract (`next_window_len == 0` with `upstream_rollback_tokens > 0`)*: No wire-layout change is required. The output stage has already trimmed locally to `new_committed_pos`. At end of turn, the `Host` broadcasts `FinalizeTurn(hdr.position = new_committed_pos, flush_pending_token = NO_PENDING_TOKEN)` so upstream stages (`0..N-2` in `TailOutput`, `1..N-1` in `HeadOutput`) rewind their uncommitted speculative tail before live prefix reuse or parking. If `FinalizeTurn` is skipped, the `Host` must pass `upstream_rollback_tokens` on the next `ForwardWindow` if decoding continues, or refuse live prefix reuse and issue `ResetSession` (or `RestoreState`) before starting a new turn.
     - Each `LeaderDraftTokenOut`: `token_id: u32` || `item_flags: u8` (`bit 0 = is_eos`, `bit 1 = is_stop`, `bits 2..7 = 0`) || `n_logprobs: u8 (<= 16)` || `reserved: u16 (0)` || `piece_len: u32 (<= 4096)` || `piece_bytes: [u8; piece_len]` || `logprobs: LogprobEntry[n_logprobs]`, where each `LogprobEntry` is `token_id: u32 (4B LE) || logprob: f32 (4B LE)` (`8` bytes; `0` bytes total when `top_logprobs == 0`).

### 7.3.1 Expert Fabric (`op = 24..=27`)

All four roles (`Host`, `Head`, `Stage`, `Tail`) are authorized to initiate `op = 24..=27` to an Expert Fabric worker (`CAP_EXPERT_FABRIC = 1 << 9`). Expert Fabric payloads do not carry `OpHeader`; each opcode defines its own compact little-endian header, and decoders **MUST** reject any trailing bytes.

1. **`ExpertHello` (`op = 24`, `FrameHeader::flags == 0`)**:
   - **Request** (`8 B` fixed):
     `client_version: u32 (0..4, MUST equal 1)` || `reserved: u32 (4..8, MUST equal 0)`.
   - **Response** (`32 + 4 * n_formats` B, max `1,056 B`):
     `server_version: u32 (0..4, MUST equal 1)` || `cpu_threads: u32 (4..8)` || `max_ram_bytes: u64 (8..16)` || `capabilities: u64 (16..24, MUST set CAP_EXPERT_FABRIC)` || `max_batch_tokens: u32 (24..28, 1..=1024)` || `n_formats: u16 (28..30, <= 256)` || `reserved: u16 (30..32, MUST equal 0)` || `format_ids: u32[n_formats] (32..32+4*n_formats)`.
     - Every entry in `format_ids` **MUST** be unique (duplicate IDs are rejected). Range `0x0000_0000..=0x0000_FFFF` maps to GGML type IDs.

2. **`ExpertAssign` (`op = 25`, `FrameHeader::flags == 0`)**:
   - **Request** (`36 B` fixed header + optional `32 B` `model_hash` + `16 * n_layer_specs B` + `4 * n_assignments B`, max `327,748 B`):
     `plan_epoch: u64 (0..8)` || `n_layers: u32 (8..12, 1..=4096)` || `n_experts: u32 (12..16, 1..=65536)` || `n_embd: u32 (16..20, 1..=65536)` || `ff_dim: u32 (20..24, > 0)` || `flags: u32 (24..28)` || `n_layer_specs: u32 (28..32)` || `n_assignments: u32 (32..36, <= 65536)` || *(optional `model_hash: [u8; 32]` at `36..68` iff `ASSIGN_FLAG_HAS_MODEL_HASH`)* || `layer_specs: ExpertLayerSpec[n_layer_specs]` || `assignments: ExpertIdPair[n_assignments]`.
     - **Flag invariants**: `0x01 = ASSIGN_FLAG_RESET` (reset/replace arena; `0` = append), `0x02 = ASSIGN_FLAG_KEEP_EXISTING` (retain matching already-loaded experts and return `missing_bitmap`), `0x04 = ASSIGN_FLAG_HAS_MODEL_HASH` (attach 32-byte `model_hash`). Any unknown bits `(flags & !0x07) != 0` **MUST** be rejected. `ASSIGN_FLAG_KEEP_EXISTING (0x02)` **REQUIRES** `ASSIGN_FLAG_RESET (0x01)`. `n_layer_specs` **MUST** equal `n_layers` when `ASSIGN_FLAG_RESET` is set and **MUST** equal `0` when `ASSIGN_FLAG_RESET` is unset.
     - **`ExpertLayerSpec` (`16 B`)**: `gate_format_id: u32 (0..4)` || `up_format_id: u32 (4..8)` || `down_format_id: u32 (8..12)` || `flags: u32 (12..16)`.
       - `flags & 0x0F` (`EXPERT_ACT_MASK`, bits `[3:0]`) encodes `act_type`: `0 = SwiGLU` (`silu(gate) * up`), `1 = GeGLU` (`gelu(gate) * up`), `2 = ReGLU` (`relu(gate) * up`, Rust constant `EXPERT_ACT_RELU2 = 2`; computes gated `ReGLU`, not ungated `relu(x)^2`), `3 = SiLU_NoGate` (`silu(gate)` with `up_len == 0`). Values `4..=15` are reserved and **MUST** be rejected.
       - `flags & 0x0000_FFF0` (bits `[15:4]`, `EXPERT_RESERVED_FLAGS_MASK`) is reserved and **MUST** be `0` (non-zero rejected).
       - `(flags >> 16) as u16` (bits `[31:16]`, `EXPERT_CLAMP_F16_MASK`) encodes an optional IEEE-754 binary16 positive finite SwiGLU clamp limit `L`: `0x0000` means unclamped (`+INF`), and non-zero values **MUST** lie in `0x0001..=0x7BFF` (positive finite binary16) and **MUST** be paired with `act_type == 0 (SwiGLU)` (non-SwiGLU, negative, subnormal/zero-neg, Inf, or NaN values **MUST** be rejected). Workers supporting clamped SwiGLU advertise `CAP_EXPERT_SWIGLU_CLAMP = 1 << 10` in `ExpertHelloRsp::capabilities`.
     - **`ExpertIdPair` (`4 B`)**: `layer_id: u16 (0..2, < n_layers)` || `expert_id: u16 (2..4, < n_experts)`.
   - **Response** (`24 B` fixed header + optional `KEEP_EXISTING` suffix, max `8,224 B`):
     `plan_epoch: u64 (0..8)` || `accepted_count: u32 (8..12)` || `total_assigned: u32 (12..16)` || `allocated_bytes: u64 (16..24)`.
     - When `ASSIGN_FLAG_KEEP_EXISTING` is unset in the request, the response is strictly `24 B` (no suffix).
     - When `ASSIGN_FLAG_KEEP_EXISTING` is set, the response appends `already_loaded_count: u32 (24..28, <= accepted_count)` || `bitmap_bytes: u32 (28..32, == ceil(accepted_count / 8))` || `missing_bitmap: [u8; bitmap_bytes] (32..32+bitmap_bytes)`. Bit `i` (`(missing_bitmap[i >> 3] >> (i & 7)) & 1`) is `1` if assignment `i` is missing and requires `ExpertLoad`, or `0` if already loaded. Unused trailing bits in the final byte **MUST** be `0`.

3. **`ExpertLoad` (`op = 26`, `FrameHeader::flags == 0`)**:
   - **Request** (`16 B` fixed header + variable items, total `<= 64 MiB` / `MAX_EXPERT_LOAD_FRAME_BYTES`):
     `plan_epoch: u64 (0..8)` || `n_items: u32 (8..12, <= 4096)` || `flags: u32 (12..16, bit 0 = EXPERT_LOAD_FLAG_FINAL = 0x01; unknown bits (flags & !0x01) != 0 MUST be rejected)`.
     - Followed by `n_items` entries, each with a `20 B` item header (`layer_id: u16` || `expert_id: u16` || `gate_len: u32` || `up_len: u32` || `down_len: u32` || `extra_len: u32`) and contiguous `gate_bytes[gate_len]`, `up_bytes[up_len]`, `down_bytes[down_len]`, `extra_bytes[extra_len]` (`extra_len == 0` for standard 3-matrix MoE; `up_len == 0` for `SiLU_NoGate`).
   - **Response** (`24 B` fixed):
     `plan_epoch: u64 (0..8)` || `loaded_items: u32 (8..12)` || `total_loaded: u32 (12..16)` || `loaded_bytes: u64 (16..24)`.

4. **`ExpertEval` (`op = 27`, `FrameHeader::flags = dtype` in `1..=4`, single unified weighted-reduce contract)**:
   - **Request** (`24 B` fixed header + `pairs` + `weights` + `zero_pad_to_64` + `x_rows`):
     `plan_epoch: u64 (0..8)` || `layer_id: u32 (8..12)` || `n_embd: u32 (12..16, 1..=65536)` || `n_active_tokens: u16 (16..18, 1..=1024)` || `n_pairs: u16 (18..20, 1..=8192)` || `dtype: u8 (20, MUST equal FrameHeader::flags & 0x0F)` || `eval_flags: u8 (21, MUST equal 0)` || `_pad: u16 (22..24, MUST equal 0)` || `pairs: (active_tok_idx: u16, expert_id: u16)[n_pairs]` (every `active_tok_idx < n_active_tokens`) || `weights: f32[n_pairs]` (all finite) || `zero_pad_to_64` (to `x_offset = align_up_64(24 + n_pairs * 8)`, verified via `verify_zero_pad_64`) || `x_rows` (`encoded_matrix_bytes(dtype, n_active_tokens, n_embd)` bytes).
   - **Response** (`24 B` fixed header + `40 B` zero pad to exact offset `64` + `out_rows`):
     `plan_epoch: u64 (0..8)` || `layer_id: u32 (8..12)` || `n_embd: u32 (12..16, 1..=65536)` || `n_out_rows: u16 (16..18, 1..=1024, equals n_active_tokens)` || `dtype: u8 (18, MUST equal FrameHeader::flags & 0x0F)` || `eval_flags: u8 (19, MUST equal 0)` || `compute_us: u32 (20..24)` || `zero_pad_64: [u8; 40] (24..64, MUST be all 0x00 via verify_zero_pad_64)` || `out_rows` (`encoded_matrix_bytes(dtype, n_out_rows, n_embd)` bytes; weighted sum per active token, with `0`-pair tokens producing exact zeros).

### 7.4 Accord Control Extension: Managed Island Agent RPC (`op = 32`) & Binary `SliceChunk` (`op = 33`)

1. **`AgentRpc` (`op = 32`, UTF-8 JSON `<= 1 MiB`)**:
   Uses a flat, language-neutral internally tagged `"op"` discriminator (`snake_case`) so standard JSON parsers in Go, Python, C++, Swift, and Rust decode every command uniformly:
   - **Requests (`AgentControlReq`)**:
     - `{"op": "probe"}`
     - `{"op": "has_slice", "slice_sha256": "<64-hex>", "expected_bytes": 1073741824}`
     - `{"op": "begin_slice_upload", "slice_sha256": "<64-hex>", "expected_bytes": 1073741824}`
     - `{"op": "commit_slice_upload", "slice_sha256": "<64-hex>"}`
     - `{"op": "start_worker", "stage_id": 1, "role": "Tail", "first_layer": 20, "end_layer": 48, "manifest_id_hex": "<64-hex>", "slice_sha256_hex": "<64-hex>", "plan_epoch": 1, "backend": "vulkan", "device": 0, "wire_quant": "q8_0", "ctx_len": 8192, "tap_layers": [35, 45], "resource_box": {"max_chunk": 512, "max_window": 8}}`
       - Required `start_worker` fields (all shown in the example above): `stage_id`, `role`, `first_layer`, `end_layer`, `manifest_id_hex`, `slice_sha256_hex`, `plan_epoch`, `backend`, `device` (required single-GPU index, unlike `start_expert_worker` where `device` defaults to `0`), `wire_quant`, `ctx_len`, `tap_layers`.
       - Optional `start_worker` fields (omitted when unset or empty): `local_model_override`, `devices` (`number[]` for multi-GPU coalescing), `device_vram_budgets` (`number[]`), `device_splits` (`number[]`), `drafter`, `draft_slice_sha256` (`string`, optional 64-hex SHA-256 of a cached companion draft GGUF slice), `adapter_id`, `kv_cache`, `resource_box` (`object`: `vram_budget_bytes`, `vram_reserve_mib`, `ram_budget_bytes`, `ram_keep_mib`, `spill_budget_bytes`, `cpu_cores`, `max_chunk`, `max_window`), `engine_args` (`string[]`), `trace_stage` (`boolean`), `engine` (e.g. `"accord-engine-llamacpp"` or `"accord-engine-strata"`), `group`.
     - `{"op": "start_expert_worker", "backend": "cpu", "device": 0, "threads": 8, "max_ram_bytes": 25769803776}`
       - Launches a standalone Expert Fabric worker (`--accord-expert-worker`) and replies with `AgentControlRsp::WorkerStarted`, deriving `edge_secret` with `stage_id = 0`. All fields are optional (`backend` defaults to `""`, `device` to `0`; optional keys omitted when unset or empty: `threads`, `max_ram_bytes`, `io_timeout_secs`, `engine`, `engine_args`, `group`).
     - `{"op": "stop_worker"}`
     - `{"op": "shutdown_agent"}`
     - `{"op": "revoke_link", "group": "lab"}` *(`group` optional)*
     - `{"op": "get_logs", "role": "all", "tail_lines": 100, "since_seq": 1}` *(pull-based bounded log fetch from the Agent's 2,000-line / 512 KiB ring buffer; `role` in `"all"|"agent"|"stage"|"expert"`, `tail_lines` capped server-side at `500`, `since_seq` optional monotonic cursor)*
     - `{"op": "get_telemetry", "include_clocks": true, "include_ring_samples": false}` *(on-demand pull of OS/hardware telemetry; zero background polling unless `--sample-telemetry` is explicitly opted in on the Agent)*
   - **Responses (`AgentControlRsp`)**:
     - `{"op": "probe", "island_id": "...", "cache_dir": "...", "has_engine_bin": true, "hardware_json": "{...}", "max_active_stages": 1, "protocol_version": "0.6.0", "accord_version": "0.6.0", "plugins_json": "[...]", "worker_busy": false, "active_group": null}` *(optional metadata fields default cleanly when omitted by older peers)*
     - `{"op": "slice_status", "cached": true}`
     - `{"op": "upload_ack"}`
     - `{"op": "worker_started", "stage_addr": "192.0.2.30:30552", "responder_id": "edge_minipc.gpu0", "edge_nonce_hex": "<64-hex>"}` *(Both Agent and Host derive the 32-byte per-worker `edge_secret = HMAC-SHA256(island_secret, b"acrd-edge-v1\0" || edge_nonce || u16_le(stage_id))` locally, where `stage_id` is a 2-byte little-endian `u16` (`stage_id = 0` / `0x00, 0x00` for `start_expert_worker`); no plaintext edge secret is transmitted on the wire.)*
     - `{"op": "worker_stopped"}`
     - `{"op": "agent_shutting_down"}`
     - `{"op": "link_revoked"}`
     - `{"op": "logs", "lines": [{"seq": 1, "ts_ms": 0, "source": "agent", "text": "..."}], "next_seq": 2, "truncated": false}`
     - `{"op": "telemetry", "os": "linux"}` *(all OS-specific fields such as `cpu_freq_mhz`, `gpu_freq_mhz`, `gpu_temp_c`, `gpu_power_w`, `gpu_util_pct`, `thermal_state`, `battery_pct`, `battery_temp_c`, `charging`, `mem_avail_bytes`, `mem_total_bytes`, `swap_used_bytes`, `worker_rss_bytes`, `metal_working_set_bytes`, `last_perf_summary`, and `ring_samples` are optional and omitted when unavailable)*
     - `{"op": "error", "message": "..."}`

2. **`SliceChunk` (`op = 33`, Binary Chunk Payload `<= 8 + 4 MiB`)**:
   ```text
   offset: u64 (8 B LE) || data: [u8; chunk_len]   // 1 <= chunk_len <= 4,194,304
   ```
   After `begin_slice_upload`, the `Host` transmits chunks at explicit file byte `offset`s; upon `commit_slice_upload`, the Agent verifies that the complete staged file matches `expected_bytes` and `SHA-256 == slice_sha256` before atomically renaming it into `cache_dir`.

---

## 8. Multi-Slot Interleaving & Interoperability Checklist

### 8.1 Multi-Slot State Multiplexing (`slot_id: u16`)

A stage worker advertising `max_slots = S` (`S >= 1`) in `ReadyAck` maintains `S` independent per-slot execution contexts (`0 <= slot_id < S`) sharing immutable model weights:
- Each slot isolates its own `forwarded_pos`, KV cache pages, recurrent GDN/SSM state rollback ring, and `pending_token` state.
- Pipeline coordinators **MAY** interleave Slot `0` on `Tail` concurrently with Slot `1` on `Head` over the same `AuthenticatedChannel` (processing requests in strict `frame_seq` arrival order) or across parallel per-stage channels.
- `(req_id, op_seq)` monotonicity is enforced per connection across accepted operations (pre-execution validation rejections do not advance the cursor).
- `ResetSession` with `hdr.slot_id == 0xFFFF` (`u16::MAX`) resets all `S` slots and—when paired with a strictly newer `plan_epoch`—lifts epoch-wide quarantine; `slot_id < S` resets only that slot within the current healthy `plan_epoch`.

### 8.2 Ten-Point Interoperability Checklist for Implementers

1. **Pre-Allocation Defense**: Always run `FrameBounds::validate_header` on the 24-byte `FrameHeader` *before* allocating `payload_len` bytes.
2. **Strict Clean-EOF vs Mid-Frame Drop**: Return clean EOF *only* when `0` bytes are read at byte `0` of a new `FrameHeader`; treat any partial header, payload, or 32B trailer EOF as fatal `UnexpectedEof`.
3. **Constant-Time Tag Verification**: Compare all 32-byte HMAC tags in constant time before parsing untrusted payload fields, and close pre-auth handshake connections silently without `ErrorRsp` on failure.
4. **Peer Credential Policy Binding**: Pair per-key role separation (distinct per-edge secrets) with `expected_responder_id`, `expected_responder_role`, `expected_edge_kind`, and `allowed_initiator_roles` checks during `AuthInit` so worker keys excluding `Host` can never impersonate `Host`.
5. **Directional Sequence Saturation**: Never wrap `frame_seq` past `u64::MAX`; fail closed and re-handshake.
6. **64-Byte Zero-Pad Verification**: Pad aligned tensor starts (`PrefillChunkReq`, `ForwardWindowReq`, `ActivationRsp`, `StageOutputStepReq` when `dtype != None`, `ExpertEvalReq`, and `ExpertEvalRsp`) with `0x00` to `offset % 64 == 0`, and reject non-zero padding bytes on decode.
7. **Opaque Relay Preservation**: Never decode `Q8_0` / `BF16` / `F16` tensors to `F32` on intermediate coordinators (`Host`); forward `hidden_encoded`, `TapBlock`, and `AuxBlock` slices byte-for-byte.
8. **`ggml`-Exact `Q8_0` Arithmetic**: Reject `NaN`/`±Inf` and `amax > 8,319,008.0f32`; compute `id = 1.0f32 / (amax / 127.0f32)` in `f32` and round halfway ties away from zero.
9. **Hybrid Recurrent Rollback**: Snapshot or ring-buffer in-place recurrent states (GDN / SSM) at window boundaries so `rollback_tokens > 0` restores exact mathematical state at `pos`.
10. **JSON Forward Compatibility**: Serialize optional `None`/`null` tuning keys with omission (`skip_serializing_if_none`) and parse unknown/missing optional keys with safe defaults (`#[serde(default)]`).
