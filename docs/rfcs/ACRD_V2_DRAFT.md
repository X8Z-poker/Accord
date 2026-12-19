# ACRD v2 Protocol Evolution Draft (RFC / Future Planning Note)

[日本語版 (ACRD_V2_DRAFT.ja.md)](ACRD_V2_DRAFT.ja.md)

- **Status**: Draft RFC (Design Memo — Not Yet Implemented)
- **Prerequisite**: `ACRD v1` (`docs/ACRD_WIRE_SPEC.md`) is the canonical, verified wire bus for TCP (`1GbE`–`10GbE` / WireGuard) and baseline `shm://`.
- **Activation Gate**: Implementation begins only once local multi-GPU (PCIe P2P / heterogeneous multi-GPU) or RDMA becomes a clear priority for end-to-end verification.

---

## 1. Motivation: Decoupling Semantics from TCP Transport

`ACRD v1` targets heterogeneous inference across commodity TCP (`1GbE` / `2.5GbE` / `10GbE` / WireGuard) using `SecurityProfile::TrustedBus = 0` (1-RTT mutual HMAC-SHA256 authentication + per-frame 32B MAC).

On **same-host PCIe Gen4/5 (`24–64 GB/s`) or GPU-to-GPU P2P (`cudaIpcMemHandle`, `VK_KHR_external_memory`, `dma-buf`, unified memory)**, TCP-oriented framing introduces avoidable bottlenecks:

1. **Per-payload CPU HMAC-SHA256**: Negligible on 1–10GbE TCP (`0.1–1.2 GB/s`), but at PCIe speeds sweeping every multi-MiB tensor through CPU cache becomes the primary throughput ceiling and defeats direct GPU-to-GPU DMA.
2. **Inline serialization & Host relay hops**: Stages co-located on the same machine should pass registered memory handles and aligned offsets rather than copying full activation matrices through sockets.

`ACRD v2` therefore decouples **inference semantics** from **transport framing / integrity**, allowing local PCIe/IPC links to strip per-payload MAC and inline serialization cleanly.

---

## 2. Core Architecture: Control / Data Plane Separation

`ACRD v2` preserves core `ACRD v1` semantics:
- 32-byte `OpHeader` (`plan_epoch`, `req_id`, `op_seq`, `position`, `slot_id`, `dtype`, `op_flags`)
- 1-Window 1-RTT execution, lazy `rollback_tokens`, `TailOutput` `StageOutputStep (op = 23)` and Expert Fabric (`op = 24..=27`)
- Unified `TapDescriptor` / `TapBlock` and `AuxBlock` (including `AUX_FLAG_OPTIONAL`)
- 64-byte alignment (`align_up_64` / `SHM_HEADER_BYTES = 64`) and opaque tensor relay

Below the semantic layer, transport splits into a tiny authenticated **Control Plane** and a pluggable **Data Plane**:

```mermaid
flowchart TB
    subgraph CP["Control Plane (Tens of Bytes / Authenticated & Ordered)"]
        Op["OpHeader (32B) + BufferDescriptor (region_id, byte_offset, byte_len, fence_value)"]
    end

    subgraph DP["Data Plane (Pluggable Per-Edge Transport)"]
        TCP["Profile A: TrustedBus TCP (v1 Baseline)\nInline payload + 32B HMAC"]
        LOCAL["Profile B: LocalZeroCopy (v2 Primary)\nPCIe P2P / GPU IPC / shm://\nZero payload MAC, zero CPU touch, OS IPC isolation"]
        RDMA["Profile B+: RDMA / RoCEv2 (Future)\nMR (rkey, vaddr, len) + completion queue"]
        SEC["Profile C: SecureWan (Opt-In Reserved)\nSecurityProfile >= 1 / FLAG_RESERVED_SECURE"]
    end

    CP --> TCP
    CP --> LOCAL
    CP --> RDMA
    CP --> SEC
```

---

## 3. Transport Profile Matrix

| Profile | Primary Target | Trust Boundary | Tensor Transfer | Payload MAC / Encryption |
| :--- | :--- | :--- | :--- | :--- |
| **`TrustedBus` (`v1` Baseline)** | Trusted LAN / WireGuard TCP | 1-RTT mutual HMAC + RBAC | Inline frame payload (64B-aligned) | 32B HMAC / No encryption |
| **`LocalZeroCopy` (`v2` Primary)** | Same-host PCIe / multi-GPU / `shm://` | OS process UID, IPC fd passing, Windows DACL | `BufferDescriptor` handle + offset passing | **Omitted (0 CPU byte touch)** |
| **`DirectRing` (`v2` Extension)** | 3+ stage pipelines (TCP or PCIe) | Per-edge secret or OS IPC isolation | Direct `Head -> Stage -> Tail` data edges (`Host` controls only) | Selected per edge kind |
| **`SecureWan` (Opt-In Reserved)** | Untrusted networks without VPN (explicit perf trade-off) | `SecurityProfile >= 1` (ephemeral KEX + AEAD) | Inline frame payload | Opt-in (`FLAG_RESERVED_SECURE = 0x80`) |

### 3.1 Proposed `BufferDescriptor` Primitive (`32 B` LE)

Under `LocalZeroCopy`, activation frames carry only a fixed 32-byte descriptor on the control plane instead of inline tensor bytes:

```text
BufferDescriptor (32 B LE):
  handle_kind : u8    // 1 = ShmSlot, 2 = CudaIpc, 3 = VulkanExtMem, 4 = DmaBuf, 5 = RdmaMr
  flags       : u8    // bit 0 = device_resident, bit 1 = host_pinned
  reserved    : u16   // 0
  region_id   : u32   // Pre-registered shared memory / GPU pool ID exchanged at HelloReady
  byte_offset : u64   // Offset within region_base[region_id], 64B-aligned (offset % 64 == 0 REQUIRED)
  byte_len    : u64   // Exact encoded_matrix_bytes(dtype, rows, row_width)
  fence_value : u64   // Timeline semaphore / CUDA event / atomic sequence value
```

- **Setup (once)**: During `HelloReady` or pool registration, adjacent stages exchange shared memory / external GPU memory handles (`shm://`, `VK_KHR_external_memory`, `cudaIpcMemHandle`, `dma-buf`) and timeline sync handles bound to `region_id`.
- **Hot Path (per window)**: Upstream writes directly into `region_base[region_id] + byte_offset`, signals `fence_value`, and sends `OpHeader + BufferDescriptor` over the control plane. Downstream waits on `fence_value` and reads directly in-kernel (`0` CPU copies, `0` CPU MAC sweeps).
- **Hybrid Cluster Composition**: Because profiles bind per edge (`EdgeKind`), a single cluster seamlessly mixes `LocalZeroCopy` between local GPUs and `TrustedBus` TCP to remote LAN nodes.

---

## 4. Companion `v2+` Roadmap Candidates

1. **Direct Ring (`Host`-bypassed stage-to-stage data edges)**: Realize `PipelineRoutingMode::DirectRing` for 3+ stages so `Host` handles only orchestration, verification verdicts, and slot scheduling.
2. **Multi-Slot Pipeline Parallelism (Slot Interleaving)**: Leverage `v1`'s `slot_id: u16` so `Head` executes Slot `1` while `Tail` executes Slot `0`, eliminating pipeline bubbles under concurrent requests.
3. **Double-Buffered Ping-Pong Prefetch**: Alternate even/odd `region_id` slots to fully overlap chunk transfer with next-chunk compute during long prefills.

---

## 5. Non-Breaking Invariants to Preserve During `v1` Evolution

To ensure a painless `v1 -> v2` transition, `v1` implementations MUST preserve:
1. **Transport-agnostic semantics**: Keep TCP/socket specifics out of `OpHeader`, `TapDescriptor`, and `AuxBlock`.
2. **64-byte alignment & opaque relay**: Keep primary activation buffers 64-byte aligned and opaque across coordinators.
3. **Reserved extension slots**: Never repurpose unassigned bits in `ReadyAck::capabilities` (`11..63`), `SecurityProfile` (`1..=255`), `FLAG_RESERVED_SECURE` (`0x80`), or `EdgeKind` (`4..=255`).
