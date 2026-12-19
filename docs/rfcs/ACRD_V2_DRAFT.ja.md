# ACRD v2 プロトコル拡張草案（RFC / 将来計画メモ）

[English Version (ACRD_V2_DRAFT.md)](ACRD_V2_DRAFT.md)

- **ステータス**: Draft RFC（設計メモ・実装未着手）
- **前提**: `ACRD v1`（`docs/ACRD_WIRE_SPEC.ja.md`）は TCP（1GbE〜10GbE / WireGuard）および基本 `shm://` 上の推論バスとして機能・検証済み。
- **着手条件**: 同一マシン内マルチ GPU（PCIe P2P / 異種複数 GPU）または RDMA の検証・運用需要が明確になった段階で実装フェーズへ移行する。

---

## 1. 背景と目的：なぜ `v2` 思想が必要か

`ACRD v1` は「1GbE / 2.5GbE / 10GbE TCP 越しの異種デバイス協調推論」を主な対象とし、`SecurityProfile::TrustedBus = 0`（1-RTT 相互 HMAC-SHA256 認証＋全フレーム 32B MAC）で安全性とゼロコピーのバランスを最適化した。

しかし、**同一ホスト内の PCIe Gen4/5（24〜64 GB/s）や GPU 間 P2P（CUDA IPC / Vulkan External Memory / `dma-buf` / ユニファイドメモリ）** 上で複数ステージを繋ぐ場合、TCP 前提の仕組みがそのままボトルネックになる：

1. **全ペイロード HMAC-SHA256 の CPU 走査コスト**：ネットワーク帯域（0.1〜1.2 GB/s）では隠れていた CPU 側 MAC 計算（SHA-NI でも数 GB/s 級）が、PCIe 帯域下では最大の律速要因になり、GPU→CPU→GPU の不要なキャッシュ汚染を引き起こす。
2. **インライン・シリアライズと `Host` 経由ホップ**：同一ホスト上の Stage A → Stage B 間で巨大テンソルをソケットバッファへシリアライズし直す必要がなく、GPU メモリや共有メモリのハンドル／オフセットだけを直接渡せば済む。

そこで `ACRD v2` では、**「推論プロトコルの意味論（Semantics）」と下位トランスポート（Wire Framing / Integrity / Transport）を明確に分離** し、PCIe / ローカル IPC 接続時は不要なオーバーヘッドを丸ごと外せる設計を目指す。

---

## 2. 核心アーキテクチャ：制御プレーンとデータプレーンの分離

`ACRD v1` が確立した推論の **主要な意味論は `v2` でも維持** する：
- 32B `OpHeader`（`plan_epoch`, `req_id`, `op_seq`, `position`, `slot_id`, `dtype`, `op_flags`）
- 1-Window 1-RTT 実行・遅延 `rollback_tokens`・`TailOutput` `StageOutputStep (op = 23)` および Expert Fabric（`op = 24..=27`）
- `TapDescriptor` / `TapBlock` および `AuxBlock`（`AUX_FLAG_OPTIONAL` 含む）
- 64B 境界整列（`align_up_64` / `SHM_HEADER_BYTES = 64`）と不透明中継原則

その上で、下位のトランスポート層を **制御プレーン（Control Plane）** と **データプレーン（Data Plane）** に分離する：

```mermaid
flowchart TB
    subgraph CP["Control Plane (数十 B / 認証・順序保証)"]
        Op["OpHeader (32B) + BufferDescriptor (region_id, byte_offset, byte_len, fence_value)"]
    end

    subgraph DP["Data Plane (トランスポート別に差替可能)"]
        TCP["Profile A: TrustedBus TCP (v1 現行)\nインラインペイロード + 32B HMAC"]
        LOCAL["Profile B: LocalZeroCopy (v2 主軸)\nPCIe P2P / GPU IPC / shm://\nMAC なし・CPU 非接触・OS 権限隔離"]
        RDMA["Profile B+: RDMA / RoCEv2 (将来)\nMR (rkey, vaddr, len) + 完了キュー"]
        SEC["Profile C: SecureWan (オプトイン予約)\nSecurityProfile >= 1 / FLAG_RESERVED_SECURE"]
    end

    CP --> TCP
    CP --> LOCAL
    CP --> RDMA
    CP --> SEC
```

---

## 3. 想定トランスポート・プロファイル階層

| プロファイル | 主用途 | 信頼境界 | テンソル本体転送 | ペイロード MAC / 暗号化 |
| :--- | :--- | :--- | :--- | :--- |
| **`TrustedBus` (`v1` 現行)** | 信頼済み LAN / WireGuard 上の TCP | 1-RTT 相互 HMAC＋ロール認可 | フレーム内インライン（64B 整列） | 32B HMAC あり / 暗号化なし |
| **`LocalZeroCopy` (`v2` 主軸)** | 同一ホスト内 PCIe / 複数 GPU / `shm://` | OS プロセス権限・IPC fd・Windows DACL | `BufferDescriptor` によるハンドル＋オフセット参照渡し | **完全省略（0 CPU 走査）** |
| **`DirectRing` (`v2` 拡張)** | 3 段以上の多段パイプライン（TCP / PCIe 共通） | ステージ間エッジ鍵または OS IPC 権限 | `Head -> Stage -> Tail` 直接転送（`Host` は制御のみ） | エッジ種別に応じて選択 |
| **`SecureWan`（オプトイン予約）** | VPN なしの非信頼網（性能低下を許容する特殊用途） | `SecurityProfile >= 1`（一時鍵交換＋AEAD） | フレーム内インライン | あり（`FLAG_RESERVED_SECURE = 0x80`） |

### 3.1 `LocalZeroCopy`（PCIe / GPU IPC）の最小プリミティブ案

`LocalZeroCopy` では、活性化ペイロード本体をワイヤに載せず、制御フレーム上に固定長 **`BufferDescriptor`**（例：`32` バイト）のみを載せる：

```text
BufferDescriptor (32 B LE):
  handle_kind : u8    // 1 = ShmSlot, 2 = CudaIpc, 3 = VulkanExtMem, 4 = DmaBuf, 5 = RdmaMr
  flags       : u8    // bit 0 = device_resident, bit 1 = host_pinned
  reserved    : u16   // 0
  region_id   : u32   // HelloReady 時に事前登録・交換済みの共有メモリ／GPU プール ID
  byte_offset : u64   // region_base[region_id] 内の 64B 境界整列オフセット（offset % 64 == 0 必須）
  byte_len    : u64   // encoded_matrix_bytes(dtype, rows, row_width) と厳密一致
  fence_value : u64   // Timeline Semaphore / CUDA Event / atomic sequence 同期値
```

- **初期化フェーズ（1 回のみ）**：`HelloReady` または専用制御 RPC で、ステージ間の共有バッファプール（`shm://` / `VK_KHR_external_memory` / `cudaIpcMemHandle` / `dma-buf`）とタイムライン同期オブジェクトを事前登録し、`region_id` に紐づける。
- **ホットパス（1 ウィンドウごと）**：上流 GPU が `region_base[region_id] + byte_offset` へ直接出力を書き出して `fence_value` をシグナルし、制御プレーン経由で `OpHeader + BufferDescriptor` だけを下流へ通知する。下流 GPU は `fence_value` 待機後、そのままカーネル入力として読む（CPU メモリコピー `0` 回・MAC 計算 `0` 回）。
- **ハイブリッド構成（同一ホスト PCIe ＋ LAN 越し別マシン）の混在**：エッジ単位（`EdgeKind`）でプロファイルを切り替えられるため、「同一ホスト内の GPU0 ↔ GPU1 は `LocalZeroCopy`、ローカルホスト ↔ LAN 越しリモート機は `TrustedBus` TCP」という 1 クラスタ内混在が自然に成立する。

---

## 4. `v2` 以降で併せて検討する拡張候補

1. **Direct Ring（`Host` 非経由のステージ直結データプレーン）**：
   - 3 ステージ以上では `Head -> Stage -> Tail` を直接結び、`Host` は `OpHeader` の開始・完了・投機採択数だけを受け取る（`PipelineRoutingMode::DirectRing` の実データプレーン実装）。
2. **マルチスロット・パイプライン並列（Slot Interleaving）**：
   - `v1` で導入済みの `slot_id: u16` を使い、`Tail` が Slot `0` を演算中に `Head` が Slot `1` を流すことで、複数同時リクエストやバッチ推論時のパイプラインバブルを削減する。
3. **非同期パイプライン・プリフェッチ（Double-Buffered Ping-Pong Slots）**：
   - `BufferDescriptor` のダブルバッファ（偶数／奇数 `region_id`）により、Prefill チャンク転送と次チャンクの GPU 演算を完全オーバーラップさせる。

---

## 5. `ACRD v1` 運用中に守っておくべき非破壊ルール

将来 `v2` へ円滑に移行するため、`v1` の保守・エンジン実装中は以下の 3 点だけを崩さないこと：

1. **意味論とトランスポートの非結合**：`OpHeader`、`TapDescriptor`、`AuxBlock` に TCP 固有（ソケット長・IP 等）の前提を混ぜない。
2. **64B 整列と不透明バイト表現の維持**：主テンソルは常に 64B 境界・不透明表現とし、中間層で `F32` 変換しない。
3. **予約枠の温存**：`ReadyAck::capabilities: u64`（未使用ビット `11..63`）、`SecurityProfile`（`1..=255`）、`FLAG_RESERVED_SECURE`（`0x80`）、および `EdgeKind`（`4..=255`）を勝手な独自用途で潰さない。
