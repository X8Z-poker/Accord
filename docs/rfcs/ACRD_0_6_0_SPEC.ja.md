# ACRD v1（0.6 拡張プロファイル）仕様書：位置と機能の分離・`StageOutputStep`・`accord-wire-c` C-ABI

[English Version (ACRD_0_6_0_SPEC.md)](ACRD_0_6_0_SPEC.md)

本文書では、`ACRD v1`（ワイヤバージョン `version = 1`）の `0.6` 拡張プロファイルを定義し、簡略表記として `ACRD 0.6.0` を同義に用います。

- **ステータス**: 実装済み拡張仕様（ワイヤバージョン `ACRD v1` / `ACRD_VERSION = 1`、`Accord v0.6.0` で導入、複数エンジンで検証済み）
- **バージョニング整理**:
  - **下位ワイヤバージョン（固定）**: `ACRD v1`（`FrameHeader` の `version = 1`）。フレーミング、相互認証、基本オペコードなどの下位ワイヤ基盤は `ACRD v1` をそのまま継承します。`0.6` 拡張プロファイル内の拡張機能は `ReadyAck::capabilities` と `OpHeader::op_flags` でネゴシエートします。
  - **`0.6` 拡張プロファイル（本書 / `ACRD 0.6.0`）**: 位置と機能の分離、`StageOutputStep (op = 23)`、Expert Fabric（`op = 24..=27`）、統一 9 シンボル `accord-wire-c` C-ABI v4（`ACRD_CABI_VERSION = 4`）を規定します。
  - **3 層構成（論理分離）**:
    1. **ACRD v1 コアプロファイル**: `Ping (1)`, `AuthInit (2)`, `AuthReply (3)`, `HelloReady (4)`, `PrefillChunk (5)`, `ForwardWindow (6)`, `FinalizeTurn (7)`, `SaveState (8)`, `RestoreState (9)`, `ResetSession (12)`, `Shutdown (13)`, `ErrorRsp (255)` に加え、`0.6` 拡張プロファイルの `StageOutputStep (23)`、`CAP_TOKENIZER` 宣言時の `LeaderChatPrepare (16)`、および `CAP_EXPERT_FABRIC` 宣言時の Expert Fabric（`ExpertHello (24)`, `ExpertAssign (25)`, `ExpertLoad (26)`, `ExpertEval (27)`）を含みます。`accord-wire`（`--no-default-features`）および `accord-wire-c` が提供します。
    2. **任意推論拡張**: `AuxBlock`（任意タグ `6` の `AUX_KIND_REMOTE_TAP_TAG` を含む）および `TapBlock` です。（`op = 17..=22` は予約済み・未割当です。）
    3. **Accord 管理拡張（`op = 32..35`）**: 純粋な ACRD コアでは `op = 32..=63` を上位オーケストレータ拡張用に予約します。`accord-wire` では `op = 32..=35` の識別子、境界、ペアリング送受信ヘルパ、および `agent_ops` ペイロード型をすべて `feature = "agent-rpc"` 配下へ分離しています。
- **対象リポジトリ**: `Accord`（MIT コア：`crates/accord-wire`, `crates/accord-wire-c`, `crates/accord-engine`, `crates/accord-cli`）および公開 MIT 外部エンジンプラグイン（`accord-engine-llamacpp`, `accord-engine-strata`, `accord-engine-experimental-mobile`）、ならびに将来の `vLLM` / `SGLang` などの外部プラグイン
- **前提文書**: [docs/ACRD_WIRE_SPEC.ja.md](../ACRD_WIRE_SPEC.ja.md)（`ACRD v1` 仕様書）
- **関連文書**: [docs/rfcs/ACRD_V2_DRAFT.ja.md](ACRD_V2_DRAFT.ja.md)（未実装の将来トランスポート分離 RFC）
- **ライセンス**: MIT（ベンダー中立・推論エンジン非依存）

---

## 1. 背景と設計目的

`ACRD v1` の下位ワイヤ基盤は、24 バイトのフレームヘッダ、1-RTT 相互 HMAC-SHA256 認証（`TrustedBus`）、事前確保境界検査（`FrameBounds`）、64 バイト境界整列、`ggml` 互換 `Q8_0` コーデック、遅延 `rollback_tokens`、`TapBlock` / `AuxBlock`、マルチスロット `slot_id` を備えた仮想テンソルバスを確立しました。

多様な外部推論エンジンで異種・多段パイプラインを素直に構成するため、`0.6` 拡張プロファイルでは以下の 3 つの設計課題に対応しています。

1. **主要外部エンジンのネイティブ構造との整合**:
   `Strata`（`accord-engine-strata`）、`llama.cpp`（`accord-engine-llamacpp`）、`vLLM`、`SGLang` などの外部推論エンジンは、**先頭ステージに `Embed`、最終ステージ（`Tail`）に `Output Head + Native Drafter (MTP / Draft Block)`** を置く一直線パイプラインを前提としています。`Output` や `Drafter` を先頭ステージ（`Stage 0` / `Head`）へ固定結合すると、上流エンジンの検証・採択・ドラフトの中核ループを前後で分割する改造が必要になり、上流の更新へ追従しにくくなります。パイプライン位置と機能を分離することで、各ステージが本来の境界機能を持てるようになります。
2. **多段（`N >= 3`）パイプラインでの戻しホップと負荷集中の回避**:
   `Stage N-1` から `Stage 0` への最終隠れ状態返送が発生すると、入口と出口の通信が同一ノードに集中します。最終ステージで出力とドラフトを完結させることでこの戻しホップをなくします。
3. **非 Rust エンジン実装の参入障壁の低減**:
   共通の C-ABI 層がない場合、C++ / Python / Zig 製エンジンが `ACRD` ワーカーになるたびに HMAC 相互認証、`frame_seq`、`FrameBounds`、64B ゼロパディング、`Q8_0` 量子化を各言語で再実装する必要があります。

**`ACRD 0.6.0`（`ACRD v1` の `0.6` 拡張プロファイル）** は、`ACRD v1` の下位ワイヤ基盤（`FrameHeader` `version = 1`、フレーミング・認証・基本オペコードなど、§2〜§6・§7.1・§7.2・§7.4）を下位互換性を保ったまま継承し、以下の 3 点を定義します。

1. **位置（`StageRole`）と機能（`ReadyAck::capabilities`）の完全分離**
2. **最終ステージ GPU 内 1 発完結オペコード `StageOutputStep`（`op = 23`）**
3. **Rust コア直結の薄い C-ABI ライブラリ `accord-wire-c`（`accord_wire.h` 1 枚）**

---

## 2. 位置と機能の分離（`StageRole` × `ReadyAck::capabilities`）

### 2.1 `StageRole` の再定義（パイプライン上の位置のみ）

`StageRole`（`u8`）の値は `ACRD v1` と同じ `0..=3` とし、意味を **パイプライン上の論理位置** に限定します。

| 値 | 識別子 | 意味 |
|---:|---|---|
| `0` | `Host` | クラスタ調停オーケストレータ兼 OpenAI HTTP/SSE ゲートウェイ |
| `1` | `Head` | パイプライン先頭ステージ（`stage_id == 0`, `first_layer == 0`） |
| `2` | `Stage` | パイプライン中間ステージ（`0 < stage_id < N - 1`）、または `HeadOutput` モード時の最終ステージ（`stage_id == N - 1`） |
| `3` | `Tail` | パイプライン最終ステージ（`stage_id == N - 1`, `end_layer == n_layers`；`HeadOutput` 時は `Stage` として起動） |

*（単一ステージ `N == 1` の場合、`stage_id == 0` は従来通り `Head` とし、`CAP_IN_PLACE_HEAD_EMBED | CAP_OUTPUT_HEAD` などを併せて宣言します。）*

### 2.2 `ReadyAck::capabilities: u64` の拡張ビット割当

`ACRD v1` 仕様（§6.2）が規定する `capabilities: u64`（`0.6` 導入前の未割当ビット `3..63`、未知ビットは無視）を以下のように割り当てます。

| Bit | 定数名 | 意味 |
|---:|---|---|
| `0` | *(Reserved)* | 予約済み・未割当（`0`、旧 `CAP_FUSED_DRAFT_STEP`） |
| `1` | `CAP_IN_PLACE_HEAD_EMBED` | *(既存 `ACRD v1`)* `WireDType::None + FLAG_HAS_TOKEN_IDS` による現地埋め込みに対応 |
| `2` | `CAP_MULTI_SLOT` | *(既存 `ACRD v1`)* `max_slots > 1` マルチスロット多重化に対応 |
| **`3`** | **`CAP_TOKENIZER`** | `LeaderChatPrepare`（`op = 16`）および応答トークンの UTF-8 デトークナイズが可能 |
| **`4`** | **`CAP_OUTPUT_HEAD`** | `output_norm` + `output.weight` によるロジット計算とサンプリングが可能 |
| **`5`** | **`CAP_NATIVE_DRAFT`** | 内蔵 MTP / ドラフトブロック / 同梱ドラフトモデルによる投機提案・検証・ローカル `keep` が可能 |
| **`6`** | **`CAP_STAGE_OUTPUT_STEP`** | **`WireOp::StageOutputStep`（`op = 23`）** に対応（最終ステージでの GPU 内 1 発完結） |
| **`7`** | **`CAP_VIRTUAL_SLICE`** | 物理スライスファイル不要でフル GGUF から `[first_layer, end_layer)` 直接ロード可能 |
| **`8`** | **`CAP_NO_HIDDEN_OUT`** | `PrefillChunk` 要求の `OP_FLAG_NO_HIDDEN_OUT (0x10)` を受理し `out_rows = 0` を返却可能 |
| **`9`** | **`CAP_EXPERT_FABRIC`** | Expert Fabric（`op = 24..=27`：`ExpertHello` / `ExpertAssign` / `ExpertLoad` / `ExpertEval`）に対応 |
| **`10`** | **`CAP_EXPERT_SWIGLU_CLAMP`** | `ExpertLayerSpec::flags[31:16]` の IEEE-754 binary16 SwiGLU クランプ上限に対応 |
| `11..63` | *(Reserved)* | 将来拡張（`LocalZeroCopy` / `DirectRing` 等）用に予約 |

### 2.3 `StageOutputStep` の出力パス（`TailOutput` と同一プロセス `HeadOutput`）とトークナイザルーティング

`ClusterCoordinator` は接続済みステージ群の `ReadyAck::capabilities` と `--accord-capabilities` の `head_output` を検証し、同一の `StageOutputStep`（`op = 23`）を用いて `TailOutput` と `HeadOutput` の 2 種類の出力配置に対応します。

- **`TailOutput`（`--output-owner tail`）**: 最終ステージ `stages[N-1]` が `CAP_STAGE_OUTPUT_STEP` を宣言する標準の一直線パスです（単一ステージ `N == 1` から多段 `N >= 2` まで共通）。
- **同一プロセス `HeadOutput`（`--output-owner head`）**: `N >= 2` で Stage 0 が `--accord-capabilities` に `"head_output": true` かつ `ReadyAck` に `CAP_STAGE_OUTPUT_STEP` を宣言し、後続ステージ `stages[1..N]` が純粋な変換層（`--role stage`）として起動される構成です。コーディネータは最終層の隠れ状態を Stage 0 へ返し、Stage 0 上の同一プロセスで `StageOutputStep`（`op = 23`）を実行します。CLI の `--output-owner auto`（既定）は、Stage 0 が `head_output: true` を持つローカルホストかつ最終段がリモートのときに `head` を自動選択し、それ以外は `tail` を選びます。

- `LeaderChatPrepare (op = 16)` は、**`CAP_TOKENIZER` を宣言したステージ**（複数ある場合は `Host` に最も近いローカルステージ、既定は `TailOutput` 時 `stages[N-1]`、`HeadOutput` 時 `stages[0]`）へ送ります。
- プラグイン能力 JSON（`--accord-capabilities`）の `"protocol"` 文字列はメタデータとして `"acrd-0.6"` を推奨します（メタデータとしては `"acrd-v1"` も受理されます）。一方、Host と Island Agent 間の `Probe` 応答における `protocol_version` 検査は `major.minor` 一致（`0.6.x`）を厳格に要求し、`0.6.x` 以外の不一致バージョンは Fail-Closed で拒否します。

---

## 3. 新オペコード `StageOutputStep`（`op = 23`）とフラグ拡張

### 3.1 `OpHeader::op_flags` 拡張（`bits 4..5`、残 `6..7` 予約）

| ビット | 定数名 | 対象 Op | 意味 |
|---:|---|---|---|
| `0x10` | `OP_FLAG_NO_HIDDEN_OUT` | `PrefillChunk (5)`, `StageOutputStep (23)` | `PrefillChunk` では応答 `ActivationRsp` の隠れ状態出力を省略します（`out_rows = 0, hidden_len = 0, hdr.dtype = None`）。`StageOutputStep` では中間チャンクを表し（`OP_FLAG_PREFILL_FINAL` / `OP_FLAG_TAIL_REDUCE` と排他）、応答は `accepted_count == 0`、`emitted_count == 0`、`next_window_len == 0`、`upstream_rollback_tokens == 0` が必須です。 |
| `0x20` | `OP_FLAG_PREFILL_FINAL` | `StageOutputStep (23)` | Prefill 最終チャンク実行、末尾行サンプリング、初回ドラフト提案を行うモードです（`dtype != None` 時に `OP_FLAG_TAIL_REDUCE (0x01)` と併用して 1 行 `hidden_encoded` 入力を取れます）。未セット時は Decode 投機検証ウィンドウモードです。 |

*（`OP_FLAG_NO_HIDDEN_OUT` が立った `PrefillChunk` 応答に限り、`ActivationRsp` の `hdr.dtype == WireDType::None`, `out_rows == 0`, `hidden_len == 0` を正当とします。また、`TailOutput` モードの中間 `PrefillChunkReq` 上で上流 `TapBlock` を最終ステージへ渡す際は、任意の `AuxBlock` タグ `AUX_KIND_REMOTE_TAP_TAG = 6`（`AUX_FLAG_OPTIONAL = 0x0001`）で包んで送るため、非対応の既存ワーカーでも安全に無視できます。）*

### 3.2 `TailOutput` モードの通信シーケンス（2 ステージ = 2 RPC / Stage 0 がローカル・Tail がリモート時は 1 LAN RTT）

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

**このシーケンスの利点**:

1. **上流エンジンの中核ループを分割せずに維持**: `Strata` や `llama.cpp` などの外部エンジンでは、`Stage N-1` が `StageOutputStep` 1 回の呼び出し内で「上流隠れ状態の入力 → ウィンドウ前進 → 採択判定 → 確定トークン保持（`1 + k`）→ 次ドラフト生成」を上流の単機ループと同じ順序でそのまま実行できます。
2. **最終ステージ側の巻き戻し通信ゼロ**: `Stage N-1` は受信済みの `hidden_mid` を保持したままその場で `keep(1 + k)` を完了します。そのため次サイクルで `Stage N-1` に送る `rollback_tokens` は通常の投機検証では `0` になります（明示的な巻き戻し時のみ非ゼロ。上流 `Stage 0..N-2` のみ `upstream_rollback_tokens = n_tokens - (1 + k)` を次ウィンドウにピギーバック適用）。EOS/停止で `next_window_len == 0` かつ `upstream_rollback_tokens > 0` となった場合もワイヤ形式の変更は不要です。ターン終了の `FinalizeTurn(hdr.position = new_committed_pos, flush_pending_token = NO_PENDING_TOKEN)` が上流ステージ（`TailOutput` では `0..N-2`、`HeadOutput` では `1..N-1`）を `new_committed_pos` まで切り詰めます（`FinalizeTurn` を省略した場合、次ターンはライブプレフィックス再利用を拒否して `ResetSession` または `RestoreState` を行い、デコード継続時は次の `ForwardWindow` に `upstream_rollback_tokens` を乗せます）。
3. **最終ステージからの隠れ状態返送ゼロ**: 応答は確定トークンと次ドラフト列（数十バイト）のみです。
4. **単一ステージ（`N == 1`）も完全統一**: `Stage 0 == Stage N-1` の場合、`Host` は `StageOutputStep` に `dtype = None + FLAG_HAS_TOKEN_IDS` を直接送るだけで **1 RPC 完結**します。
5. **外部ドラフタ（`DFlash2` 等）も同一 Op で動作**: 上流ステージの `TapBlock` は `ForwardWindow` 応答で前から後ろへ運ばれ、`StageOutputStepReq::remote_taps` として最終ステージへ渡ります。

### 3.3 `StageOutputStepReq`（`op = 23`, Request）バイナリレイアウト

- **許可ロール**: `StageRole::Host`
- **`FrameHeader::flags`**:
  - `dtype = flags & 0x0F`（`0 = None` は `N == 1` 現地埋め込み時のみ、`1..=4` は上流からの隠れ状態入力時）
  - `FLAG_HAS_TOKEN_IDS (0x20)`: **MUST** `1`（対象ウィンドウまたは Prefill 最終チャンクのトークン ID 列）
  - `FLAG_HAS_ROLLBACK (0x10)`: `rollback_tokens > 0` と同値（通常 `TailOutput` では `0`、明示巻き戻し時のみ非ゼロ）
  - `FLAG_HAS_AUX (0x40)`: `!aux.is_empty()` と同値

| 順序 | Size | Field | Type | 説明 |
|---:|---|---|---|
| 1 | `32 B` | `hdr` | `OpHeader` | `position = pos`, `dtype = flags & 0x0F`, `op_flags`（`0`、`OP_FLAG_NO_HIDDEN_OUT`、`OP_FLAG_PREFILL_FINAL`、または `OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE`；`NO_HIDDEN_OUT` は `PREFILL_FINAL`/`TAIL_REDUCE` と排他、`PREFILL_FINAL | TAIL_REDUCE` は `dtype != None` の 1 行 `hidden_encoded` 入力） |
| 2 | `4 B` | `rollback_tokens` | `u32` | 実行前に巻き戻すトークン数（通常 `0`） |
| 3 | `4 B` | `n_tokens` | `u32` | 入力トークン数（`PREFILL_FINAL` 時は `1..=max_chunk`、Decode 時は `1..=max_window`） |
| 4 | `4 B` | `row_width` | `u32` | 行幅（`row_width % hidden_dim == 0`） |
| 5 | `4 B` | `max_draft_tokens` | `u32` | 次ウィンドウ用に要求する最大ドラフト数 `B`（`0` = ドラフト無効、1 トークンずつ） |
| 6 | `4 B` | `temperature` | `f32` | サンプリング温度（`>= 0.0`、有限値必須） |
| 7 | `4 B` | `top_p` | `f32` | Nucleus サンプリング（`(0.0, 1.0]`） |
| 8 | `4 B` | `min_p` | `f32` | Min-P（`[0.0, 1.0]`） |
| 9 | `4 B` | `top_k` | `u32` | Top-K（`0` = 無制限） |
| 10 | `4 B` | `repeat_penalty` | `f32` | 反復ペナルティ（`> 0.0`、有限値必須；`0.0` / `-0.0` は拒否） |
| 11 | `8 B` | `seed` | `u64` | 決定的乱数シード |
| 12 | `1 B` | `top_logprobs` | `u8` | 要求する上位 logprobs 数（`0..=16`；ワイヤ形式のみ定義済み、`v0.6.0` の C-ABI v4・HTTP ゲートウェイでは未露出） |
| 13 | `3 B` | `reserved` | `[u8; 3]` | **MUST** `[0, 0, 0]` |
| 14 | `4 B` | `n_recent` | `u32` | 反復ペナルティ履歴長（`0..=4096`） |
| 15 | `4 * n_recent B` | `recent_tokens` | `u32[n_recent]` | 直近生成トークン列 |
| 16 | `4 * n_tokens B` | `token_ids` | `u32[n_tokens]` | 今回の入力トークン ID 列（全要素 `!= NO_PENDING_TOKEN`） |
| 17 | `4 B + var` | `remote_taps` | `u32 + TapBlock[]` | `n_taps: u32 (0..=64)` + 連続 `TapBlock`（MTP のみなら `n_taps = 0` で `4 B`） |
| 18 | *(if `dtype != None`)* `4 B + pad` | `hidden_len` + `pad_64` | `u32 + [0u8; P]` | `hidden_encoded` が **`offset % 64 == 0`** で始まるようゼロパディング（非ゼロ拒否） |
| 19 | *(if `dtype != None`)* `hidden_len B` | `hidden_encoded` | `[u8; hidden_len]` | 64B 境界整列された `[n_tokens, row_width]` 入力隠れ状態 |
| 20 | *(opt, `FLAG_HAS_AUX`)* `4 B + var` | `aux` | `u32 + AuxBlock[]` | `n_aux: u32 (1..=32)` + 連続 `AuxBlock` |

*固定ヘッダ部サイズ：`84 B`（オフセット `0..84`）。*

### 3.4 `StageOutputStepRsp`（`op = 23`, Response）バイナリレイアウト

- **`FrameHeader::flags`**: `0`（`FLAG_HAS_AUX` のみ任意、それ以外は `0`）。

| 順序 | Size | Field | Type | 説明 |
|---:|---|---|---|
| 1 | `32 B` | `hdr` | `OpHeader` | `position = new_committed_pos`, `dtype = None (0)` |
| 2 | `4 B` | `accepted_count` | `u32` | 採択されたドラフト数 `k`（`PREFILL_FINAL`・`NO_HIDDEN_OUT` 時は `0`、Decode 時は `0..=n_tokens - 1`） |
| 3 | `4 B` | `emitted_count` | `u32` | 確定出力トークン数（`NO_HIDDEN_OUT` 時は `0`、`PREFILL_FINAL` 時は `1`、Decode 時は `1 + accepted_count` かつ `1..=max_window`） |
| 4 | `4 B` | `next_window_len` | `u32` | 次ウィンドウ候補長（`NO_HIDDEN_OUT` や EOS/停止時は `0`、継続時は `0..=max_window` で先頭 `bonus_token` + ドラフト群） |
| 5 | `4 B` | `upstream_rollback_tokens` | `u32` | 上流ステージが巻き戻すべき未確定トークン数（`PREFILL_FINAL`・`NO_HIDDEN_OUT` 時は `0`、Decode 時は `n_tokens - (1 + accepted_count)`。次サイクルの `ForwardWindow` へピギーバック、EOS/停止で `next_window_len == 0` のときは `FinalizeTurn(new_committed_pos, NO_PENDING_TOKEN)` で切り詰め、`FinalizeTurn` 省略時は次ターンの `ResetSession`/`RestoreState` で破棄） |
| 6 | *(var)* | `emitted` | `LeaderDraftTokenOut[emitted_count]` | `ACRD v1` の `LeaderDraftTokenOut` と 1 バイト単位で同一の表現 |
| 7 | `4 * next_window_len B` | `next_window_tokens` | `u32[next_window_len]` | 次サイクルで `Stage 0` へ投入するトークン列 |
| 8 | *(opt, `FLAG_HAS_AUX`)* `4 B + var` | `aux_out` | `u32 + AuxBlock[]` | 任意の応答サイドバンド |

### 3.5 `FrameBounds` 事前確保上限（`op = 23`）

バッファ確保前に厳密検証します（最終的に `min(raw, MAX_FRAME_PAYLOAD_BYTES = 256 MiB)`）。

- **Request**:
  - `T = max(max_chunk, max_window)`（`PREFILL_FINAL` を含むため）
  - `taps_total = min(MAX_OWNED_TAPS * (20 + T * max_tap_width * 4), MAX_FRAME_PAYLOAD_BYTES)`（`MAX_OWNED_TAPS = 64`；`Tail` は自身の `owned_tap_layers.len() == 0` でも上流の `remote_taps` を受信するため `max_owned_taps` ではなく `MAX_OWNED_TAPS` を使い、`MAX_FRAME_PAYLOAD_BYTES` で飽和クランプします）
  - `M = 84 + 4 * MAX_LEADER_RECENT_TOKENS + 4 * T + 4 + taps_total`
  - `H = (dtype == None) ? 0 : (align_up_64(M + 4) - M + encoded_bytes(dtype, T, row_width))`
  - `A = (flags & FLAG_HAS_AUX != 0) ? MAX_AUX_SECTION_BYTES : 0`
  - `bound = M + H + A`
- **Response**:
  - `48 + max_window * (12 + MAX_LEADER_PIECE_BYTES + MAX_TOP_LOGPROBS * 8) + 4 * max_window + A`

---

## 4. C-ABI ライブラリ仕様：`accord-wire-c`（`accord_wire.h`）

### 4.1 設計方針

- `Accord` ワークスペースに `crates/accord-wire-c`（`crate-type = ["rlib", "staticlib", "cdylib"]`）を配置し、単一 C99 ヘッダ `include/accord_wire.h` を配布します。
- **他言語エンジン（C++ / Python ctypes / Zig / Swift）は、HMAC 認証、`frame_seq`、`FrameBounds`、64B 整列、`Q8_0`/`BF16`/`F16`/`F32` 変換、秘密鍵ファイル読込、TCP ループをエンジン側で個別に実装する必要はありません。**
- すべてのワイヤ処理は Rust `accord-wire` 本体が実行し、C++ 側には **デコード済み `float*`（または不透明バイト列）と単純な C 構造体だけ** をコールバックで渡します。

### 4.2 統一 9 シンボル C-ABI v4 サーフェス（`accord_wire.h` 概要）

`crates/accord-wire-c/include/accord_wire.h` は **`ACRD_CABI_VERSION = 4u`** で Stage サーバー、Expert サーバー、非同期 Expert クライアントを **9 シンボル** へ統一しています。すべての設定・コールバック・要求・応答構造体は先頭に `(uint32_t abi_version, uint32_t struct_size)` を持ち、対応する `*_stamp_abi()` インラインヘルパで初期化します。

```c
#define ACRD_CABI_VERSION           4u
#define ACRD_EXPERT_MAX_FORMATS     256u
#define ACRD_CAP_EXPERT_FABRIC      (1ull << 9)
#define ACRD_CAP_EXPERT_SWIGLU_CLAMP (1ull << 10)

/* 1. ABI バージョン照会 */
uint32_t acrd_cabi_version(void);

/* 2. 統一 Stage サーバー（stop_flag == NULL でブロッキング実行） */
int32_t acrd_serve_stage_tcp(
    const acrd_server_config_t* srv_cfg,
    const acrd_stage_config_t* stage_cfg,
    const acrd_stage_callbacks_t* cbs,
    const volatile uint8_t* stop_flag);

/* 3. 統一 Expert サーバー（op = 24..=27、重み付き集約評価） */
int32_t acrd_serve_expert_tcp(
    const acrd_server_config_t* srv_cfg,
    const acrd_expert_server_callbacks_t* cbs,
    const volatile uint8_t* stop_flag);

/* 4-9. 統一 Expert クライアント */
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

共有秘密鍵は `acrd_server_config_t` / `acrd_expert_client_config_t` の `(secret, secret_len)`（生バイト `32..=128 B`）または `secret_file_path` / `ACCORD_EDGE_SECRET_FILE` / `ACCORD_CLUSTER_SECRET`（厳密 64 文字 hex -> 32 B 復号、Unix ファイルは `0600` 検証）で統一して読み込みます。詳細レイアウトは [crates/accord-wire-c/include/accord_wire.h](../../crates/accord-wire-c/include/accord_wire.h) を正本とします。

---

## 5. 各コンポーネントの実装構成

### 5.1 `Accord`（MIT コア）

1. **`crates/accord-wire`**:
   - `header.rs`: `CAP_TOKENIZER`〜`CAP_EXPERT_SWIGLU_CLAMP`（`bits 3..=10`）、`OP_FLAG_NO_HIDDEN_OUT` / `OP_FLAG_PREFILL_FINAL` を定義します。
   - `aux_tap.rs`: `AUX_KIND_REMOTE_TAP_TAG = 6`（`AUX_FLAG_OPTIONAL`）による途中 Prefill チャンク向けリモートタップ運搬を定義します。
   - `frame/mod.rs` / `bounds/mod.rs` / `bounds/validate.rs`: `WireOp::StageOutputStep = 23`、Expert Fabric（`op = 24..=27`）、事前確保上限式、フラグ規律、および予約済み（未割当）`op = 17..=22` の拒否を実装します。
   - `stage_output_step.rs` / `expert/{mod,assign,eval,eval_rsp}.rs`: `StageOutputStepReq` / `StageOutputStepRsp` および Expert Fabric 各エンベロープの符号化・復号と単体・境界テストを実装します。
2. **`crates/accord-wire-c`**:
   - `accord-wire`（`default-features = false`）をラップし、`include/accord_wire.h`（`ACRD_CABI_VERSION = 4`）の 9 シンボル（`acrd_cabi_version`, `acrd_serve_stage_tcp`, `acrd_serve_expert_tcp`, `acrd_expert_client_{connect,destroy,assign,load,eval_begin,eval_finish}`）をエクスポートします。
   - Rust `ClusterCoordinator` と C-ABI モックワーカー間の 2 ステージ `TailOutput` ループバック E2E テストを提供します。
3. **`crates/accord-engine`**:
   - `tail_output.rs`: `ClusterCoordinator` の単一標準出力パスとして、共有 `StageOutputStep` 実行モジュール（`TailOutput` と `HeadOutput` の双方で使う `prefill_tail_output` / `step_tail_output`）を提供します。
   - `LeaderChatPrepare` の送信先を `CAP_TOKENIZER` 保有ステージへ自動ルーティングします。
4. **`crates/accord-cli`**:
   - `auto_up/mod.rs` / `manual_plan.rs`: 接続後の `ReadyAck::capabilities`（`CAP_STAGE_OUTPUT_STEP`, `CAP_TOKENIZER`, `CAP_EXPERT_FABRIC` 等）を検証し、`TailOutput` ステージ群および Expert Fabric ワーカーの構成と起動を行います。

### 5.2 外部 `TailOutput` プラグインの汎用リファレンス構成（MIT プラグイン群）

公開されている MIT 外部プラグイン（`accord-engine-llamacpp`, `accord-engine-strata`, `accord-engine-experimental-mobile`）や将来の C++ プラグインは、以下の 2 層構成で `TailOutput` ワーカーを実装します。

1. **薄いステージ分割フック（エンジン側）**:
   - 担当レイヤ範囲 `[first_layer, end_layer)` だけを読み込み・実行する仮想スライス設定を追加します。
   - 先頭以外のステージ（`first_layer > 0`）では上流の隠れ状態を受け取り、最終以外のステージ（`end_layer < n_layers`）では中間隠れ状態を出力します。
   - 上流エンジンの前進、採択、保持、ドラフト、状態保存・復元の各処理は分割せずそのまま呼び出します。
2. **ACRD ワーカー層（`accord-wire-c` リンク側）**:
   - `accord_wire.h` をインクルードして `accord-wire-c`（`ACRD_CABI_VERSION = 4`）をリンクし、`--accord-capabilities`（`"protocol": "acrd-0.6"` を推奨）、`--accord-probe`、およびワーカー起動モードを提供します。
   - `acrd_serve_stage_tcp` にコールバックを登録し、先頭・中間ステージ（`end_layer < n_layers`）では `on_forward`、最終ステージ（`end_layer == n_layers`）では `on_stage_output_step` で 1 回の RPC 内に処理を完結させます。

---

## 6. 検証マイルストーン（品質ゲート）

1. **Gate 1（単体ビルド・単独実測）**: 対象の公開 MIT プラグイン（`accord-engine-llamacpp`, `accord-engine-strata`, `accord-engine-experimental-mobile` 等）を対象バックエンド向けにビルドし、`--accord-capabilities` / `--accord-probe` とローカルモデルでの単体起動・基本動作を確認します。
2. **Gate 2（ワイヤ＆C-ABI 互換）**: `cargo test -p accord-wire -p accord-wire-c` で全ゴールデンベクタ、境界防御、C-ABI 2 ステージモック E2E をすべて通過させます。
3. **Gate 3（同種 `TailOutput` パリティ）**: 同一の公開 MIT プラグインを用いた 2 ステージ構成（`Stage 0 -> ACRD 0.6.0 -> Stage 1 (Tail)`、例：`accord-engine-llamacpp` 同士または `accord-engine-strata` 同士）を同一 PC のループバックで実行し、単体実行と Greedy トークンが一致することを確認します。
4. **Gate 4（異種エンジン混載パリティ）**: 異なる MIT エンジン（例：`accord-engine-strata` CUDA と `accord-engine-llamacpp` CPU）を組み合わせた `ACRD 0.6.0` パイプラインおよび Expert Fabric で、単機基準に対する Greedy 一致と定量誤差を確認します。
5. **Gate 5（予約済みオペコード拒否・単一出力パス検証）**: 予約済み（未割当）オペコード（`17..=22`）が `accord-wire` デコーダで確実に拒否され、リモートプローブでも `0.6.x` 以外の不一致 `protocol_version` が Fail-Closed で拒否されること、ならびに全ステージが単一標準の `StageOutputStep`（`op = 23`）経路で動作することを確認します。
