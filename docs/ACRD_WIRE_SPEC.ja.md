# ACRD v1 ワイヤプロトコル仕様書

[English Specification (ACRD_WIRE_SPEC.md)](ACRD_WIRE_SPEC.md)

- **プロトコル名**: Accord Stage Wire Protocol (`ACRD`)
- **ワイヤマジック**: 要求 `"ACRD"` (`0x41 0x43 0x52 0x44`) / 応答 `"ACRR"` (`0x41 0x43 0x52 0x52`)
- **ワイヤバージョン**: `ACRD v1`（`ACRD_VERSION = 1`, `AUTH_PROTOCOL_VERSION = 1`）— Accord `v0.6.0` で導入した後方互換な `0.6` 拡張プロファイル（`StageOutputStep`, `TailOutput`, Expert Fabric `op = 24..=27`, `OP_FLAG_NO_HIDDEN_OUT`, `OP_FLAG_PREFILL_FINAL`, `ReadyAck::capabilities` ビット `3..=10`）を含む
- **3 層アーキテクチャ構成**:
  1. **ACRD v1 コアプロファイル**: 推論エンジン中立の最小必須推論プロトコル — `Ping (1)`, `AuthInit (2)`, `AuthReply (3)`, `HelloReady (4)`, `PrefillChunk (5)`, `ForwardWindow (6)`, `FinalizeTurn (7)`, `ResetSession (12)`, `Shutdown (13)`, `ErrorRsp (255)`、任意の状態スナップショット（`SaveState (8)`, `RestoreState (9)`）、さらに `0.6` `TailOutput` 向けの `StageOutputStep (23)`、`CAP_TOKENIZER` 宣言時の `LeaderChatPrepare (16)`、および `CAP_EXPERT_FABRIC` 宣言時の Expert Fabric（`ExpertHello (24)`, `ExpertAssign (25)`, `ExpertLoad (26)`, `ExpertEval (27)`）。`accord-wire`（`default-features = false`）と `accord-wire-c` が提供する。外部推論エンジンはこの層のみを実装する。
  2. **任意推論拡張**: モデルや投機方式に応じた補助サイドバンド — `AuxBlock`（任意タグ `6` の `AUX_KIND_REMOTE_TAP_TAG` を含む）および `TapBlock`。（オペコード `17..=22` は未割当の予約済み領域。）
  3. **Accord 管理拡張（`op = 32..35`）**: クラスタ管理・ペアリング・スライス配布用の任意拡張層（`AgentRpc`, `SliceChunk`, `PairInit`, `PairAccept`）。純粋な ACRD コアでは `op = 32..=63` を上位オーケストレータ拡張用に予約しており、`accord-wire` では `op = 32..=35` の識別子・境界定義・ペアリング送受信ヘルパ・`agent_ops` ペイロード型をすべて Cargo feature `agent-rpc` 配下に完全分離している（`accord-cli` では既定有効、`accord-wire-c` では `default-features = false` で無効）。
- **ステータス**: v1.0 仕様書（参照実装：Accord `v0.6.0`）
- **ライセンス**: MIT（ベンダ中立・推論エンジン非依存）

---

## 1. 概要と設計思想（Overview & Design Rationale）

**`ACRD v1`** は、Dense Transformer、Mixture-of-Experts（MoE）、Gated DeltaNet（GDN）／状態空間モデル（SSM）ハイブリッド、マルチストリーム残差／Hyper-Connections アーキテクチャ（`hc_n > 1`）、Per-Layer Embeddings（PLE）、およびマルチモーダル視覚言語モデル（VLM）を含む大規模系列モデルを、コモディティな TCP ネットワーク（`1GbE`, `2.5GbE`, `10GbE`, `Thunderbolt IP`, WireGuard / Tailscale）または同一ホスト共有メモリ（`shm://`）で接続された異種計算デバイス群にまたがって協調実行するための、**プロトコル状態遷移として決定的な認証付きバイナリ仮想テンソルバス規格** である。*(各ステージ内部の浮動小数点カーネル演算自体は各アクセラレータ実装の丸め規則に従うが、`ACRD v1` はフレーミング、KV／状態カーソル・スロット遷移、ロールバック境界、および不透明テンソル中継のバイト単位完全一致を決定的に保証する。)*

> [!NOTE]
> **セキュリティ境界と「仮想テンソルバス（Virtual Tensor Interconnect）」設計モデル**：
> PCIe、NVLink、RDMA、および `NCCL` と同様、`ACRD v1.0` は **信頼済みプライベート LAN または暗号化ネットワークオーバーレイ（WireGuard / Tailscale 等）上で動作する低遅延・広帯域な計算バス** として設計されている。`ACRD v1.0` は 1-RTT 相互 `HMAC-SHA256` 認証、ロールベース認可、リプレイ防止、事前確保サイズ検査、およびストリームフレーミング接続（`TCP` / `AF_UNIX`）上のフレーム単位 MAC 整合性検証（`SecurityProfile::TrustedBus = 0`；実験的な同一ホスト `shm://` スロットは `FrameHeader` と 32 B MAC トレーラを省略する、§2.3・§5.4 参照）を必須化することで、未認可ピアからの接続およびフレーム改ざん・破損を検証で遮断する一方、GPU `HOST_VISIBLE` メモリやゼロコピー DMA 経路を阻害する CPU 側のペイロード暗号化は意図的に行わない。なお、将来オプトイン方式の暗号化トランスポート拡張（セキュアモード）を後方互換で追加できるよう、`SecurityProfile` の `1..=255` および `FrameHeader` フラグ `0x80`（`FLAG_RESERVED_SECURE`）が予約されている。
>
> **`ACRD v1` が自前の通信暗号化・PAKE を持たない設計根拠**：最小依存のコードベースで X25519/AEAD や楕円曲線 PAKE を自前実装するよりも、通信の秘匿性と前方秘匿性は監査済みのトンネル（WireGuard / Tailscale 等）へ委ねる方が安全かつ合理的である。そのため `ACRD v1` ではプロトコル側の暗号範囲を意図的に標準の `HMAC-SHA256` 認証・改ざん検知に絞り込んでいる。
>
> **モデル固有拡張の隔離原則**：モデル世代の進化に伴うプロトコル肥大化を防ぐため、アーキテクチャ固有データ（PLE / Engram、VLM DeepStack、ツリー投機親配列、将来のループアダプタ等）は固定 `24 B` `FrameHeader`・`32 B` `OpHeader` や新規コアオペコードへ直書きしてはならず、必ず `AuxBlock`（任意・拡張タグには `AUX_FLAG_OPTIONAL` を使用）または `TapBlock` サイドバンドへ隔離しなければならない（**MUST**。機能ビットが定義された項目のみ `ReadyAck::capabilities` を用い、アーキテクチャ別の個別機能ビットは設けない）。

従来の分散推論方式は以下の二極に分裂していた：

1. **細粒度テンソル／カーネル RPC 方式**（演算子単位のリモート呼び出し等）：1 トークン生成あたり数百回のネットワーク往復（RTT）が発生するため、一般的なイーサネット環境（1 ホップあたり `0.2〜1.5 ms`）では通信遅延が計算時間を圧倒してしまう。
2. **同種クラスタ向け集合通信方式**（RDMA / NVLink 上の Tensor Parallelism 等）：同一ベンダ・同一世代の GPU と超広帯域インターコネクトを前提とし、異なるアーキテクチャや異なる推論エンジン実装（`CUDA` + `Vulkan` + `Metal/MLX` + `CPU` 等）を混在させることができない。

`ACRD v1` は以下の 5 つの設計原則によってこのギャップを解消する：

### 1.1 遅延ロールバック付き・粗粒度「1 ウィンドウ 1 往復（1-Window 1-RTT）」ステージパイプライン
モデルを連続したレイヤ区間 `[first_layer, end_layer)` ごとの順序付きステージ（`Head`、0 個以上の中間 `Stage`、および `Tail`）に分割する。プロンプト処理（Prefill）や投機検証（Speculative Verification）の際、`[n_tokens, row_width]` の活性化行列全体が各ステージ境界を **1 ステップにつき 1 回だけ** 通過する。投機ドラフトトークンが棄却された場合でも独立したロールバック RPC は一切発行せず、次ステップの `ForwardWindow` 要求先頭に `rollback_tokens`（`FLAG_HAS_ROLLBACK`）をピギーバックして送信し、新しいウィンドウを 1 回の GPU バーストで計算する直前に KV キャッシュおよび GDN / SSM 回帰状態を巻き戻す。

### 1.2 ゼロコピー不透明 `Host` リレー（中間 `F32` 再量子化ゼロ）
オーケストレータである `Host` はモデル構造にも推論エンジンにも 100% 非依存であり、トークナイザ、チャットテンプレート、GGUF テンソルローダ、浮動小数点変換カーネルを一切必要としない。符号化済み隠れ状態（`hidden_encoded`）、ドラフタ用中間層特徴タップ（`TapBlock`）、および補助サイドバンド（`AuxBlock`）はすべて **不透明なバイトスライス（Opaque Byte Slices）** として `Host` をそのまま通過する。`Host` 上での不要な `Q8_0 -> F32 -> Q8_0` 往復変換を撤廃することで、チャンクあたり数十 MiB の一時ヒープ確保と CPU SIMD 負荷を排除し、3 段以上の多段パイプラインでも **再量子化丸め劣化ゼロ** を保証する。

### 1.3 デュアルパス `Head` 現地埋め込みと一直線 `TailOutput`（`StageOutputStep`）
チャットテンプレート展開、トークナイズ、トークン埋め込み、出力ヘッドサンプリング、および投機ドラフト生成といったモデル固有の境界処理は、`Host` ではなく対応能力を宣言したステージワーカーへ委譲される：
- **`Head` 現地埋め込み（`WireDType::None` + `FLAG_HAS_TOKEN_IDS`、および `FinalizeTurn`）**：`Head` に対する通常のテキスト Prefill・デコード窓では、`Host` は `dtype = None (0)` かつ `FLAG_HAS_TOKEN_IDS` をセットしてコンパクトな `u32` トークン ID 列のみを送り、活性化ペイロードを `0` バイトに省略できる。ターン終了フラッシュ（`FinalizeTurn`, `op = 7`）における `Head` 現地埋め込みでは `FLAG_HAS_TOKEN_IDS = 0` のまま `dtype = None (0)` と `flush_pending_token != NO_PENDING_TOKEN` を使用する（§2.5）。`Head` は自身のアクセラレータ上でトークンを直接埋め込んで直ちに担当層 `[0, L1)` を実行するため、`Head -> Host -> Head` への数百 MiB に及ぶ埋め込み往復転送が不要になる。同時に、マルチモーダル特徴量や連続潜在表現を外部から注入したい場合は従来通り `dtype = F32 | Bf16 | F16 | Q8_0` を同一フォーマットで渡すことができる。
- **`StageOutputStep`（`op = 23`、`0.6` プロファイル）による一直線 `TailOutput` と同一プロセス `HeadOutput`**：
  - **`TailOutput`**：最終ステージ（`N - 1`）が `CAP_STAGE_OUTPUT_STEP` を宣言し、`Head`（埋め込み＋層 `[0, L1)`）から `Tail`（層 `[Lm, N)`＋出力ヘッド＋任意の内蔵ドラフタ）へ一直線に流れる。`StageOutputStep` は最終層計算、出力ヘッドサンプリング、投機検証、ローカル `keep(1 + k)`、次回ドラフト提案を最終ステージ内で 1 発完結させ、確定トークン列・`next_window_tokens`・`upstream_rollback_tokens` だけを返す（途中の Prefill チャンクでは `OP_FLAG_NO_HIDDEN_OUT` で隠れ状態の返送自体を省ける）。
  - **同一プロセス `HeadOutput`（`--output-owner head`）**：Stage 0 が `--accord-capabilities` で `"head_output": true`、かつ `ReadyAck` で `CAP_STAGE_OUTPUT_STEP` を宣言し、後続ステージ `1..N-1` が純粋な変換層（`StageRole::Stage`）として動作するとき、コーディネータは最終層の隠れ状態を受け取ったあとに **Stage 0** へ `StageOutputStep`（`op = 23`）を送り、同一の `op = 23` フレーミングのみで動作する。

### 1.4 モデル固有の拡張に対応する仕組み（`AuxBlock`、動的 `max_window`、`top_logprobs`）
高速化のために特定モデル専用ルートを固定して次世代アーキテクチャの機能を損なうことがないよう、未使用時 `0` バイトの拡張機構を備える：
- **汎用 `AuxBlock` サイドバンド（`FLAG_HAS_AUX`）**：レイヤ指定またはグローバルな補助テンソル／整数テーブルを運搬し、Per-Layer Embeddings（`Ple`）、外部記憶ルックアップ（`Engram`）、3D `M-RoPE` 等の多次元位置座標（`PositionNd`）、複数中間層への視覚特徴注入（`VisualDeepstack`）、および木構造投機アテンション親子マスク（`DraftTreeParents`）を標準サポートする。
- **動的 `max_window`**：投機ウィンドウ長は小さなハードコード定数に縛られず、`ReadyAck` で合意した `max_window` によって動的に規定されるため、大ブロック拡散ドラフタや並列デコーディングにもそのまま対応する。
- **オプトイン `top_logprobs`**：`StageOutputStep`（`op = 23`）において、要求時のみ上位候補の対数確率を返すワイヤ形式を定義済み（`top_logprobs == 0` 時は `0` バイト）。ただし `v0.6.0` では C-ABI v4（`accord-wire-c`）および HTTP ゲートウェイからは未露出。

### 1.5 ネイティブ `slot_id: u16` マルチスロット多重化と 64 バイト境界整列
ステートフルなパイプライン・制御・`StageOutputStep` の各バイナリエンベロープ（`op = 5..=9, 12, 13, 23`）は、`slot_id: u16` を内蔵した共通 32 バイトの `OpHeader` から始まる（`LeaderChatPrepare (16)` は `OpHeader` を持たない UTF-8 JSON、Expert Fabric の `op = 24..=27` は `OpHeader` を使わず専用のバイナリヘッダを持つ）。1 組の常駐モデル重みを共有したまま複数の独立した KV / GDN 会話スロットを保持し、ステージ間でパイプライン・インターリーブさせることがワイヤ仕様無改造で可能である。さらに活性化ペイロードは可変長メタデータ直後を **64 バイト境界**（`align_up_64`）へゼロパディング整列させるため、`shm://`（`SHM_HEADER_BYTES = 64`）、CPU SIMD（`AVX-512` / `AVX2` / `NEON`）、および GPU `HOST_VISIBLE` マップメモリからコピーなしで直接参照できる。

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

## 2. 表記規約・トランスポート・24 バイト認証フレーミング

### 2.1 規範的キーワードとプリミティブ型符号化規則

本仕様書におけるキーワード **MUST**（ねばならない）、**MUST NOT**（してはならない）、**REQUIRED**（必須）、**SHOULD**（すべきである）、**MAY**（してもよい）は RFC 2119 の定義に準拠する。

- **バイト順序（Endianness）**：すべてのマルチバイト整数（`u16`, `u32`, `u64`, `i16`）および浮動小数点数（`f16`, `bf16`, `f32`）は **リトルエンディアン（Little-Endian, LE）** で符号化しなければならない（**MUST**。ただし FIPS 180-4 が定める SHA-256 内部パディング長表現を除く）。
- **浮動小数点数**：
  - `f32`：IEEE 754 binary32（`4` バイト LE）。
  - `f16`：IEEE 754 binary16（`2` バイト LE：符号 `1` bit + 指数 `5` bit + 仮数 `10` bit、最大有限値 `FP16_MAX_FINITE = 65504.0`）。
  - `bf16`：Brain Floating Point（`2` バイト LE：符号 `1` bit + 指数 `8` bit + 仮数 `7` bit、IEEE 754 binary32 の最近接偶数丸め上位 16 bit）。
  - 活性化テンソルおよびサンプリングパラメータ内の `NaN`, `+Inf`, `-Inf` は、エンコード時・デコード時ともに拒否しなければならない（**MUST**、`WireErrorCode::NonFiniteData`）。
- **真偽値（`bool`）**：1 バイト `u8` として符号化し、`0x00 = false`、`0x01 = true` のみを許容する。デコーダは `0x02..=0xFF` をプロトコル違反として拒否しなければならない（**MUST**）。
- **文字列と JSON**：長さプレフィックス付き文字列は NUL 終端を含まない正当な UTF-8 バイト列とする。JSON 制御ペイロード（`LeaderChatPrepare`, `AgentRpc`, `PairInit`, `PairAccept`）は正当な UTF-8 JSON オブジェクトでなければならない（**MUST**）。
- **トランスポート**：順序保証のある双方向バイトストリーム（`TCP`、`AF_UNIX` `SOCK_STREAM`）またはフレーム化共有メモリスロット（`shm://`）上で動作する。TCP 実装では Nagle 遅延を防ぐため `TCP_NODELAY = 1` を設定すべきである（**SHOULD**）。

### 2.2 プロトコル定数一覧

| 定数名 | 値 | 説明 |
| :--- | :--- | :--- |
| `ACRD_REQ_MAGIC` | `"ACRD"` (`0x41 0x43 0x52 0x44`) | Initiator -> Responder 要求フレームマジック |
| `ACRD_RSP_MAGIC` | `"ACRR"` (`0x41 0x43 0x52 0x52`) | Responder -> Initiator 応答フレームマジック |
| `ACRD_VERSION` | `1` (`u16`) | ワイヤフレーミングバージョン |
| `AUTH_PROTOCOL_VERSION` | `1` (`u16`) | 相互認証ハンドシェイクバージョン |
| `HEADER_BYTES` | `24` | 固定長 `FrameHeader` バイト数 |
| `MAC_BYTES` | `32` | フレーム末尾認証タグ（トレーラ）バイト数 |
| `OP_HEADER_BYTES` | `32` | 全操作共通 `OpHeader` バイト数 |
| `TAP_DESC_BYTES` | `16` | 固定長 `TapDescriptor` バイト数 |
| `NO_PENDING_TOKEN` | `0xFFFF_FFFF` (`u32::MAX`) | 保留トークン無しを表すセンチネル値 |
| `RESET_ALL_SLOTS` | `0xFFFF` (`u16::MAX`) | `ResetSession` で全スロット初期化を指示する `slot_id` センチネル値 |
| `MAX_PEER_ID_BYTES` | `128` | ピア識別子文字列の最大 UTF-8 バイト長 |
| `MAX_OWNED_TAPS` | `64` | 1 ステージ／1 フレームあたりの最大タップ数 |
| `MAX_AUX_BLOCKS` | `32` | 1 フレームあたりの最大 `AuxBlock` 数 |
| `MAX_ERROR_MSG_BYTES` | `4,096` | `ErrorRsp` エラーメッセージの最大 UTF-8 バイト長 |
| `MAX_LEADER_CHAT_BYTES` | `2,097,152` (`2 MiB`) | `LeaderChatPrepare` JSON 最大ペイロード長 |
| `MAX_LEADER_RECENT_TOKENS` | `4,096` | 反復ペナルティ履歴トークン配列の最大要素数 |
| `MAX_LEADER_PIECE_BYTES` | `4,096` | 1 トークンあたりのデトークナイズ済み最大バイト片長 |
| `MAX_TOP_LOGPROBS` | `16` | 1 トークンあたりの最大 Top-K 対数確率候補数 |
| `EXPERT_PROTOCOL_VERSION` | `1` (`u32`) | Expert Fabric ペイロードプロトコルバージョン（`ExpertHelloReq/Rsp`） |
| `MAX_EXPERT_HELLO_FORMATS` | `256` | `ExpertHelloRsp` で宣言できるフォーマット ID の最大数 |
| `MAX_EXPERT_LAYERS` | `4,096` | `ExpertAssignReq` で受理するモデル層数の上限 |
| `MAX_EXPERT_ASSIGNMENTS_PER_FRAME` | `65,536` | 1 `ExpertAssignReq` フレームあたりの最大 `(layer_id, expert_id)` 件数 |
| `MAX_EXPERT_LOAD_ITEMS_PER_FRAME` | `4,096` | 1 `ExpertLoadReq` フレームあたりの最大エキスパート重み件数 |
| `MAX_EXPERT_LOAD_FRAME_BYTES` | `67,108,864` (`64 MiB`) | `ExpertLoadReq` ペイロードの最大バイト数 |
| `MAX_EXPERT_EVAL_ACTIVE_TOKENS` | `1,024` (`u16`) | `ExpertEvalReq` の最大重複排除アクティブトークン数（および `ExpertEvalRsp` の `n_out_rows` 上限） |
| `MAX_EXPERT_EVAL_PAIRS` | `8,192` (`u16`) | 1 `ExpertEvalReq` あたりの最大 `(active_tok_idx, expert_id)` 評価ペア数 |
| `MAX_EXPERT_N_EMBD` | `65,536` (`u32`) | Expert Fabric フレームが対応する最大埋め込み次元 |
| `MAX_AGENT_RPC_BYTES` | `1,048,576` (`1 MiB`) | `AgentRpc` JSON 最大ペイロード長 |
| `SLICE_CHUNK_HEADER_BYTES` | `8` | `SliceChunk` 先頭 `offset: u64` ヘッダの固定バイト数 |
| `MAX_SLICE_CHUNK_BYTES` | `4,194,304` (`4 MiB`) | `SliceChunk` 1 フレームあたりの最大データ長（＋オフセット `8 B`） |
| `MAX_PAIR_FRAME_BYTES` | `16,384` (`16 KiB`) | `PairInit` / `PairAccept` JSON 最大ペイロード長 |
| `MAX_AUX_TOTAL_BYTES` | `16,777,216` (`16 MiB`) | 1 フレームあたりの全 `AuxBlock` `data` 合計上限 |
| `MAX_FRAME_PAYLOAD_BYTES` | `268,435,456` (`256 MiB`) | 単一フレーム `payload_len` の `u32` 安全ハード上限 |

### 2.3 署名付きワイヤフレーム構造と厳格なストリーム EOF 判定

認証前のハンドシェイクおよびペアリングフレームを含むすべてのストリームフレーミング上の `ACRD v1` フレーム（TCP / `AF_UNIX`）は、以下の連続した 3 セグメントで構成される（実験的な同一ホスト共有メモリ `shm://` スロットは `FrameHeader` と 32B MAC トレーラを省き、`ShmSlotHeader` 直後に生ペイロードを配置する。§5.4 参照）：

```text
+-----------------------+------------------------------------+------------------------------+
|  FrameHeader (24 B)   |  Payload (N Bytes)                 |  Auth Trailer (32 B MAC)     |
+-----------------------+------------------------------------+------------------------------+
 0                    24 24                              24+N 24+N                     56+N
```

- 最小の正当なワイヤフレーム長（`payload_len = 0`）は `56` バイト（`24 + 0 + 32`）である。
- **ストリーム EOF の厳格判定規則**：
  1. **正常切断（Clean EOF）**：新規フレームの `FrameHeader` **先頭 `0` バイト目** の読み取りで下位ストリームが `0` バイト（EOF）を返した場合のみ、正常な接続終了として扱う。
  2. **途中切断エラー（`UnexpectedEof`）**：`FrameHeader` を `1..=23` バイト読み取った後、`payload_len` バイトのペイロード読み取り途中、または末尾 `32` バイトの認証トレーラ読み取り途中で EOF が発生した場合、受信側は必ず `UnexpectedEof` として異常終了し、不完全なフレームを破棄しなければならない（**MUST**）。

### 2.4 `FrameHeader` レイアウト（固定 `24` バイト LE）

| Byte Offset | Size | Field | Type | 規範的要件 |
| :--- | :--- | :--- | :--- | :--- |
| `0..4` | `4 B` | `magic` | `[u8; 4]` | Initiator -> Responder 要求は `"ACRD"`、Responder -> Initiator 応答は `"ACRR"`。不一致時は即座に切断しなければならない（**MUST**）。 |
| `4..6` | `2 B` | `version` | `u16` | **MUST** `1` (`ACRD_VERSION`)。 |
| `6..8` | `2 B` | `op` | `u16` | `WireOp` 識別子（§4）。未知の値はメモリ確保前に拒否しなければならない（**MUST**）。 |
| `8..12` | `4 B` | `flags` | `u32` | フレームビットフラグ（§2.5）。`SecurityProfile::TrustedBus (0)` では `(flags & !0x0000_007F) == 0` でなければならない（**MUST**）。 |
| `12..16` | `4 B` | `payload_len` | `u32` | ペイロード本体のバイト長（ヘッダ `24 B` とトレーラ `32 B` は含まない）。バッファ確保前に `FrameBounds`（`<= MAX_FRAME_PAYLOAD_BYTES`）で検証する（§2.6）。 |
| `16..24` | `8 B` | `frame_seq` | `u64` | 認証前フレーム（`AuthInit`, `AuthReply`, `PairInit`, `PairAccept`, およびペアリング `ErrorRsp`）では **MUST** `0`。認証完了後は各方向とも `0` から開始し 1 フレームごとに `+1` 単調増加する。 |

### 2.5 `FrameHeader::flags` ビット割当（`ALLOWED_WIRE_FLAGS = 0x0000_007F`）

`ACRD v1` ではワイヤデータ型の表現を下位ニブル（`bits 0..3`）の `WireDType` に一本化し、`bits 4..6` を構造修飾フラグに割り当て、`bit 7`（`0x80`）を将来のオプトイン・セキュアモード用に予約する：

| Bits / Mask | Constant | 意味 |
| :--- | :--- | :--- |
| `bits 0..3` (`0x0000_000F`) | `DTYPE_FLAG_MASK` | `WireDType` 整数値 `0..=4` を格納する：<br/>`0 = None`, `1 = F32`, `2 = Bf16`, `3 = F16`, `4 = Q8_0`。<br/>`5..=15` は予約値であり、`v1.0` では拒否しなければならない（**MUST**）。 |
| `bit 4` (`0x0000_0010`) | `FLAG_HAS_ROLLBACK` | `ForwardWindow` / `StageOutputStep` 要求において `rollback_tokens > 0` であることを示す（他オペコードおよび全応答では禁止）。 |
| `bit 5` (`0x0000_0020`) | `FLAG_HAS_TOKEN_IDS` | `PrefillChunk` / `ForwardWindow` / `StageOutputStep` 要求に `token_ids: u32[n_tokens]` が含まれることを示す（`StageOutputStep` 要求では必須。応答および他オペコードでは禁止；`FinalizeTurn` は `flush_pending_token` を使用）。 |
| `bit 6` (`0x0000_0040`) | `FLAG_HAS_AUX` | フレームが非空の `AuxBlock` リストを伴うことを示す（`PrefillChunk` / `ForwardWindow` / `StageOutputStep` の要求・応答）。 |
| `bit 7` (`0x0000_0080`) | `FLAG_RESERVED_SECURE` | `ACRD v1.0`（`SecurityProfile::TrustedBus = 0`）では **MUST** `0`。将来のオプトイン暗号化トランスポートプロファイル（`SecurityProfile >= 1`）用に予約。 |
| `bits 8..31` (`0xFFFF_FF00`) | *(Reserved)* | **MUST** `0`（`v1.0` では `(flags & !0x0000_007F) != 0` のフレームをすべて Fail-Closed で拒否しなければならない）。 |

**オペコード別フラグ規律**：
1. **`PrefillChunk (5)` & `ForwardWindow (6)` 要求**：`dtype = flags & 0x0F` は正当な `WireDType`（`0..=4`）でなければならない（**MUST**）。`dtype == None (0)` の場合（`Head` 現地埋め込み）、`FLAG_HAS_TOKEN_IDS (0x20)` が必ずセットされていなければならない（**MUST**）。`FLAG_HAS_ROLLBACK (0x10)` は `ForwardWindow` 要求のみで許可される（`rollback_tokens > 0` と同値）。`FLAG_HAS_AUX (0x40)` は任意。
2. **`PrefillChunk (5)` & `ForwardWindow (6)` 応答（`ActivationRsp`）**：`FLAG_HAS_ROLLBACK` および `FLAG_HAS_TOKEN_IDS` は **MUST** `0`、`FLAG_HAS_AUX` は任意。`ForwardWindow (6)` 応答では `dtype = flags & 0x0F` は非 `None`（`1..=4`）でなければならない（**MUST**）。`PrefillChunk (5)` 応答でも原則 `1..=4` とするが、`OpHeader::op_flags` に `OP_FLAG_NO_HIDDEN_OUT (0x10)` が立つ場合に限り `dtype == None (0)`（`out_rows == 0`, `hidden_len == 0`）を必須とする。
3. **`FinalizeTurn (7)` 要求・応答**：`FLAG_HAS_ROLLBACK | FLAG_HAS_TOKEN_IDS | FLAG_HAS_AUX` は **MUST** `0`。符号化済み活性化行を持たない場合（未フラッシュ時、または `FLAG_HAS_TOKEN_IDS` を使わず `flush_pending_token != NO_PENDING_TOKEN` で行う `Head` 現地フラッシュ時）は `dtype == None (0)`、`[1, row_width]` 活性化行を運ぶ場合は `dtype == 1..=4` とする。
4. **`StageOutputStep (23)`**：要求は `FLAG_HAS_TOKEN_IDS (0x20)` が **MUST** `1`、かつ正当な `dtype = flags & 0x0F`（単一ステージ `N == 1` の現地埋め込み時は `0 = None`、上流からの隠れ状態入力時は `1..=4`）に加え、任意の `FLAG_HAS_ROLLBACK`（`rollback_tokens > 0` と同値）および `FLAG_HAS_AUX`（`!aux.is_empty()` と同値）を許容する。応答は `(flags & !FLAG_HAS_AUX) == 0` を満たさなければならない（`dtype == None (0)`、`FLAG_HAS_ROLLBACK | FLAG_HAS_TOKEN_IDS == 0`、`FLAG_HAS_AUX` は `!aux_out.is_empty()` と同値）。
5. **`ExpertEval (27)` 要求・応答**：`(flags & !DTYPE_FLAG_MASK) == 0`（`FLAG_HAS_ROLLBACK | FLAG_HAS_TOKEN_IDS | FLAG_HAS_AUX` は **MUST** `0`）とし、かつ `dtype = flags & 0x0F` は非 `None`（`1..=4`）でなければならない（**MUST**）。
6. **その他すべての制御・ハンドシェイク・ペアリング・Expert 準備系オペコード**：`ExpertHello (24)`, `ExpertAssign (25)`, `ExpertLoad (26)` および残りすべての制御・ハンドシェイク・ペアリング系オペコードは、厳密に `flags == 0` でなければならない（**MUST**）。（予約済みオペコード `17..=22` は未知のオペコードとして拒否しなければならない。）

### 2.6 事前確保ペイロード上限検査（`FrameBounds`）

不正または悪意ある巨大 `payload_len` によるメモリ枯渇（OOM DoS）を防ぐため、すべての受信実装は 24 バイトの `FrameHeader` をデコードした直後、**受信バッファの確保や拡張を行うより前に** `hdr.payload_len <= max_payload_bytes(op, is_request, flags)` を検証しなければならない（**MUST**）。

`hidden_dim >= 1`, `hc_n >= 1`, `row_width = max(1, hc_n) * hidden_dim`, `max_tap_width = row_width`, `max_chunk >= 1`, `max_window >= 1`, `max_owned_taps <= 64` とする。すべての計算上限は **`min(raw_bound, MAX_FRAME_PAYLOAD_BYTES)`（`256 MiB`）** で飽和クランプされ、`u32`（`4 GiB`）を絶対に超過しない。`HelloReady` 完了前のチャネルは初期境界 `FrameBounds::handshake_only()`（`hidden_dim = 32, hc_n = 1, max_chunk = 1, max_window = 1, max_owned_taps = 0`）で動作する。単独の Expert Fabric ワーカー（`op = 24..=27`）は、`FrameBounds::handshake_only()` の別名である `FrameBounds::expert_worker()` を使用する：

| オペコード | 事前確保上限 `max_payload_bytes`（`min(..., 256 MiB)` 適用前） |
| :--- | :--- |
| `Ping (1)` | `256` B |
| `AuthInit (2)` / `AuthReply (3)` | `1,024` B |
| `HelloReady (4)` | Req `0` B / Rsp `114 + 64 * 4 = 370` B |
| `PrefillChunk (5)` | `T = max_chunk`, `q = dtype(flags)`, `M = 32 + 12 + max_owned_taps * 16 + ((flags & FLAG_HAS_TOKEN_IDS != 0) ? 4 * T : 0)`, `A = (flags & FLAG_HAS_AUX != 0) ? MAX_AUX_SECTION_BYTES : 0`（`16,777,860` B）とおくと：<br/>**Req (`q == None`)**: `M + A`<br/>**Req (`q != None`)**: `align_up_64(M + 4) + encoded_bytes(q, T, row_width) + A`<br/>**Rsp**: `64 + ((q == None) ? 0 : encoded_bytes(q, T, row_width)) + max_owned_taps * (20 + T * max_tap_width * 4) + A` |
| `ForwardWindow (6)` | `T = max_window` とし、Request の `M` に `+4` B（`rollback_tokens: u32`）を加算した以外は `PrefillChunk` と同一（Rsp は `q != None` 必須）。 |
| `FinalizeTurn (7)` | 固定部 `44` B (Req) / `41` B (Rsp) `+ ((q == None) ? 0 : encoded_bytes(q, 1, row_width))` |
| `SaveState (8)` | Req `80` B / Rsp `81` B |
| `RestoreState (9)` | Req `72` B / Rsp `73` B |
| `ResetSession (12)` | Req `33` B / Rsp `34` B |
| `Shutdown (13)` | `32` B (`OP_HEADER_BYTES`) |
| `LeaderChatPrepare (16)` | `2,097,152` B (`2 MiB`) |
| `17..=22` *(予約)* | バッファ確保前に拒否（未割当の予約済みオペコード） |
| `StageOutputStep (23)` | `T = max(max_chunk, max_window)`, `q = dtype(flags)`, `A = (flags & FLAG_HAS_AUX != 0) ? MAX_AUX_SECTION_BYTES : 0`, `taps_total = min(MAX_OWNED_TAPS * (20 + T * max_tap_width * 4), MAX_FRAME_PAYLOAD_BYTES)`（`MAX_OWNED_TAPS = 64`）, `M = 84 + 4096 * 4 + 4 * T + 4 + taps_total` とおくと：<br/>**Req (`q == None`)**: `M + A`<br/>**Req (`q != None`)**: `align_up_64(M + 4) + encoded_bytes(q, T, row_width) + A`<br/>**Rsp**: `48 + max_window * (12 + 4096 + 16 * 8) + 4 * max_window + A` |
| `ExpertHello (24)` | Req `8` B / Rsp `32 + 256 * 4 = 1,056` B |
| `ExpertAssign (25)` | Req `36 + 32 + 4096 * 16 + 65536 * 4 = 327,748` B / Rsp `24 + 8 + 8192 = 8,224` B |
| `ExpertLoad (26)` | Req `67,108,864` B (`64 MiB`, `MAX_EXPERT_LOAD_FRAME_BYTES`) / Rsp `24` B |
| `ExpertEval (27)` | `q = dtype(flags)`（`1..=4`）とおくと、Req `align_up_64(24 + 8192 * 8) + encoded_bytes(q, 1024, 65536)` / Rsp `64 + encoded_bytes(q, 1024, 65536)` |
| `AgentRpc (32)` | `1,048,576` B (`1 MiB`) |
| `SliceChunk (33)` | `8 + 4,194,304 = 4,194,312` B（`8 B` `offset` + `4 MiB` チャンクデータ） |
| `PairInit (34)` / `PairAccept (35)` | `16,384` B (`16 KiB`) |
| `ErrorRsp (255)` | `30 + 4,096 = 4,126` B |

*(注：`MAX_AUX_SECTION_BYTES = 4 + 32 * 20 + 16,777,216 = 16,777,860` B（セクション合計 `16 MiB + 644 B`）により 1 フレームあたりの `AuxBlock` `data` 合計は `16 MiB` 以内に制限され、すべての加算・乗算は `checked_*` で `usize` オーバーフローを検査した上で `MAX_FRAME_PAYLOAD_BYTES = 256 MiB` 以下に収められる。)*

---

## 3. 単一パス相互認証ハンドシェイク・`SecurityProfile`・ペアリング

### 3.1 接続列挙型（`EdgeKind`, `StageRole`, `SecurityProfile`）

| 列挙型 | 値 (`u8`) | 識別子 | 意味 |
| :--- | :--- | :--- | :--- |
| `EdgeKind` | `1` | `HostToWorker` | `Host` からステージワーカーまたは Island Agent への制御・推論リンク |
| `EdgeKind` | `2` | `StageToStageTcp` | 上流ステージから下流ステージへの直接 TCP パイプラインエッジ*（`accord-wire` に定義済み、`ClusterCoordinator` の `DirectRing` 経路は未接続）* |
| `EdgeKind` | `3` | `StageToStageShm` | 同一ホスト内の上流ステージから下流ステージへの共有メモリ（`shm://`）エッジ*（`accord-wire` に定義済み、`ClusterCoordinator` の `DirectRing` 経路は未接続）* |
| `StageRole` | `0` | `Host` | クラスタ全体の進行管理オーケストレータ兼 HTTP/SSE ゲートウェイ |
| `StageRole` | `1` | `Head` | 先頭ステージ `0`（`[0, L1)`）：入力トークン埋め込み層を保持（単一ステージ `N == 1` 時は出力ヘッド・ドラフタも兼任） |
| `StageRole` | `2` | `Stage` | 中間ステージ（`[Lk, Lk+1)`）、または `HeadOutput` モード時の最終ステージ（`stage_id == N - 1`） |
| `StageRole` | `3` | `Tail` | 最終ステージ（`[Lm, N)`）：最終正規化層・出力ヘッド・任意の内蔵ドラフタを保持（`TailOutput`） |
| `SecurityProfile` | `0` | `TrustedBus` | `v1.0` 標準プロファイル：信頼済み LAN / VPN 上での 1-RTT 相互 `HMAC-SHA256` 認証＋方向別 32B フレーム MAC（`FLAG_RESERVED_SECURE == 0`、ペイロード平文ゼロコピー） |
| `SecurityProfile` | `1..=255` | *(Reserved)* | 将来のオプトイン・セキュアモード（例：一時鍵 ECDHE + フレーム AEAD）用に予約。`v1.0` 実装では受信時に拒否しなければならない（**MUST**） |

### 3.2 単一パス相互認証ハンドシェイク（`AuthInit` / `AuthReply`）

空でない事前共有秘密鍵 `shared_secret`（通常は 32 バイト乱数のエッジ秘密鍵）を持つ Initiator と Responder は、認証済み操作を開始する前に必ず 1 往復の相互チャレンジ＆レスポンスを完了しなければならない（**MUST**）。`ACRD v1` では 24 バイト `FrameHeader`・ペイロード・トランスクリプト全体を単一パスのドメイン分離 HMAC で直接署名する。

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

#### `AuthInit`（`op = 2`, Request, `flags = 0`, `frame_seq = 0`）

`AuthInit_payload`（`42 + len(initiator_id) + len(responder_id)` バイト）：

| Offset | Size | Field | Type | 検証規則 |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | `2 B` | `protocol_ver` | `u16` | **MUST** `1` (`AUTH_PROTOCOL_VERSION`) |
| `2` | `1 B` | `edge_kind` | `u8` | 正当な `EdgeKind` (`1..=3`) |
| `3` | `1 B` | `initiator_role` | `u8` | 正当な `StageRole` (`0..=3`) |
| `4` | `1 B` | `responder_role` | `u8` | 正当な `StageRole` (`0..=3`) |
| `5` | `1 B` | `security_profile` | `u8` | `v1.0` では **MUST** `0` (`SecurityProfile::TrustedBus`；`1..=255` は予約) |
| `6..8` | `2 B` | `init_id_len` | `u16` | `1..=128` (`MAX_PEER_ID_BYTES`) |
| `8..8+I` | `I B` | `initiator_id` | `UTF-8` | 空でない正当な UTF-8 文字列 |
| `8+I..10+I` | `2 B` | `resp_id_len` | `u16` | `1..=128` (`MAX_PEER_ID_BYTES`) |
| `10+I..10+I+R` | `R B` | `responder_id` | `UTF-8` | 空でない正当な UTF-8 文字列 |
| `10+I+R..42+I+R` | `32 B` | `nonce_i` | `[u8; 32]` | Initiator CSPRNG 乱数。全ゼロ `[0u8; 32]` は **MUST** 拒否 |

- **外側 32 バイトフレームトレーラ**：
  ```text
  auth_init_tag = HMAC-SHA256(shared_secret, b"ACRD-1.0-AUTH-INIT" || header_24b || AuthInit_payload)
  ```
- **Responder 側の検証手順とサイレント切断規則（No Pre-Auth `ErrorRsp`）**：
  1. 未信頼のペイロード内容を解釈する前に、`auth_init_tag` を定数時間比較（`ct_eq_32`）で検証する。
  2. `AuthInit_payload` をデコードし、ローカルの `PeerCredentialPolicy` を厳格に照合する：
     - `responder_id == policy.expected_responder_id`
     - `responder_role == policy.expected_responder_role`
     - `edge_kind == policy.expected_edge_kind`
     - `security_profile >= policy.min_security_profile`
     - `policy.allowed_initiator_id` が指定されている場合は `initiator_id` と完全一致すること。
     - `initiator_role` が `policy.allowed_initiator_roles` に含まれること。*（鍵ごとのロール分離、すなわちエッジ別に鍵を分けワーカー用ポリシーから `StageRole::Host` を除外している場合、ワーカー秘密鍵が漏洩しても `Host` への成りすましを防げる。漏洩した鍵自体が `Host` ロールを許可している場合はロール照合のみでは防げない。）*
  3. `ReplayGuard`（上限付き FIFO/LRU キャッシュ、既定容量 `4,096` 件・最小 `16` 件）で `(initiator_id, nonce_i)` が未使用であることを確認し、記録する（重複ノンスは即座に拒否）。
  4. **認証前ハンドシェイク失敗時の即切断**：`AuthInit` の検証がいずれかの段階で失敗した場合、Responder は `ErrorRsp` フレームを一切送信せず**即座にトランスポート接続を閉じなければならない（MUST）**（セッション MAC 鍵未確立状態での無署名エラー応答やオラクル漏洩を防ぐため）。

#### ハンドシェイクトランスクリプトと `AuthReply`（`op = 3`, Response, `flags = 0`, `frame_seq = 0`）

Responder は `nonce_r != [0u8; 32]` かつ `nonce_r != nonce_i` を満たす 32 バイト CSPRNG 乱数 `nonce_r` を生成し、以下の正規ハンドシェイクトランスクリプトを構築する：

```text
transcript        = b"ACRD-1.0-HANDSHAKE" || AuthInit_payload || nonce_r
AuthReply_payload = AuthInit_payload || nonce_r
auth_reply_tag    = HMAC-SHA256(shared_secret, b"ACRD-1.0-AUTH-REPLY" || header_24b || AuthReply_payload || transcript)
```

- **Initiator 側の検証手順**：
  1. `AuthReply_payload` の長さが `len(AuthInit_payload) + 32` であること、先頭 `AuthReply_payload[0..len(AuthInit_payload)]` が送信した `AuthInit_payload`（`security_profile` や `nonce_i` を含む）と 1 バイトの狂いもなく一致すること、および `nonce_r != [0u8; 32]` かつ `nonce_r != nonce_i` であることを確認する。
  2. `transcript` を再構築し、`auth_reply_tag` を定数時間（`ct_eq_32`）で検証する。

### 3.3 方向別 `SessionKeys` 導出と単調増加 `frame_seq`

ハンドシェイク検証後、双方は `shared_secret` と `transcript` から 2 本の独立した方向別 256-bit MAC 鍵を導出する：

```text
k_c2s = HMAC-SHA256(shared_secret, transcript || b"mac-c2s")   // Initiator -> Responder MAC 鍵
k_s2c = HMAC-SHA256(shared_secret, transcript || b"mac-s2c")   // Responder -> Initiator MAC 鍵
```

- 認証完了後のフレーム番号は両方向とも **`frame_seq = 0`**（`tx_seq = 0`, `rx_expected_seq = 0`）から開始し、1 フレームごとに独立して `+1` ずつ増加させる。
- `hdr.frame_seq != rx_expected_seq` の受信フレームは即座に拒否しなければならない（**MUST**。再送・欠落・順序入替・反射攻撃を完全に遮断する）。
- `tx_seq == u64::MAX` または `rx_expected_seq == u64::MAX` に到達した場合、`0` へのラップアラウンドを絶対に許さず Fail-Closed でエラー終了し、再ハンドシェイクを行わなければならない（**MUST**）。
- チャネル破棄時には両方の 32 バイト鍵を揮発性書き込み（Volatile Zeroize）でゼロ消去すべきである（**SHOULD**）。

### 3.4 認証後フレーム保護（`TrustedBus`）と将来のセキュアモード拡張枠

1. **`SecurityProfile::TrustedBus (0)`（`ACRD v1.0` 標準）**：
   - すべてのフレームで `FLAG_RESERVED_SECURE (0x80)` は **MUST** `0`（`(flags & 0x80) != 0` の受信フレームは拒否）。
   - GPU `HOST_VISIBLE` メモリや CPU SIMD パスからのゼロコピー送信を妨げないようペイロードは暗号化せず、ストリーム上のすべてのフレームに方向別 32 バイト MAC トレーラを付与する：
     ```text
     trailer_32b = HMAC-SHA256(mac_key, header_24b || payload)
     ```
     （`Initiator -> Responder` は `k_c2s`、`Responder -> Initiator` は `k_s2c`）。受信側はペイロードを解釈する前に必ず `trailer_32b` を定数時間（`ct_eq_32`）で検証しなければならない（**MUST**）。*（なお実験的 `shm://` プリミティブ `ShmSlotChannel` はフレーム毎の HMAC トレーラを持たず、OS 共有メモリ権限／DACL と `(plan_epoch, slot_use_seq)` CAS 遷移に依存する。また `StageTransport::Shm` は `ClusterCoordinator` の活性化ルーティングには未接続。）*
   - **盗聴秘匿に関する運用境界**：公衆網、共有 Wi-Fi、マルチテナント VPC 等の非信頼ネットワークを跨ぐ場合、運用者は必ず WireGuard / Tailscale 等の暗号化ネットワークトンネル上で `ACRD` を動作させなければならない（**MUST**）。
   - **Host 権限と単一ワーカー枠の排他（`BUSY`）**：参照実装の Accord Agent 拡張（`op = 32..35`）では、ペアリング済み `Host` はワーカー上で信頼済みプラグインを起動する権限を持つ（信頼できる `Host` とのみペアリングし、共有ワーカーではワーカー側 `accept_remote_engine_args = false` および `allowed_model_dirs` で制限すること）。他 Host 稼働中の `BUSY` 応答は VRAM/RAM 競合を防ぐ単一スロット排他であり、Host 間のセキュリティ隔離境界ではない。
2. **将来のオプトイン・セキュアモード予約枠（`SecurityProfile = 1..=255`, `FLAG_RESERVED_SECURE = 0x80`）**：
   - `AuthInit`/`AuthReply` の第 6 バイト（オフセット `5`）の `security_profile`、`PeerCredentialPolicy::min_security_profile`、`FrameHeader::flags` の `0x80` ビット、および `ReadyAck::capabilities` が予約されているため、将来 `ACRD` 単体での完全暗号化モード（例：一時鍵 X25519 前方秘匿性＋全フレーム AEAD）が必要になった場合も、既存の `v1` ヘッダやエンベロープ構造を一切変更せずにオプトイン・プロファイルとして追加できる。

### 3.5 セッション固定コードによるペアリングプロトコル（`PairInit` / `PairAccept`）

信頼済みプライベート LAN 内の未ペアリング計算ノードは、**`accord link open` セッション中固定の 8 文字ペアリングコード**（`XXXX-XXXX`、31 文字アルファベット `23456789ABCDEFGHJKMNPQRSTUVWXYZ` から生成、紛らわしい 5 文字 `0/O/1/I/L` 除外・入力時は大文字小文字とハイフン不問）を用いて、専用の未認証ペアリング接続（`op = 34`, `op = 35`、失敗時はペアリング `ErrorRsp = 255`；`frame_seq = 0`, `flags = 0`、認証前ペイロード上限 `16 KiB`）上で 256-bit `island_secret` をプロビジョニングする。1 つの `link open` セッション中は同じペアリングコードで複数台を続けてペアリングでき、各ピアには個別のランダムな 256-bit `island_secret` と毎回新しい `server_nonce` が払い出される（失敗 5 回で自動ロックアウト・500 ms バックオフ・`client_nonce` リプレイ拒否・既定 5 分タイムアウト）。非信頼ネットワーク環境では WireGuard/Tailscale 等の暗号化トンネル越しに `accord link` を行うか、帯域外で `0600` ローカル鍵ストアを事前配布しなければならない（**MUST**）。*（セキュリティ上の注記：8 文字ペアリングコード＋65,536 ラウンド HMAC はオンライン総当たりや誤接続を防ぐものであり、盗聴・録画された LAN キャプチャに対するオフライン総当たり耐性はなく、SPAKE2 / CPace のようなゼロ知識 PAKE も未実装であるため、ペアリングは必ず信頼できるプライベート LAN または WireGuard / Tailscale 等の暗号化トンネル内で実施すること。）* 認証前の `ErrorRsp (255)` はこのペアリング接続上（`b"ACRD-1.0-PAIR-WIRE"` 署名付き）でのみ許可される。

1. **外側ワイヤ完全性タグ**：固定ワイヤ鍵 `b"ACRD-1.0-PAIR-WIRE"` による `HMAC-SHA256(b"ACRD-1.0-PAIR-WIRE", header_24b || payload)` を付与する。
2. **コード正規化（`normalize_pairing_code`）**：すべての Unicode 空白文字および ASCII ハイフン `'-'` を除去する。除去後のバイト長が `<= 32` の場合は ASCII 小文字を大文字へ変換し、`> 32`（長大な登録トークン）の場合は大文字・小文字を保持する。
3. **65,536 ラウンド鍵ストレッチング（`stretch_pairing_key`, `PAIR_KDF_ITERS = 65_536`）**：
   ```text
   key = HMAC-SHA256(code_norm_utf8, b"ACRD-1.0-PAIR-KDF" || client_nonce)
   for round in 0u32 .. 65536:
       key = HMAC-SHA256(key, client_nonce || round.to_le_bytes())
   ```
4. **32 バイト秘密鍵の方向別 XOR マスク（`xor_mask_secret_32`）**：
   ```text
   pad = HMAC-SHA256(stretched_key, b"ACRD-1.0-PAIR-PAD" || client_nonce || server_nonce)
   masked_island_secret[i] = island_secret[i] ^ pad[i]   // i = 0..32
   ```
5. **長さプレフィックス付きバイナリ HMAC トランスクリプトと Hex JSON 表現**：
   Windows ドライブ文字（`C:\...`）や IPv6 アドレスに含まれる `':'` との区切り文字衝突を完全に排除するため、ペアリング MAC トランスクリプト内の可変長フィールドはすべて `u32` リトルエンディアン長プレフィックス `u32_lp(bytes) = (len as u32).to_le_bytes() || bytes` で連結し、JSON 内の 32 バイト乱数・MAC・マスク済み秘密鍵はすべて **64 文字の小文字 16 進文字列（Hex）** としてシリアライズする：
   - **`PairInitPayload`（`op = 34`, UTF-8 JSON `<= 16 KiB`）**：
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
     *(任意フィールド `desired_island_id`, `agent_listen_port`, `agent_hardware_json` は `null` または省略可能。未指定時は文字列フィールドを `u32_lp(b"")`、`agent_listen_port` を `0u16.to_le_bytes()` として MAC を計算する。)*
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
   - **`PairAcceptPayload`（`op = 35`, UTF-8 JSON `<= 16 KiB`）**：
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

### 3.6 決定論的暗号ゴールデンテストベクタ（`SecurityProfile::TrustedBus = 0`）

他言語で `ACRD v1` を実装する際は、以下の共通入力に対するゴールデンベクタ（`accord-wire` 単体テストにて実計算検証済み）とビット単位で一致することを検証すべきである（**SHOULD**）：
- `shared_secret` = ASCII `"accord-golden-interop-secret-v1"`（`31` バイト；注：このテスト鍵長は `accord-wire-c` C-ABI の生秘密鍵最小長 `32` バイト未満のため C-ABI 経由では直接渡せない）
- `protocol_ver = 1`, `edge_kind = 1` (`HostToWorker`), `initiator_role = 0` (`Host`), `responder_role = 3` (`Tail`), `security_profile = 0` (`TrustedBus`)
- `initiator_id` = `"host_0"`, `responder_id` = `"stage_2"`
- `nonce_i` = `[0x11; 32]`, `nonce_r` = `[0x22; 32]`

- `AuthInit_payload`（`55 B` hex）：
  `0100010003000600686f73745f30070073746167655f321111111111111111111111111111111111111111111111111111111111111111`
- `AuthInit` `header_24b`（`hex`）：`414352440100020000000000370000000000000000000000`
- `AuthInit` 32B トレーラ（`hex`）：`0f94478af4056e079832e27db44b8e832692a7950a5a22fd26316111c9cfd5a3`
- `AuthReply` `header_24b`（`hex`）：`414352520100030000000000570000000000000000000000`
- `AuthReply` 32B トレーラ（`hex`）：`775e91cde7948b0e3e12ba43a0092ffe53f500bde2670b558c94a21859793d09`
- 導出鍵 `k_c2s`（`hex`）：`a73afc0ceef3ec2225b9a14e104d4b5866306fe1efc2f01c4d37e806ef6c81ba`
- 導出鍵 `k_s2c`（`hex`）：`34e0a39736442205a2671d78da5022b0e1f7ef22aa1f286c7de98c916f6e3394`
- 認証後 `Ping (op=1, flags=0, seq=0)` ペイロード `"golden-frame"`（`12 B`）：
  - `header_24b`（`hex`）：`4143524401000100000000000c0000000000000000000000`
  - 32B MAC トレーラ（`hex`）：`055092a3639e5cd41df39dcc55a647da461d52da174afd98d6132a612c711a18`

---

## 4. オペコード一覧とロール別認可マトリクス（Opcodes & RBAC）

認証前の接続は用途コンテキストごとに厳密に分離される：
- **通常ハンドシェイク接続**：要求として `AuthInit (2)` のみ、応答として `AuthReply (3)` のみを許可し、いかなる検証失敗時も `ErrorRsp` を送らず即座に切断しなければならない（**MUST**）。
- **未認証ペアリング接続**：要求として `PairInit (34)` のみ、応答として `PairAccept (35)` または `ErrorRsp (255)` のみを許可する（すべて `b"ACRD-1.0-PAIR-WIRE"` で署名；**MUST**）。
- **認証完了後の接続**：ハンドシェイク・ペアリング系オペコード（`2, 3, 34, 35`）をすべて拒否しなければならない（**MUST**）。また `ErrorRsp (255)` は常に応答専用（`"ACRR"`）であり、要求マジック `"ACRD"` で受信した場合は Fail-Closed で拒否しなければならない（**MUST**）。

*(注：オペコード番号 `10` および `11` は `ACRD v1` では欠番であり、ステージ退避／復帰（Park / Unpark）は `OP_FLAG_PARK = 0x02` を介して `SaveState (8)` / `RestoreState (9)` に統合されている。純粋な ACRD コアでは `op = 32..=63` を上位オーケストレータ拡張用に予約しており、Accord 管理拡張はそのうち `32..=35` を使用する。)*

| `op` (`u16`) | 識別子 | 層 | フェーズ | 要求送信が許可されるロール | 概要 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `1` | `Ping` | コア | Auth | `Host`, `Head`, `Stage`, `Tail` | 死活監視・RTT エコー（`<= 256 B`） |
| `2` | `AuthInit` | コア | Pre-Auth | *(未認証 Initiator)* | 単一パス相互認証チャレンジ |
| `3` | `AuthReply` | コア | Pre-Auth | *(応答専用)* | 単一パス相互認証レスポンス |
| `4` | `HelloReady` | コア | Auth | `Host`, `Head` | ステージ幾何・`capabilities`・`max_slots`・`max_window`・スライス SHA-256 拘束 |
| `5` | `PrefillChunk` | コア | Auth | `Host`, `Head`, `Stage` | 連続プロンプトチャンク順伝播（`[n_tokens, row_width]`） |
| `6` | `ForwardWindow` | コア | Auth | `Host`, `Head`, `Stage` | 遅延 `rollback_tokens` 付きデコード／投機ウィンドウ順伝播 |
| `7` | `FinalizeTurn` | コア | Auth | `Host` | ターン完了バリア＆保留トークン（`pending_token`）確定フラッシュ |
| `8` | `SaveState` | コア（任意） | Auth | `Host` | KV / GDN / SSM プレフィックス状態保存（`OP_FLAG_PARK` で退避ヒント） |
| `9` | `RestoreState` | コア（任意） | Auth | `Host` | KV / GDN / SSM プレフィックス状態復元（`OP_FLAG_PARK` で復帰） |
| `12` | `ResetSession` | コア | Auth | `Host` | 指定スロット／全スロットの状態初期化および汚染隔離（Quarantine）解除 |
| `13` | `Shutdown` | コア | Auth | `Host` | ワーカープロセスの正常終了要求 |
| `16` | `LeaderChatPrepare` | コア（`CAP_TOKENIZER`） | Auth | `Host` | モデルネイティブのチャットテンプレート展開＆トークナイズ（JSON） |
| `17..=22` | *(予約)* | — | — | *(拒否)* | 未割当の予約済みオペコード（デコーダは確保前に拒否 **MUST**） |
| `23` | `StageOutputStep` | コア（`0.6` `TailOutput`） | Auth | `Host` | 最終ステージ内 1 発完結の順伝播・サンプリング・検証・ローカル `keep`・次ドラフト提案 |
| `24` | `ExpertHello` | コア（Expert Fabric） | Auth | `Host`, `Head`, `Stage`, `Tail` | ワーカー能力と可変長 `u32` `format_ids[]` のネゴシエーション |
| `25` | `ExpertAssign` | コア（Expert Fabric） | Auth | `Host`, `Head`, `Stage`, `Tail` | エキスパート配置、`ExpertLayerSpec` 活性化種別、`KEEP_EXISTING` 差分ビットマップ |
| `26` | `ExpertLoad` | コア（Expert Fabric） | Auth | `Host`, `Head`, `Stage`, `Tail` | 量子化済みエキスパート重み転送（`gate`/`up`/`down`＋任意 `extra_bytes`） |
| `27` | `ExpertEval` | コア（Expert Fabric） | Auth | `Host`, `Head`, `Stage`, `Tail` | 統一重み付き集約リモート MoE 評価（64B 整列、`eval_flags = 0` 固定） |
| `32` | `AgentRpc` | 管理拡張 | Auth | `Host` | Island Agent プロセス管理・スライスキャッシュ制御（`{"op": ...}` JSON） |
| `33` | `SliceChunk` | 管理拡張 | Auth | `Host` | バイナリ GGUF スライスチャンク転送（`offset: u64 LE \|\| data`、最大 `4 MiB`） |
| `34` | `PairInit` | 管理拡張 | Pre-Auth | *(未ペアリング Initiator)* | セッションコードによるペアリング開始要求（`<= 16 KiB` JSON） |
| `35` | `PairAccept` | 管理拡張 | Pre-Auth | *(応答専用)* | マスク済み `island_secret` 払い出し応答（`<= 16 KiB` JSON） |
| `255` | `ErrorRsp` | コア | Pre / Auth | *(応答専用)* | 構造化エラー応答（`WireErrorCode`, epoch/req/seq/slot, UTF-8 メッセージ） |

---

## 5. 統一 `WireDType`・テンソル行コーデック・64 バイト境界整列

### 5.1 統一 `WireDType` (`u8`) と行列バイト長計算

`ACRD v1` ではプロトコル全域（`FrameHeader::flags & 0x0F`, `OpHeader.dtype`, `TapDescriptor.dtype`, `AuxBlock.dtype`）で単一の `WireDType` 列挙型を使用する。設定スキーマ互換性のため `ActivationQuant` は `WireDType` の型エイリアスとして定義される。

基底隠れ次元 `hidden_dim > 0` と 1 トークンあたりの残差ストリーム倍率 `hc_n >= 1`（通常の Dense / MoE モデルでは `hc_n = 1`、マルチストリーム／Hyper-Connections アーキテクチャでは `hc_n > 1`）に対し、平坦化された 1 トークンあたりの行幅は次式で定まる：

```text
row_width = max(1, hc_n) * hidden_dim
```

| `WireDType` (`u8`) | 正規文字列（`parse` 別名） | 符号化バイト長式 `encoded_matrix_bytes(n_rows, row_width)` |
| :--- | :--- | :--- |
| `0` (`None`) | `"none"` | `0` バイト（`n_rows * row_width > 0` に対する `encode_rows`/`decode_rows` は **MUST** 拒否；ペイロード省略時および生整数 `AuxBlock` テーブルで使用） |
| `1` (`F32`) | `"f32"`, `"fp32"` | `n_rows * row_width * 4` バイト（IEEE 754 binary32 LE） |
| `2` (`Bf16`) | `"bf16"`, `"bfloat16"` | `n_rows * row_width * 2` バイト（bfloat16 LE；`f32 -> bf16` 変換で `±Inf` に溢れた場合は **MUST** エラー） |
| `3` (`F16`) | `"f16"`, `"fp16"` | `n_rows * row_width * 2` バイト（IEEE 754 binary16 LE；`\|v\| > 65504.0` 等で `±Inf` に丸められた場合は **MUST** エラー） |
| `4` (`Q8_0`) | `"q8_0"`, `"q8"` | `row_width % 32 == 0` 必須（非整列時は **MUST** エラー）。`n_rows * (row_width / 32) * 34` バイト |

### 5.2 `ggml` 完全互換 `Q8_0` 34 バイトブロック仕様

各行内の連続 32 要素スライス `block[0..32]`（`f32`）は **34 バイト** のブロックへ量子化される：

| ブロック内オフセット | Size | Field | Type | 説明 |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | `2 B` | `scale_h` | `f16` (LE) | ブロックスケール `f16::from_f32(amax / 127.0)`。非有限 `f16`（`(bits & 0x7C00) == 0x7C00`）は **MUST** 拒否。 |
| `2..34` | `32 B` | `qs` | `[i8; 32]` | 2 の補数符号付き 8-bit 整数（エンコード時 `-127..=127`、デコード時は `-128..=127` を許容）。 |

**規範的 `Q8_0` エンコード手順（`ggml quantize_row_q8_0_ref` 完全一致）**：
1. 32 要素 `block[0..32]` を検査し、1 要素でも `NaN` または `±Inf` が含まれれば拒否しなければならない（**MUST**）。
2. 最大絶対値 `amax = max_{0 <= j < 32} |block[j]|` を求める。`amax == 0.0`（`-0.0` を含む）の場合は `34` バイトすべてに `0x00` を出力して当該ブロックを完了する。
3. IEEE 754 `f32` で `d = amax / 127.0f32` を計算する。`!d.is_finite()` または `d > 65504.0f32`（すなわち `amax > 8,319,008.0f32`）の場合は FP16 スケールオーバーフローとして拒否しなければならない（**MUST**）。
4. `scale_h = f16::from_f32(d)`（最近接偶数丸め）へ変換し、`scale_h` が有限値であることを確認する。
5. 逆スケール `id = 1.0f32 / d` を **`scale_h.to_f32()` ではなく `f32` の `d` から** 計算する。極小サブノーマルな `d` により `id` が `f32` 無限大へ溢れた場合（`!id.is_finite()`）は `34` バイトすべて `0x00` を出力して完了する。*（`d = 2^-26` のように `scale_h` が `0x0000` にアンダーフローしても `id` が有限である領域では、そのまま `id` を用いて `qs` を算出することで `ggml` とバイト単位で一致させる。）*
6. `scale_h` を LE 2 バイトで `out[0..2]` に書き込む。各 `j = 0..32` について、**0 から離れる丸め（Round Halfway Cases Away From Zero：C `roundf` / Rust `f32::round`）** を用いて `qs[j] = clamp(round_ties_away(block[j] * id), -127.0, 127.0) as i8` を計算し `out[2 + j]` に書き込む。

**規範的 `Q8_0` デコード手順**：
1. `scale_bits = u16::from_le_bytes(src[0..2])` を読み取り、`(scale_bits & 0x7C00) == 0x7C00` であれば拒否しなければならない（**MUST**）。
2. `scale = f16::from_bits(scale_bits).to_f32()` に変換し、各 `k = 0..32` について `dst[k] = (src[2 + k] as i8 as f32) * scale` を算出する。

### 5.3 バイト完全一致 `Q8_0` ゴールデンテストベクタ（`1` ブロック = `32` 要素 = `34` Bytes）

- **Vector 1 — ゼロ行（`+0.0` と `-0.0` の混在）**：
  - 入力：`v[0..16] = +0.0f32`, `v[16..32] = -0.0f32`
  - Hex（`34 B`）：`00000000000000000000000000000000000000000000000000000000000000000000`
- **Vector 2 — 正負混在＆ちょうど `±0.5` の境界丸め検証（`d = 0.25 -> scale_h = 0x3400` LE `00 34`）**：
  - 入力 `[f32; 32]`：
    `[31.75, -31.75, 0.125, -0.125, 0.375, -0.375, 0.625, -0.625, 0.875, -0.875, 0.25, -0.25, 0.0, -0.0, 1.0, -1.0, 2.5, -2.5, 10.0, -10.0, 15.875, -15.875, 31.5, -31.5, 0.5, -0.5, 3.125, -3.125, 7.375, -7.375, 12.625, -12.625]`
  - Hex（`34 B`）：`00347f8101ff02fe03fd04fc01ff000004fc0af628d840c07e8202fe0df31ee233cd`
- **Vector 3 — 最大有限 `f16` スケール境界（`amax = 8319008.0, d = 65504.0 -> scale_h = 0x7BFF` LE `ff 7b`）**：
  - 入力：`v[0..8] = [8319008.0, -8319008.0, 65504.0, -65504.0, 32752.0, -32752.0, 98256.0, -98256.0]`, `v[8..32] = 0.0`
  - Hex（`34 B`）：`ff7b7f8101ff01ff02fe000000000000000000000000000000000000000000000000`
  - *(オーバーフロー境界：`f32::from_bits(8319008.0f32.to_bits() + 1) == 8319008.5f32` はスケールオーバーフローとして **MUST** エラーとなる。)*
- **Vector 4 — `f16` サブノーマルアンダーフロー境界（`d = 2^-26, amax = 127 * 2^-26`）**：
  - 入力：`v[0] = 127.0 * 2^-26`, `v[1] = -127.0 * 2^-26`, `v[2] = 2^-26`, `v[3..32] = 0.0`
  - 出力：`out[0..2] = 00 00`, `out[2] = 0x7f (127)`, `out[3] = 0x81 (-127)`, `out[4] = 0x01 (1)`, `out[5..34] = 0x00`。

### 5.4 64 バイトペイロード整列（`align_up_64`）と `shm://` 共有メモリ転送

非整列 `memcpy` なしでゼロコピー SIMD ロード（`AVX-512` / `AVX2` / `NEON`）および GPU `HOST_VISIBLE` バッファの直接マッピングを可能にするため、`PrefillChunkReq`, `ForwardWindowReq`, `ActivationRsp`, `StageOutputStepReq`（`dtype != None` 時）, `ExpertEvalReq`, および `ExpertEvalRsp` 内の主活性化テンソルは必ずペイロード先頭から **厳密に 64 バイトの倍数オフセット**（`offset % 64 == 0`）で開始する：

```text
align_up_64(off) = (off + 63) & !63
pad_bytes        = align_up_64(off) - off   // 0..=63 バイトのゼロパディング (0x00)
```

- **厳格ゼロパディング規則**：送信側はすべての `pad_bytes` を `0x00` で埋めなければならない（**MUST**、`pad_to_64`）。受信側はすべてのパディングバイトが `0x00` であることを検証し（`verify_zero_pad_64`）、未初期化メモリ漏洩や隠蔽チャネルを防ぐため非ゼロのパディングバイトを拒否しなければならない（**MUST**）。
- **同一ホスト `shm://` スロット整列（`SHM_HEADER_BYTES = 64`）**：
  OS 共有メモリ（`shm://<英数字・アンダースコア・ハイフン 1..128 文字>`）上でペイロードを受け渡す際、各スロットの先頭には 64 バイトキャッシュライン整列された `ShmSlotHeader` が配置される：

  | Offset | Size | Field | Type | 説明 |
  | :--- | :--- | :--- | :--- | :--- |
  | `0..8` | `8 B` | `magic` | `[u8; 8]` | `"ACRDSHM1"` (`0x41 0x43 0x52 0x44 0x53 0x48 0x4D 0x31`) |
  | `8..16` | `8 B` | `plan_epoch` | `AtomicU64` | すべての状態遷移で検証されるプランエポック |
  | `16..24` | `8 B` | `slot_use_seq` | `AtomicU64` | 単調増加パブリッシュ番号（1 回ごとに `+1`、飽和時は `Tainted`） |
  | `24..28` | `4 B` | `state` | `AtomicU32` | `0=Uninitialized, 1=Empty, 2=Writing, 3=Ready, 4=Reading, 5=Done, 6=Tainted, 7=Reclaiming` |
  | `28..32` | `4 B` | `byte_len` | `AtomicU32` | 有効ペイロードバイト長（`<= payload_cap`） |
  | `32..36` | `4 B` | `payload_cap` | `u32` | 不変のスロットペイロード容量 |
  | `36..64` | `28 B` | `_reserved` | `[u32; 7]` | ゼロ初期化予約領域 |

  OS ページマッピングは `>= 4096` バイト整列されており `SHM_HEADER_BYTES == 64` であるため、`region_base + 64` から始まる生オペレーションペイロード領域（24B の TCP `FrameHeader` と 32B MAC トレーラの双方を含まず、OS IPC 隔離と `(plan_epoch, slot_use_seq)` CAS 遷移に依存する）自体が 64 バイト境界に一致し、その内部で `align_up_64` されたすべての主テンソルも物理・仮想アドレス上で厳密に 64 バイト境界へ配置される（TCP 上では `align_up_64` はペイロード先頭基準の 64 バイトオフセット整列を保証する。また `Tainted = 6` は各境界の `AcqRel` CAS によって復活不能な終端状態として保護され、`StageTransport::Shm` は `ClusterCoordinator` の活性化ルーティングには未接続である）。

---

## 6. 共通 `OpHeader`・`ReadyAck`・`TapBlock`・`AuxBlock`・パイプラインエンベロープ

### 6.1 全操作共通 `OpHeader`（`32` バイト LE）

ステートフルなすべてのパイプライン・制御・`StageOutputStep` バイナリエンベロープ（`op = 5..=9, 12, 13, 23`）は、ペイロード先頭 `0..32` バイトに `OpHeader` を持つ（`manifest_id` は `HelloReady` で一度だけ拘束し毎フレームの再送を行わない。`LeaderChatPrepare (16)` は `OpHeader` を持たない UTF-8 JSON、Expert Fabric の `op = 24..=27` は `OpHeader` を持たない専用バイナリヘッダを用いる）：

| Offset | Size | Field | Type | 説明 |
| :--- | :--- | :--- | :--- | :--- |
| `0..8` | `8 B` | `plan_epoch` | `u64` | 実行中プランのエポック番号（不一致時は `EpochMismatch = 4`） |
| `8..16` | `8 B` | `req_id` | `u64` | リクエスト追跡・相関 ID |
| `16..24` | `8 B` | `op_seq` | `u64` | セッション内の論理操作シーケンス番号 |
| `24..28` | `4 B` | `position` | `u32` | シーケンス KV／状態位置（Req では `pos`、Rsp では `new_forwarded_pos` / `new_committed_pos`） |
| `28..30` | `2 B` | `slot_id` | `u16` | マルチスロット状態番号（`0 .. max_slots - 1`；`ResetSession` の `0xFFFF` は全スロット対象） |
| `30` | `1 B` | `dtype` | `u8` | `WireDType`（`0 = None, 1 = F32, 2 = Bf16, 3 = F16, 4 = Q8_0`） |
| `31` | `1 B` | `op_flags` | `u8` | 操作修飾フラグ（`ALLOWED_OP_FLAGS = 0x3F`、未割当の `bits 6..7` は **MUST** `0`）：<br/>`0x01 = OP_FLAG_TAIL_REDUCE`（`PrefillChunk`/`ForwardWindow` = 最終層正規化・Tail 縮約を適用、`StageOutputStep` + `OP_FLAG_PREFILL_FINAL` = 1 行の `hidden_encoded` 入力）<br/>`0x02 = OP_FLAG_PARK`（`SaveState` = ステージ退避、`RestoreState` = ステージ復帰）<br/>`0x04 = OP_FLAG_CLEAR_SNAPS`（`ResetSession` = 保存済みスナップショットも全削除）<br/>`0x08 = OP_FLAG_FLUSHED`（`FinalizeTurn` = 保留トークンのフラッシュ実行）<br/>`0x10 = OP_FLAG_NO_HIDDEN_OUT`（`PrefillChunk` = `ActivationRsp` の隠れ状態出力を省略し `out_rows = 0, dtype = None` を返却、`StageOutputStep` = 中間チャンクとして空配列と全 0 カウントを返却。`OP_FLAG_PREFILL_FINAL` / `OP_FLAG_TAIL_REDUCE` と排他）<br/>`0x20 = OP_FLAG_PREFILL_FINAL`（`StageOutputStep` = Prefill 最終チャンク＋初回サンプリング＋初回ドラフト提案。未セット時は Decode 検証ウィンドウ） |

### 6.2 `HelloReady` / `ReadyAck`（`op = 4`, Req `0` B / Rsp `114 + 4 * n_taps` バイト LE）

相互認証完了直後に交換され（`Host` または `Head` が空の `0` バイト要求を送信し、Responder が `ReadyAck` を返す。`Stage` と `Tail` からの `HelloReady` 要求は `authorize_request_role` で拒否される）、モデルスライスの SHA-256 ダイジェスト、機能交渉ビットマスク、幾何パラメータ、スロット容量、および以降のチャネル `FrameBounds` を確定させる：

| Offset | Size | Field | Type | 検証規則・意味 |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | `2 B` | `stage_id` | `u16` | ステージ番号（`0, 1, ...`） |
| `2` | `1 B` | `role` | `u8` | `StageRole` (`0..=3`) |
| `3` | `1 B` | `reserved` | `u8` | **MUST** `0` |
| `4..6` | `2 B` | `max_slots` | `u16` | 同時保持可能な KV / GDN 状態スロット数（**MUST** `>= 1`） |
| `6..10` | `4 B` | `first_layer` | `u32` | 担当開始レイヤ番号（含む） |
| `10..14` | `4 B` | `end_layer` | `u32` | 担当終了レイヤ番号（含まない、`first_layer <= end_layer`） |
| `14..46` | `32 B` | `slice_sha256` | `[u8; 32]` | ロード済み GGUF ステージスライスの SHA-256 |
| `46..78` | `32 B` | `manifest_id` | `[u8; 32]` | クラスタマニフェスト SHA-256（不一致時は `ManifestMismatch = 5`） |
| `78..86` | `8 B` | `plan_epoch` | `u64` | 拘束プランエポック番号 |
| `86..94` | `8 B` | `capabilities` | `u64` | 機能交渉ビットマスク：<br/>`bit 0` 予約（未割当）<br/>`bit 1 = CAP_IN_PLACE_HEAD_EMBED`（`dtype = None + FLAG_HAS_TOKEN_IDS`）<br/>`bit 2 = CAP_MULTI_SLOT`（`max_slots > 1`）<br/>`bit 3 = CAP_TOKENIZER`（`LeaderChatPrepare` および UTF-8 デトークナイズ）<br/>`bit 4 = CAP_OUTPUT_HEAD`（`output_norm` + `output.weight` + サンプリング）<br/>`bit 5 = CAP_NATIVE_DRAFT`（内蔵 MTP / ドラフトブロック / 同梱ドラフタ）<br/>`bit 6 = CAP_STAGE_OUTPUT_STEP`（`StageOutputStep`, `op = 23`）<br/>`bit 7 = CAP_VIRTUAL_SLICE`（フル GGUF から `[first_layer, end_layer)` を直接ロード）<br/>`bit 8 = CAP_NO_HIDDEN_OUT`（`PrefillChunk` の `OP_FLAG_NO_HIDDEN_OUT` を受理）<br/>`bit 9 = CAP_EXPERT_FABRIC`（Expert Fabric `op = 24..=27` に対応）<br/>`bit 10 = CAP_EXPERT_SWIGLU_CLAMP`（`ExpertLayerSpec::flags[31:16]` の IEEE-754 binary16 SwiGLU クランプ上限に対応）<br/>`bits 11..63` は予約（未知ビットはオプトイン機能が要求しない限り無視しなければならない **MUST**。なお `Ple`/`Engram`/`VisualDeepstack` 等の `AuxBlock` 種別には専用の能力ビットを割り当てず、`FLAG_HAS_AUX` と `AuxKind` タグで通知する） |
| `94..98` | `4 B` | `hidden_dim` | `u32` | 基底隠れ次元（**MUST** `> 0`） |
| `98..102` | `4 B` | `hc_n` | `u32` | 1 トークンあたりの残差ストリーム倍率（通常の Dense / MoE モデルでは `1`、マルチストリーム／Hyper-Connections アーキテクチャでは `> 1`；**MUST** `>= 1`） |
| `102..106` | `4 B` | `max_chunk` | `u32` | `PrefillChunk` 最大トークン数（**MUST** `>= 1`） |
| `106..110` | `4 B` | `max_window` | `u32` | `ForwardWindow`／投機ドラフト窓の最大トークン数（**MUST** `>= 1`） |
| `110..114` | `4 B` | `n_taps` | `u32` | 所有タップ層数（`0..=64`） |
| `114..114+4*n_taps` | `4 * n_taps B` | `owned_tap_layers` | `u32[n_taps]` | このステージが抽出可能なグローバルレイヤ番号リスト |

### 6.3 `TapDescriptor`（固定 `16` バイト LE）と統一 `TapBlock`

`PrefillChunkReq`, `ForwardWindowReq`, `ActivationRsp`, および `StageOutputStepReq` のすべてで完全に同一のバイナリ表現を使用する（`owner_stage_id: u16` は `ReadyAck::stage_id: u16` と同一型）：

| Offset | Size | Field | Type | 説明 |
| :--- | :--- | :--- | :--- | :--- |
| `0..4` | `4 B` | `layer_id` | `u32` | モデル全体の `0` 始まりグローバルレイヤ番号 |
| `4` | `1 B` | `tap_order` | `u8` | ドラフタ特徴連結における順序スロット番号（`0..=63`, `< MAX_OWNED_TAPS`） |
| `5` | `1 B` | `dtype` | `u8` | `WireDType`（`1 = F32, 2 = Bf16, 3 = F16, 4 = Q8_0`；主隠れ状態の `dtype` と独立） |
| `6..8` | `2 B` | `owner_stage_id` | `u16` | このレイヤを保持するステージ番号（`ReadyAck::stage_id` と一致） |
| `8..12` | `4 B` | `tap_width` | `u32` | タップ特徴行列の列幅（**MUST** `> 0`） |
| `12..16` | `4 B` | `n_rows` | `u32` | トークン行数 `T`（期待バイト数 = `(n_rows == 0) ? 0 : encoded_matrix_bytes(dtype, n_rows, tap_width)`） |

**統一 `TapBlock` ワイヤ符号化（`20 + data_len` バイト）**：
```text
desc: TapDescriptor (16 B) || data_len: u32 (4 B LE) || data: [u8; data_len]
```
デコーダは `data_len == desc.expected_bytes()` を必ず検証しなければならない（**MUST**）。`ACRD v1` 内のすべてのタップ個数フィールド（`n_taps`）は親ヘッダ内・独立リストを問わず **`u32`（`0..=64`）** に統一されている。

### 6.4 表現力保持サイドバンド `AuxBlock`（`FLAG_HAS_AUX` & `AUX_FLAG_OPTIONAL`）

`FLAG_HAS_AUX (0x40)` セット時において、`AuxBlock` 列はすべて **`n_aux: u32`（`<= MAX_AUX_BLOCKS = 32`）** プレフィックスに続けて以下の各ブロック（固定ヘッダ `20` バイト＋`data`、1 フレーム内合計 `data` 長 `<= MAX_AUX_TOTAL_BYTES = 16 MiB`）を連結する：

| `AuxBlock` 内オフセット | Size | Field | Type | 説明 |
| :--- | :--- | :--- | :--- | :--- |
| `0` | `1 B` | `kind` | `u8` (`AuxKind`) | `1 = Ple`, `2 = Engram`, `3 = PositionNd`, `4 = VisualDeepstack`, `5 = DraftTreeParents`, `6 = AUX_KIND_REMOTE_TAP_TAG`（任意；`7..=255` 拡張領域、`0` は不正） |
| `1` | `1 B` | `dtype` | `u8` (`WireDType`) | `0 = None`（生整数テーブル）または `1..=4`（`F32`, `Bf16`, `F16`, `Q8_0`） |
| `2..4` | `2 B` | `aux_flags` | `u16` | `0x0001 = AUX_FLAG_OPTIONAL`（未割当の `bits 1..15` は **MUST** `0`）。<br/>- `0`（**必須／Critical**、既定値）：未知の `kind` を受信した場合は拒否しなければならない（**MUST**、`ProtocolViolation`）。<br/>- `0x0001`（**任意ヒント／Optional**）：未知の `kind`（`7..=255`、および `AUX_KIND_REMOTE_TAP_TAG` 非対応の旧実装では `6`）も不透明中継時はそのまま保持・転送し、対応しない終端ステージでは安全に無視してよい（**MAY**）。 |
| `4..8` | `4 B` | `target_layer` | `u32` | 対象レイヤ番号、またはグローバル／全レイヤ向けを表す `0xFFFF_FFFF` (`u32::MAX`) |
| `8..12` | `4 B` | `dim0` | `u32` | 第 1 次元（例：`n_rows` または座標次元数 `n_dims`） |
| `12..16` | `4 B` | `dim1` | `u32` | 第 2 次元（例：`hidden_dim`, `width`, または `n_tokens`） |
| `16..20` | `4 B` | `data_len` | `u32` | `data` のバイト長（`dtype != None` の場合、`encoded_matrix_bytes(dtype, dim0, dim1)` と完全一致 **MUST**） |
| `20..20+data_len` | `data_len B` | `data` | `[u8; data_len]` | 生整数配列または行量子化済み補助テンソル |

**`AuxKind` 標準運用規約**：
- `Ple (1)`：Per-Layer Embedding サイドバンド（`dtype = 1..=4`, `target_layer = u32::MAX`, `dim0 = n_tokens`, `dim1 = hidden_dim`）。
- `Engram (2)`：外部記憶・N-gram ルックアップ特徴量（`dtype = 1..=4`, `dim0 = n_tokens`, `dim1 = width`）。
- `PositionNd (3)`：3D `M-RoPE` 等の多次元位置座標（`dtype = None`, `dim0 = ndims` 例 `3`, `dim1 = n_tokens`, `data = u32 LE [dim0 * dim1]`, `data_len = 4 * dim0 * dim1`）。
- `VisualDeepstack (4)`：指定 `target_layer` へ直接注入される視覚パッチ特徴量（`dtype = 1..=4`, `dim0 = n_patches`, `dim1 = width`）。
- `DraftTreeParents (5)`：木構造投機デコーディングの親インデックス表（`dtype = None`, `dim0 = 1`, `dim1 = n_tokens`, `data = i16 LE [n_tokens]`, `data_len = 2 * n_tokens`、ルートは `-1`）。
- `AUX_KIND_REMOTE_TAP_TAG (6)`：`TailOutput` モードの途中 `PrefillChunkReq` 上で上流の `TapBlock` ペイロードを運ぶ任意サイドバンド（最終 `StageOutputStep` チャンクだけでなく、全プロンプトチャンクのタップを最終ステージのドラフタへ渡す用途）。常に `AUX_FLAG_OPTIONAL (0x0001)` 付きで符号化し（`dtype = tap.desc.dtype`, `target_layer = tap.desc.layer_id`, `dim0 = tap.desc.n_rows`, `dim1 = tap.desc.tap_width`, `data = tap.data`）、非対応の既存ワーカーでも安全に読み飛ばせる。

### 6.5 `PrefillChunkReq`（`op = 5`）と `ForwardWindowReq`（`op = 6`）

両要求エンベロープは同一の 64 バイト境界整列テンソル構造を共有し、`ForwardWindowReq` のみ `OpHeader` 直後に `rollback_tokens: u32` を持つ：

| `PrefillChunkReq` | `ForwardWindowReq` | Size | Field | Type | 説明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `0..32` | `0..32` | `32 B` | `hdr` | `OpHeader` | `hdr.position = pos`; `hdr.dtype = flags & 0x0F` |
| — | `32..36` | `4 B` | `rollback_tokens` | `u32` | `pos` への書き込み前に巻き戻す未確定ドラフトトークン数（`> 0` は `FLAG_HAS_ROLLBACK` と同値） |
| `32..36` | `36..40` | `4 B` | `n_tokens` | `u32` | 今回の窓トークン数（`1..=max_chunk` または `1..=max_window`） |
| `36..40` | `40..44` | `4 B` | `row_width` | `u32` | 行幅（`row_width % hidden_dim == 0` 必須） |
| `40..44` | `44..48` | `4 B` | `n_taps` | `u32` | 抽出要求タップ数（`0..=64`） |
| *(var)* | *(var)* | `16 * n_taps B` | `requested_taps` | `TapDescriptor[n_taps]` | タップ抽出記述子配列 |
| *(opt)* | *(opt)* | `4 * n_tokens B` | `token_ids` | `u32[n_tokens]` | `FLAG_HAS_TOKEN_IDS` セット時のみ存在。全要素 `!= NO_PENDING_TOKEN` **MUST** |
| *(if `dtype != None`)* | *(if `dtype != None`)* | `4 B + pad` | `hidden_len` + `pad_64` | `u32` + `[0u8; P]` | `hidden_len == encoded_matrix_bytes(dtype, n_tokens, row_width)` に続けて、`hidden_encoded` が `offset % 64 == 0` で始まるよう `0..63` 個の `0x00` をパディング。*(`dtype == None` 時はこのフィールド群を省略する。)* |
| *(if `dtype != None`)* | *(if `dtype != None`)* | `hidden_len B` | `hidden_encoded` | `[u8; hidden_len]` | 64B 境界整列された `[n_tokens, row_width]` 入力隠れ状態（`dtype == None` 時は `0 B`） |
| *(opt)* | *(opt)* | `4 B + var` | `aux` | `u32` + `AuxBlock[]` | `FLAG_HAS_AUX` セット時のみ存在（`n_aux: u32` `1..=32` + `AuxBlock[n_aux]`） |

### 6.6 `ActivationRsp`（`op = 5` & `op = 6` 共通応答）

`OpHeader (32 B)` ＋固定応答スカラー部（`16 B`）＝ `48 B` となるため、直後に決定論的な `16` バイトのゼロパディングを置くことで、`hidden_encoded` は常に **厳密なオフセット `64`** から開始する：

| Offset | Size | Field | Type | 説明 |
| :--- | :--- | :--- | :--- | :--- |
| `0..32` | `32 B` | `hdr` | `OpHeader` | `hdr.position = new_forwarded_pos`, `hdr.dtype = 1..=4`（`PrefillChunk` で `OP_FLAG_NO_HIDDEN_OUT` が立つ場合のみ `0 = None`）、`== flags & 0x0F` |
| `32..36` | `4 B` | `out_rows` | `u32` | 出力トークン行数（下記の `OP_FLAG_NO_HIDDEN_OUT` / `OP_FLAG_TAIL_REDUCE` 規則に厳密に従う **MUST**） |
| `36..40` | `4 B` | `row_width` | `u32` | 行幅（`row_width % hidden_dim == 0`） |
| `40..44` | `4 B` | `hidden_len` | `u32` | `OP_FLAG_NO_HIDDEN_OUT` 時は `0`、それ以外は `== encoded_matrix_bytes(hdr.dtype, out_rows, row_width)` |
| `44..48` | `4 B` | `n_taps` | `u32` | 返却タップブロック数（`0..=64`） |
| `48..64` | `16 B` | `zero_pad_64` | `[u8; 16]` | すべて `0x00` でなければならない（**MUST**、`verify_zero_pad_64`） |
| `64..64+hidden_len` | `hidden_len B` | `hidden_encoded` | `[u8; hidden_len]` | **厳密なオフセット `64` 開始。** `[out_rows, row_width]` 出力活性化行列（`OP_FLAG_NO_HIDDEN_OUT` 時は `0 B`） |
| *(var)* | *(var)* | `taps` | `TapBlock[n_taps]` | `n_taps` 個の連続 `TapBlock`（`16B desc \|\| u32 len \|\| data`） |
| *(opt)* | `4 B + var` | `aux` | `u32` + `AuxBlock[]` | `FLAG_HAS_AUX` セット時のみ存在（`n_aux: u32` `1..=32` + `AuxBlock[n_aux]`） |

**`out_rows`・`OP_FLAG_NO_HIDDEN_OUT`・`OP_FLAG_TAIL_REDUCE` の厳密規則**：
- `OP_FLAG_NO_HIDDEN_OUT (0x10)` と `OP_FLAG_TAIL_REDUCE (0x01)` は **排他** であり、両方を同時に立てた `ActivationRsp` は拒否しなければならない（**MUST**）。
- 要求側で `(req.hdr.op_flags & OP_FLAG_NO_HIDDEN_OUT) != 0` の場合（`TailOutput` モードで最終ステージへ送る途中 `PrefillChunk`）：ステージは `OP_FLAG_NO_HIDDEN_OUT` のみを立て（`OP_FLAG_TAIL_REDUCE = 0`）、**`hdr.dtype = None (0)`**、**`rsp.out_rows == 0`**、**`rsp.hidden_len == 0`** を返さなければならない（**MUST**）。
- どちらのフラグも立っていない場合：ステージは両フラグを `0`、`hdr.dtype = 1..=4` とし、全行 `rsp.out_rows == req.n_tokens` を返さなければならない（**MUST**）。
- 要求側で `(req.hdr.op_flags & OP_FLAG_TAIL_REDUCE) != 0` の場合（ステージ応答から末尾トークン行のみを取得する任意リダクション指定時）：ステージは応答の `rsp.hdr.op_flags` に `OP_FLAG_TAIL_REDUCE` を立て、`hdr.dtype = 1..=4` として必ず **`rsp.out_rows == 1`**（末尾トークン行 `[1, row_width]`）を返さなければならない（**MUST**）。これらの規則に反する `ActivationRsp` は拒否しなければならない（**MUST**）。

> [!IMPORTANT]
> **ハイブリッド回帰状態層（`GDN` / `Mamba` / `Linear Attention`）の実装不変条件**：
> 標準 Attention の KV キャッシュは書き込みカーソルを `pos` へ戻すだけで巻き戻せるが、Gated DeltaNet の状態行列 `S` や SSM の `conv_state` のようにインプレース更新を行うステージは、アクティブな `slot_id` ごとにウィンドウ実行前の状態チェックポイント（またはトークン単位リングバッファ）を保持し、`rollback_tokens > 0` を受信した際に `pos` 時点の正確な数学的状態を復元してから新ウィンドウを計算しなければならない（**MUST**）。万一計算途中で非有限値や回復不能エラーが発生した場合、ワーカーはそのエポックを汚染状態（`WireErrorCode::EpochTainted = 3`）へ遷移させ、`ResetSession` が完了するまでデータ操作を拒否しなければならない（**MUST**）。

---

## 7. セッション制御・チャット準備・`TailOutput`・Expert Fabric・`Agent` エンベロープ

### 7.1 セッション制御・スナップショット／退避・エラー応答（`op = 7..9, 12, 13, 255`）

1. **`FinalizeTurn`（`op = 7`）**：
   - **Request**（`44 + hidden_len` B）：
     `hdr: OpHeader (32B, position = expected_forwarded_pos)` || `flush_pending_token: u32 (4B)` || `row_width: u32 (4B)` || `hidden_len: u32 (4B)` || `pending_hidden_encoded: [u8; hidden_len]`（`FLAG_HAS_TOKEN_IDS` は **MUST** `0`）。
     - *未フラッシュ時（`flush_pending_token == NO_PENDING_TOKEN`）*：`hdr.dtype = None (0)`, `(hdr.op_flags & OP_FLAG_FLUSHED) == 0`, `hidden_len = 0`。ステージの現在 `forwarded_pos` より小さい `hdr.position` が渡された場合（例：`TailOutput` の上流 `0..N-2` や `HeadOutput` の `1..N-1` で、EOS/停止の `StageOutputStep` が `next_window_len = 0` かつ `upstream_rollback_tokens > 0` を返した後のターン終了）、ステージは未確定の投機状態を `hdr.position` まで切り詰めて `final_forwarded_pos == hdr.position` を返さなければならない（**MUST**）。
     - *`Head` 現地フラッシュ時*：`flush_pending_token != NO_PENDING_TOKEN`, `hdr.op_flags |= OP_FLAG_FLUSHED (0x08)`, `hdr.dtype = None (0)`（`FrameHeader::flags == 0`, `hidden_len = 0`, `FLAG_HAS_TOKEN_IDS` を使わず `Head` が GPU 上で `flush_pending_token` を直接埋め込んで順伝播）**または** `hdr.dtype = 1..=4`（`hidden_len == encoded_matrix_bytes(dtype, 1, row_width)`）。
     - *下流 `Stage` / `Tail` フラッシュ時*：`flush_pending_token != NO_PENDING_TOKEN`, `hdr.op_flags |= OP_FLAG_FLUSHED`, `hdr.dtype = 1..=4` とし、上流ステージ応答の `flushed_hidden_encoded` をそのまま連鎖入力する。
   - **Response**（`41 + hidden_len` B）：
     `hdr: OpHeader (32B, position = final_forwarded_pos)` || `flushed: bool (1B)` || `row_width: u32 (4B)` || `hidden_len: u32 (4B)` || `flushed_hidden_encoded: [u8; hidden_len]`。
     *(`flushed == true` 時は `hdr.op_flags` に `OP_FLAG_FLUSHED` を立て、`hdr.dtype = 1..=4`, `hidden_len == encoded_matrix_bytes(dtype, 1, row_width)`；`flushed == false` 時は `hdr.dtype = None`, `hidden_len = 0`。)*

2. **`SaveState`（`op = 8`；ステージ退避 Park 時は `hdr.op_flags` に `OP_FLAG_PARK = 0x02` をセット）**：
   - **Request**（固定 `80` B）：`hdr: OpHeader (32B, position = expected_forwarded_pos)` || `snapshot_id: u64 (8B)` || `prefix_hash: [u8; 32]` || `ram_budget_bytes: u64 (8B)`（`ram_budget_bytes == 0` は指定 `snapshot_id` の破棄として機能し `saved = false` を返す）。
   - **Response**（固定 `81` B）：`hdr: OpHeader (32B, position = forwarded_pos)` || `snapshot_id: u64 (8B)` || `prefix_hash: [u8; 32]` || `saved: bool (1B)` || `used_ram_bytes: u64 (8B)`。

3. **`RestoreState`（`op = 9`；ステージ復帰 Unpark 時は `hdr.op_flags` に `OP_FLAG_PARK = 0x02` をセット）**：
   - **Request**（固定 `72` B）：`hdr: OpHeader (32B)` || `snapshot_id: u64 (8B)` || `expected_prefix_hash: [u8; 32]`。
   - **Response**（固定 `73` B）：`hdr: OpHeader (32B, position = forwarded_pos)` || `snapshot_id: u64 (8B)` || `restored: bool (1B)` || `prefix_hash: [u8; 32]`。

4. **`ResetSession`（`op = 12`）**：
   - **Request**（固定 `33` B）：`hdr: OpHeader (32B; clear_snapshots 時は OP_FLAG_CLEAR_SNAPS; slot_id = 0xFFFF は全スロット初期化、それ以外は指定 slot_id のみ初期化)` || `clear_snapshots: bool (1B)`。`plan_epoch` の更新または `tainted` 汚染隔離の解除を行う場合は `slot_id == 0xFFFF` かつより新しい `plan_epoch` を指定しなければならない（**MUST**）。
   - **Response**（固定 `34` B）：`hdr: OpHeader (32B)` || `cleared_snapshots: bool (1B)` || `quarantine_lifted: bool (1B)`。

5. **`Shutdown`（`op = 13`）**：
   - **Request / Response**（固定 `32` B）：`hdr: OpHeader (32B)`。

6. **`ErrorRsp`（`op = 255`, 応答専用, `30 + msg_len` バイト）**：
   - レイアウト：`code: u16 (0..2)` || `slot_id: u16 (2..4)` || `plan_epoch: u64 (4..12)` || `req_id: u64 (12..20)` || `op_seq: u64 (20..28)` || `msg_len: u16 (28..30, <= 4096)` || `message: UTF-8 [msg_len B]`。
   - **`WireErrorCode` (`u16`)**：
     `1 = ProtocolViolation`, `2 = AuthFailed`, `3 = EpochTainted`, `4 = EpochMismatch`, `5 = ManifestMismatch`, `6 = BoundsExceeded`, `7 = NonFiniteData`, `8 = SnapshotMissing`, `9 = BudgetExhausted`, `10 = InternalError`。

### 7.2 チャット準備エンベロープ（`op = 16`）

1. **`LeaderChatPrepare`（`op = 16`, UTF-8 JSON `<= 2 MiB`）**：
   - **Request**：`{ "messages": [{ "role": "user", "content": "..." }], "enable_thinking": false }`（`enable_thinking` は省略可能、既定値 `null`）。
   - **Response**：`{ "prompt_ids": [1, 2], "generation_suffix_ids": [3], "eos_ids": [2], "vocab_size": 32000 }`（`u32` トークン ID 配列と `u32` `vocab_size`；`prompt_ids` は非空 **MUST**）。

*(注：オペコード `17..=22` は未割当の予約済み領域であり、デコーダは確保前に未知のオペコードとして拒否しなければならない（**MUST**）。)*

### 7.3 `StageOutputStep`（`op = 23`、`TailOutput` および同一プロセス `HeadOutput`）

`StageOutputStep` のサンプリング係数はすべて有限値でなければならず、`temperature >= 0.0`、`top_p in (0.0, 1.0]`、`min_p in [0.0, 1.0]`、`repeat_penalty > 0.0`（`0.0` および `-0.0` は拒否）を厳格に検証しなければならない（**MUST**）。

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

1. **`StageOutputStep`（`op = 23`, `0.6` プロファイル `TailOutput`／同一プロセス `HeadOutput`／単一ステージ 1 発完結ステップ）**：
   `CAP_STAGE_OUTPUT_STEP` を宣言する出力担当ステージで実行する（`TailOutput` 時は最終ステージ `N - 1`、同一プロセス `HeadOutput` 時［`--output-owner head`、Stage 0 が `head_output: true` を宣言し後続 `1..N-1` が `Stage` 動作］は Stage `0`）。全体シーケンス図および C-ABI バインディングの詳細は [ACRD_0_6_0_SPEC.ja.md](rfcs/ACRD_0_6_0_SPEC.ja.md) を参照。
   - **Request**（固定ヘッダ部 `84 B` ＋可変長配列、`FLAG_HAS_TOKEN_IDS` 必須）：
     `hdr: OpHeader (32B, position = pos, dtype = 0..=4, op_flags = 0, OP_FLAG_NO_HIDDEN_OUT, OP_FLAG_PREFILL_FINAL, または OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE)` || `rollback_tokens: u32` || `n_tokens: u32 (1..=max_chunk または 1..=max_window)` || `row_width: u32` || `max_draft_tokens: u32` || `temperature: f32 (>= 0.0)` || `top_p: f32 ((0.0, 1.0])` || `min_p: f32 ([0.0, 1.0])` || `top_k: u32` || `repeat_penalty: f32 (> 0.0)` || `seed: u64` || `top_logprobs: u8 (<= 16)` || `reserved: [u8; 3] (0)` || `n_recent: u32 (<= 4096)` || `recent_tokens: u32[n_recent]` || `token_ids: u32[n_tokens]` || `n_taps: u32 (<= 64)` || `remote_taps: TapBlock[n_taps]` || *(`dtype != None` 時のみ：`hidden_len: u32` || `zero_pad_to_64` || `hidden_encoded: [u8; hidden_len]`、`offset % 64 == 0` 開始。`OP_FLAG_PREFILL_FINAL | OP_FLAG_TAIL_REDUCE` 時は 1 行入力)* || *(`FLAG_HAS_AUX` 時のみ：`n_aux: u32 (1..=32)` || `aux: AuxBlock[n_aux]`)*。（`OP_FLAG_NO_HIDDEN_OUT` は中間チャンク用で `OP_FLAG_PREFILL_FINAL` / `OP_FLAG_TAIL_REDUCE` と排他です。）
   - **Response**（固定ヘッダ部 `48 B` ＋可変長配列、`hdr.dtype = None`、`(flags & !FLAG_HAS_AUX) == 0`）：
     `hdr: OpHeader (32B, position = new_committed_pos, dtype = None)` || `accepted_count: u32` || `emitted_count: u32 (OP_FLAG_NO_HIDDEN_OUT 時は 0、それ以外は == accepted_count + 1, <= max_window)` || `next_window_len: u32 (<= max_window)` || `upstream_rollback_tokens: u32` || `emitted: LeaderDraftTokenOut[emitted_count]` || `next_window_tokens: u32[next_window_len]` || *(`FLAG_HAS_AUX` 時のみ：`n_aux: u32 (1..=32)` || `aux_out: AuxBlock[n_aux]`)*。（`OP_FLAG_NO_HIDDEN_OUT` 時は `accepted_count == 0`, `emitted_count == 0`, `next_window_len == 0`, `upstream_rollback_tokens == 0` が必須です。）
     - *EOS/停止時の巻き戻し契約（`next_window_len == 0` かつ `upstream_rollback_tokens > 0`）*：ワイヤレイアウトの変更は不要です。出力担当ステージはすでに `new_committed_pos` へローカル切り詰め済みのため、ターン終了時に `Host` は全ステージへ `FinalizeTurn(hdr.position = new_committed_pos, flush_pending_token = NO_PENDING_TOKEN)` を送信し、上流ステージ（`TailOutput` では `0..N-2`、`HeadOutput` では `1..N-1`）の未確定投機テールを巻き戻してからライブプレフィックス再利用または退避を行います。`FinalizeTurn` を省略する場合、`Host` はデコード継続なら次の `ForwardWindow` に `upstream_rollback_tokens` を乗せ、新規ターン開始ならライブプレフィックス再利用を拒否して `ResetSession`（または `RestoreState`）を実行しなければなりません。
     - 各 `LeaderDraftTokenOut`：`token_id: u32` || `item_flags: u8`（`bit 0 = is_eos`, `bit 1 = is_stop`, `bits 2..7 = 0`） || `n_logprobs: u8 (<= 16)` || `reserved: u16 (0)` || `piece_len: u32 (<= 4096)` || `piece_bytes: [u8; piece_len]` || `logprobs: LogprobEntry[n_logprobs]`。各 `LogprobEntry` は `token_id: u32 (4B LE) || logprob: f32 (4B LE)` の `8` バイト（`top_logprobs == 0` 時は `0` バイト）。

### 7.3.1 Expert Fabric（`op = 24..=27`）

4 つのロールすべて（`Host`, `Head`, `Stage`, `Tail`）が Expert Fabric ワーカー（`CAP_EXPERT_FABRIC = 1 << 9`）に対して `op = 24..=27` を発行できる。Expert Fabric ペイロードは `OpHeader` を持たず、各オペコードが専用の短いリトルエンディアンヘッダを定義する。デコーダは末尾の余剰バイトをすべて拒否しなければならない（**MUST**）。

1. **`ExpertHello`（`op = 24`, `FrameHeader::flags == 0`）**：
   - **Request**（固定 `8 B`）：
     `client_version: u32 (0..4, MUST 1)` || `reserved: u32 (4..8, MUST 0)`。
   - **Response**（`32 + 4 * n_formats` B、最大 `1,056 B`）：
     `server_version: u32 (0..4, MUST 1)` || `cpu_threads: u32 (4..8)` || `max_ram_bytes: u64 (8..16)` || `capabilities: u64 (16..24, CAP_EXPERT_FABRIC 必須)` || `max_batch_tokens: u32 (24..28, 1..=1024)` || `n_formats: u16 (28..30, <= 256)` || `reserved: u16 (30..32, MUST 0)` || `format_ids: u32[n_formats] (32..32+4*n_formats)`。
     - `format_ids` の各要素は重複してはならない（重複 ID は拒否）。`0x0000_0000..=0x0000_FFFF` は GGML 型 ID に対応する。

2. **`ExpertAssign`（`op = 25`, `FrameHeader::flags == 0`）**：
   - **Request**（固定ヘッダ `36 B` ＋任意 `32 B` `model_hash` ＋ `16 * n_layer_specs B` ＋ `4 * n_assignments B`、最大 `327,748 B`）：
     `plan_epoch: u64 (0..8)` || `n_layers: u32 (8..12, 1..=4096)` || `n_experts: u32 (12..16, 1..=65536)` || `n_embd: u32 (16..20, 1..=65536)` || `ff_dim: u32 (20..24, > 0)` || `flags: u32 (24..28)` || `n_layer_specs: u32 (28..32)` || `n_assignments: u32 (32..36, <= 65536)` || *(`ASSIGN_FLAG_HAS_MODEL_HASH` 時のみ `36..68` に `model_hash: [u8; 32]`)* || `layer_specs: ExpertLayerSpec[n_layer_specs]` || `assignments: ExpertIdPair[n_assignments]`。
     - **フラグ不変条件**：`0x01 = ASSIGN_FLAG_RESET`（アリーナ初期化／置換、`0` は追記）、`0x02 = ASSIGN_FLAG_KEEP_EXISTING`（一致する既ロード重みを保持し応答で `missing_bitmap` を返す）、`0x04 = ASSIGN_FLAG_HAS_MODEL_HASH`（32 バイト `model_hash` を添付）。未知ビット `(flags & !0x07) != 0` は拒否しなければならない（**MUST**）。`ASSIGN_FLAG_KEEP_EXISTING (0x02)` は `ASSIGN_FLAG_RESET (0x01)` を必須とする。`n_layer_specs` は `ASSIGN_FLAG_RESET` 時は `n_layers` と一致し、未セット時（追記モード）は `0` でなければならない（**MUST**）。
     - **`ExpertLayerSpec`（`16 B`）**：`gate_format_id: u32 (0..4)` || `up_format_id: u32 (4..8)` || `down_format_id: u32 (8..12)` || `flags: u32 (12..16)`。
       - `flags & 0x0F`（`EXPERT_ACT_MASK`, bits `[3:0]`）が活性化種別 `act_type` を表す：`0 = SwiGLU`（`silu(gate) * up`）、`1 = GeGLU`（`gelu(gate) * up`）、`2 = ReGLU`（`relu(gate) * up`、Rust 定数名 `EXPERT_ACT_RELU2 = 2`；注：非ゲート型の `relu(x)^2` ではなくゲート付き `ReGLU` を計算する）、`3 = SiLU_NoGate`（`up_len == 0` の `silu(gate)`）。`4..=15` は予約値であり拒否しなければならない（**MUST**）。
       - `flags & 0x0000_FFF0`（bits `[15:4]`, `EXPERT_RESERVED_FLAGS_MASK`）は予約ビットであり、`0` でなければならない（非ゼロは拒否 **MUST**）。
       - `(flags >> 16) as u16`（bits `[31:16]`, `EXPERT_CLAMP_F16_MASK`）は任意の IEEE-754 binary16 正有限 SwiGLU クランプ上限 `L` を表す：`0x0000` はクランプなし（`+INF`）、非ゼロ時は `0x0001..=0x7BFF`（正の有限 binary16）かつ `act_type == 0 (SwiGLU)` でなければならない（非 SwiGLU・負値・Inf・NaN は拒否 **MUST**）。対応ワーカーは `ExpertHelloRsp::capabilities` に `CAP_EXPERT_SWIGLU_CLAMP = 1 << 10` を宣言する。
     - **`ExpertIdPair`（`4 B`）**：`layer_id: u16 (0..2, < n_layers)` || `expert_id: u16 (2..4, < n_experts)`。
   - **Response**（固定ヘッダ `24 B` ＋任意 `KEEP_EXISTING` 末尾部、最大 `8,224 B`）：
     `plan_epoch: u64 (0..8)` || `accepted_count: u32 (8..12)` || `total_assigned: u32 (12..16)` || `allocated_bytes: u64 (16..24)`。
     - 要求で `ASSIGN_FLAG_KEEP_EXISTING` が未セットの場合、末尾部は省略され厳密に `24 B` となる。
     - `ASSIGN_FLAG_KEEP_EXISTING` がセットされている場合、`already_loaded_count: u32 (24..28, <= accepted_count)` || `bitmap_bytes: u32 (28..32, == ceil(accepted_count / 8))` || `missing_bitmap: [u8; bitmap_bytes] (32..32+bitmap_bytes)` が続く。ビット `i`（`(missing_bitmap[i >> 3] >> (i & 7)) & 1`）は `1` が未ロード（`ExpertLoad` 要転送）、`0` が既ロードを示す。末尾バイトの未使用上位ビットは **MUST** `0` とする。

3. **`ExpertLoad`（`op = 26`, `FrameHeader::flags == 0`）**：
   - **Request**（固定ヘッダ `16 B` ＋可変項目、全体 `<= 64 MiB` / `MAX_EXPERT_LOAD_FRAME_BYTES`）：
     `plan_epoch: u64 (0..8)` || `n_items: u32 (8..12, <= 4096)` || `flags: u32 (12..16, bit 0 = EXPERT_LOAD_FLAG_FINAL = 0x01；未知フラグ (flags & !0x01) != 0 は拒否 MUST)`。
     - 続けて `n_items` 個の項目が並ぶ。各項目は `20 B` ヘッダ（`layer_id: u16` || `expert_id: u16` || `gate_len: u32` || `up_len: u32` || `down_len: u32` || `extra_len: u32`）の直後に `gate_bytes[gate_len]`, `up_bytes[up_len]`, `down_bytes[down_len]`, `extra_bytes[extra_len]` を連続配置する（標準 3 行列 MoE では `extra_len == 0`、`SiLU_NoGate` では `up_len == 0`）。
   - **Response**（固定 `24 B`）：
     `plan_epoch: u64 (0..8)` || `loaded_items: u32 (8..12)` || `total_loaded: u32 (12..16)` || `loaded_bytes: u64 (16..24)`。

4. **`ExpertEval`（`op = 27`, `FrameHeader::flags = dtype` は `1..=4`、単一統一の重み付き集約契約）**：
   - **Request**（固定ヘッダ `24 B` ＋ `pairs` ＋ `weights` ＋ `zero_pad_to_64` ＋ `x_rows`）：
     `plan_epoch: u64 (0..8)` || `layer_id: u32 (8..12)` || `n_embd: u32 (12..16, 1..=65536)` || `n_active_tokens: u16 (16..18, 1..=1024)` || `n_pairs: u16 (18..20, 1..=8192)` || `dtype: u8 (20, FrameHeader::flags & 0x0F と一致 MUST)` || `eval_flags: u8 (21, MUST 0)` || `_pad: u16 (22..24, MUST 0)` || `pairs: (active_tok_idx: u16, expert_id: u16)[n_pairs]`（全要素 `active_tok_idx < n_active_tokens`） || `weights: f32[n_pairs]`（すべて有限値） || `zero_pad_to_64`（`x_offset = align_up_64(24 + n_pairs * 8)` までゼロ詰め、`verify_zero_pad_64` で厳密検証） || `x_rows`（厳密長 `encoded_matrix_bytes(dtype, n_active_tokens, n_embd)`）。
   - **Response**（固定ヘッダ `24 B` ＋オフセット `64` までの `40 B` ゼロパディング＋ `out_rows`）：
     `plan_epoch: u64 (0..8)` || `layer_id: u32 (8..12)` || `n_embd: u32 (12..16, 1..=65536)` || `n_out_rows: u16 (16..18, 1..=1024, 要求の n_active_tokens と一致)` || `dtype: u8 (18, FrameHeader::flags & 0x0F と一致 MUST)` || `eval_flags: u8 (19, MUST 0)` || `compute_us: u32 (20..24)` || `zero_pad_64: [u8; 40] (24..64, verify_zero_pad_64 で全 0x00 を必須検証)` || `out_rows`（厳密長 `encoded_matrix_bytes(dtype, n_out_rows, n_embd)`。アクティブトークンごとの重み付き和を返し、ペア 0 件のトークンは厳密なゼロ行とする）。

### 7.4 Accord 管理拡張：Island Agent 管理 RPC（`op = 32`）とバイナリ `SliceChunk`（`op = 33`）

1. **`AgentRpc`（`op = 32`, UTF-8 JSON `<= 1 MiB`）**：
   Go, Python, C++, Swift, Rust 等のあらゆる標準 JSON パーサで統一的に扱えるよう、フラットな内部タグ `"op"`（`snake_case`）形式を採用する：
   - **要求（`AgentControlReq`）**：
     - `{"op": "probe"}`
     - `{"op": "has_slice", "slice_sha256": "<64-hex>", "expected_bytes": 1073741824}`
     - `{"op": "begin_slice_upload", "slice_sha256": "<64-hex>", "expected_bytes": 1073741824}`
     - `{"op": "commit_slice_upload", "slice_sha256": "<64-hex>"}`
     - `{"op": "start_worker", "stage_id": 1, "role": "Tail", "first_layer": 20, "end_layer": 48, "manifest_id_hex": "<64-hex>", "slice_sha256_hex": "<64-hex>", "plan_epoch": 1, "backend": "vulkan", "device": 0, "wire_quant": "q8_0", "ctx_len": 8192, "tap_layers": [35, 45], "resource_box": {"max_chunk": 512, "max_window": 8}}`
       - 必須の `start_worker` フィールド（上例記載の基本項目）：`stage_id`, `role`, `first_layer`, `end_layer`, `manifest_id_hex`, `slice_sha256_hex`, `plan_epoch`, `backend`, `device`（単一 GPU 指定時に必須；`device` が省略可能で既定値 `0` となる `start_expert_worker` とは異なる）, `wire_quant`, `ctx_len`, `tap_layers`。
       - 任意の `start_worker` フィールド（未指定・空時は省略）：`local_model_override`、`devices`（同一ホスト複数 GPU 集約用の `number[]`）、`device_vram_budgets`（`number[]`）、`device_splits`（`number[]`）、`drafter`、`draft_slice_sha256`（`string`、キャッシュ済みドラフト GGUF スライスの任意 64 文字 hex SHA-256）、`adapter_id`、`kv_cache`、`resource_box`（`object`: `vram_budget_bytes`, `vram_reserve_mib`, `ram_budget_bytes`, `ram_keep_mib`, `spill_budget_bytes`, `cpu_cores`, `max_chunk`, `max_window`）、`engine_args`（`string[]`）、`trace_stage`（`boolean`）、`engine`（例：`"accord-engine-llamacpp"` または `"accord-engine-strata"`）、`group`。
     - `{"op": "start_expert_worker", "backend": "cpu", "device": 0, "threads": 8, "max_ram_bytes": 25769803776}`
       - 単独の Expert Fabric ワーカー（`--accord-expert-worker`）を起動し、`AgentControlRsp::WorkerStarted` を返す（`edge_secret` の導出には `stage_id = 0` を使用する）。全フィールドが省略可能（`backend` 既定 `""`、`device` 既定 `0`、未指定・空時に省略される任意項目：`threads`, `max_ram_bytes`, `io_timeout_secs`, `engine`, `engine_args`, `group`）。
     - `{"op": "stop_worker"}`
     - `{"op": "shutdown_agent"}`
     - `{"op": "revoke_link", "group": "lab"}` *（`group` は省略可能）*
     - `{"op": "get_logs", "role": "all", "tail_lines": 100, "since_seq": 1}` *（Agent の 2,000 行 / 512 KiB 有界リングから Pull 型でログ取得；`role` は `"all"|"agent"|"stage"|"expert"`、`tail_lines` はサーバー側上限 `500`、`since_seq` は任意の単調カーソル）*
     - `{"op": "get_telemetry", "include_clocks": true, "include_ring_samples": false}` *（OS・ハードウェア状態のオンデマンド Pull 取得；Agent 側で `--sample-telemetry` を明示指定しない限り常駐ポーリングなし）*
   - **応答（`AgentControlRsp`）**：
     - `{"op": "probe", "island_id": "...", "cache_dir": "...", "has_engine_bin": true, "hardware_json": "{...}", "max_active_stages": 1, "protocol_version": "0.6.0", "accord_version": "0.6.0", "plugins_json": "[...]", "worker_busy": false, "active_group": null}` *（追加メタデータ項目は旧ピアで省略されても安全に既定値へフォールバックする）*
     - `{"op": "slice_status", "cached": true}`
     - `{"op": "upload_ack"}`
     - `{"op": "worker_started", "stage_addr": "192.0.2.30:30552", "responder_id": "edge_minipc.gpu0", "edge_nonce_hex": "<64-hex>"}` *（Agent・Host 双方がローカルで `edge_secret = HMAC-SHA256(island_secret, b"acrd-edge-v1\0" || edge_nonce || u16_le(stage_id))` を導出する。`stage_id` は `u16`（2 バイト・リトルエンディアン）であり、`start_expert_worker` 時は `stage_id = 0`（`0x00, 0x00`）を用いる。エッジ秘密鍵自体は平文で通信路へ流れない。）*
     - `{"op": "worker_stopped"}`
     - `{"op": "agent_shutting_down"}`
     - `{"op": "link_revoked"}`
     - `{"op": "logs", "lines": [{"seq": 1, "ts_ms": 0, "source": "agent", "text": "..."}], "next_seq": 2, "truncated": false}`
     - `{"op": "telemetry", "os": "linux"}` *（`cpu_freq_mhz`, `gpu_freq_mhz`, `gpu_temp_c`, `gpu_power_w`, `gpu_util_pct`, `thermal_state`, `battery_pct`, `battery_temp_c`, `charging`, `mem_avail_bytes`, `mem_total_bytes`, `swap_used_bytes`, `worker_rss_bytes`, `metal_working_set_bytes`, `last_perf_summary`, `ring_samples` の各 OS 固有フィールドはすべて任意であり未対応環境では省略される）*
     - `{"op": "error", "message": "..."}`

2. **`SliceChunk`（`op = 33`, バイナリチャンクペイロード `<= 8 + 4 MiB`）**：
   ```text
   offset: u64 (8 B LE) || data: [u8; chunk_len]   // 1 <= chunk_len <= 4,194,304
   ```
   `begin_slice_upload` 後に `Host` が明示的ファイルバイト位置 `offset` 付きでバイナリチャンクを転送し、`commit_slice_upload` 受信時に Agent は一時ファイル全体のサイズ `expected_bytes` および `SHA-256 == slice_sha256` を完全検証してから `cache_dir` 内へアトミックに確定リネームする。

---

## 8. マルチスロット・インターリーブと相互運用性チェックリスト

### 8.1 マルチスロット状態多重化（`slot_id: u16`）

`ReadyAck` で `max_slots = S`（`S >= 1`）を広告したステージワーカーは、不変のモデル重みを共有しつつ `S` 個の独立したスロット実行コンテキスト（`0 <= slot_id < S`）を保持する：
- 各スロットは固有の `forwarded_pos`、KV キャッシュページ、GDN / SSM 回帰状態ロールバックリング、および `pending_token` を完全に分離して保持する。
- パイプラインオーケストレータは、同一 `AuthenticatedChannel` 上（`frame_seq` 到着順で逐次処理）またはステージごとの並列チャネル上で、`Tail` が Slot `0` を計算している間に `Head` が Slot `1` を計算するパイプライン・インターリーブを実行してよい（**MAY**）。
- `(req_id, op_seq)` の単調増加検査は接続全体で受理済み操作に対して適用される（実行前の事前検証エラーで拒否された要求は連番を消費しない）。
- `ResetSession` において `hdr.slot_id == 0xFFFF`（`u16::MAX`）を指定した場合は全 `S` スロットを一括初期化し（より新しい `plan_epoch` と組み合わせた場合はエポック全体の汚染隔離も解除し）、`slot_id < S` を指定した場合は健全な現エポック内の当該スロットのみを初期化する。

### 8.2 他言語実装者向け 10 項目チェックリスト

1. **バッファ確保前の境界防御**：`payload_len` バイトのメモリを確保する **前に**、必ず 24 バイト `FrameHeader` に対して `FrameBounds::validate_header` を実行すること。
2. **正常 EOF と途中切断の厳密区別**：新規 `FrameHeader` 先頭 `0` バイト目での `0` バイト読み取りのみを Clean EOF とし、ヘッダ途中・ペイロード途中・32B トレーラ途中の EOF はすべて致命的 `UnexpectedEof` とすること。
3. **定数時間タグ検証**：未信頼ペイロードをパースする前に 32 バイト HMAC タグを定数時間で検証し、認証前ハンドシェイクの検証失敗時は `ErrorRsp` を送らず即座に切断すること。
4. **`PeerCredentialPolicy` 拘束**：鍵ごとのロール分離（エッジ別の秘密鍵分離）と併用し、`AuthInit` 時に `expected_responder_id`, `expected_responder_role`, `expected_edge_kind`, `allowed_initiator_roles` を厳格照合して、`Host` 権限を持たないワーカー秘密鍵による `Host` 成りすましを防ぐこと。
5. **方向別シーケンス飽和停止**：`frame_seq` が `u64::MAX` に達した際は決して `0` へ巻き戻さず、Fail-Closed で切断・再ハンドシェイクすること。
6. **64 バイトゼロパディング検証**：整列対象テンソル先頭（`PrefillChunkReq`, `ForwardWindowReq`, `ActivationRsp`, `dtype != None` 時の `StageOutputStepReq`, `ExpertEvalReq`, および `ExpertEvalRsp`）を `0x00` で `offset % 64 == 0` に揃え、デコード時に非ゼロパディングを拒否すること。
7. **不透明リレーの維持**：中継オーケストレータ（`Host`）で `Q8_0` / `BF16` / `F16` テンソルを `F32` へデコードせず、`hidden_encoded`, `TapBlock`, `AuxBlock` をそのままバイト転送すること。
8. **`ggml` 完全互換 `Q8_0` 算術**：`NaN`/`±Inf` および `amax > 8,319,008.0f32` を拒否し、`f32` の `id = 1.0f32 / (amax / 127.0f32)` と 0 から離れる丸め（`round_ties_away`）を使用すること。
9. **ハイブリッド回帰層のロールバック保証**：GDN / SSM 等のインプレース回帰状態をウィンドウ境界で保存し、`rollback_tokens > 0` 受信時に `pos` 時点の正確な状態へ復元すること。
10. **JSON 前方互換規律**：任意の `None`/`null` チューニング項目はシリアライズ時に省略（`skip_serializing_if_none`）し、デシリアライズ時は未知・未指定の任意キーを安全な既定値へフォールバックさせること。
