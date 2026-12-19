# Accord エンジンプラグイン開発ガイド（`ACRD v1` / `0.6` プロファイル）

[English Guide (PLUGIN_DEV_GUIDE.md)](PLUGIN_DEV_GUIDE.md) · [Canonical ACRD 通信仕様書 (ACRD_WIRE_SPEC.ja.md)](ACRD_WIRE_SPEC.ja.md) · [ACRD 0.6 プロファイル RFC](rfcs/ACRD_0_6_0_SPEC.ja.md)

Accord はクラスタ調停を担う MIT コアと、推論を実行する外部エンジンプラグインを別プロセスで分離しています（アプリ内で静的リンクする iOS を除く）。Accord 本体を改造しなくても、C++、Rust、Python など任意の言語と任意のライセンスで推論エンジンのラッパーを書けます。

- C / C++ エンジン向け: `crates/accord-wire-c` が 9 シンボルの静的・動的ライブラリ（`accord_wire.h`、C-ABI v4）を提供しています。認証、フレーミング、境界検査、`Q8_0`/`BF16`/`F16`/`F32` 変換を自前で実装せず、コールバック関数を登録して `acrd_serve_stage_tcp`（または Expert Fabric ワーカー向け `acrd_serve_expert_tcp`）を呼ぶだけで `ACRD v1`（`0.6` プロファイル）サーバーを起動できます（§5 参照）。
- Middle / 非出力 Tail ワーカーから始める: 担当する層範囲 `[first_layer..end_layer)` の推論と状態操作（`PrefillChunk`, `ForwardWindow`, `FinalizeTurn`, `SaveState`, `RestoreState`, `ResetSession`, `Shutdown`）だけを実装すれば、既存の別エンジンと混在して動かせます（`TailOutput` を担当する Tail には `StageOutputStep` も、トークナイザ能力を宣言するステージには `LeaderChatPrepare` も必要です）。
- TailOutput（`ACRD v1` `0.6` プロファイル推奨）: 最終ステージ（Tail）がトークナイザ、出力ヘッド（`lm_head`）、および任意のドラフタを持つ構成です。`StageOutputStep`（`op = 23`）により出力トークンのサンプリングや投機デコードを最終ステージ内で完結できます（トークナイザ能力を宣言する場合は `LeaderChatPrepare`（`op = 16`）も実装します）。

---

## 1. バイナリ命名規約と自動選択の仕組み

### 1.1 命名規約と配置場所
1. 実行ファイル名は必ず `accord-engine-<name>`（Windows は `accord-engine-<name>.exe`）にします。使用できる文字は ASCII の英数字と `_` `.` `-` のみで、ファイル名全体（`accord-engine-` 接頭辞および Windows の `.exe` を含む）で 64 文字以内とします。パス区切りは使えません。
2. ビルドしたバイナリは次のいずれかの信頼済みディレクトリに配置します。
   - `accord` 実行ファイルと同じディレクトリ
   - `<ACCORD_HOME>/plugins/`（既定は Windows が `%LOCALAPPDATA%\Accord\plugins`、Linux と macOS が `$XDG_DATA_HOME/accord/plugins` または `~/.local/share/accord/plugins`）
3. `accord status`、`accord doctor`、および自動選択は上記の信頼済みディレクトリ内の `accord-engine-*` だけを走査します（capability 宣言済みプラグインが無い場合の互換フォールバックを除く）。設定ファイルやリモート RPC から任意の `PATH` 実行ファイルを起動することはできません。

### 1.2 エンジン選択の優先順位
Accord は次の順序でステージのエンジンを決めます。

1. CLI の明示指定（`accord up --engine <name|path>`）
2. クラスタ設定の Island 指定（`[islands.<id>] engine = "accord-engine-<name>"`）
3. マシン設定の指定（`local.toml` の `[local] engine = "accord-engine-<name>"`）
4. 自動選択（`engine = "auto"` または未指定）

自動選択では信頼済みディレクトリ内の全 `accord-engine-*` に `--accord-capabilities` を照会し、空でない `architectures` と要求された `backends` の両方に一致するプラグインを絞り込みます。候補の中に `virtual_slice: true` を宣言しているものがあれば、該当するプラグインだけにさらに絞り込みます。Accord が自動決定するのは **候補がちょうど 1 つだけ残った場合** のみです。同じ優先順位の候補に複数の対応プラグインが残った場合、名前順で勝手に決めず Fail-Closed（`Ambiguous`）でエラー終了し、候補一覧とともに `--engine <name>` や `[local]` / `[islands.<id>]` の `engine = "<name>"` による明示指定を促します。明示指定したエンジンがモデル非対応だった場合は、起動前にエラーを出し、導入済みの対応プラグインを案内します。

---

## 2. CLI 契約（`--accord-capabilities`, `--accord-probe`, `accord-worker`）

### 2.1 能力宣言（`--accord-capabilities`・推奨）
Accord は 2 秒のタイムアウトで `<plugin> --accord-capabilities` を実行し、標準出力から JSON を 1 つ読み取ります。このコマンドは GPU を初期化せず即座に返してください。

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

- `virtual_slice: true` を宣言すると、Accord はホスト Island 上でスライス GGUF を物理コピーせず、元の GGUF パス（`--model <path.gguf>`）と shard 0 の 64 文字小文字 hex SHA-256（`--slice-sha256`）をそのまま渡します。
- `head_output: true`（任意、既定 `false`）を宣言すると、`HeadOutput` に対応していることを Accord へ伝えられます。`HeadOutput` では Stage 0 に `--head-output` を渡し、最終段の隠れ状態を Stage 0 へ戻して同一プロセスで `StageOutputStep`（最終出力とドラフト）を実行します。
- `roles` に `"expert"` を宣言すると、同一バイナリが単独の Expert Fabric ワーカーモード（`--accord-expert-worker`、`acrd_serve_expert_tcp` で `ACRD op = 24..=27` を提供し、`AgentRpc` の `start_expert_worker` から起動）にも対応していることを Accord へ伝えられます。
- `multi_device_backends`（任意、例: `["cuda"]`）にバックエンドを宣言すると、Accord は同一ホスト上の複数 GPU を 1 つのワーカープロセスへ集約し、`--devices`・`--device-vram-budgets`・`--device-splits` を渡せるようになります。
- `drafters` に含まれない自動検出ドラフタは Accord 側で自動的にスキップされます（明示 `--draft-model` 指定時のみエラーになります）。
- `max_verify_rows`（任意）を宣言すると、Accord は投機デコードの `--max-window` をその上限以下へ自動で収めます。

### 2.2 ハードウェアプローブ（`--accord-probe`・任意）
GPU の VRAM 容量や推定メモリ帯域を Accord プランナへ伝える場合は、`<plugin> --accord-probe`（5 秒タイムアウト、標準出力上限 1 MiB）を実装します。`crates/accord-probe/src/types/mod.rs` に準拠した `schema_version: 1` の JSON を返してください。GPU が無い環境では終了コード 0 のまま `devices: []` を返します。

### 2.3 ワーカー起動引数（3 グループ構造）
Accord は次の 3 グループに分けてワーカーを起動します。

```text
<plugin> accord-worker \
  [Group A: ACRD 境界と認証フラグ] \
  [Group B: 外枠 ResourceBox フラグ（未指定は省略）] \
  -- \
  [Group C: エンジン固有の生引数（engine_args）]
```

#### Group A: ACRD 境界と共通設定
```text
--listen tcp://127.0.0.1:<port>   (エイリアス: --bind)
--worker-id <island>.stage_<id>   (--island は未指定時のフォールバック)
--edge-kind <host-to-worker|stage-to-stage-tcp|stage-to-stage-shm> (任意・単体起動用)
--allowed-initiator-id <id>       (任意・単体起動用)
--allowed-initiator-roles <csv>   (任意・単体起動用)
--model <path.gguf>               (エイリアス: --slice)
--stage-id <u16>
--role <head|stage|tail>
--first-layer <u32>
--end-layer <u32>
--manifest-id <64-hex>
--slice-sha256 <64-hex>           (virtual_slice: true 時も shard 0 の 64 文字 hex SHA-256)
--plan-epoch <u64>
--backend <auto|cuda|metal|vulkan|hip|opencl|hexagon|cpu>
--device <usize>
--devices <csv>                   (任意: 同一ホストで集約する 2 基以上のデバイス番号)
--device-vram-budgets <csv>       (任意: --devices と 1:1 対応する各デバイスの VRAM 上限バイト数)
--device-splits <csv>             (任意: 内部レイヤ分割境界、要素数 = devices.len() - 1)
--wire-quant <q8_0|bf16|f16|f32>
--ctx <usize>
--head-output                     (任意: Stage 0 同一プロセス出力時; --role head かつ --first-layer 0 必須)
--kv <format>                     (任意)
--tap-layers <csv>                (任意)
--drafter <none|dflash2|mtp>      (任意)
--draft-model <path>              (任意)
--draft-sha256 <64-hex>           (任意)
--trace-stage / --trace-stage-log <path> (任意)
--io-timeout-secs <u64>
```

エッジ秘密鍵は引数に載せません。Accord は秘密鍵を `0600` の一時ファイルへ書き出し、環境変数 `ACCORD_EDGE_SECRET_FILE` でそのパスを渡します。フォールバック環境変数として `ACCORD_CLUSTER_SECRET` を利用できます（`accord-wire-c` と同一仕様）。

#### Group B: 外枠 `ResourceBox`（すべて任意）
Accord が `[islands.<id>.units]` や共通 CLI オプションから計算して渡すリソース枠です。未指定の項目は引数として渡されないため、プラグイン側で固定値を押し付けず、エンジン本来の `auto` 動作を維持してください。

| フラグ | 意味 | プラグイン側での扱い |
|---|---|---|
| `--vram-reserve-mib <u64>` | OS や他アプリ用に残す VRAM 余白（MiB） | VRAM マージンへ設定する |
| `--vram-budget-bytes <u64>` | ステージが使ってよい最大 VRAM（B） | GPU 総 VRAM から逆算し、`vram_reserve_mib` と比較して厳しい方を適用する |
| `--ram-budget-bytes <u64>` | ステージが使ってよい最大 RAM（B） | `0` は未指定ではなく、RAM キャッシュ無効（純 VRAM）として扱う |
| `--ram-keep-mib <u64>` | OS 用に残す空き RAM 余白（MiB） | 実測の空き RAM から差し引いた上限へ変換する（Windows は `GlobalMemoryStatusEx`、Linux は `/proc/meminfo` の `MemAvailable` を使う） |
| `--spill-budget-bytes <u64>` | ストレージスピル上限（B） | `0` は SSD スピル禁止として扱う |
| `--cpu-cores <spec>` | コア数または範囲指定（例: `8`, `0-17`, `0,2,4,6`） | スレッド数やコア割り当てへ変換する |
| `--max-chunk <u32>` | プリフィル 1 フレームの最大行数 | 未指定時はエンジンの既定チャンク幅を残す |
| `--max-window <u32>` | 投機デコード検証窓の最大行数 | ドラフタ有効時や明示時のみ渡される |

#### Group C: 末尾の生引数（`-- <engine_args...>`）
Accord は設定ファイルや CLI の `engine_args` を解釈せず、配列のまま `--` の後ろへ渡します。エンジン固有の最適化フラグはすべてここから受け取ります。

---

## 3. Wrapper の 3 ステップ解決ルール

Accord 由来の設定とユーザーが生指定した `engine_args` がぶつかっても安全に動作するよう、Wrapper は起動時に次の 3 ステップで引数を解決します。

1. **Step 1（境界フラグの上書き禁止）**
   `--` より後ろに、ACRD の接続・認証・層範囲・複数 GPU 集約に関わるフラグが含まれていたら起動を中止します。`--flag=value` 形式も検査対象です。
   禁止対象: `--listen`, `--bind`, `--worker-id`, `--island`, `--edge-kind`, `--allowed-initiator-id`, `--allowed-initiator-roles`, `--stage-id`, `--role`, `--head-output`, `--first-layer`, `--end-layer`, `--model`, `--slice`, `--manifest-id`, `--slice-sha256`, `--virtual-slice`, `--plan-epoch`, `--wire-quant`, `--tap-layers`, `--draft-sha256`, `--devices`, `--device-vram-budgets`, `--device-splits`。
2. **Step 2（`ResourceBox` を自エンジン設定へ翻訳）**
   Group A と Group B を自エンジンの設定へ反映し、どの項目が Accord から指定されたかを覚えておきます。
3. **Step 3（生引数を後勝ちで適用し、差分ログとサマリを出す）**
   Group C を先頭から順に適用します。同じフラグが複数回あってもエラーにせず、最後の指定を有効にします。
   - 自エンジンが知らないフラグはタイポ防止のためエラー終了します。
   - Step 2 で Accord から渡された値を生引数で変更した場合は、標準エラーへ次の 1 行を出します。
     ```text
     [accord-wrapper:<name>] override: <field> (accord=<old> -> engine_args=<new>)
     ```
     `--ctx` を変更したときは末尾に `; Gateway --ctx may differ` を付けます。
   - 最後に起動サマリを標準エラーへ 1 行出力してフラッシュします。
     ```text
     [accord-wrapper:<name>] box=(...) overrides=N -> effective=(...)
     ```

Accord はワーカーの標準エラーを捕捉しています。起動が失敗したときは末尾 20 行を `accord up` のエラー出力へそのまま表示し、起動が成功したときは `[accord-wrapper:...]` の行を画面へエコーします。

---

## 4. プラグイン実装上の詳細な挙動と注意点

- `--` より後ろを冒頭スキャンしない: `--accord-capabilities`、`--accord-probe`、`--help` の簡易判定ループは必ず `--` で止めます。さもないと `-- --help` が起動を乗っ取ります。
- `--kv` は黙ってフォールバックしない: 自エンジンが対応していない KV 形式が渡されたときは、既定の `fp16` や `int8` に黙って落とさず、対応一覧を添えてエラー終了します。
- RAM 上限と keep 余白の合成順序: 生引数で `--ram-keep-mib` を小さくして上限を緩める操作が効くよう、明示 RAM 上限と keep 余白は別々に保持し、引数解析の最後に 1 回だけ合成します。
- `virtual_slice: true` 時の `--slice-sha256` の扱い: Accord はホスト Island で `virtual_slice: true` を使う場合でも、文字列 `"virtual"` ではなく shard 0 の 64 文字小文字 hex SHA-256 を `--slice-sha256` に渡します。この 64 文字の 16 進文字列を 32 バイトの生データへデコードし（64 バイトの ASCII 文字列のまま渡さないでください）、そのまま `ReadyAck::slice_sha256` へ返してください（手動の単体実行向けに `--virtual-slice` を追加対応するのは任意です）。
- 既定の `<think>` 処理: `LeaderChatPrepare`（`op = 16`）の JSON では `enable_thinking` は任意の真偽値（`boolean`、省略時は未指定）です。`<|im_start|>` テンプレートと `<think>` / `</think>` トークンを持つモデルでは、オフまたは未指定時にプロンプト末尾へ `<think>\n\n</think>\n\n` を付け、オン時に `<think>\n` を開きます（C/C++ 側で三値整数へ変換する場合は `-1`=未指定・`0`=オフ・`1`=オンとし、`<= 0` を無効、`== 1` をオンとして扱います）。これにより既定の応答本文へ `<think>` タグが漏れるのを防ぎます。
- Windows デバッグビルドのスタック上限: Windows の既定メインスレッドスタックは 1 MiB です。引数パーサが大きい場合は、8 MiB 程度のスタックを持つスレッドで CLI 解析を実行するとデバッグビルドでも安全に動きます。

---

## 5. 統一 9 シンボル C-ABI v4 ライブラリ（`accord-wire-c`）

C / C++ / Python `ctypes` / Zig / Swift などの非 Rust プラグインは、単一ヘッダ `crates/accord-wire-c/include/accord_wire.h` をインクルードし、`accord-wire-c` ライブラリ（`crates/accord-wire-c`、`crate-type = ["rlib", "staticlib", "cdylib"]`）をリンクすることで、HMAC 認証・境界検査・64 バイト整列・`Q8_0`/`BF16`/`F16`/`F32` 変換を自前実装せずにワーカーを構築できます。

### 5.1 ABI バージョンと構造体スタンプ（`ACRD_CABI_VERSION = 4`）
- バージョン定数と実行時確認: `ACRD_CABI_VERSION` は `4u` です。リンク済みライブラリのバージョンは `acrd_cabi_version()` で取得できます。
- 9 個のエクスポートシンボル
  1. `acrd_cabi_version`
  2. `acrd_serve_stage_tcp(srv_cfg, stage_cfg, cbs, stop_flag)`
  3. `acrd_serve_expert_tcp(srv_cfg, cbs, stop_flag)`
  4. `acrd_expert_client_connect(cfg, out_hello, err_buf, err_cap)`
  5. `acrd_expert_client_destroy(client)`
  6. `acrd_expert_client_assign(client, req, out_rsp, err_buf, err_cap)`
  7. `acrd_expert_client_load(client, req, out_rsp, err_buf, err_cap)`
  8. `acrd_expert_client_eval_begin(client, req, err_buf, err_cap)`
  9. `acrd_expert_client_eval_finish(client, out_f32, expected_active_tokens, out_compute_us, out_wall_us, err_buf, err_cap)`
- 必須ヘッダ項目: すべての設定・コールバック・要求・応答構造体は先頭に `uint32_t abi_version` と `uint32_t struct_size` を持ちます。構造体をゼロ初期化したあと、必ずインラインヘルパでスタンプしてから呼び出してください。
  ```c
  acrd_server_config_t srv_cfg = {0};
  acrd_server_config_stamp_abi(&srv_cfg);

  acrd_stage_config_t stage_cfg = {0};
  acrd_stage_config_stamp_abi(&stage_cfg);

  acrd_stage_callbacks_t cb = {0};
  acrd_stage_callbacks_stamp_abi(&cb);
  ```
- 終了コードと協調停止: `acrd_serve_stage_tcp` と `acrd_serve_expert_tcp` は任意の `const volatile uint8_t* stop_flag`（`NULL` でブロッキング。`accord-wire-c` 側は `AtomicU8` の `Acquire` ロードで読むため他スレッドからは原子的に更新する）を受け取ります。正常な `Shutdown (op = 13)` または協調停止で `0`、ABI・サイズ不一致や起動失敗・致命的 I/O エラーで `-1`、FFI 境界で Rust パニックを捕捉した場合は `-2` を返します。また `acrd_expert_client_*` は、トランスポート層の切断・タイムアウト・予期せぬ EOF に対して `ACRD_ERR_TRANSPORT (-3)` を返します（`-1` の一般・プロトコルエラーとは区別され、再接続用にクライアントが poison されます）。
- 秘密鍵の統一読み込み: `acrd_server_config_t` / `acrd_expert_client_config_t` では生バイト `(secret, secret_len)`（`32..=128` バイト）を渡すか、`secret = NULL`（`secret_len = 0`）として `secret_file_path`（Unix では `0600` 検証）→ `ACCORD_EDGE_SECRET_FILE` → `ACCORD_CLUSTER_SECRET` から厳密 64 文字 hex を読み込みます。

### 5.2 Stage コールバック一覧（`acrd_stage_callbacks_t`、最大 9 本）
常に必須なのは `on_forward` のみで、残り 8 本は任意または機能ビットに応じたフックです。なお `acrd_serve_stage_tcp` は `on_forward`・`on_stage_output_step`・`on_chat_prepare_json` の `NULL` 検査を起動時ではなくフレーム受信時に遅延して行い（未登録時は `ProtocolViolation` 応答）、`StageRole::Head` で `on_stage_output_step != NULL` を登録すると自動で `ACRD_CAP_STAGE_OUTPUT_STEP | ACRD_CAP_OUTPUT_HEAD` を付与します。

| コールバック | 要否 | 役割とバッファ規約 |
|---|---|---|
| `on_forward` | **必須** | `PrefillChunk` と `ForwardWindow` を実行する。`out_hidden_cap` に `out_hidden_f32` の float 要素数上限（`>= out_rows_init * row_width`。`out_rows_init` は `OP_FLAG_TAIL_REDUCE` 設定時 `1`、それ以外は `n_tokens`）が渡される（`OP_FLAG_NO_HIDDEN_OUT` 時は `out_hidden_f32 = NULL`・`out_hidden_cap = 0`）。 |
| `on_listening` | 任意 | `srv_cfg.on_listening` が `NULL` のときのフォールバックとして、TCP bind 成功直後に確定した `bound_port` を 1 回通知する。 |
| `on_stage_output_step` | `ACRD_CAP_STAGE_OUTPUT_STEP` 宣言時は必須（フレーム受信時に検査） | `TailOutput` / `HeadOutput` / 単一ステージ 1 発完結の `StageOutputStep (op = 23)` を実行する（`StageRole::Head` で登録時は `ACRD_CAP_STAGE_OUTPUT_STEP \| ACRD_CAP_OUTPUT_HEAD` を自動設定）。 |
| `on_finalize_turn` | 任意（`NULL` 時は `flushed = 0`） | `FinalizeTurn (op = 7)` を実行する。`flush_pending_token == NO_PENDING_TOKEN`（フラッシュなし）のときは `out_hidden_f32 = NULL`・`out_hidden_cap = 0` が渡され、保留トークンのフラッシュ時のみ `out_hidden_cap >= row_width`（float 要素数）となる。 |
| `on_reset` | 任意 | `ResetSession (op = 12)` を実行する（`slot_id == ACRD_RESET_ALL_SLOTS` / `0xFFFF` で全スロット初期化）。 |
| `on_save_state` | 任意（`NULL` 時は `saved = 0`） | `SaveState (op = 8)` を実行する。 |
| `on_restore_state` | 任意（`NULL` 時は `restored = 0`） | `RestoreState (op = 9)` を実行する。 |
| `on_chat_prepare_json` | `ACRD_CAP_TOKENIZER` 宣言時は必須（フレーム受信時に検査） | `LeaderChatPrepare (op = 16)` の UTF-8 JSON を処理し、出力バイト長を `out_rsp_len` に書き込む。 |
| `on_collect_taps` | 任意 | `n_owned_taps > 0` のとき `on_forward` 直後に呼ばれ、エンジン所有の `acrd_tap_out_t` 配列を返す。 |

### 5.3 `acrd_output_step_result_t` と `on_collect_taps` の返却ポインタの有効期間
`on_stage_output_step` で返す `acrd_output_step_result_t` 内のエンジン所有ポインタ（`emitted`、各 `emitted[i].piece_utf8`、および `next_window_tokens`）は、**コールバックから戻ったあとも**、同じ `user_ctx` に対する次回コールバック呼び出し（または `acrd_serve_stage_tcp` 終了）まで有効なメモリを指し続けている必要があります。同様に、`on_collect_taps` が返す `*out_taps` 配列と各 `acrd_tap_out_t::data_f32` も同じ `user_ctx` への次回コールバック（または `acrd_serve_stage_tcp` 終了）まで有効に保つ必要があります。コールバック内のスタック局所変数は絶対に指さないでください。`accord-wire-c` はコールバック返却直後にすべてのバイト列をコピーします。

### 5.4 Expert Fabric サーバーコールバック一覧（`acrd_expert_server_callbacks_t`、4 本）
`--accord-capabilities` で `"expert"` を宣言するプラグインは `acrd_expert_server_callbacks_stamp_abi` でスタンプした 4 コールバックを登録して `acrd_serve_expert_tcp(srv_cfg, cbs, stop_flag)` を呼び出します。

| コールバック | 要否 | 役割 |
|---|---|---|
| `on_hello` | **必須** | `acrd_expert_hello_t` を設定する（`capabilities` に `ACRD_CAP_EXPERT_FABRIC` 必須、`ExpertLayerSpec::flags[31:16]` の binary16 SwiGLU クランプ対応時は `ACRD_CAP_EXPERT_SWIGLU_CLAMP` も設定し、対応 GGML `format_ids` と `max_ram_bytes` を返す）。 |
| `on_assign` | **必須** | `layer_specs`（`act_type` および任意の SwiGLU クランプ上限）を検証し、エキスパートスロットを確保／再利用する（`ACRD_ASSIGN_FLAG_KEEP_EXISTING` 時は `out_reused_count` と `out_missing_bitmap` を返す）。 |
| `on_load` | **必須** | 未ロードエキスパートの `gate` / `up` / `down`（および任意 `extra`）量子化重みを受け取って格納する。 |
| `on_eval` | **必須** | `(pairs, weights_f32, x_f32)` の重み付き集約 MoE 和を計算し、ゼロ初期化済み `out_f32`（`[n_active_tokens * n_embd]`）へ書き込む（任意で `out_compute_us` を設定）。 |

---

## 6. `ACRD v1`（`0.6` プロファイル）ワイヤの最小ライフサイクル

バイト単位の仕様とゴールデンベクタは [ACRD_WIRE_SPEC.ja.md](ACRD_WIRE_SPEC.ja.md) および [ACRD_0_6_0_SPEC.ja.md](rfcs/ACRD_0_6_0_SPEC.ja.md) を参照してください。

1. 認証と疎通確認: 24 バイトヘッダ + ペイロード + 32 バイト HMAC-SHA256 で通信します。`AuthInit`（`op = 2`）→ `AuthReply`（`op = 3`）で方向別鍵を導出し、続く `Ping`（`op = 1`）をそのまま返すと準備完了になります。
2. ステージ初期化: 空（0 バイト）の `HelloReady`（`op = 4`）要求を受け取り、`manifest_id`・`slice_sha256`・`capabilities` ビットマスク（`CAP_VIRTUAL_SLICE`, `CAP_NO_HIDDEN_OUT`, `CAP_OUTPUT_HEAD`, `CAP_STAGE_OUTPUT_STEP`, `CAP_TOKENIZER`, `CAP_NATIVE_DRAFT` 等）を載せた `ReadyAck` を返します（Host 側が期待するスライスと照合します）。
3. 推論と状態操作
   - `PrefillChunk`（`op = 5`）: 64B 整列済み活性化を受け取り、担当層を実行します。`OP_FLAG_NO_HIDDEN_OUT` が立っていれば出力行を省き、`out_rows = 0, dtype = None` を返します。
   - `ForwardWindow`（`op = 6`）: `rollback_tokens > 0` なら KV キャッシュと回帰状態（GDN / SSM）を巻き戻してから `n_tokens` 行を実行します。
   - `StageOutputStep`（`op = 23`・`TailOutput` / `HeadOutput` / 単一ステージ時）: 出力担当ステージ内（`TailOutput` 時は最終ステージ、`HeadOutput` 時および単一ステージ時は Stage 0）でサンプリング、EOS 判定、任意の投機ドラフトまで実行してトークン列を返します。
   - `FinalizeTurn`（`op = 7`）、`SaveState`（`op = 8`）、`RestoreState`（`op = 9`）、`ResetSession`（`op = 12`）、`Shutdown`（`op = 13`）。

---

## 7. 検証チェックリスト

プラグインを `<ACCORD_HOME>/plugins/` に配置したら、次の 4 段階で動作を確認します。

1. 能力検出とプローブ
   ```text
   ./accord-engine-example --accord-capabilities
   ./accord-engine-example --accord-probe
   accord status --local
   accord doctor
   ```
   JSON 構文、`protocol: "acrd-0.6"`、`architectures`、および（宣言している場合）`max_verify_rows` が正しく認識されることを確認します（`--accord-probe` は実装している場合のみ確認してください）。
2. ラッパー契約の境界テスト
   - `-- --first-layer 1` のような禁止境界フラグが非 0 で拒否されること
   - `-- --unknown-typo 1` が非 0 で拒否され、`-- --help` が終了コード 0 で抜けないこと
   - 競合する生引数を渡したとき、標準エラーに `[accord-wrapper:<name>] override:` と起動サマリ行が出ること
3. ワイヤ互換の確認
   ```text
   cargo test --offline -p accord-wire
   cargo test --offline -p accord-wire-c
   ```
4. 実モデル E2E 確認
   `accord up ./model.gguf` で起動し、`/v1/chat/completions` から HTTP 200 の応答が返ること、`--engine` 未指定の `auto` 選択と `-- <engine_args...>` 上書きが意図どおり動くことを確認します。
