# Accord コマンド一覧（`accord`）

> `accord` CLI の全コマンドと実行例をまとめたリファレンスです（人間とエージェントの両方向け）。
> 英語版: [COMMANDS.md](COMMANDS.md)

## コマンド早見表

| コマンド | 別名 | 役割 |
| :--- | :--- | :--- |
| `accord setup` | — | `<ACCORD_HOME>/local.toml` と初期 `groups/default.toml`（`-g` 指定時は `groups/<group>.toml`）を作成します（CPU 専用機では後者を省略）。 |
| `accord link` | — | 端末の 1:1 ペアリング（`open` / `into`）、ワーカー待機、一覧（`ls`）、離脱（`out`）、削除（`rm`）を行います。 |
| `accord group` | — | `cluster.toml` 内の名前付きグループを管理します（`ls`, `set`, `use`, `rm`）。 |
| `accord up` | `start` | 使うマシンを選び、層分割・重み準備・ワーカー起動・OpenAI 互換ゲートウェイと Chat UI を開きます。 |
| `accord down` | `stop` | ローカルの `accord up` を止め、リモートワーカーの VRAM と RAM を解放します（`--all` で待機エージェントも停止）。 |
| `accord pause` | — | ゲートウェイを残したままローカル・リモートのワーカーを終了してメモリを解放します。 |
| `accord resume` | — | 一時停止中のゲートウェイにワーカーを再起動して推論を再開します。 |
| `accord status` | — | クラスタの疎通、稼働中 `up` の 1 行要約、グループ一覧、`-u` / `-v` / `-s` / `-t` / `-a` / `-w` の詳細を表示します。 |
| `accord ps` | — | ネットワーク通信なしで稼働中モデル、担当層、自動解放の残り時間、待機エージェントを即座に表示します。 |
| `accord logs` | — | ペアリング済みリモート端末（1 台または `--all`）のエージェント・ワーカーログを行数制限付きで取得または追従します。 |
| `accord plugin` | — | `<ACCORD_HOME>/plugins/` のエンジンプラグインを一覧・追加・削除します。 |
| `accord model` | — | GGUF モデルの登録・削除・既定設定・一覧・検査・分割見積もり・スライスを行います。 |
| `accord cache` | — | `<ACCORD_HOME>/cache/` 内のスライス容量確認と古いキャッシュの掃除を行います。 |
| `accord doctor` | — | `local.toml`、クラスタ設定、プラグイン、OS 設定、キャッシュ安全性を診断します。 |

以下の例示 IP は RFC 5737 `TEST-NET-1`（`192.0.2.0/24`）または `127.0.0.1` を使っています。

### データ保存先（`<ACCORD_HOME>`）

環境変数 `ACCORD_HOME` を指定した場合はその場所、未指定時は以下を使います。
- Windows: `%LOCALAPPDATA%\Accord`
- Linux / macOS: `$XDG_DATA_HOME/accord` または `~/.local/share/accord`

主なファイル・フォルダ
- `local.toml`: そのマシン固有の設定（`[local]`）、登録モデル（`[models.<alias>]`）、既定モデル `default_model`。
- `groups/default.toml` と `cluster.toml`: `accord setup` は `groups/default.toml`（`-g` 指定時は `groups/<group>.toml`）を生成し、`cluster.toml` はホスト側のクラスタ構成・各マシンのメモリ予算・`[groups.<name>]`・既定グループ `[cluster].active_group` を上書きする任意の設定ファイルです（`cluster.toml` がある場合は `groups/default.toml` より優先されます）。`[local]` や `[models.<alias>]`・`default_model` を `cluster.toml` に書くこともでき、優先順位は `[local]` では `local.toml` 優先（ただし `engine_args` は連結、`accept_remote_engine_args` はより厳しい `false` 優先）、`[models.*]` と `default_model` では `cluster.toml` 優先です。
- `plugins/`: 信頼済みの `accord-engine-*` 実行ファイル置き場。
- `cache/`: スライス済み GGUF（`<sha256>.gguf`）、`.sha256` サイドカー、一時転送ファイル。
- `run/`: 稼働中プロセスの `0600` 状態ファイル（`up.json`, `agent.json`）。
- `host_keystore.json`: ホスト側が各 Island ID ごとに持つ `0600` の 1:1 認証鍵ストア。
- `agent_state.json`: ワーカー側が各 Host ID ごとに持つ `0600` の 1:1 認証鍵ストア。

### 安全上の決まり

- コマンド引数への秘密鍵の直書き（`--secret`, `--api-key`, `--token`）は常に拒否されます。
- ゲートウェイの Bearer キーは `--api-key-from file:<path>`、`env:<VAR>`、`stdin`、または環境変数 `ACCORD_API_KEY` のみ受け付けます。
- `accord up -b` をループバック以外へ公開する場合は `--api-key-from` または環境変数 `ACCORD_API_KEY` が必須です。Accord 自体は TLS 終端を持たないため、非ループバック公開時は信頼済み LAN・WireGuard / Tailscale トンネル・または TLS リバースプロキシ経由で利用してください（起動時にも警告を表示します）。
- **ACRD 通信の保護**: ワーカー間およびステージ間の ACRD 通信は HMAC-SHA256 で認証されますが暗号化されない平文です。信頼済み LAN または暗号化トンネル（WireGuard / Tailscale）内で利用してください。
- **脅威モデル（Host 権限）**: ペアリングした Host にはワーカー上で信頼済みプラグインを任意のエンジン引数付きで起動する権限を与えます。自分と同等に信頼できる Host とのみペアリングしてください。複数 Host でワーカーを共有する場合は、ワーカー側 `local.toml` の `[local]` に `accept_remote_engine_args = false` や `allowed_model_dirs = ["/path/to/models"]` を設定して制限できます（既定は `true`・許可）。
- **単一ワーカー枠の排他（`BUSY`）**: 各 Island Agent は同時に 1 つのアクティブな推論ワーカーのみ保持します。別 Host が稼働中に返る `BUSY` エラーは VRAM/RAM 競合やプロセス上書きを防ぐ運用上の排他制御であり、Host 間のセキュリティ隔離境界ではありません。
- `Ctrl+C` 1 回で安全終了（ローカル・リモート両方のワーカーを停止）します。2 回連続で押すと強制終了します。

---

## 1. 初期設定とプラグイン管理

### `accord setup`

`local.toml` と `<ACCORD_HOME>/groups/default.toml`（`-g` 指定時は `groups/<group>.toml`）を作成します（GPU/APU を 0 基しか検出しない CPU 専用環境では後者を省略、`cluster.toml` は任意の上書き設定）。

```sh
accord setup
```

対話入力を省き、既存の設定ファイルを上書きする例です。

```sh
accord setup --non-interactive --force
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `-g, --group <GROUP>` | `default` | 作成・上書きするグループ設定名（`<ACCORD_HOME>/groups/<group>.toml`。GPU/APU が 0 基の環境ではスキップ）。 |
| `--non-interactive` | `false` | 対話入力を省き、検出した既定値をそのまま書き込みます。 |
| `--force` | `false` | 既存の `local.toml` と `groups/<group>.toml` を上書きします。 |

### `accord plugin ls | add | rm`

`<ACCORD_HOME>/plugins/` 配下の `accord-engine-*` バイナリを管理します。

```sh
accord plugin ls --json
accord plugin add ./accord-engine-llamacpp
accord plugin add ./accord-engine-strata
accord plugin add ./my-engine --name accord-engine-custom --force
accord plugin rm accord-engine-custom
```

| サブコマンド | 別名・オプション | 説明 |
| :--- | :--- | :--- |
| `accord plugin ls` | `list`, `--json` | 信頼ディレクトリ、検出済みプラグイン、`--accord-capabilities` を一覧表示します。 |
| `accord plugin add <PATH>` | `-n, --name <NAME>`, `-f, --force` | バイナリを `<ACCORD_HOME>/plugins/` へアトミックにコピーし、対応モデルとバックエンドを検査します。 |
| `accord plugin rm <NAME>` | `remove` | `<ACCORD_HOME>/plugins/` 内のプラグインだけを削除します。 |

---

## 2. 端末ペアリングとワーカー待機（`accord link`）

ペアリングは Host と Island の 1:1 の信頼関係だけを作ります。グループ分けはホスト側の `accord group` で行うため、`link open` / `link into` に `-g` は不要です。

### `accord link`（サブコマンドなし）

すでにペアリング済みなら、リンク済みの全ホスト向けにワーカー待機エージェントを起動します。未接続なら対話メニューを開きます。

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `-o, --open` | `false` | `accord link open` の短縮形。 |
| `-i, --into <TARGET>` | — | `accord link into <TARGET>` の短縮形（`IP` または `IP:PORT` を指定、既定ポート `30551`）。 |
| `-y, --yes` | `false` | `-o` 併用時、ペアコードが一致した接続を自動承認します。 |
| `-b, --bind <ADDR>` | `0.0.0.0:30550` | 待機エージェントの待受アドレス。 |
| `--stage-port <PORT>` | 自動採番 | 推論ステージワーカーに使う固定 TCP ポート（`1..=65535`、USB `adb forward` や SSH 転送向け。`local.toml` の `[local].stage_port` でも設定可能）。 |
| `--expert-port <PORT>` | 自動採番 | Expert Fabric ワーカーに使う固定 TCP ポート（`1..=65535`。`local.toml` の `[local].expert_port` でも設定可能）。 |
| `--cache-dir <DIR>` | `<ACCORD_HOME>/cache` | スライスキャッシュ保存先。 |
| `--engine <PATH>` | 自動検出 | ローカルのエンジンプラグインを既存の実行ファイルパスで上書き指定します（プラグイン名のみの指定は不可）。 |
| `--non-interactive` | `false` | 未ペアリング時にメニューを開かずエラーで終了します。 |

### `accord link open`

ホスト側でペアリング受付を開きます。

- ネットワーク環境を自動判定せず、毎回セキュリティ注意文を表示して Enter キーの確認後に待受を開始します（`-y` 指定時は注意文表示のみで Enter 待ちをスキップします）。
- ペアリングおよび ACRD 通信は認証付きですが暗号化されない平文のため、信頼済み LAN または暗号化トンネル内でのみ実行してください。`--timeout 0` を指定すると受付セッションに期限を設けず、`Ctrl+C` で止めるまで開き続けます。
- 1 回の `link open` 起動につき 8 文字のペアコード（`XXXX-XXXX`、`0/O/1/I/L` を除外した 31 文字英数字。入力時はハイフン・空白・大文字小文字を無視）を 1 つ発行し、そのセッション中は同じコードのまま複数台を受け入れます。各ピアには個別の秘密鍵が発行され、リプレイ nonce は拒否されます。
- すでに登録済みのマシンが再接続した場合（island ID またはアドレスが一致）、その場で再リンクするか確認します。承認すると元の island ID と `#slot` を保ったまま鍵を更新し、`cluster.toml` の `[islands.<id>]` を重複なく置き換えます。

```sh
accord link open
accord link open -y -b 192.0.2.20:30551
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `-y, --yes` | `false` | ペアコード一致時の新規接続を自動承認します（既存 Island の再リンクは拒否するため、再リンク時は `-y` なしで対話確認します）。 |
| `-b, --bind <ADDR>` | `0.0.0.0:30551` | ペアリング待受アドレス。 |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml`（未存在かつ `groups/default.toml` がある場合はそれを使用。`./cluster.toml` は非参照） | クラスタ設定ファイルの明示指定。 |
| `--timeout <SECS>` | `300` | 受付タイムアウト秒数（`0` で無制限）。 |

### `accord link into <TARGET> [PAIRCODE]`

別名: `accord link join`。受付中のホストへ接続して 1:1 ペアリングし、`host_id` ごとに認証鍵を保存してワーカー待機状態へ入ります。同じポートで既存のローカル待機エージェントが動いている場合は、安全に停止してから再起動します。

```sh
accord link into 192.0.2.20:30551 K9W2-7R4M
accord link into 192.0.2.20:30551 K9W2-7R4M --island mini_pc
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--island <ID>` | 自動 | 任意の island ID を指定します。 |
| `-b, --bind <ADDR>` | `0.0.0.0:30550` | ワーカー待機アドレス。 |
| `--stage-port <PORT>` | 自動採番 | 推論ステージワーカーに使う固定 TCP ポート（`1..=65535`、USB `adb forward` 等向け。`local.toml` の `[local].stage_port` でも設定可能）。 |
| `--expert-port <PORT>` | 自動採番 | Expert Fabric ワーカーに使う固定 TCP ポート（`1..=65535`。`local.toml` の `[local].expert_port` でも設定可能）。 |
| `--cache-dir <DIR>` | `<ACCORD_HOME>/cache` | スライスキャッシュ保存先。 |
| `--engine <PATH>` | 自動検出 | ローカルのエンジンプラグインを既存の実行ファイルパスで上書き指定します（プラグイン名のみの指定は不可）。 |
| `--retry-secs <SECS>` | `180` | ホスト受付開始まで再試行する最大秒数。 |

### `accord link out [HOST]`

別名: `accord link leave`。**ワーカー側の自己離脱専用です。**

`agent_state.json` から対象のホスト鍵を削除し、キャッシュディレクトリ内の `.part.*` 一時ファイルだけを掃除します（`.gguf` やシンボリックリンクは触りません）。残るホストがなければローカル待機エージェントも停止します。ホスト側へリモート通知は送らず、`host_keystore.json` も変更しません。ホスト側からワーカーを外すときは `accord link rm` を使ってください。

```sh
accord link out
accord link out host_main
```

注意として、`--all` はリンク済みの全ホスト認証情報を消去し、`agent_state.json` を削除します。

```sh
accord link out --all
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `[HOST]` | 唯一のリンク先ホスト | 離脱する `host_id`（複数ホストに接続中かつ `--all` なしの場合は指定が必要です）。 |
| `--all` | `false` | すべてのホストとの接続情報を消去し、`agent_state.json` を削除します。 |
| `--json` | `false` | JSON 形式で出力します。 |

### `accord link rm <ISLAND|#SLOT>`

別名: `accord link remove`。**ホスト側のローカル登録削除専用です。**

`host_keystore.json` と `cluster.toml` から対象マシンを削除し、`[groups.<name>]` のリストからも取り除きます。リモート通信を行わないため、相手がオフラインでも同じ手順で完了します。ホスト自身（`[cluster].host`）は削除できません。

```sh
accord link rm mini_pc
accord link rm '#1'
```

注意として、`--all` はホストに登録された全リモートマシンと `[groups.*]` 内の参照を削除します。

```sh
accord link rm --all
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `<ISLAND\|#SLOT>` | — | 削除する island ID または `#slot` 番号（`--all` なしの場合は必須）。 |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml`（`groups/default.toml`、次いで `./cluster.toml` へフォールバック） | クラスタ `.toml` の明示指定。 |
| `--all` | `false` | ホストに登録された全リモートマシンを削除します。 |
| `--json` | `false` | JSON 形式で出力します。 |

### `accord link ls`

別名: `accord link list`。ホスト側で登録済みのピア一覧（`#slot`、ID、ホスト名、アドレス、所属グループ）と、ワーカー側でリンク中のホスト一覧（`host_id`、`island_id`、`cache_dir`）を表示します。

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml`（`groups/default.toml`、次いで `./cluster.toml` へフォールバック） | クラスタ `.toml` の明示指定。 |
| `--json` | `false` | JSON 形式で出力します。 |

---

## 3. グループ管理（`accord group`）

`cluster.toml` の `[groups.<name>]` にマシン編成を登録しておくと、ペアリングをやり直さずに単機・2 台・全台の編成を切り替えられます。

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

| サブコマンド | 別名・オプション | 説明 |
| :--- | :--- | :--- |
| `accord group` / `accord group ls` | `list`, `-c`, `--json` | 登録済みグループを一覧表示し、現在の既定グループ（未指定時は `all`）に印を付けます。 |
| `accord group set <NAME> <ISLANDS...>` | `-c`, `--json` | island ID、`#slot`、または `local`（ホスト単機）で `[groups.<NAME>]` を作成・更新します。予約語 `all` は指定できません。 |
| `accord group use <NAME\|all>` | `-c`, `--json` | `[cluster].active_group` を `<NAME>` に設定します。`all` を指定すると既定で全台を使います。 |
| `accord group rm <NAME>` | `remove`, `-c`, `--json` | `[groups.<NAME>]` を削除します。選択中のグループなら `active_group` も解除します。 |

---

## 4. 起動・一時停止・停止

### `accord up [MODEL]`

別名: `accord start`。クラスタのコーディネータとワーカーを起動し、OpenAI 互換 HTTP/SSE ゲートウェイと内蔵 Chat UI を開きます。

使うマシンの優先順位は `--local` > `-i / --only` > `-g / --group` > `[cluster].active_group` > ペアリング済み全台 となり、最後に `--exclude` を除外します。対象外のマシンには接続しません。

`virtual_slice: true` を宣言するプラグインでは元の GGUF から担当層を直接読む仮想スライス（ディスク複製 0 GB）が自動で有効になります。同一ホスト上で同じエンジン・バックエンドを使う隣接 GPU は、プラグインが `multi_device_backends` にそのバックエンドを宣言している場合に 1 ワーカーへ自動統合されるほか、`cluster.toml` の各計算ユニットごとに `engine` と `backend` を個別指定できます。`engine = "auto"` のときに対象モデルへ対応するプラグインが複数見つかった場合は `virtual_slice: true` のプラグインを優先して絞り込み、それでも候補が複数残る場合のみ自動選択せずエラー終了するため、`--engine` または設定ファイル（`[local].engine` や `[islands.<id>].engine`）で明示指定してください。

```sh
accord up
accord up qwen38 --local
accord up qwen38 -i '#1' --ctx 32768 --kv q8 --idle-unload 15m
accord up qwen38 -g duo --strict
accord up qwen38 --exclude backup_box
accord up qwen38 --stage-layers rtx_box.gpu1=0..40 --stage-layers edge_minipc.cpu=40..48
accord up qwen38 -- --custom-engine-flag 1
```

#### モデル指定
| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `[MODEL]` / `-m, --model <MODEL>` | `default_model` | 登録済みエイリアス、または `.gguf` ファイルパス。 |
| `-d, --draft-model <PATH>` | 自動検出 | 併用するドラフトモデル `.gguf`（DFlash2 または外部 MTP）。 |
| `--drafter <MODE>` | `auto` | 投機デコードの方式を指定します（`auto`、`dflash2`、`mtp`、`none`）。 |
| `--no-draft` | `false` | 全ステージで投機デコードを無効化します（`--drafter none` の別名）。 |

#### マシン選択とクラスタ指定
| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--local` | `false` | リモート機へ接続せずホスト単機だけで起動します。 |
| `-i, --only <ISLANDS>` | — | ホストと指定マシンだけで起動します（ID または `#slot`、カンマ区切り・複数指定可）。 |
| `--exclude <ISLANDS>` | — | 指定したリモート機だけ今回の起動から外します（カンマ区切り・複数指定可）。 |
| `-g, --group <NAME>` | `[cluster].active_group` / `all` | `[groups.<NAME>]` の編成を使います。`all` で `active_group` を一時上書きできます。 |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml`（`groups/default.toml`、次いで `./cluster.toml` へフォールバック） | クラスタ設定 `.toml` / `.json` の明示指定。 |
| `--stage-layers <SPEC>` | 自動分割 | `<island>.<compute>=<start>..<end>` で層を手動固定します（複数指定可）。使わないリモート機には接続しません。 |
| `--output-owner <MODE>` | `auto` | 多段実行時の出力ヘッドとドラフタの配置先を指定します（`auto`, `tail`, `head`、`[local.tune]` の `output_owner` でも指定可）。`auto` は `N >= 2` かつ Stage 0 が `head_output: true` を持つローカルホストで最終段がリモートの場合に `head`（同一プロセス `HeadOutput`）を自動選択し、それ以外は `tail`（`TailOutput`）を使います。 |
| `--strict` | `false` | 対象のリモート機が 1 台でもオフラインならエラー停止します（既定では手動固定されていないオフライン機を警告付きでスキップ）。 |

#### エンジンとリソース枠
| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--ctx <TOKENS>` | `4096` | コンテキスト長（`[gateway]` 未指定時、`max_context_tokens = ctx`、`max_prompt_tokens = max(ctx - 256, ctx / 2, 1)`［既定 `4096` 時 `3840`］、`max_output_tokens = min(4096, ctx)` となります。他の `[gateway]` キー: `max_body_bytes`, `max_queue`, `max_queue_bytes`, `sse_write_timeout_ms`）。 |
| `--kv <FORMAT>` | エンジン既定 | KV キャッシュ量子化（`f16`, `q8`, `q4`, `turbo4`；`turbo4` は `f16` の 1/4 として見積もられエンジンへそのまま渡される 4-bit KV 形式）。（`cluster.toml` のステージ間 `wire_quant` は `q8_0`, `bf16`, `f16`, `f32` を指定でき、既定は `q8_0` です。） |
| `--vram-reserve <MIB>` | 設定 / エンジン既定 | ホスト側のデスクトップ用途に残す VRAM 空き容量（MiB）。プランナーと実行時の両方に適用されます。 |
| `--ram-keep <MIB>` | 設定 / エンジン既定 | ホスト側の OS や他アプリ用に残す空き RAM 容量（MiB）。プランナーと実行時の両方に適用されます。 |
| `--ram-budget <BYTES>` | 設定 / エンジン既定 | ローカルステージの RAM 上限（例: `24GiB`、`0` で RAM キャッシュ禁止）。プランナーと実行時の両方に適用されます。 |
| `--cpu-cores <SPEC>` | 設定 / エンジン既定 | CPU コア数またはアフィニティ（例: `8`, `0-17`, `0,2,4,6`）。 |
| `--max-chunk <ROWS>` | エンジン既定 | Prefill チャンク上限。 |
| `--engine <NAME\|PATH>` | `[local].engine` | ローカルホスト用プラグインの上書き指定。 |
| `--backend <BACKEND>` | `[local].backend` | ローカルホスト用バックエンド（例: `auto`, `cuda`, `metal`, `vulkan`, `hip`, `opencl`, `hexagon`, `cpu`）。 |
| `-- <ENGINE_ARGS...>` | — | ローカルホストのエンジンラッパーへ生の引数をそのまま渡します。 |
| `--trace` | `false` | ウィンドウ・ステージ単位のミリ秒計測ログを出します。 |
| `--trace-stage-log <PATH>` | — | エンジン内部のステージログ出力先（`v0.6.0` の `accord-engine-llamacpp` / `accord-engine-strata` では互換用 no-op）。 |

#### ゲートウェイ設定
| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `-b, --bind <ADDR>` | `127.0.0.1:8080` | HTTP 待受アドレス。ループバック以外は `--api-key-from` または環境変数 `ACCORD_API_KEY` が必須。 |
| `--api-key-from <SOURCE>` | — | Bearer 認証キーの読み込み元（`file:<path>`, `env:<VAR>`, `stdin`。未指定時は環境変数 `ACCORD_API_KEY` も参照）。 |
| `--idle-unload <DURATION>` | 無効 | 無通信が続いたら自動で一時停止しワーカーを解放します（例: `10m`, `300s`, `1h30m`。`0` や `off` で無効化）。 |
| `--dry-run` | `false` | 設定・認証・ローカルハードウェア検出だけ検証して終了します。`--vram-reserve`・`--ram-keep`・`--ram-budget`・`[local.tune]` を反映したホストの `budget_breakdown` を含む JSON を出力します。 |

#### ゲートウェイ API
- `GET /`: 内蔵 Chat UI を返します。
- `GET /health`: ゲートウェイの状態と待機キューの件数を返します。
- `GET /v1/models`: 稼働中モデルの一覧を返します。
- `POST /v1/chat/completions`: OpenAI 互換の Chat Completions API です（通常応答と SSE ストリーミングに対応します）。
- `POST /v1/responses`: OpenAI 互換の Responses API です（通常応答と SSE ストリーミングに対応し、`previous_response_id` は未対応のため HTTP `400` を返します）。

OpenAI 互換の主な対応内容
- 配列形式の `messages[].content`、`null` の `content`、`developer` ロール、履歴の `reasoning_content` と `reasoning`、未知の OpenAI フィールド、`stop` シーケンス、`min_p`、`top_k`、`repeat_penalty` を受け付けます。
- `tools` 定義から構造化された `tool_calls`（`/v1/responses` では `function_call`）を返し、`<think>...</think>` の出力を `reasoning_content` へ分離します。
- `stream_options.include_usage` による最終 `usage` チャンク出力、SSE キープアライブコメント（`: keep-alive`）、`Transfer-Encoding: chunked`、CORS の `OPTIONS` プリフライトに対応します。

### `accord pause` / `accord resume`

ゲートウェイを閉じずにワーカーを解放し、必要なときに復帰させます。

```sh
accord pause
accord resume
accord pause --json
```

- 一時停止中に `/v1/chat/completions` や `/v1/responses` を呼ぶと `accord resume` の案内付きで HTTP `503` を返します。
- ローカルのワーカー子プロセスは完全に終了してワーカーが確保した VRAM を解放し、リモート側にも `StopWorker` を送ります。

### `accord down`

別名: `accord stop`。ローカルの `accord up` を正常停止し、ペア済みリモート機へ `StopWorker` を送ってメモリを解放します。キャッシュファイルは削除しないため、スライスの掃除には `accord cache prune` を使ってください。

```sh
accord down
accord down --all
accord down --local --json
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `-g, --group <GROUP>` | 稼働中グループ／使用中ステージ（未稼働時はペア済み対象） | 停止対象グループ。 |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml`（`groups/default.toml`、次いで `./cluster.toml` へフォールバック） | クラスタ `.toml` の明示指定。 |
| `--all`（`--agents`） | `false` | ローカルおよびリモートの `accord link` 待機エージェントも停止します（`ShutdownAgent`）。 |
| `--local` | `false` | リモート機へ接続せずローカルプロセスだけ停止します。 |
| `--timeout-ms <MS>` | `3000` | 各ピアへの RPC タイムアウト。 |
| `--json` | `false` | JSON 形式で出力します。 |

---

## 5. 状態確認と診断

### `accord status`

ローカル環境、ペア済みピアの疎通、登録済みグループ、メモリ単位、バージョン整合、稼働中サービスを確認します。短いフラグは重ね掛けできます（`-uvs`, `-aw`, `-uvsa`）。

- `accord up` が稼働中または一時停止中のときは、`-s` を付けなくても上部に `Active:` の 1 行要約と `accord ps` の案内を表示します。
- `cluster.toml` に `[groups]` があるときは、グループ一覧と現在の `Active group` を表示します。
- リモートの問い合わせで認証に失敗した場合（ワーカー側で `accord link out` した直後など）は、そのピア行に `auth failed (worker may have left — run 'accord link rm <id>' or re-link)` と案内を表示します。

```sh
accord status
accord status -uvs
accord status -t
accord status -t --json
accord status -aw --interval-ms 2000
accord status -a --json
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml`（`groups/default.toml`、次いで `./cluster.toml` へフォールバック） | クラスタ設定の明示指定。 |
| `-g, --group <GROUP>` | — | 対象グループ名の上書き指定。 |
| `--local` | `false` | ローカル環境だけ表示し、リモート疎通を省略します。 |
| `-u, --units` | `false` | 各マシンの VRAM / RAM / キャッシュ予算と現在の空き容量を展開表示します。 |
| `-v, --versions` | `false` | オンラインのペア済みピアへ問い合わせ、ACRD プロトコル・CLI・プラグインの互換性を確認します（非互換は `[INCOMPATIBLE]`、小差は `[WARN]`）。 |
| `-s, --service` | `false` | ローカルの `up` と `link` の詳細な稼働状態、層分割、自動解放残り時間、鍵ストア件数を表示します。 |
| `-t, --telemetry` | `false` | ローカルとリモート各端末のテレメトリ（CPU/GPU クロック、サーマル状態、バッテリー、メモリ、スワップ、ワーカー RSS）を並列でオンデマンド取得します。 |
| `-a, --all` | `false` | `-u`, `-v`, `-s` をすべて有効にします。 |
| `-w, --watch` | `false` | `Ctrl+C` まで定期更新します（`--json` 併用時は 1 行 1 JSON の NDJSON）。 |
| `--interval-ms <MS>` | `2000` | `--watch` の更新間隔（ミリ秒）。 |
| `--timeout-ms <MS>` | `2000` | 各ピアへの接続タイムアウト。 |
| `--json` | `false` | 標準出力に JSON を出します。 |

### `accord ps`

ネットワーク通信なしで、稼働中の `accord up` モデル、各マシンの担当層、VRAM/RAM 使用量、`--idle-unload` 残り時間、ローカル待機エージェントを即座に表示します。

```sh
accord ps
accord ps --json
```

### `accord logs`

認証済み `agent-rpc` 経由で、指定した 1 台（island ID または `#slot`）または全ペアリング済みリモート端末のログを取得・追従します。

```sh
accord logs mini_pc
accord logs '#1' --role stage --tail 200
accord logs --all --role expert --out ./run_logs
accord logs mini_pc --follow
accord logs --all --json --out ./run_logs
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `<ISLAND>` | — | 取得対象の island ID または `#slot`（`--all` 未指定時は必須、`--all` と同時指定不可）。 |
| `--all` | `false` | ペアリング済みの全リモート端末から並列でログを取得します（`#slot`, `island_id` 順に表示）。 |
| `--role <ROLE>` | `all` | 取得対象ロールを絞り込みます（`all`, `agent`, `stage`, `expert`）。 |
| `--tail <N>` | `100` | 端末ごとの最大取得行数（上限 `500`）。 |
| `-f, --follow` | `false` | `Ctrl+C` まで `500 ms` ごとに差分ログを追従します（欠損発生時は警告を表示）。 |
| `-o, --out <DIR>` | — | `<DIR>` を作成し、端末ごとに `<DIR>/<island>.log`（`--json` 併用時は `<DIR>/<island>.json`、`--follow --json` 併用時は NDJSON の `<DIR>/<island>.jsonl`）へ保存します。 |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml`（`groups/default.toml`、次いで `./cluster.toml` へフォールバック） | アドレス解決に使うクラスタ設定の明示指定。 |
| `--timeout-ms <MS>` | `2000` | ピアごとの RPC タイムアウト（ミリ秒）。 |
| `--json` | `false` | 標準出力に JSON を出します（`--follow` 併用時は更新ごとの NDJSON）。 |

### `accord doctor`

`local.toml`、クラスタ設定、プラグイン配置、モデルパス、Windows の省電力設定、キャッシュ保護をまとめて診断します。

```sh
accord doctor
accord doctor --json
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `-c, --config <PATH>` | `<ACCORD_HOME>/cluster.toml`（`groups/default.toml`、次いで `./cluster.toml` へフォールバック） | クラスタ設定の明示指定。 |
| `-g, --group <GROUP>` | — | 対象グループ名の上書き指定。 |
| `--json` | `false` | JSON 形式で出力します。 |

---

## 6. モデルとキャッシュ管理

### `accord model`

GGUF モデルの登録・管理・検査・分割見積もり・スライス作成を行います。

```sh
accord model add qwen38 /models/Qwen3.8-00001-of-00004.gguf --draft /models/DFlash2.gguf --default
accord model ls --json
accord model default qwen38
accord model inspect /models/model.gguf --sha256
accord model plan -m /models/model.gguf
accord model slice -m /models/model.gguf --first-layer 40 --end-layer 48 --role tail -o tail.gguf
```

登録済みエイリアスを `local.toml` から削除する例です（ディスク上の GGUF 本体は残ります）。

```sh
accord model rm qwen38
```

| サブコマンド | 別名・主なオプション | 説明 |
| :--- | :--- | :--- |
| `accord model ls` | `list`, `-c`, `-g`, `--json` | `[models.<alias>]` の一覧、アーキテクチャ、層数、対応プラグインを表示します。 |
| `accord model add <ALIAS> <PATH>` | `-d, --draft`, `--mmproj`, `--default`, `-f, --force`, `--json` | 完全な GGUF か検査した上で `<ACCORD_HOME>/local.toml` へ登録します。 |
| `accord model rm <ALIAS>` | `remove`, `--json` | `local.toml` から登録を外します（ディスク上の GGUF 本体は消しません）。 |
| `accord model default <ALIAS>` | `--json` | `local.toml` の `default_model` を切り替えます。 |
| `accord model inspect <PATH>` | `--sha256`, `--expect-sha256 <HEX>`, `--json` | アーキテクチャ、層数、容量、SHA-256 を確認します。 |
| `accord model plan -m <PATH>` | `-c`, `-g`, `--kv-per-layer`, `--scratch-bytes`, `--json` | オフラインで連続層分割の見積もりを計算します。 |
| `accord model slice -m <PATH>` | `--first-layer`, `--end-layer`, `--role <head\|stage\|tail\|tail-output>`, `-o <OUT>`, `--overwrite` | 指定した連続層範囲を単独の GGUF v3 ファイルへ切り出します（`tail` と `tail-output` は同一の別名）。 |

- 補足: `accord model add` / `rm` / `default` は `local.toml` を更新し、同じエイリアスや `default_model` が `cluster.toml` で上書きされている場合は `stderr` へ警告を出します。

### `accord cache ls | prune`

`<ACCORD_HOME>/cache/` 直下にあるキャッシュ済みスライスと一時ファイルだけを確認・掃除します。シンボリックリンクは追従せず、登録モデルの保存ディレクトリと重なる場合は削除を拒否します。

```sh
accord cache ls
accord cache prune --older-than 24h --dry-run
accord cache prune --older-than 24h
```

注意として、`--all` は `<ACCORD_HOME>/cache/` 配下のキャッシュ済み `.gguf` スライス、`.sha256` サイドカー、一時ファイルをすべて削除します。

```sh
accord cache prune --all --json
```

| サブコマンド | 別名・主なオプション | 説明 |
| :--- | :--- | :--- |
| `accord cache ls` | `list`, `--json` | スライス `.gguf`、`.sha256`、一時ファイルのサイズと経過時間を一覧表示します。 |
| `accord cache prune` | `--older-than <DUR>`（既定 `7d`）, `--all`, `--dry-run`, `--json` | 一時ファイルと指定期間より古い（またはすべての）スライスを削除します。 |

---

## 7. よく使う手順

**単機での最短起動:**
```sh
accord setup --non-interactive
accord plugin add ./accord-engine-llamacpp
accord model add qwen38 /models/Qwen3.8.gguf --default
accord up --local --ctx 32768 --kv q8 --idle-unload 15m
```

**2 台 LAN 構成とグループ運用:**

前提: 両方のマシンに `accord-engine-*` プラグインを導入し（`accord plugin add ...`）、ホスト側で `qwen38` を登録するか（`accord model add qwen38 ...`）、`accord up` に `.gguf` パスを直接指定してください。`accord link open` を起動したまま（またはペアリング後に終了してから）、手順 3〜4 はホスト PC の別ターミナルで実行します。

```sh
# 1. ホスト PC: ペアリング受付を開く（セキュリティ注意文で Enter）
accord link open

# 2. ワーカー PC: ホスト画面に表示された 1 行をそのまま貼る
accord link into 192.0.2.20:30551 K9W2-7R4M

# 3. ホスト PC: 必要ならグループを作成して疎通を確認
accord group set duo '#1'
accord group use duo
accord status -uvs

# 4. 起動（単発の切り替えは --local / -i / --exclude）
accord up qwen38 --ctx 65536 --kv q8
```

補足: CPU のみワーカー（GPU 0 基）はペアリング直後に `sys_ram = { use = false, budget = "0B", by = "none" }` で生成されるため、`accord up` の前に `groups/default.toml` または `cluster.toml` で `use = true`・`budget`・`by = "cpu"`（EP 構成なら `role = "expert"`）を有効化してください。

**稼働状態の確認・一時退避・停止・キャッシュ掃除:**
```sh
accord ps
accord pause
accord resume
accord down
accord cache prune --older-than 7d
```
