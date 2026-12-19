<div align="center">

# Accord

**繋がる世界。**
*PC、タブレット、スマートフォンなど手元の計算資源を束ねて、1 つのモデルを実行する。*
*ハードウェア、OS、推論エンジンに縛られない新しい選択肢。*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Protocol: ACRD 0.6.0](https://img.shields.io/badge/Protocol-ACRD%200.6.0-00b894.svg)](docs/rfcs/ACRD_0_6_0_SPEC.ja.md)
[![Version: v0.6.0](https://img.shields.io/badge/Version-v0.6.0-6c5ce7.svg)](Cargo.toml)

[English](README.md) · **日本語**

[よくある質問](#よくある質問) · [実測結果](#実測結果) · [対応状況](#対応状況) · [仕組みとリポジトリ](#仕組みと公開リポジトリ) · [クイックスタート](#クイックスタート) · [制約と免責](#制約と免責事項) · [ロードマップ](docs/ROADMAP.md) · [セキュリティ](SECURITY.md)

</div>

---

Accord は推論エンジン本体ではなく `llama.cpp` や `Strata` などの既存エンジンを別プロセスのまま接続するコーディネータです（iOS / iPadOS のみプロセス内で静的リンク）。PC・タブレット・スマートフォンを LAN・VPN・USB で束ね、1 つの LLM を実行します。

- 単機前提の `Strata` を複数台へ拡張できます。
- 異なる OS・GPU・推論エンジンを 1 つの推論に混在させられます。
- ホスト PC が使う RAM に上限を設け、超過分だけを別端末の RAM や VRAM に置けるため、OS やブラウザ・IDE など他のアプリ用の空き RAM を残したまま大型モデルを実行できます。

公開中の本体・エンジン 4 リポジトリと付随のベンチマーク集リポジトリはすべて MIT License です（[一覧](#公開リポジトリ)）。依存ライブラリや GPU ランタイムなどは各ライセンスに従います。

> **実験的プロジェクト・利用前の注意**: Accord は限られた手元の環境で検証した実験的なプロジェクトです。コードとドキュメントはすべて AI コーディングエージェント経由で作成しており、人間による精査・監査は行っていません（無保証・AS IS）。
> 利用前に [免責事項](#免責事項) と [SECURITY.md](SECURITY.md) を確認し、信頼できる閉域 LAN または VPN 内でのみ実行してください。

---

## よくある質問

**Q1. Accord は何をするツールですか？**
`llama.cpp` や `Strata` がモデルの重みを移す場所を、自分の PC の RAM や SSD だけでなく、**別のマシンや別プロセスの RAM・VRAM まで広げる仕組み**です。1 台に入りきらない大きなモデルを複数台で分担して動かしたり、メイン PC の空き RAM を残したまま実行したりできます。

**Q2. 別のマシンにメモリを借りるのは、なぜ今まで一般的ではなかったのですか？**
単機向けのエンジンは他のマシンのメモリを直接使えません。また、複数のマシンで 1 つのモデルを動かすツールは、同じエンジン・同じ OS・同じ種類の GPU や、10GbE / Thunderbolt のような高速な接続を前提とするものが多く、家庭にあるバラバラの機材と普通の LAN では扱いにくいのが実情でした。

**Q3. なぜ Accord は普通の LAN やバラバラの機材でも動くのですか？**
各マシンで別々のエンジンをそのまま動かし、担当する層やエキスパートを計算するからです。重みやスライスの読み込みは初回に行い、再起動時はローカルキャッシュを再利用します。定常推論中にやり取りするのはモデルの重みではなく **ステージ境界の活性値や層ごとのエキスパート入出力だけ** です。転送量は decode 1 ステップあたり数 KB〜数十 KB（長い入力の読み込み時はチャンクサイズに応じて増加）のため、1GbE LAN や USB でも、OS・GPU・エンジンが違っていても接続できます。

**Q4. 途中結果をやり取りしたり別エンジンを混ぜたりして、出力の質は落ちませんか？**
差はゼロではありません。ただ、既定の `q8_0` 量子化（`f32` 比で転送量約 1/3.8、約 73% 削減）による誤差は、既定の層分割（PP）で Mean KLD `8.60e-4` でした。これは同じ `llama.cpp` 単機で CUDA と CPU を切り替えたときの差（`2.43e-2`）の約 1/28 です。全 40 層を跨ぐエキスパート分散（EP）では同程度の `2.09e-2`（`batch` 条件差あり）です。混載時の検証結果も含め、詳細は [docs/BENCHMARKS.md](docs/BENCHMARKS.md) に載せています。

**Q5. 1 台の PC で直接動かすのと何が違いますか？**
モデルが 1 台の GPU VRAM に収まるなら、単機エンジンを直接実行する方が通信遅延がなく高速です。Accord は 1 台の VRAM や RAM に収まらない重みを SSD ではなく別端末の RAM・VRAM に置きたい場合や、メイン PC に OS・他アプリ用の空き RAM を残したい場合に使います。

---

## 実測結果

Windows 11 メイン PC（RTX 4070 Ti SUPER 16 GiB / 64 GiB RAM）、Ubuntu 24.04 ミニ PC（Ryzen 7 5825U CPU 8T / 32 GiB RAM）、有線接続のモバイル端末を 1GbE LAN または USB で接続して実測した値です。プロンプトキャッシュは無効で、`pp` = prefill、`tg` = token generation、`MTP` = Multi-Token Prediction です。起動フラグと計測手順の詳細は [docs/BENCHMARKS.md](docs/BENCHMARKS.md) に記載しています。

| 検証項目 | 構成 | 主な実測値 |
| :--- | :--- | :--- |
| 同一 `llama.cpp` での `ggml-rpc` 比較 | `Qwen3.6-35B-A3B`（`Q4_K_M`、25+15 層、1GbE） | 同一条件（ドラフタなし）：PP 22.95（1.51×）/ EP 27.00（1.78×）対 ggml-rpc 15.21 tok/s。Accord PP+MTP は 33.70 tok/s。初回ロード 78.2 s（PP）/ 96.6 s（EP）対 83.6 s、再起動 8.3 s（PP）/ 12.9 s（EP・5.87 GiB キャッシュ検証）対 83.6 s（-c 時 39.0 s）。 |
| `Strata` と `llama.cpp` の異種エンジン合体 | `Qwen4-35B-A3B`（`UD-Q4_K_XL`）、PC `Strata` + ミニ PC `llamacpp`（PP、1GbE） | 49.4 tok/s（pp8192 219 tok/s）、ホスト空き RAM 28.5 GiB 維持（sanity 6/6、T=0 反復ループ 1/12 件）。単機 Strata 対照は 112.5 tok/s、出力崩れ 0/24 件（T=0・T=0.7）、sanity 5/6（詳細は BENCHMARKS.md）。 |
| 通信量子化（`q8_0`）の精度影響 | `Qwen4-35B-A3B`（934 tok）、`q8_0`（`f32` 比 約 1/3.8、約 73% 削減） | PP Mean KLD 8.60e-4（単機 CUDA/CPU 差 2.43e-2 の約 1/28）、EP 2.09e-2（ΔPPL +0.85%、35B のみ計測）。 |
| メイン PC の空き RAM を残した 125B 実行 | `Qwen3.8-Flash-Next` 125B（`UD-IQ4_XS`）、PC `Strata` 30 GiB + ミニ PC `llamacpp` 22 GiB（EP、1GbE） | EMA 適用時 real 43.7 tok/s・pp8192 1,002（プロファイルなし 31.1）、ホスト空き RAM 14.1 GiB 維持。同一 30 GiB 上限の公式 `Strata`（`v0.2.32` / エンジン `0.1.81`）既定（19.4 tok/s、空き 17.5 GiB）の 2.26×（単機 Accord 30 GiB でも 41.5 tok/s・2.14×）で、無制限の公式 `Strata` 既定（43.6 tok/s、空き 0.33 GiB）と同等。短文 TTFT は公式 `Strata` 優位。 |
| 4 OS × 4 アクセラレータの異種統合 | `Qwen3.8-Flash-Next` 125B（`UD-IQ4_XS` + `DFlash2`：Win11 CUDA + Linux CPU + iPad Metal + Android Hexagon NPU） | 4 OS EP は 30.4 tok/s（pp8192 925 tok/s、ホスト空き RAM 19.5 GiB）で、同一ドラフタの 4 OS PP（14.7 tok/s、pp8192 65 tok/s、空き 14.3 GiB）に対しデコード 2.07×・長文 prefill 14.1×。出力崩れ 0 件（sanity 6/6）。 |

1 台の GPU VRAM や余裕のある単機 RAM に収まるなら、分割しない方が高速です。たとえば単機実行では Qwen3.6-35B-A3B Q4_K_M（llama.cpp）が 61.2 tok/s、Qwen4-35B-A3B UD-Q4_K_XL（Strata）が 112.5 tok/s、125B は Accord 単機（accord-engine-strata、起動前空き 57 GiB・実行中最小空き 1.98 GiB）が 51.1 tok/s、公式 `Strata`（`v0.2.32` / エンジン `0.1.81`）直接実行が 43.6 tok/s でした。詳細な条件・プロファイルなし基準・CV%・メモリ内訳・注意点は [docs/BENCHMARKS.md](docs/BENCHMARKS.md) にまとめています。

---

## 対応状況

### 実装・検証済み

- 複数端末での単一推論：PC・タブレット・スマートフォンを束ね、1 台のメモリに収まらないモデルを実行できます。
- 小型・異種計算資源の統合：スマートフォンの NPU（Snapdragon 8s Gen 4 / Hexagon HTP v73）、8 GiB タブレット（iPad Air M3）、GPU 非搭載のミニ PC（Ryzen 7 5825U）をワーカーとして組み込めます（詳細は [docs/BENCHMARKS.md](docs/BENCHMARKS.md)）。
- OS を跨いだ接続：`ACRD` 通信が可能であれば、Windows・Linux・iPadOS・Android を共通手順で接続できます。macOS はビルドに対応していますが、メンテナ環境では未検証です。

### 実装済み・メンテナ環境で未計測

以下の組み合わせは現行の `Accord` と別配布の MIT プラグインで設計・実装上は対応していますが、メンテナの所有機材に検証用実機がないため未計測です。動作や性能の保証はありませんが、[`X8Z-poker/accord-bench`](https://github.com/X8Z-poker/accord-bench) への動作報告は歓迎します。

- 2 台目にも十分な VRAM や高速メモリがある環境で、システム RAM へのオフロードを減らした構成。
- 大容量・中帯域の機材（DGX Spark / Strix Halo / 大容量 Mac など）と、小容量・高帯域の GPU PC（NVIDIA GPU 搭載機など）を組み合わせた役割分担。
- 異なるメーカーや世代の GPU（NVIDIA CUDA と AMD Vulkan / ROCm、コンテナ等で環境を分けた Tesla P40 / V100 などの旧世代 GPU）や、大容量 RAM の Xeon 機を、別マシンまたは同一 PC 上の別ワーカープロセスとして組み合わせた構成。

**非推奨の目安**: Android（RAM 6 GB 以下）、iOS / iPadOS（RAM 4 GB 以下）、Raspberry Pi 4 以下または RAM 4 GB 以下の SBC、旧 Celeron / Atom 搭載の省電力 NAS などは、OS によるメモリ強制終了や帯域不足のため非推奨です。OS・セットアップの基本事項は [docs/AI_SETUP.md](docs/AI_SETUP.md) を参照してください。

### 追加プラグインが必要な拡張

`ACRD` / C-ABI v4 の設計上は接続可能ですが、対応プラグインやアダプタの実装が別途必要です。

- 新規エンジンの接続：Accord 本体はモデル構造を持たないため、新しい推論エンジンを C-ABI v4 に対応させれば本体を改修せずに利用できます。
- 既存クラスタエンジンの統合：境界の途中結果を受け渡すアダプタを実装すれば、InfiniBand・NVLink・RDMA 等を使う既存エンジン（`vLLM` / `SGLang` 等）も、内部の通信最適化を保ったまま 1 つのステージやワーカーとして扱えます。現時点の別配布プラグインは `llama.cpp` 系と `Strata` です。

---

## 仕組みと公開リポジトリ

```text
  Client / Harness / Built-in Chat UI (/v1/chat/completions, /v1/responses)
                                      │
                                      ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │                Accord Core · Host Coordinator (MIT, v0.6.0)          │
  │     CLI (setup / link / up / down / pause / status / plugin ...)     │
  │     Gateway · ACRD 0.6.0 (HMAC-SHA256) · C-ABI v4 (accord-wire-c)    │
  └───────────────▲──────────────────────────────────────▲───────────────┘
                  │ intermediate tensors                 │ intermediate tensors
                  ▼ (ACRD 0.6.0, relayed via Core)       ▼ (ACRD 0.6.0)
  ┌────────────────────────────────┐    ┌────────────────────────────────┐
  │ Host plugin (front layers)     │    │ Worker plugin (rear layers)    │
  │ e.g. accord-engine-strata      │    │ e.g. accord-engine-llamacpp    │
  │      / -llamacpp (CUDA, etc.)  │    │      (CPU / Metal / Vulkan)    │
  └────────────────────────────────┘    └────────────────────────────────┘
```

**分割モード（既定の層分割 PP と条件付きのエキスパート分散 EP）**
既定の `accord up` はモデルを前後の層に分ける層分割（PP）で動作します。1 ステップ（投機時は 1 ウィンドウ）につき、各ステージ境界で 1 往復のみ通信します（2 段構成なら 1 往復）。回線遅延に強く、Dense / MoE の両方で使える標準モードです。
これとは別に、使用頻度の低い MoE エキスパートだけを別端末へ置くエキスパート分散モード（EP：`role = "expert"`）があります。EP は MoE モデル、サブミリ秒（`< 0.4 ms` 目安）の低遅延有線リンク、ホストとリモートの合計で SSD スピルを起こさないメモリ予算、ルーティング頻度プロファイルの調整の 4 条件をすべて満たす環境向けです。詳細は [docs/TUNING_PLAYBOOK.md](docs/TUNING_PLAYBOOK.md) に記載しています。

- 初回読込と定常推論の分離：PP は初回に不足スライスのみ読み込み、推論中はステージ境界の活性値のみ送受信します（再起動時はワーカー側キャッシュを再利用）。EP も担当エキスパートを初回のみ配置し、デコード中は層ごとのエキスパート入出力のみ送受信します（再起動時は `KEEP_EXISTING` とローカルキャッシュで保持）。
- メモリ上限の指定：`--vram-reserve`、`--ram-keep`、または `cluster.toml` の `free:<N>%` で使用する VRAM・RAM の上限を明示できます。たとえば `free:65%` は現在の空き RAM の 65% のみを使い、残りを OS や他のアプリ用に確保します。
- 認証付き通信：8 文字のペアコードで 1:1 の鍵を交換し、全フレームを `HMAC-SHA256` と単調連番（`frame_seq`）で検証します。コマンド引数（`argv`）への長期秘密鍵・API キーの直書きは拒否します。
- OpenAI 互換 API と内蔵 Chat UI：`POST /v1/chat/completions`、`POST /v1/responses`、ブラウザ Chat UI を `127.0.0.1:8080` で提供します。
- 外部ランタイム不要：Python、Docker、Node.js、Ray、MPI、NCCL、RDMA、`sudo`、クラウド中継を必要としません。

### 公開リポジトリ

本体・エンジン 4 リポジトリと付随のベンチマーク集リポジトリはすべて MIT License です。依存ライブラリや GPU ランタイムなどは各ライセンスに従います。

| リポジトリ | 役割 | ライセンス |
| :--- | :--- | :--- |
| [`X8Z-poker/Accord`](https://github.com/X8Z-poker/Accord) | CLI、`ACRD` プロトコル、C-ABI v4（`accord-wire-c`）、OpenAI 互換ゲートウェイ、Chat UI、モバイルワーカーアプリ | MIT |
| [`X8Z-poker/accord-engine-llamacpp`](https://github.com/X8Z-poker/accord-engine-llamacpp) | 上流 `ggml-org/llama.cpp` フォーク（`ggml/` 0 差分）。1 バイナリで PP と `--accord-expert-worker`（EP ホスト / ワーカー）の両方に対応 | MIT |
| [`X8Z-poker/accord-engine-strata`](https://github.com/X8Z-poker/accord-engine-strata) | 上流 `Niko1221/Strata` フォーク（上流カーネル無改造）。CUDA / HIP 向けの PP および EP ホストに対応 | MIT |
| [`X8Z-poker/accord-engine-experimental-mobile`](https://github.com/X8Z-poker/accord-engine-experimental-mobile) | モバイル向け `llama.cpp` フォーク。Qualcomm Hexagon DSP 向けの限定修正とモバイル UMA 調整（ベストエフォート） | MIT |
| [`X8Z-poker/accord-bench`](https://github.com/X8Z-poker/accord-bench) | 付随のコミュニティハードウェア・ベンチマーク報告リポジトリ（`entry.json` や参照用 `cluster.toml` 構成を収録。Mac・Strix Halo・DGX Spark・NVIDIA+AMD・マルチ GPU・Xeon 等の未計測環境からの報告も歓迎） | MIT |

- 自作プラグイン：[`accord-wire-c`](crates/accord-wire-c/include/accord_wire.h)（C-ABI v4・9 シンボル）を実装すれば、C / C++ / Rust / Python / Swift / Go 等から任意のエンジンを接続できます（[docs/PLUGIN_DEV_GUIDE.ja.md](docs/PLUGIN_DEV_GUIDE.ja.md)）。
- 複数プラグイン時の動作：`engine = "auto"` は `virtual_slice: true` のプラグインを優先して絞り込み、それでも候補が複数残る場合のみエラーで停止します。その場合は `--engine` または設定ファイルで明示してください。
- ビルド・配布対象
  - 自動リリース配布（GitHub Releases）：Windows（`x86_64`）、Linux（`x86_64`）
  - 手動ワークフロー／ソースビルド対応：Android（`arm64`）、iOS / iPadOS（未署名ビルド）、Windows（`arm64`）、Linux（`aarch64`）、macOS（`arm64` / `x86_64`）

---

## クイックスタート

各リポジトリの GitHub Releases から `accord` とエンジンプラグイン（汎用なら `accord-engine-llamacpp`）を取得し、任意のフォルダへ展開します。プラグインは `accord` と同じフォルダに並べるか、下の `accord plugin add` でデータフォルダ内の `plugins/` へ登録します。

PATH 未登録の場合は Linux / macOS で `./accord`、Windows PowerShell で `.\accord.exe` に読み替えてください。Windows ではプラグイン実行ファイルにも `.exe` が付きます（例：`.\accord-engine-llamacpp.exe`）。下のコマンド例の IP は RFC 5737 の `192.0.2.0/24` を使用しています。

```bash
# 1. 各端末でプラグイン登録と初期設定（同じフォルダに置いた場合は plugin add 省略可）
accord plugin add ./accord-engine-llamacpp
accord setup

# 2. ペアリング（ホスト側で 8 文字のコードを発行し、ワーカー側から接続）
accord link open                              # ホスト側 (192.0.2.20)
accord link into 192.0.2.20:30551 K9W2-7R4M   # ワーカー側 (192.0.2.30)

# 3. ホスト側でモデルを指定して起動（http://127.0.0.1:8080 で Chat UI と OpenAI 互換 API）
accord up /path/to/model.gguf
```

ペアリング時はホスト側で Enter と `[y/N]` 承認を行い、ワーカー側の `link into` は待機状態のまま残します。ペアコード引数は省略すると対話入力できます。ホストの `accord up` は `link open` 終了後か別ターミナルで実行してください。

上記の手順で安全な初期設定（層分割 PP）として起動します。`accord link open`（`0.0.0.0:30551`）と待機エージェント `accord link`（`0.0.0.0:30550`）は既定で全インターフェースに待ち受けるため、必ず信頼済み LAN または VPN 内で実行してください。待ち受けアドレスは `-b <ip>:<port>` で限定できます。

- データ保存先（`<ACCORD_HOME>`）：既定では設定ファイル（`accord setup` が生成する `local.toml`・`groups/default.toml`、および任意の上書き設定 `cluster.toml`）、ペアリング鍵、登録済み `plugins/`、スライス等の `cache/` をすべて 1 つのフォルダに保存します。既定の場所は Windows が `%LOCALAPPDATA%\Accord`、Linux / macOS が `$XDG_DATA_HOME/accord` または `~/.local/share/accord` です。保存先は環境変数 `ACCORD_HOME` で変更でき、キャッシュは `cache_dir` で外部指定もできます。システム領域やレジストリは変更しません。
- CPU 専用ワーカー（GPU 0 基）：ペアリング直後は `sys_ram = { use = false, budget = "0B", by = "none" }` で生成されるため、起動前に `groups/default.toml` または `cluster.toml` で `use = true`・`budget`・`by = "cpu"`（EP 構成なら `role = "expert"`）を有効化してください。
- チューニング（自動最適化なし）：`accord up` の既定の割り当ては安全に起動するための初期値であり、最適解を自動探索する機能はありません。速度や空き RAM を引き出すには、コーディングエージェントに [docs/AI_SETUP.md](docs/AI_SETUP.md) と [docs/TUNING_PLAYBOOK.md](docs/TUNING_PLAYBOOK.md) を読ませて `--json` / `--trace` の実測値から調整させるか、[docs/TUNING_PLAYBOOK.md](docs/TUNING_PLAYBOOK.md) と [docs/COMMANDS.ja.md](docs/COMMANDS.ja.md) を参照して手動で調整してください。

---

## 制約と免責事項

### 向かない場面

- モデルが 1 台の GPU VRAM に収まる場合：通信遅延がないため単機エンジンを直接実行する方が高速です。1 台の RAM に収まる場合も通常は単機が高速です。
- 設定調整なしで最高速度を求める場合：自動最適化機能はありません。AI エージェントまたは手動での調整を前提としています。
- 多人数からの同時リクエストを高並列で処理する場合：`v0.6.0` は同時に 1 件のアクティブ要求のみ処理します（待機キュー上限 8、連続バッチ未対応）。総スループット重視の用途には `vLLM` や `SGLang` が適しています。
- 無停止の自動フェイルオーバー（HA）を求める場合：推論途中にノードが切断されても自動切り替えは行わず、要求エラーとなります。
- VPN なしの信頼できないネットワーク越しの利用：`ACRD` はフレーム認証（`HMAC-SHA256`）を行いますが、低遅延のためペイロード自体は暗号化しません。必ず信頼済み LAN または WireGuard / Tailscale などの暗号化トンネル経由で利用してください。

`v0.6.0` の既知の制約・回避策および `v0.6.1` / `v0.7+` の計画は [docs/ROADMAP.md](docs/ROADMAP.md) を参照してください。

### 免責事項

- AI エージェントによる実装と未監査：設計方針・要件定義・実機での動作確認はメンテナが行っていますが、本リポジトリ内のコードとドキュメントはすべて AI コーディングエージェント経由で作成しています。メンテナ自身はコードを手動で読み書きしておらず、コード品質・メモリ安全性・並行処理・暗号処理・ネットワークセキュリティについて人間による精査・監査はしていません。この記載の対象は `Accord` 本体のみであり、先行事例や上流の OSS・推論エンジンは下のクレジットに記載しています。
- 検証範囲の限界：動作確認はメンテナの所有機材（数台の限られた環境）に限られます。他の環境で同様に動作する保証はありません。
- 無保証および保守非保証：本ソフトウェアは MIT License に基づき現状有姿・無保証（AS IS）で公開しています。利用によって生じた不具合や損害についてメンテナは責任を負わず、不具合修正や継続的なメンテナンス・サポートも保証しません。
- 脅威モデルの前提：ペアリングした Host にはワーカー上で信頼済みプラグインを任意のエンジン引数付きで起動する権限を与えます。同等に信頼できる端末同士でのみペアリングしてください。共有ワーカーではワーカー側 `local.toml` の `accept_remote_engine_args = false` や `allowed_model_dirs` で制限できます。別 Host への `BUSY` 応答は単一ワーカー枠の資源競合を防ぐ運用上の排他であり、Host 間のセキュリティ隔離ではありません。詳細は [SECURITY.md](SECURITY.md) を参照してください。

---

## 詳細リファレンス

<details>
<summary><strong>クラスタ設定例（<code>examples/cluster.toml</code>）</strong></summary>

各マシンを `islands.<name>`、配下の GPU / RAM / キャッシュ領域を `units` として定義します（例示 IP は RFC 5737 `192.0.2.0/24`）。既定は層分割（PP）として扱われ、エキスパート分散（EP）ワーカーにする場合は対象の `islands.<name>` に `role = "expert"` を追加します。

```toml
# Example Accord heterogeneous cluster configuration (.toml)
# Uses RFC 5737 TEST-NET-1 (192.0.2.0/24) example addresses.
# Replace these addresses and model paths with your own trusted LAN or VPN values.
# Example paths below use POSIX style; adjust for Windows paths on Windows hosts.

[cluster]
host          = "rtx_box"
leader        = "rtx_box.gpu1"
wire_quant    = "q8_0"          # "q8_0" | "bf16" | "f16" | "f32"
default_model = "qwen38"

[local]
engine  = "auto"                # "auto" | "accord-engine-llamacpp" | "accord-engine-strata" | "accord-engine-experimental-mobile"
backend = "auto"                # "auto" | "cuda" | "metal" | "vulkan" | "hip" | "opencl" | "hexagon" | "cpu"

[models.qwen38]
path  = "/models/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00004.gguf"
draft = "/models/Qwen3.8-Flash-Next-DFlash2.gguf"

[islands.rtx_box]
address = "192.0.2.20:30550"
engine  = "accord-engine-strata"
[islands.rtx_box.units]
gpu1_vram = { use = true,  budget = "-1728MiB" }                        # Leave desktop VRAM headroom
sys_ram   = { use = true,  budget = "free:65%", by = "gpu1" }           # Keep free RAM for OS and other apps (set "0" for VRAM-only)
nvme_c    = { use = true,  cache_dir = "/path/to/accord/cache", max = "80GiB", by = "gpu1" }  # Optional override; defaults to <ACCORD_HOME>/cache

[islands.edge_minipc]
address = "192.0.2.30:30550"
tier    = 2
engine  = "accord-engine-llamacpp"                                      # Standard MIT zero-diff ggml plugin (Stage PP or Expert Fabric)
backend = "cpu"
[islands.edge_minipc.units]
sys_ram = { use = true, budget = "free:50%", by = "cpu" }  # Single physical memory pool (no double-counting)
```

- ゲートウェイの既定待受は `127.0.0.1:8080` です。非ループバック公開時は `--api-key-from file:./key.txt`、`--api-key-from env:ACCORD_API_KEY`、`--api-key-from stdin`、または `ACCORD_API_KEY` が必須です。
- Accord が OS の設定やファイアウォールを自動で書き換えることはありません。
- `leader`・`tier`・`unit`（`<compute>_vram` / `by`）・`free:<N>%` 上限・キャッシュ単位キー（`cache_dir` / `max`）などの定義は [docs/GLOSSARY.md](docs/GLOSSARY.md) を参照してください。

</details>

<details>
<summary><strong>ソースビルド・ワークスペース構成・ドキュメント索引</strong></summary>

ソースからビルドして `./dist/` へ揃える場合は `.\bootstrap.bat`（Windows）または `./scripts/bootstrap.sh`（Linux / macOS）を実行します。PR 規約やチェック手順は [CONTRIBUTING.md](CONTRIBUTING.md)、変更履歴は [CHANGELOG.md](CHANGELOG.md)、脅威モデル・脆弱性報告は [SECURITY.md](SECURITY.md) を参照してください。

```text
Accord/
├── SECURITY.md            # 脅威モデル・ゲートウェイ認証範囲・脆弱性報告
├── CHANGELOG.md           # 変更履歴
├── CONTRIBUTING.md        # PR 規約・検証チェック手順
├── crates/
│   ├── accord-config/     # [cluster]/[local]/[models]/[islands] TOML/JSON パーサ・検証
│   ├── accord-gguf/       # 省 RAM GGUF 検査・元ファイル保護・仮想/連続スライサ
│   ├── accord-probe/      # OS ハードウェア検出・--accord-probe 統合・プラグイン探索
│   ├── accord-planner/    # 物理 RAM ピーク追跡付き多階層プランナ
│   ├── accord-wire/       # ACRD 0.6.0 フレーミング・方向別 HMAC-SHA256・Q8_0/BF16/F16/F32・EP
│   ├── accord-wire-c/     # MIT C-ABI v4 ライブラリ（accord_wire.h）
│   ├── accord-engine/     # 子プロセス監視・コーディネータ・PP/EP ドライバ
│   ├── accord-cli/        # `accord` CLI（setup, link, group, up, down, pause/resume, status, ps, logs, cache, plugin, doctor, model）
│   ├── accord-ios-agent/  # iOS / iPadOS ワーカーエージェント
│   └── accord-usb-bridge/ # USB 接続ブリッジ（Android AOA 等）
├── mobile/                # エンジン中立の 1 画面ワーカーアプリ（android / ios）
├── docs/
│   ├── BENCHMARKS.md                 # ベンチマーク結果と計測方針（英語）
│   ├── COMMANDS.ja.md                # CLI コマンド一覧（英語: COMMANDS.md）
│   ├── AI_SETUP.md                   # AI エージェント向けセットアップガイド（英語）
│   ├── TUNING_PLAYBOOK.md            # チューニングプレイブック（英語）
│   ├── FAQ.md                        # よくある質問（英語）
│   ├── GLOSSARY.md                   # 用語と設定キーの定義（英語）
│   ├── ROADMAP.md                    # 既知の制約・回避策・ロードマップ（英語）
│   ├── PLUGIN_DEV_GUIDE.ja.md        # プラグイン開発ガイド（英語: PLUGIN_DEV_GUIDE.md）
│   ├── ACRD_WIRE_SPEC.ja.md          # ACRD ワイヤ仕様書（英語: ACRD_WIRE_SPEC.md）
│   ├── USB_AOA_BRIDGE_SPEC.ja.md     # USB AOA ブリッジ仕様書（英語: USB_AOA_BRIDGE_SPEC.md）
│   └── rfcs/ACRD_0_6_0_SPEC.ja.md    # ACRD 0.6.0 RFC 仕様（英語: ACRD_0_6_0_SPEC.md）
└── examples/
    └── cluster.toml                  # RFC 5737 ベースのクラスタ設定例
```

</details>

---

## クレジットとライセンス

Accord 本体は MIT License（[LICENSE](LICENSE)）で公開されており、外部の推論エンジンプラグインは別リポジトリで管理されます。変更履歴は [CHANGELOG.md](CHANGELOG.md)、コントリビュート規約は [CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。

### 先行事例と謝辞

Accord のステージ分割をはじめとする分散設計は、ローカル推論コミュニティの公開実装・PR・実測ベンチマークから多くの着想を得ています（各著者は Accord と提携・推奨関係にはありません）。

- `lask3802`（`lask3802/Strata-Link`, `Niko1221/Strata` PR `#1748` / `#1887`）：民生 LAN 上での 1 往復連続層分割、`BF16` 境界転送、分散 KV チェックポイント再利用、ウィンドウ間 GPU クロック低下対策の先駆的実装。
- `Arinko Inc.`（`Arinko-inc/Strata`, `YukihiroHemmi` & `minami`, `Niko1221/Strata` PR `#2240`・[`strata-mesh-q4ks`](https://arinko.jp/strata-mesh-q4ks/)）：`2.5GbE` LAN 越しの異種 GPU（`CUDA` + `HIP` + `SYCL`）複数台 125B MoE 実運用、チャンク Prefill パイプライン、KL パリティ実証。
- `dexmac221`（`dexmac221/strata-cluster`）：`1GbE` LAN ステージ分割による単機 RAM / SSD スピル解消の実測ベンチマーク。
- `milpster`（`milpster/strata-dflash2-gfx906-mixed-rocm-cuda`）：異種 GPU 混在時の単一ソケット HOL ブロッキングとドラフター配置分析。
- `petria`（`Niko1221/Strata` Issue `#5298`）：コーディネータ・ワーカー構成と層間圧縮 KV 境界の検討。

### 関連プロジェクトと上流謝辞

本プロジェクトは Qwen、ISTA-DASLab、Unsloth、UkisAI、`Niko1221/Strata`、`ggml-org/llama.cpp` をはじめとするオープンウェイトモデルおよびローカル推論コミュニティの成果の上に成り立っています。

---

<sub>Accord が役立った場合は、[GitHub Sponsors](https://github.com/sponsors/X8Z-poker) での支援をご検討ください。支援は任意であり、MIT リポジトリ群の実機テストやクロスプラットフォーム保守の費用に充てられます。</sub>
