# Accord USB AOA Raw Bulk ブリッジ仕様書

[English Specification (USB_AOA_BRIDGE_SPEC.md)](USB_AOA_BRIDGE_SPEC.md)

- **トランスポート名**: Accord USB AOA Raw Bulk トンネル（`"AU"`）
- **ワイヤマジック**: `"AU"`（`0x41 0x55`）
- **ヘッダ長**: 固定 `8` バイト（リトルエンディアン）
- **最大 USB バルク転送サイズ**: `16,384` バイト（ヘッダ `8` B と最大 `16,376` B のペイロード）
- **参照実装**:
  - ホスト側 CLI と WinUSB 実装: `crates/accord-usb-bridge`
  - Android APK 側ブリッジ: `mobile/android/app/src/main/java/com/pokanymous/accord/{UsbTunnelProtocol,UsbAccessoryBridge}.kt`
- **ライセンス**: MIT（推論エンジン非依存・OS 非依存のワイヤ仕様）

---

## 1. 適用範囲とレイヤ構造

Accord USB AOA Raw Bulk ブリッジは、`ACRD` より下位に置かれるバイトストリーム転送層です。ローカルのループバック TCP（`127.0.0.1`）を 1 組の Android Open Accessory（AOA）USB バルクエンドポイント上へ多重化します。

```text
ホスト側オーケストレータ / エンジン            Android ワーカー / エージェント
  (すべての ACRD フレーム, HMAC)              (すべての ACRD フレーム, HMAC)
               |                                          |
         TCP 127.0.0.1                              TCP 127.0.0.1
               |                                          |
      accord-usb-bridge   <=== USB Bulk ===>     UsbAccessoryBridge (APK)
        ("AU" 8B フレーム)      (<= 16 KiB)         ("AU" 8B フレーム)
```

この層が守る前提は次の 4 点です。

1. **`ACRD` ワイヤ仕様への影響はゼロ**: すべての `ACRD` フレーム（`AgentRpc` や `ErrorRsp` を含む）、フレームヘッダ、`accord-wire-c` の 9 シンボル C-ABI v4 は一切変わりません。推論エンジン側へ USB 固有のコードを入れる必要はありません。
2. **エンドツーエンド認証を維持**: `ACRD` フレームはそのまま不透明な TCP バイト列として通過します。ホストとワーカー間の `HMAC-SHA256` 認証、フレーム連番（`frame_seq`）、リプレイ防止はそのまま機能します。
3. **ブリッジは秘密鍵を持たない**: `accord-usb-bridge` も `UsbAccessoryBridge` も、`ACRD` の共有鍵を保持しません。ペイロードの中身も復号や検査をしません。
4. **低遅延ソケット設定**: 双方がループバック TCP ソケットへ `TCP_NODELAY` を設定します。Windows ホスト側は OS 全体のレジストリを変更せず、ソケット単位で遅延 ACK の抑制（`SIO_TCP_SET_ACK_FREQUENCY = 1`、Linux と Android 向けビルドでは `TCP_QUICKACK = 1`）もベストエフォートで適用します。

---

## 2. AOA 2.0 ハンドシェイク仕様

接続された Android 端末を Accessory モードへ切り替えるため、ホストは USB エンドポイント 0 で標準の AOA コントロール転送を順番に送ります。

### 2.1 コントロール転送の手順

| 順序 | 要求名 | `bmRequestType` | `bRequest` | `wValue` | `wIndex` | `wLength` | 方向とペイロード |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `AOA_GET_PROTOCOL` | `0xC0` | `51` | `0` | `0` | `2` | 端末 -> ホスト。2 バイト LE `u16` の AOA バージョン（`1` 以上が必須。`0` は非対応） |
| 2 | `AOA_SEND_STRING` | `0x40` | `52` | `0` | `0..=5` | `len + 1` | ホスト -> 端末。NUL 終端 UTF-8 の識別文字列 |
| 3 | `AOA_START` | `0x40` | `53` | `0` | `0` | `0` | ホスト -> 端末。データなし。端末が AOA モードへ再列挙する |

参照実装では各コントロール転送のタイムアウトを `3,000 ms` に設定しています。

### 2.2 固定の識別文字列（`AOA_SEND_STRING`）

各文字列は UTF-8 で符号化し、末尾に NUL バイト（`0x00`）を付けて送信します。

| `wIndex` | 項目 | 値 | ワイヤ長（NUL 込み） |
| :--- | :--- | :--- | :--- |
| `0` | Manufacturer | `Accord` | `7` B |
| `1` | Model | `AccordWorker` | `13` B |
| `2` | Description | `Accord USB Bulk Worker Bridge` | `30` B |
| `3` | Version | `1.0` | `4` B |
| `4` | URI | `https://accord.local` | `21` B |
| `5` | Serial | `0001` | `5` B |

Android APK は `mobile/android/app/src/main/res/xml/accessory_filter.xml` でこの識別情報に一致させます。

```xml
<resources>
    <usb-accessory manufacturer="Accord" model="AccordWorker" version="1.0" />
</resources>
```

実行時も `UsbAccessoryBridge` が `manufacturer == "Accord"` と `model == "AccordWorker"` を確認してから開きます。

### 2.3 対象の USB ID とインターフェース選択

`AOA_START (53)` の後、Android 端末は Google の Vendor ID（`0x18D1`）として再列挙されます。

| VID:PID | モード | AOA バルク対象インターフェース | 除外するインターフェース |
| :--- | :--- | :--- | :--- |
| `0x18D1:0x2D00` | Accessory 専用 | 単一インターフェース（`None` または `MI_00`） | なし |
| `0x18D1:0x2D01` | Accessory と ADB の複合 | `MI_00` のみ | `MI_01`（ADB）および複合親デバイス |

`accord-usb-bridge switch` で `--vid` や `--pid` を省略した場合、既知の Android ベンダおよびチップセット VID を持ち、WinUSB が有効な端末だけを候補にします。無関係な WinUSB 周辺機器へベンダ要求を送らないための安全策です。明示的に `--vid` や `--pid` を指定すれば任意の端末を対象にできます。

### 2.4 切替直後の必須ルール

- `AOA_START (53)` の後に `reset_device` や USB ポートリセットを **呼んではいけません**。リセットすると Android 側の再列挙が中断されることがあります。
- `AOA_START (53)` が成功したら、切替前の WinUSB ハンドル（`WinUsb_Free`）と OS のデバイスハンドル（`CloseHandle`）を直ちに閉じます。
- その後、`0x18D1:0x2D00` または `0x18D1:0x2D01 MI_00` が WinUSB 利用可能になるまで再列挙をポーリングして待ちます（参照実装は `120 ms` 間隔、上限 `--wait-secs`、既定 `5` 秒）。

---

## 3. 8 バイト `"AU"` トンネルフレーミングとストリーム多重化

複数バイトの整数はすべて **リトルエンディアン（LE）** で符号化します。

### 3.1 フレームのバイト配置

| オフセット | サイズ | フィールド | 型 | 説明 |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | `2 B` | `magic` | `[u8; 2]` | 固定の ASCII `"AU"`（`0x41`, `0x55`） |
| `2` | `1 B` | `channel` | `u8` | 論理チャネル ID |
| `3` | `1 B` | `flags` | `u8` | フレーム種別ビットマスク（`0x01..=0x20`） |
| `4..8` | `4 B` | `payload_len` | `u32` LE | ペイロード長（`0..=16376` バイト） |
| `8..` | `payload_len` B | `payload` | `[u8]` | ペイロード本体 |

### 3.2 サイズ上限

| 定数 | 値 | 意味 |
| :--- | :--- | :--- |
| `HEADER_LEN` | `8` B | 固定ヘッダ長 |
| `MAX_USB_CHUNK` | `16,384` B | 1 回の USB バルク転送の上限（ヘッダとペイロードの合計） |
| `MAX_PAYLOAD_LEN` | `16,376` B | ワイヤ／デコーダ上の最大ペイロード長（`16384 - 8`） |
| `MAX_TX_PAYLOAD_LEN` | `16,375` B | 参照送信側で `FLAG_DATA` やベンチマーク送信に使う推奨ペイロード上限（`MAX_TX_WIRE_LEN = 16,383` B）。単一バルク書込が厳密な `16,384` B ZLP 境界に当たるのを避ける |

エンコーダは `16,376` バイトを超えるペイロードを拒否します。デコーダも `payload_len > 16376` のヘッダを拒否します。参照送信実装は `android_f_accessory.c` の末尾 ZLP 詰まりを避けるため `FLAG_DATA` やベンチマーク送信の上限を `MAX_TX_PAYLOAD_LEN = 16,375` B（ワイヤ `16,383` B）へ抑える一方、受信した `16,376` B の `FLAG_PING` に対しては同一の `16,376` B `FLAG_PONG`（ワイヤ `16,384` B）をそのまま返し、`8` バイトの `CH_CONTROL / FLAG_SINK` 短パケットパディングを続けて ZLP 詰まりを回避します。

### 3.3 チャネル一覧

| チャネル ID | 定数名 | 用途 | 既定のローカル TCP ポート |
| :--- | :--- | :--- | :--- |
| `0x01` | `CH_AGENT` | Agent RPC サービス | `30550` |
| `0x02` | `CH_STAGE` | Stage ワーカーサービス | `30551` |
| `0x03` | `CH_EP` | Expert Parallel ワーカーサービス | `30552` |
| `0xFE` | `CH_CONTROL` | 制御とベンチマーク（`PING`, `PONG`, `SINK`） | なし |

*(注：単体プラグインの既定 `--listen` は `30552` 番ポートのため、`CH_STAGE=30551` 経由で Stage PP を単体起動する場合は `--listen 127.0.0.1:30551` を指定してください。)*

### 3.4 フラグ一覧と `stream_id` の扱い

既知フラグのビットマスクは `KNOWN_FLAGS_MASK = 0x3F`（`0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x20`）です。

| フラグ | 定数名 | 対象チャネル | ペイロード | 動作 |
| :--- | :--- | :--- | :--- | :--- |
| `0x01` | `FLAG_OPEN` | `0x01..=0x03` | `4 B` `stream_id`（`u32` LE） | チャネル上に新しい論理 TCP ストリームを開く。古いストリームがあれば置き換える |
| `0x02` | `FLAG_DATA` | `0x01..=0x03` | `1..=16376 B` の生バイト列 | そのチャネルで有効な TCP ストリームへ生バイトを転送する |
| `0x04` | `FLAG_CLOSE` | `0x01..=0x03` | `4 B` `stream_id`（`u32` LE）または `0 B` | `stream_id` が一致するストリームを閉じる。`0 B` のときはチャネル上の有効ストリームを無条件に閉じる |
| `0x08` | `FLAG_PING` | `0xFE` | `0..=16376 B` の任意データ | エコー要求。受信側は同じペイロードで `FLAG_PONG` を返す（`16,376 B` 時もそのまま返し、`512 B` 倍数時は短パケットパディングで終端する） |
| `0x10` | `FLAG_PONG` | `0xFE` | `0..=16376 B` のエコー応答 | 直前の `FLAG_PING` に対する応答 |
| `0x20` | `FLAG_SINK` | `0xFE` | `0..=16376 B` の任意データ | 片方向スループット計測用。受信側はペイロードを即座に破棄する |

#### 遅延した `CLOSE` による誤切断の防止（`stream_id` による隔離）

各データチャネルは同時に 1 本の TCP ストリームを扱います。短い間隔で再接続すると、古い接続の `FLAG_CLOSE` が新しい接続の確立後に遅れて届くことがあります。

これを防ぐため、次の手順でストリーム世代を管理します。

1. ホストは新しい TCP 接続を受け入れるたびに、単調増加する `u32` の `stream_id`（`1, 2, ...`）を割り当てます。
2. 同じチャネルに古いストリームが残っていた場合、ホストは古いローカルソケットを閉じ、`FLAG_CLOSE(old_stream_id)` を送ってから `FLAG_OPEN(new_stream_id)` を送ります。
3. Android は `FLAG_OPEN(stream_id)` を受けると古いソケットを閉じ、`127.0.0.1:<port>` へ接続します（タイムアウト `2,000 ms`）。接続に失敗した場合は `FLAG_CLOSE(stream_id)` を返します。
4. 4 バイトの `stream_id` 付き `FLAG_CLOSE` を受けた場合、双方は現在有効な `stream_id` と一致するときだけソケットを閉じます。一致しない古い `FLAG_CLOSE` は無視します。
5. ペイロード長 `0` バイトの `FLAG_CLOSE` はワイルドカードとして扱い、現在有効なストリームを閉じます。

#### 再接続時の古い `DATA` 混入防止（ワイヤ形式変更なし）

`FLAG_DATA` フレームには `stream_id` を含めず、ヘッダは固定 `8` バイト（データフレームあたりの追加オーバーヘッド `0` バイト）のまま維持します。同じチャネルで再接続した直後に、前の TCP 接続でキュー積み・送信途中だった `FLAG_DATA` が新しい接続へ混入することを防ぐため、次の手順を用います。

1. **メモリ内での送信フィルタ（双方）**: ホスト（`accord-usb-bridge`）と Android（`UsbAccessoryBridge`）は、送信キュー内の `FLAG_DATA` フレームにメモリ上で `(channel, stream_id)` を紐づけます。送信スレッドは USB へ書き出す直前に現在の有効な `stream_id` と照合し、古いストリームのフレームを即座に破棄します。
2. **ホスト側の再接続ドレインバリア**: 過去にストリームを開いたチャネルへ新しい接続を開く前、ホストはまず旧ローカルストリームを切り離して受信側（`usb-rx`）でそのチャネルの `FLAG_DATA` を破棄する状態にし、`FLAG_CLOSE(prev_stream_id)` に続けて 12 バイトの `CH_CONTROL / FLAG_PING` バリアフレーム（`"AUBARR01"` + 4 バイト LE トークン）を送信します。同一ペイロードの `FLAG_PONG` が返るまで待機し（上限 `1,000 ms`、タイムアウト・終了・パイプ回復時はフェイルクローズで新接続を閉じる）、応答確認後に初めて新ストリームを登録して `FLAG_OPEN(new_stream_id)` を送信します。
3. **Android 側の優先制御応答**: Android 側の送信キューが満杯でもバリア応答を落とさないよう、`FLAG_PONG` と `FLAG_CLOSE` は補助制御キューと 0 バイトのウェイクセンチネル経由で待避します。送信スレッドは進行中の転送を終えた後、残りのキュー済み `FLAG_DATA` より先に補助制御キューを排出します。

送信キューはホスト側と Android 側ともに上限 `256` フレームです。ホストの `serve` は `CH_CONTROL` 上で定期的なキープアライブ `FLAG_PING` を送れます（既定 `5` 秒間隔）。バリア用の `FLAG_PONG` は別途処理され、キープアライブ応答カウンタには加算しません。

### 3.5 ストリーム分割と再同期ルール

USB バルク受信では、1 つのフレームが複数の `read` に分かれることも、複数のフレームが 1 回の `read` に結合されることもあります。デコーダは内部バッファでストリームを再構成します。

再同期の手順は次のとおりです。

1. バッファ先頭が `[0x41, 0x55]` でない場合、前方へ `[0x41, 0x55]` を探して手前の不要バイトを捨てます。見つからず末尾の 1 バイトが `0x41` だった場合、次の受信先頭が `0x55` の可能性があるためその 1 バイトだけ残します。
2. バッファ残量が `8` バイト未満なら次の受信を待ちます。
3. ヘッダ候補を次の条件で検証します。
   - `magic == [0x41, 0x55]`
   - `channel` が既知のチャネル ID（`is_valid_channel(channel)`: `0x01`, `0x02`, `0x03`, `0xFE` のいずれか）
   - `flags` が既知フラグの単一ビットのみ（`flags.count_ones() == 1 && (flags & !0x3F) == 0`、すなわち `0x01`, `0x02`, `0x04`, `0x08`, `0x10`, `0x20` のいずれか 1 つ）
   - `payload_len <= 16376`
4. 検証に通らない場合は偽マジックとみなし、先頭を `1` バイト進めて探索を続けます。
5. `8 + payload_len` バイトが揃ったら 1 フレームを取り出し、読み位置を進めます。

---

## 4. OS カーネルおよびドライバの制約（Android と Windows 11）

### 4.1 Android 非 root 環境の権限モデル

非 root の Android 端末では、`/dev/usb_accessory` の権限が `0660 root:usb` に設定され、SELinux でも保護されています。単体のネイティブ CLI バイナリから直接開くことはできません。

そのため、Accord Android APK が `UsbManager.openAccessory(accessory)` で `ParcelFileDescriptor` を取得し、フォアグラウンドサービス内でブリッジを動かします。

### 4.2 `android_f_accessory.c` のカーネル制約

Android カーネルのアクセサリドライバ（`android_f_accessory.c`）には次の 2 つの制約があります。

1. **必ず `16,384` バイトで `read()` する**: `acc_read()` は `16,384` バイト（`MAX_USB_CHUNK`）のバッファを前提にしています。Android 側は常に `read(fd, buf, 16384)` を呼びます。
2. **`.poll()` 非対応**: `/dev/usb_accessory` は `.poll()`、`select()`、`epoll()` をサポートしません。そのため全二重通信には専用の 2 スレッド構成が必要です。
   - 受信専用スレッド 1 本が `read(fd, rxBuf, 16384)` を継続的に呼びます。
   - 送信専用スレッド 1 本が送信キューからフレームを取り出し、`16,384` バイト以下で `write()` します。

ドライバ内部の受信スロット（`rx_req[0]`）が単一であるため、セッションを再起動するときは古い `ParcelFileDescriptor` を閉じてから旧受信スレッドの終了を短時間待ち、2 本の受信スレッドが重ならないようにします。

### 4.3 ZLP（Zero-Length Packet）の非対称性

USB エンドポイントの `wMaxPacketSize`（USB 2.0 High-Speed は `512` B、USB 3.x SuperSpeed は `1,024` B）のちょうど整数倍となる転送では、ホスト側と Android 側で ZLP の挙動が非対称になります。

- **ホスト -> Android（OUT パイプ）**:
  - Windows ホストは `WinUsb_SetPipePolicy` でバルク OUT パイプに `SHORT_PACKET_TERMINATE = 1`（`0x01`）を必ず設定します。
  - これを設定しないと、`16,384` B 未満かつ `512` B や `1,024` B の整数倍の送信で終端 ZLP が出ず、Android の `acc_read()` が残りのバイトを待ち続けてハングします。
  - `accord-usb-bridge` は `SHORT_PACKET_TERMINATE = 1` の設定に失敗した場合、起動を中断します。
- **Android -> ホスト（IN パイプ）**:
  - Android の `acc_write()` は、転送長が `512` B、`1,024` B、`16,384` B の整数倍になったとき末尾に ZLP を送出します。
  - Windows の `WinUsb_ReadPipe` はこの ZLP を「正常完了・転送バイト数 `0`」として返します。
  - したがってホストの `read_bulk()` は、中断フラグが立っていない限り `0` バイト完了を EOF とみなさず、スキップして読み取りを再発行しなければなりません。`0` を EOF として返すのは明示的な中断または終了時だけです。

### 4.4 Windows 11 の電源制御・終了処理・WinUSB ドライバ設定

- **セレクティブサスペンド無効化と高スループット非同期リング**: `WinUsb_SetPowerPolicy` で `AUTO_SUSPEND = 0`（`0x81`）を設定し、パイプ側へ `RESET_PIPE_ON_RESUME = 1` および（アラインメントと `MAXIMUM_TRANSFER_SIZE` が満たされる場合）Bulk IN `RAW_IO = 1` を設定します。Bulk IN/OUT は 4 スロット Overlapped リングと有界パイプ回復（`WinUsb_ResetPipe` / `FlushPipe`、最大 3 回 / 10 秒）で駆動し、一時的な USB 詰まりから安全に復帰します。
- **安全な非同期終了処理**: バルク I/O は `FILE_FLAG_OVERLAPPED` と専用イベントで実行します。Ctrl-C や終了要求時には `WinUsb_AbortPipe` と `CancelIoEx` を呼び、`WinUsb_GetOverlappedResult(..., TRUE)` で未完了 I/O の回収を終えてからバッファ解放と `WinUsb_Free` / `CloseHandle` を行います。
- **初回のみの Zadig WinUSB バインド**: AOA ガジェットは Microsoft OS Descriptors を返さないため、Windows は自動で WinUSB を割り当てません。初回だけ Zadig（`Options` -> `List All Devices`）で WinUSB を導入します。
  - `0x18D1:0x2D01`（Accessory + ADB）: **Interface 0（`MI_00`）だけ** に WinUSB を導入します。**Interface 1（`MI_01`、ADB Interface）は触らないでください**。これにより `adb` と同時併用できます。
  - `0x18D1:0x2D00`（Accessory 専用）: `0x18D1:0x2D00` に WinUSB を導入します。
- **排他ハンドル競合（`ERROR_ACCESS_DENIED` / Win32 エラー `5`）**: 切替前の ADB デバイスを開くとき、`adb.exe` が排他ハンドルを握っているとエラー `5` になります。`adb kill-server` を実行してから `accord-usb-bridge switch` を再実行してください。
- **依存構成**: `accord-usb-bridge` は外部 USB クレートを使わず、System32 の `winusb.dll`、`setupapi.dll`、`advapi32.dll` を動的ロード（`LOAD_LIBRARY_SEARCH_SYSTEM32`）します。Zadig が登録するカスタム `DeviceInterfaceGUIDs` も自動で検出します。

---

## 5. CLI の使い方（`accord-usb-bridge`）

### 5.1 `list`

検出された Android 端末、AOA 端末、WinUSB 端末の一覧と WinUSB 準備状態を表示します。

```text
accord-usb-bridge list [--all] [--json]
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--all` | `false` | Android や AOA や WinUSB に絞らず全 USB デバイスを表示する |
| `--json` | `false` | 機械可読な JSON で出力する |

### 5.2 `switch`

AOA コントロール転送（`51` / `52` / `53`）を送り、AOA モードへの再列挙を待ちます。

```text
accord-usb-bridge switch [--vid <HEX>] [--pid <HEX>] [--serial <SUBSTR>] [--wait-secs 5]
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--vid <HEX>` | なし | 対象を絞る 16 進 Vendor ID（例: `18D1`, `0x04E8`） |
| `--pid <HEX>` | なし | 対象を絞る 16 進 Product ID（例: `4EE7`） |
| `--serial <SUBSTR>` | なし | USB シリアル／インスタンス部分一致フィルタ（大文字小文字無視、複数 Android 接続時に有効） |
| `--wait-secs <N>` | `5` | `0x18D1:0x2D00` または `0x18D1:0x2D01 MI_00` の再列挙待ち秒数 |

### 5.3 `serve`

ローカルの TCP リスナを AOA USB バルクトンネルへ中継します。Ctrl-C で安全に終了します。

```text
accord-usb-bridge serve [--bind 127.0.0.1] [--agent-port 30550] [--stage-port 30551] [--ep-port 30552] [--auto-switch] [--device-path <PATH>] [--keepalive-secs 5] [--wait-secs 5]
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--ep-port <PORT>` | `30552` | `CH_EP`（`0x03`）のローカル TCP ポート（`0` で無効） |
| `--stage-port <PORT>` | `30551` | `CH_STAGE`（`0x02`）のローカル TCP ポート（`0` で無効；単体プラグインの既定 `--listen` は `30552` のため、Stage PP 単体起動時は `--listen 127.0.0.1:30551` を指定） |
| `--agent-port <PORT>` | `30550` | `CH_AGENT`（`0x01`）のローカル TCP ポート（`0` で無効） |
| `--bind <IP>` | `127.0.0.1` | TCP リスナをバインドするローカル IP |
| `--auto-switch` | `false` | AOA WinUSB 端末が見つからないときに自動で AOA 切替を行う |
| `--device-path <PATH>` | なし | Windows の WinUSB デバイスインターフェースパスを明示指定する |
| `--keepalive-secs <N>` | `5` | `CH_CONTROL` 上のキープアライブ `FLAG_PING` 間隔（秒、`0` で無効） |
| `--wait-secs <N>` | `5` | `--auto-switch` 後の再列挙待ち秒数 |

### 5.4 `bench`

`CH_CONTROL`（`0xFE`）上で 4 種類の USB バルク実測ベンチを実行します。各 RTT サンプルでは `FLAG_PONG` のバイト一致を検証します。

```text
accord-usb-bridge bench [--iters 200] [--load-mib 16] [--auto-switch] [--device-path <PATH>] [--wait-secs 5] [--json]
```

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--iters <N>` | `200` | 各 `FLAG_PING` RTT 計測（`64 B`, `8,192 B`, `32,766 B` ワイヤ / `32,750 B` ペイロード 2 チャンク）の反復回数 |
| `--load-mib <N>` | `16` | 片方向 `FLAG_SINK` と `FLAG_PING` バリア計測の送信量（MiB） |
| `--auto-switch` | `false` | AOA WinUSB 端末が見つからないときに自動で AOA 切替を行う |
| `--device-path <PATH>` | なし | Windows の WinUSB デバイスインターフェースパスを明示指定する |
| `--wait-secs <N>` | `5` | `--auto-switch` 後の再列挙待ち秒数 |
| `--json` | `false` | 機械可読な JSON で出力する |

---

## 6. 実測リファレンス結果

以下の数値はすべて同一の物理環境で実測しました。

- **Android 端末**: POCO F7（Android 16、RAM 12 GB、USB 2.0 接続、`0x18D1:0x2D01` の `MI_00` に WinUSB を設定し `MI_01` の ADB と同時併用）
- **ホスト PC**: Windows 11 デスクトップ（RTX 4070 Ti SUPER 16 GB）

### 6.1 ブリッジ単体ベンチマーク

コマンド: `accord-usb-bridge bench --iters 200 --load-mib 16`

| 項目 | 条件 | 実測値 |
| :--- | :--- | :--- |
| `64 B` `FLAG_PING` RTT | `200` 回、`1` チャンク | `min = 0.251 ms`, `p50 = 0.500 ms`, `p95 = 0.963 ms` |
| `8,192 B` `FLAG_PING` RTT（デコード時 `ExpertEval` 相当） | `200` 回、`1` チャンク | `min = 0.618 ms`, `p50 = 1.009 ms`, `p95 = 2.065 ms` |
| `32,766 B` ワイヤ / 2 チャンク `FLAG_PING` RTT（ペイロード `32,750 B`、`16,375 B × 2`） | `200` 回、`2` チャンク | `min = 2.329 ms`, `p50 = 3.368 ms` |
| `16 MiB` 片方向 `FLAG_SINK` + `FLAG_PING` バリア | ペイロード `16 MiB` | `14.22 MB/s`（`1,179.46 ms`）初期実測；4 スロットのリングバッファ＋`RAW_IO=1`＋`16,375 B` 送信上限導入後は **`19.42 MB/s`**（`64 B` `p50 = 0.428 ms`, `32,766 B` `p50 = 2.799 ms`）。 |

- **参考（別端末実測 — Nothing Phone (3)、Android 17・USB 2.0）**: `64 B` `p50 = 0.278 ms`, `8 KB` `p50 = 0.738 ms`, `32,766 B` `p50 = 2.196 ms`, `SINK = 25.7〜27.3 MB/s`（エラー 0 件）。

### 6.2 MoE エキスパート分散の A/B 比較

計測条件は次のとおりです。

- **モデル**: `Qwen4-35B-A3B-UD-Q4_K_XL`（全 40 層）
- **オフロード配分**: 全エキスパートの `25%`（`2,560` エキスパート、`4.98 GiB`）をスマートフォン CPU（`6` スレッド）へ配置
- **推論設定**: `quant = q8_0`, `ctx = 4096`, `kv = q8`, `--no-draft`
- **検証方法**: 3 プロンプトの Greedy 生成（全 4 アーム × 3 プロンプト、`12/12` SHA-256 出力完全一致）を確認

| トランスポート | 試行条件 | 生成速度 | `adb forward` 比 |
| :--- | :--- | :--- | :--- |
| `adb forward` | 初回実行 | `9.41 tok/s` | 基準 |
| `adb forward` | 再実行 | `9.86 tok/s` | 基準 |
| USB AOA ブリッジ | RAM 再利用（`0.05 s`） | `12.16 tok/s` | 再実行比 `+23.3%`（初回比 `+29.2%`） |
| USB AOA ブリッジ | ワーカー再起動後、端末の UFS ローカルキャッシュから `4.98 GiB` を `6.55 s` で復元（USB 転送 `0.00 GiB`） | `12.24 tok/s` | 再実行比 `+24.1%`（初回比 `+30.1%`） |

### 6.3 USB 2.0 での大容量重み転送に関する注意

この端末における USB 2.0 のバルク書き込み速度は `14〜19 MB/s`（初期 `14 MB/s`、最適化後 `~19 MB/s`）です。トークン生成時の小さな活性化往復（`8 KiB` で約 `1 ms`）には十分高速ですが、数 GiB のエキスパート重みを毎回 USB 経由で初回転送すると時間がかかります。

数 GiB 規模のエキスパートを扱う場合は、ワーカー側のローカルストレージキャッシュ（`--cache-dir`、または Android アプリ内のローカル SSD / UFS エキスパートキャッシュ機能）との併用を強く推奨します。一度 UFS ストレージへキャッシュすれば、ワーカー再起動後も `4.98 GiB` を `6.55 s` で復元でき、USB 転送量は `0.00 GiB` で済みます。
