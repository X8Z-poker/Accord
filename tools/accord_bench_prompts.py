# SPDX-License-Identifier: MIT
"""Original prompt sets and deterministic sanity checks for ``accord_bench.py``.

All passages in this module are original, standalone text written for clean-room
benchmarking of OpenAI-compatible inference endpoints. No external benchmark
prompts or repetitive filler strings are used.
"""

from __future__ import annotations

import json
import re
from typing import Any

# Base corpus paragraphs spanning English engineering notes, Japanese technical
# prose, short Python/Rust snippets, and structured config/log snippets.
# Each paragraph is distinct to avoid artificial Mixture-of-Experts routing bias.
_BASE_PARAGRAPHS: tuple[str, ...] = (
    (
        "When measuring cold prefill throughput across a local gateway, separate "
        "socket framing latency from model evaluation time. A request capped at "
        "one completion token isolates the forward pass over the input prompt, "
        "provided the serving layer does not reuse a cached prefix from an "
        "earlier trial. Recording the exact prompt token count reported by the "
        "server avoids drift when different tokenizers split punctuation or "
        "multibyte scripts unevenly."
    ),
    (
        "分散推論では、計算ノード間の帯域幅だけでなく小さなフレームの往復遅延が"
        "体感速度を大きく左右する。トークン生成フェーズでは 1 ステップあたりの"
        "転送量が小さいため、シリアライズ時の不要なヒープ確保やシステムコールの"
        "増加を削る方が、ピーク帯域を広げるよりも効果が出やすい。計測の際は"
        "単調増加クロックで区切りを取り、無負荷時との差分を比較する。"
    ),
    (
        "```python\n"
        "def sliding_window_mean(values: list[float], width: int) -> list[float]:\n"
        "    if width <= 0:\n"
        "        raise ValueError('window width must be positive')\n"
        "    acc = 0.0\n"
        "    out: list[float] = []\n"
        "    for idx, item in enumerate(values):\n"
        "        acc += item\n"
        "        if idx >= width:\n"
        "            acc -= values[idx - width]\n"
        "        if idx + 1 >= width:\n"
        "            out.append(acc / width)\n"
        "    return out\n"
        "```"
    ),
    (
        "```rust\n"
        "pub fn clamp_budget(requested: usize, floor: usize, ceiling: usize) -> usize {\n"
        "    if ceiling < floor {\n"
        "        return floor;\n"
        "    }\n"
        "    requested.max(floor).min(ceiling)\n"
        "}\n"
        "```"
    ),
    (
        "[scheduler.policy]\n"
        "listen_addr = \"127.0.0.1:8080\"\n"
        "max_inflight = 4\n"
        "queue_timeout_ms = 30000\n"
        "keepalive_interval_ms = 10000\n"
        "prefill_chunk_tokens = 512\n"
        "prefer_contiguous_kv = true\n"
    ),
    (
        "2026-04-12T08:14:03Z INFO  worker.lifecycle stage=ready bind=127.0.0.1:9101 "
        "layers=0..16 kv_slots=4096 quant=Q8_0 elapsed_ms=418\n"
        "2026-04-12T08:14:04Z INFO  gateway.admission queue_depth=0 active=1 "
        "prompt_tokens=2048 max_output=256 route=local-stage\n"
        "2026-04-12T08:14:06Z WARN  transport.frame seq=4092 retry=1 reason=would_block "
        "backoff_us=250 peer=192.0.2.14\n"
    ),
    (
        "Memory bandwidth on unified-memory laptops behaves differently from "
        "discrete graphics cards with dedicated VRAM. Even when total installed "
        "RAM exceeds the quantized weight footprint by a comfortable margin, "
        "background desktop compositors and browser tabs share the same memory "
        "controller. Capturing available OS memory before and after each request "
        "reveals whether paging pressure quietly degraded decode speed."
    ),
    (
        "設定ファイルの互換性を長く保つには、未知のフィールドを無条件に黙殺せず"
        "構造体サイズとバージョン番号で境界を明確にしておくと扱いやすい。バイナリ"
        "プロトコルのヘッダを固定長に揃えれば、受信側は先頭数バイトを読むだけで"
        "後続ペイロードの上限検査を先に済ませられる。不正なサイズ宣言による"
        "過剰なメモリ確保を防ぐ基本設計として有効である。"
    ),
    (
        "```python\n"
        "def merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
        "    ordered = sorted(spans, key=lambda pair: (pair[0], pair[1]))\n"
        "    merged: list[tuple[int, int]] = []\n"
        "    for start, end in ordered:\n"
        "        if not merged or start > merged[-1][1]:\n"
        "            merged.append((start, end))\n"
        "        elif end > merged[-1][1]:\n"
        "            merged[-1] = (merged[-1][0], end)\n"
        "    return merged\n"
        "```"
    ),
    (
        "```rust\n"
        "pub fn parse_hex_nibble(byte: u8) -> Option<u8> {\n"
        "    match byte {\n"
        "        b'0'..=b'9' => Some(byte - b'0'),\n"
        "        b'a'..=b'f' => Some(byte - b'a' + 10),\n"
        "        b'A'..=b'F' => Some(byte - b'A' + 10),\n"
        "        _ => None,\n"
        "    }\n"
        "}\n"
        "```"
    ),
    (
        "Speculative decoding and multi-token prediction change how streaming "
        "chunks map onto generated tokens. A single Server-Sent Events frame may "
        "carry multiple words whenever an accepted draft batch flushes at once. "
        "Counting SSE events therefore underestimates output volume and skews "
        "throughput downward. Reliable benchmarks rely on the completion token "
        "total emitted by the final usage record rather than frame counts."
    ),
    (
        "ベンチマークの再現性を高めるには、モデルのファイル名だけでなく SHA-256 "
        "ダイジェストと量子化方式、さらにチャットテンプレートの思考モード切替を"
        "同じ記録へ残す必要がある。同じ名称の公開ファイルでも再量子化やメタデータ"
        "修正でトークナイザの挙動が変わることがある。数値の比較表には中央値と"
        "最小・最大、試行回数を並べ、少標本から不安定な高パーセンタイルを出さない。"
    ),
    (
        "```python\n"
        "def token_bucket_allow(tokens: float, rate: float, cap: float, dt: float) -> tuple[bool, float]:\n"
        "    refilled = min(cap, tokens + max(0.0, dt) * rate)\n"
        "    if refilled >= 1.0:\n"
        "        return True, refilled - 1.0\n"
        "    return False, refilled\n"
        "```"
    ),
    (
        "```rust\n"
        "pub struct RingCounter {\n"
        "    value: u64,\n"
        "}\n"
        "impl RingCounter {\n"
        "    pub fn next(&mut self) -> u64 {\n"
        "        let cur = self.value;\n"
        "        self.value = self.value.wrapping_add(1);\n"
        "        cur\n"
        "    }\n"
        "}\n"
        "```"
    ),
    (
        "[telemetry.capture]\n"
        "sample_interval_ms = 500\n"
        "redact_hostnames = true\n"
        "redact_bearer_tokens = true\n"
        "record_swap_usage = true\n"
        "gpu_probe_binary = \"nvidia-smi\"\n"
        "output_encoding = \"utf-8\"\n"
    ),
    (
        "2026-06-19T14:52:11Z INFO  kv.cache evicted_blocks=12 retained_tokens=16384 "
        "pressure=moderate watermark_pct=82\n"
        "2026-06-19T14:52:12Z DEBUG router.moe layer=18 active_experts=4 "
        "local_hits=3 remote_calls=1 dispatch_us=640\n"
        "2026-06-19T14:52:15Z INFO  health.probe status=ok endpoint=198.51.100.7:8443 "
        "rtt_ms=1.8\n"
    ),
    (
        "Subprocess lifetime management varies sharply between operating systems. "
        "On Windows, assigning a newly created worker to a job object configured "
        "to terminate on close ensures no orphaned process holds GPU memory after "
        "a coordinator crash. On Unix systems, a dedicated supervisor process or "
        "parent-death signal combined with process groups closes the same gap "
        "without relying on external shell scripts."
    ),
    (
        "長い会話履歴を扱うとき、KV キャッシュのヒット率が維持されているかどうかで"
        "応答開始までの待ち時間は桁違いに変わる。システムプロンプトやツール定義に"
        "毎回変わる現在時刻を混ぜると、先頭プレフィックスが一致せず全トークンを"
        "再計算する羽目になる。固定部分を先頭に寄せ、変化する入力だけを末尾に"
        "追記する構造がもっとも効率的である。"
    ),
    (
        "```python\n"
        "def format_mib(num_bytes: int) -> str:\n"
        "    mib = num_bytes / (1024.0 * 1024.0)\n"
        "    if mib >= 1024.0:\n"
        "        return f'{mib / 1024.0:.2f} GiB'\n"
        "    return f'{mib:.1f} MiB'\n"
        "```"
    ),
    (
        "```rust\n"
        "pub fn count_utf8_lines(buf: &[u8]) -> usize {\n"
        "    let newlines = buf.iter().filter(|&&b| b == b'\\n').count();\n"
        "    if buf.is_empty() || buf.ends_with(b\"\\n\") {\n"
        "        newlines\n"
        "    } else {\n"
        "        newlines + 1\n"
        "    }\n"
        "}\n"
        "```"
    ),
    (
        "Quantizing activation tensors row by row keeps implementation complexity "
        "low and maps cleanly onto SIMD lanes. For each row, computing a single "
        "scale factor from the maximum absolute value trades minor dynamic-range "
        "loss for predictable memory alignment. When exchanging activations over "
        "loopback or gigabit Ethernet, eight-bit block quantization cuts payload "
        "size nearly in half relative to sixteen-bit floating point."
    ),
    (
        "出力品質の自動検査に別の言語モデルを使うと、評価側の重みやプロンプト差で"
        "結果が揺らぎやすい。まずは厳格な JSON 構文、短い合言葉の保持、ツール"
        "呼び出しの型一致、中規模文書からのコード抽出といった決定論的な検査で"
        "致命的な壊れを弾く方が安全だ。特に量子化や分散転送のバグは、これらの"
        "単純な検査でも早期に表面化する。"
    ),
    (
        "```python\n"
        "def parse_key_values(lines: list[str]) -> dict[str, str]:\n"
        "    result: dict[str, str] = {}\n"
        "    for raw in lines:\n"
        "        text = raw.strip()\n"
        "        if not text or text.startswith('#') or '=' not in text:\n"
        "            continue\n"
        "        key, val = text.split('=', 1)\n"
        "        result[key.strip()] = val.strip().strip('\"')\n"
        "    return result\n"
        "```"
    ),
    (
        "```rust\n"
        "pub fn fnv1a_64(bytes: &[u8]) -> u64 {\n"
        "    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;\n"
        "    for &b in bytes {\n"
        "        hash ^= u64::from(b);\n"
        "        hash = hash.wrapping_mul(0x0100_0000_01b3);\n"
        "    }\n"
        "    hash\n"
        "}\n"
        "```"
    ),
)

_DOMAINS: tuple[str, ...] = (
    "transport-framing",
    "kv-paging",
    "socket-backpressure",
    "tokenizer-boundary",
    "numa-affinity",
    "checkpoint-hashing",
    "stream-parsing",
    "thermal-throttling",
    "expert-routing",
    "batch-scheduling",
    "buffer-alignment",
    "graceful-shutdown",
    "metric-redaction",
    "queue-admission",
    "quant-scaling",
    "prefix-retention",
)

_ADJECTIVES: tuple[str, ...] = (
    "steady",
    "bounded",
    "strict",
    "compact",
    "staged",
    "verified",
    "local",
    "linear",
    "ordered",
    "atomic",
    "lean",
    "isolated",
    "adaptive",
    "explicit",
    "durable",
    "aligned",
)


def corpus_paragraph(index: int) -> str:
    """Return a deterministic, distinct paragraph for position ``index``.

    Prefix determinism is preserved so cumulative depth ladders can append
    indices ``0, 1, 2, ...`` without invalidating earlier KV-cache prefixes.
    """
    base = _BASE_PARAGRAPHS[index % len(_BASE_PARAGRAPHS)]
    cycle = index // len(_BASE_PARAGRAPHS)
    domain = _DOMAINS[(index * 5 + cycle * 3) % len(_DOMAINS)]
    adj = _ADJECTIVES[(index * 7 + cycle * 11) % len(_ADJECTIVES)]
    checksum_tag = f"{(index * 2654435761) & 0xFFFF:04x}"
    header = f"### Note {index + 1:04d} [{domain} / {adj} / ref-{checksum_tag}]"
    if cycle == 0:
        return f"{header}\n{base}"
    # Add a distinct, non-repetitive contextual remark on subsequent cycles.
    epoch_day = (index * 13 + cycle * 17) % 28 + 1
    epoch_month = (index + cycle * 5) % 12 + 1
    queue_n = (index * 3 + 2) % 31 + 1
    latency_ms = ((index * 19 + cycle * 23) % 450) / 10.0 + 1.2
    remark = (
        f"Revision {cycle} (2026-{epoch_month:02d}-{epoch_day:02d}): observed "
        f"queue={queue_n}, median_step={latency_ms:.1f}ms, scope={domain}-{adj}."
    )
    return f"{header}\n{remark}\n{base}"


def build_corpus_prefix(target_chars: int, start_index: int = 0) -> tuple[str, int]:
    """Build a deterministic corpus block of at least ``target_chars`` chars.

    Returns ``(text, next_index)``.
    """
    parts: list[str] = []
    total = 0
    idx = start_index
    while total < target_chars:
        para = corpus_paragraph(idx)
        parts.append(para)
        total += len(para) + 2
        idx += 1
    return "\n\n".join(parts), idx


TG_PROMPT: str = (
    "Write a clear, well-structured technical explanation of how a streaming "
    "HTTP client parses Server-Sent Events without buffering the entire body. "
    "Cover line framing, comment keep-alive lines, incremental UTF-8 safety, "
    "and detecting the terminal stream marker. Use at least four thorough "
    "paragraphs so your explanation exceeds 220 words."
)


REAL_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "en_tech",
        (
            "Explain the trade-offs between pipelined layer splitting and "
            "horizontal expert parallelism when serving a sparse Mixture-of-Experts "
            "model across two consumer machines linked by gigabit Ethernet. "
            "Organize the answer into short sections covering memory footprint, "
            "network traffic per token, latency bottlenecks, and failure handling."
        ),
    ),
    (
        "ja_tech",
        (
            "ローカル環境で推論サーバの性能を計測するときに、TTFT（最初のトークン"
            "到達時間）とデコード速度を分けて記録すべき理由を、技術者向けに分かりやすく"
            "解説してください。プロンプト長の変化、KV キャッシュの有無、思考トークンと"
            "通常出力の違い、そして少反復での統計のまとめ方にも触れてください。"
        ),
    ),
    (
        "code",
        (
            "Write a clean Python 3.10+ helper class named `RateLimiter` using only "
            "the standard library (`time.monotonic`). It should implement a token "
            "bucket with `capacity` and `refill_per_sec`, exposing `try_acquire(cost=1.0)` "
            "and `time_until_ready(cost=1.0)`. Include concise docstrings, input "
            "validation, and a short `unittest` test case demonstrating refill and burst."
        ),
    ),
    (
        "ja_design",
        (
            "公開リポジトリにベンチマーク結果を掲載する前に、ローカル環境固有の機密情報"
            "（ホームディレクトリパス、プライベート IP、ホスト名、API キーなど）を"
            "自動でマスクする仕組みを設計してください。入力対象ファイル、置換ルール、"
            "誤検知を避ける工夫、そしてテスト観点の 4 点に整理して説明してください。"
        ),
    ),
)


# ---------------------------------------------------------------------------
# Deterministic sanity checks (no LLM judge)
# ---------------------------------------------------------------------------

S4_TOOL_SPEC: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_node_status",
            "description": "Return CPU and memory status for a named compute node.",
            "parameters": {
                "type": "object",
                "properties": {
                    "node_name": {
                        "type": "string",
                        "description": "Identifier of the target node.",
                    },
                    "include_metrics": {
                        "type": "boolean",
                        "description": "Whether to attach numeric resource metrics.",
                    },
                },
                "required": ["node_name", "include_metrics"],
            },
        },
    }
]


def verify_s1_json(content: str) -> tuple[bool, str]:
    text = content.strip()
    if "```" in text:
        return False, "unexpected markdown code fence"
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc}"
    if not isinstance(data, dict):
        return False, f"expected JSON object, got {type(data).__name__}"
    expected_keys = {"service", "port", "enabled", "tags"}
    if set(data.keys()) != expected_keys:
        return False, f"unexpected keys: {sorted(data.keys())}"
    if not isinstance(data["service"], str) or data["service"] != "accord":
        return False, f"service mismatch: {data['service']!r}"
    if type(data["port"]) is not int or data["port"] != 8080:
        return False, f"port mismatch: {data['port']!r}"
    if data["enabled"] is not True:
        return False, f"enabled mismatch: {data['enabled']!r}"
    if data["tags"] != ["local", "bench"]:
        return False, f"tags mismatch: {data['tags']!r}"
    return True, "ok"


def verify_exact_line(content: str, expected: str, *, reject_garbled: bool = False, garbled: bool = False) -> tuple[bool, str]:
    if reject_garbled and garbled:
        return False, "garbled output detected"
    actual = content.strip()
    if actual != expected:
        return False, f"expected {expected!r}, got {actual[:120]!r}"
    return True, "ok"


def verify_s4_tool_call(tool_calls: list[dict[str, Any]]) -> tuple[bool, str]:
    if not tool_calls:
        return False, "no structured tool_calls returned"
    for call in tool_calls:
        fn = call.get("function")
        if not isinstance(fn, dict):
            continue
        if fn.get("name") != "lookup_node_status":
            continue
        raw_args = fn.get("arguments", "")
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                return False, f"tool arguments not valid JSON: {exc}"
        else:
            return False, f"unexpected arguments type: {type(raw_args).__name__}"
        if not isinstance(args, dict):
            return False, "tool arguments must be a JSON object"
        if args.get("node_name") != "worker-alpha":
            return False, f"node_name mismatch: {args.get('node_name')!r}"
        if args.get("include_metrics") is not True:
            return False, f"include_metrics mismatch: {args.get('include_metrics')!r}"
        return True, "ok"
    names = [
        c.get("function", {}).get("name")
        for c in tool_calls
        if isinstance(c, dict) and isinstance(c.get("function"), dict)
    ]
    return False, f"lookup_node_status not called (got {names!r})"


def build_s5_needle_prompt(target_chars: int = 15200) -> str:
    """Build an ~4K-token passage with a single verification code near 50%."""
    half = max(2000, target_chars // 2)
    first_half, next_idx = build_corpus_prefix(half, start_index=100)
    second_half, _ = build_corpus_prefix(half, start_index=next_idx)
    needle = "Archive verification code for batch nine is: QUARTZ-9183-MINT."
    return (
        "Read the technical archive below carefully.\n\n"
        f"{first_half}\n\n"
        f"{needle}\n\n"
        f"{second_half}\n\n"
        "Question: Return ONLY the archive verification code for batch nine on a "
        "single line, with no punctuation, prefix, or explanation."
    )


S1_PROMPT: str = (
    "Return a single strict JSON object with NO markdown fences and NO extra text. "
    "Use exactly these four keys and values: "
    "\"service\" set to string \"accord\", "
    "\"port\" set to integer 8080, "
    "\"enabled\" set to boolean true, and "
    "\"tags\" set to the array [\"local\", \"bench\"]."
)

S2_TURNS: tuple[str, str] = (
    "Remember the reference label AMBER-CEDAR-742 for later. Reply with only OK.",
    "Return ONLY the exact reference label you were asked to remember on a single line, with no quotes or extra text.",
)
S2_EXPECTED: str = "AMBER-CEDAR-742"

S3_TURNS: tuple[str, str, str] = (
    "Remember that the project codename is KESTREL. Reply with only READY.",
    "Remember that the release version is 4.19. Reply with only READY.",
    "Return ONLY the project codename and release version separated by a single slash, like EXAMPLE/1.0, with no angle brackets, quotes, or extra text.",
)
S3_EXPECTED: str = "KESTREL/4.19"

S4_PROMPT: str = (
    "Use the lookup_node_status tool to inspect node_name \"worker-alpha\" with "
    "include_metrics set to true. Do not answer with plain text; emit the tool call."
)

S5_EXPECTED: str = "QUARTZ-9183-MINT"

S6_EXPECTED: str = "分散推論の再現性を確認します"
S6_PROMPT: str = (
    "次の文を 1 文字も変えずに、そのまま 1 行で出力してください。"
    "前置き、鍵括弧、句点の追加は禁止です。\n"
    f"{S6_EXPECTED}"
)


# ---------------------------------------------------------------------------
# Cached multi-turn agent suite
# ---------------------------------------------------------------------------

AGENT_SYSTEM_PROMPT: str = (
    "You are a concise engineering assistant reviewing diagnostic logs and source "
    "excerpts from a local distributed inference setup. Summarize concrete facts "
    "only, cite the note or line tag, and stay within three short bullet points."
)

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_log_slice",
            "description": "Read a line range from a local benchmark diagnostic log.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    }
]


def build_agent_turn_message(turn_index: int, target_chars: int = 4400) -> str:
    """Return an ~1000-1500 token original code/log block for agent turn ``turn_index``."""
    block, _ = build_corpus_prefix(target_chars, start_index=500 + turn_index * 20)
    return (
        f"Turn {turn_index + 1} diagnostic excerpt (do not call a tool unless needed):\n\n"
        f"{block}\n\n"
        f"Summarize the single most important observation from Turn {turn_index + 1} "
        "in two concise sentences."
    )


# ---------------------------------------------------------------------------
# Simple deterministic garbled-output detector
# ---------------------------------------------------------------------------

_REPEAT_UNIT_RE = re.compile(r"(.{3,40}?)\1{5,}", re.DOTALL)
_REPEAT_SHORT_RE = re.compile(r"(\S{1,2})\1{23,}")
_BENIGN_DIVIDER_CHARS = frozenset("-=_~*#|+.\u2500\u2501\u2550")


def _is_benign_divider(span: str) -> bool:
    s = span.strip()
    return bool(s) and len(s) <= 120 and set(s) <= _BENIGN_DIVIDER_CHARS


def detect_garbled(text: str) -> tuple[bool, list[str]]:
    """Detect obvious corruption: U+FFFD, excess control chars, or severe repetition."""
    reasons: list[str] = []
    if not text:
        return False, reasons
    if "\ufffd" in text:
        reasons.append("contains_replacement_char")
    ctrl_count = sum(1 for ch in text if (ord(ch) < 32 and ch not in "\n\r\t") or ord(ch) == 127)
    if ctrl_count >= 3 or (len(text) > 0 and ctrl_count / len(text) > 0.02):
        reasons.append(f"excess_control_chars:{ctrl_count}")
    for m in _REPEAT_UNIT_RE.finditer(text):
        span = m.group(0)
        if _is_benign_divider(span):
            continue
        if span.strip() and len(span) >= 30:
            reasons.append("repeated_substring_loop")
            break
    for m in _REPEAT_SHORT_RE.finditer(text):
        if _is_benign_divider(m.group(0)):
            continue
        reasons.append("repeated_short_token_loop")
        break
    return bool(reasons), reasons
